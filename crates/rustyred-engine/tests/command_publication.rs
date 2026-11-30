use std::collections::BTreeMap;

use rustyred_thg_core::chunk_store::{
    ChunkStore, ChunkStoreCatalog, CommitMeta, ROOT_NAME_GRAPH, ROOT_NAME_OPERATIONS,
};
use rustyred_thg_core::graph_store::{
    RedCoreGraphStore, RedCoreOptions, MAX_OPERATION_RESULT_BYTES,
};
use rustyred_thg_core::hash::Hash;
use rustyred_thg_core::reachability::{compact_committed_reachable, CoreReachabilityCodec};
use rustyred_thg_core::rr_file::RustyRed;
use rustyred_thg_core::versioned_graph::{
    build_prolly_tree_from_entries, canonical_leaf_preimage, canonical_parent_preimage,
    decode_canonical_tree_node, GraphObjectKind, GraphTreeChild, GraphTreeEntry, StoredProllyNode,
};
use rustyred_thg_core::{GraphMutation, GraphMutationBatch, GraphRead, NodeRecord};
use serde_json::json;
use theorem_surface_contracts::desktop::DeviceId;

fn batch(id: &str) -> GraphMutationBatch {
    GraphMutationBatch::new([GraphMutation::NodeUpsert(NodeRecord::new(
        id,
        ["Record"],
        json!({"value": id}),
    ))])
}

#[test]
fn original_operation_survives_unretained_history_compaction_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("commands.RR");
    let device = DeviceId::new("operation-retention");
    let file = RustyRed::create(&path, &device).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    graph.set_keep_history(false);

    let key = Hash::of(b"operation id");
    let digest = Hash::of(b"request digest");
    assert!(graph.lookup_committed_operation(key).unwrap().is_none());
    let mut command = batch("accepted");
    command.expected_root = Some(Hash::from_bytes(graph.sync_cursor().root));
    let receipt = graph
        .commit_operation(key, digest, b"original result".to_vec(), command.clone())
        .unwrap();
    assert_eq!(receipt.txn_id, 1);
    assert_eq!(receipt.request_digest, digest);
    assert_eq!(receipt.result, b"original result");
    assert_eq!(
        receipt.commit_id,
        graph
            .pin_graph_history()
            .unwrap()
            .head_roots()
            .logical_commit
    );
    assert!(receipt.maintenance_failure.is_none());

    graph.commit_batch(batch("later")).unwrap();
    let prior_publication = file.committed_root().unwrap().unwrap();
    let next_key = Hash::of(b"distinct operation");
    let later = graph
        .commit_operation(
            next_key,
            digest,
            b"another result".to_vec(),
            batch("another"),
        )
        .unwrap();
    assert_eq!(
        file.committed_root().unwrap().unwrap().meta.parents,
        [prior_publication.commit],
        "the accepted command must publish exactly one physical graph/catalog commit",
    );
    let head = graph.sync_cursor();
    assert_eq!(head.txn_id, 3);
    assert_eq!(
        graph
            .commit_operation(
                key,
                digest,
                b"discarded retry result".to_vec(),
                command.clone()
            )
            .unwrap(),
        receipt,
    );
    assert_eq!(
        graph
            .commit_operation(key, Hash::of(b"changed"), vec![], command)
            .unwrap_err()
            .code,
        "redcore_operation_conflict",
    );
    assert_eq!(graph.sync_cursor(), head);

    compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec).unwrap();
    drop(graph);
    drop(file);
    let file = RustyRed::open(&path, &device).unwrap();
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    assert_eq!(
        graph.lookup_committed_operation(key).unwrap(),
        Some(receipt)
    );
    assert_eq!(
        graph.lookup_committed_operation(next_key).unwrap(),
        Some(later)
    );
    assert!(GraphRead::get_node(&graph, "accepted").is_some());
    assert_eq!(graph.sync_cursor(), head);
}

#[test]
fn a_native_file_handle_claims_one_graph_writer() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-writer");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    assert_eq!(
        RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())
            .unwrap_err()
            .code,
        "redcore_graph_writer_held",
    );
    let unified = graph.unified_chunk_store();
    let clone = file.store().as_ref().clone();
    assert_eq!(
        RedCoreGraphStore::open_with_chunk_store(unified.clone(), RedCoreOptions::default())
            .unwrap_err()
            .code,
        "redcore_graph_writer_held",
    );
    assert_eq!(
        RedCoreGraphStore::open_with_chunk_store(
            std::sync::Arc::new(clone),
            RedCoreOptions::default()
        )
        .unwrap_err()
        .code,
        "redcore_graph_writer_held",
    );
    drop(graph);
    let raw = RedCoreGraphStore::open_with_chunk_store(unified, RedCoreOptions::default()).unwrap();
    assert_eq!(
        RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())
            .unwrap_err()
            .code,
        "redcore_graph_writer_held",
    );
    drop(raw);
    RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
}

#[test]
fn a_directory_journal_clone_cannot_mount_a_second_graph_writer() {
    let dir = tempfile::tempdir().unwrap();
    let graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default()).unwrap();
    let clone = graph.unified_chunk_store();
    assert_eq!(
        RedCoreGraphStore::open_with_chunk_store(clone.clone(), RedCoreOptions::default())
            .unwrap_err()
            .code,
        "redcore_graph_writer_held",
    );
    drop(graph);
    RedCoreGraphStore::open_with_chunk_store(clone, RedCoreOptions::default()).unwrap();
}

fn fixture_meta() -> CommitMeta {
    CommitMeta {
        parents: vec![],
        author: "test".to_owned(),
        message: "install malformed test data".to_owned(),
        timestamp_unix_ms: 0,
        graph_version: 1,
    }
}

#[test]
fn a_failed_native_recovery_releases_the_graph_writer_claim() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-invalid-graph");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let bytes = b"not a recoverable graph";
    let address = Hash::of(bytes);
    file.store().write(&[(address, bytes)]).unwrap();
    file.store()
        .commit_catalog_updates(
            &BTreeMap::from([(ROOT_NAME_GRAPH.to_string(), Some(address))]),
            fixture_meta(),
        )
        .unwrap();
    for _ in 0..2 {
        assert_eq!(
            RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())
                .unwrap_err()
                .code,
            "redcore_journal_state_root_missing",
        );
    }
}

#[test]
fn malformed_indexed_receipt_prevents_lookup_and_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-invalid-receipt");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    graph.commit_batch(batch("baseline")).unwrap();
    let key = Hash::of(b"indexed operation");
    let malformed_receipt = b"not an operation receipt";
    let receipt_hash = Hash::of(malformed_receipt);
    file.store()
        .write(&[(receipt_hash, malformed_receipt)])
        .unwrap();
    let index = build_prolly_tree_from_entries(
        file.store().as_ref(),
        vec![GraphTreeEntry {
            key: key.to_string(),
            kind: GraphObjectKind::Node,
            object_hash: receipt_hash,
            tombstone: false,
        }],
    )
    .unwrap();
    file.store()
        .commit_catalog_updates(
            &BTreeMap::from([(ROOT_NAME_OPERATIONS.to_string(), Some(index.root))]),
            fixture_meta(),
        )
        .unwrap();
    assert_eq!(
        graph.lookup_committed_operation(key).unwrap_err().code,
        "redcore_operation_integrity"
    );
    assert_eq!(
        compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec)
            .unwrap_err()
            .code,
        "redcore_operation_integrity"
    );
    assert!(file.store().has(receipt_hash).unwrap());
}

#[test]
fn compact_rejects_a_receipt_address_shared_by_unrelated_operation_keys() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-mismatched-index");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    let accepted = Hash::of(b"accepted operation");
    graph
        .commit_operation(accepted, Hash::of(b"digest"), vec![123], batch("baseline"))
        .unwrap();
    let committed_index = file
        .catalog()
        .unwrap()
        .unwrap()
        .get(ROOT_NAME_OPERATIONS)
        .unwrap();
    let bytes = file.store().get(committed_index).unwrap().unwrap();
    let StoredProllyNode::Leaf(mut entries) =
        decode_canonical_tree_node(committed_index, &bytes).unwrap()
    else {
        panic!("one receipt must occupy a leaf");
    };
    let receipt_address = entries[0].object_hash;
    // Visit the correctly keyed receipt first to exercise traversal deduplication.
    let wrong_key = Hash::from_bytes([u8::MAX; 32]);
    entries.push(GraphTreeEntry {
        key: wrong_key.to_string(),
        kind: GraphObjectKind::Node,
        object_hash: receipt_address,
        tombstone: false,
    });
    entries.sort_unstable_by(|left, right| left.key.cmp(&right.key));
    let index = build_prolly_tree_from_entries(file.store().as_ref(), entries).unwrap();
    file.store()
        .commit_catalog_updates(
            &BTreeMap::from([(ROOT_NAME_OPERATIONS.to_string(), Some(index.root))]),
            fixture_meta(),
        )
        .unwrap();
    assert_eq!(
        graph
            .lookup_committed_operation(wrong_key)
            .unwrap_err()
            .code,
        "redcore_operation_integrity"
    );
    assert_eq!(
        compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec)
            .unwrap_err()
            .code,
        "redcore_operation_integrity"
    );
    assert!(file.store().has(receipt_address).unwrap());
}

#[test]
fn invalid_index_nodes_cannot_return_an_authoritative_miss() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-index-bounds");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    graph.commit_batch(batch("baseline")).unwrap();
    let key = Hash::of(b"requested operation");

    let typed_invalid = canonical_leaf_preimage(&[GraphTreeEntry {
        key: "not-an-operation-key".to_string(),
        kind: GraphObjectKind::Node,
        object_hash: Hash::of(b"referent"),
        tombstone: false,
    }])
    .unwrap();
    let oversized = vec![0; 1024 * 1024 + 1];
    let oversized_hash = Hash::of(&oversized);
    file.store()
        .write(&[(oversized_hash, oversized.as_slice())])
        .unwrap();
    let parent_of_oversized = canonical_parent_preimage(&[GraphTreeChild {
        hash: oversized_hash,
        first_key: key.to_string(),
        last_key: key.to_string(),
        entries_total: 1,
    }])
    .unwrap();

    for (bytes, code) in [
        (typed_invalid, "redcore_operation_integrity"),
        (oversized, "chunk_read_bound_refused"),
        (parent_of_oversized, "chunk_read_bound_refused"),
    ] {
        let address = Hash::of(&bytes);
        file.store().write(&[(address, &bytes)]).unwrap();
        file.store()
            .commit_catalog_updates(
                &BTreeMap::from([(ROOT_NAME_OPERATIONS.to_string(), Some(address))]),
                fixture_meta(),
            )
            .unwrap();
        assert_eq!(
            graph.lookup_committed_operation(key).unwrap_err().code,
            code
        );
    }
}

#[test]
fn result_too_large_does_not_mutate_graph_or_index() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-bounded-result");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    let key = Hash::of(b"oversized operation");
    let digest = Hash::of(b"request digest");
    let root = file.committed_root().unwrap();
    let error = graph
        .commit_operation(
            key,
            digest,
            vec![0; MAX_OPERATION_RESULT_BYTES + 1],
            batch("rejected"),
        )
        .unwrap_err();
    assert_eq!(error.code, "redcore_operation_result_too_large");
    assert_eq!(file.committed_root().unwrap(), root);
    assert!(graph.lookup_committed_operation(key).unwrap().is_none());
    assert!(GraphRead::get_node(&graph, "rejected").is_none());
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn root_barrier_faults_resolve_graph_and_receipt_together() {
    enum Fault {
        PartialRootFrame,
        FailedSyncWithRollback,
        FailedSyncWithoutRollback,
    }

    for fault in [
        Fault::PartialRootFrame,
        Fault::FailedSyncWithRollback,
        Fault::FailedSyncWithoutRollback,
    ] {
        let accepted = matches!(fault, Fault::FailedSyncWithoutRollback);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("commands.RR");
        let device = DeviceId::new("operation-barrier");
        let file = RustyRed::create(&path, &device).unwrap();
        let mut graph =
            RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
        graph.commit_batch(batch("baseline")).unwrap();
        let key = Hash::of(b"injected operation id");
        let digest = Hash::of(b"request digest");
        match fault {
            Fault::PartialRootFrame => file.store().inject_root_append_failure_for_test(1, false),
            Fault::FailedSyncWithRollback => {
                file.store().inject_root_sync_failure_for_test(true, false)
            }
            Fault::FailedSyncWithoutRollback => {
                file.store().inject_root_sync_failure_for_test(true, true)
            }
        }
        let error = graph
            .commit_operation(key, digest, b"one result".to_vec(), batch("target"))
            .unwrap_err();
        if accepted {
            assert_eq!(error.code, "chunk_store_journal_poisoned");
            assert_eq!(
                graph.lookup_committed_operation(key).unwrap_err().code,
                error.code
            );
            assert_eq!(
                graph
                    .commit_operation(
                        Hash::of(b"new operation on poisoned writer"),
                        digest,
                        vec![],
                        batch("blocked")
                    )
                    .unwrap_err()
                    .code,
                error.code,
            );
        } else {
            assert!(graph.lookup_committed_operation(key).unwrap().is_none());
        }
        drop(graph);
        drop(file);

        let file = RustyRed::open(&path, &device).unwrap();
        let mut graph =
            RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
        let saved = graph.lookup_committed_operation(key).unwrap();
        assert_eq!(saved.is_some(), accepted);
        assert_eq!(GraphRead::get_node(&graph, "target").is_some(), accepted);
        let receipt = graph
            .commit_operation(key, digest, b"one result".to_vec(), batch("target"))
            .unwrap();
        assert_eq!(receipt.txn_id, 2);
        assert_eq!(graph.sync_cursor().txn_id, 2);
        if let Some(saved) = saved {
            assert_eq!(receipt, saved);
        }
    }
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn accepted_result_reports_failed_vector_pin_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let device = DeviceId::new("operation-maintenance");
    let file = RustyRed::create(dir.path().join("commands.RR"), &device).unwrap();
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default()).unwrap();
    graph
        .designate_vector_property("Record", "embedding", 2)
        .unwrap();
    let vector = NodeRecord::new("with-vector", ["Record"], json!({"embedding": [1.0, 0.0]}));
    let key = Hash::of(b"operation with vector");
    let digest = Hash::of(b"request digest");
    file.store().inject_claimed_release_failure_for_test();
    let receipt = graph
        .commit_operation(
            key,
            digest,
            b"original result".to_vec(),
            GraphMutationBatch::new([GraphMutation::NodeUpsert(vector)]),
        )
        .unwrap();
    assert_eq!(receipt.txn_id, 2);
    assert_eq!(
        receipt.maintenance_failure.unwrap().code,
        "chunk_store_injected_claimed_release_failure"
    );
    assert!(GraphRead::get_node(&graph, "with-vector").is_some());
    let saved = graph.lookup_committed_operation(key).unwrap().unwrap();
    assert!(saved.maintenance_failure.is_none());
    assert_eq!(saved.commit_id, receipt.commit_id);
    assert_eq!(saved.result, b"original result");
}
