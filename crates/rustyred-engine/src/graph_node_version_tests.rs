use super::*;
use crate::{node_versions_hold, ABSENT_NODE_VERSION};
use serde_json::json;
use theorem_surface_contracts::desktop::DeviceId;

fn upsert(id: &str, body: Value) -> GraphMutation {
    GraphMutation::NodeUpsert(NodeRecord::new(id, ["Example"], body))
}

fn batch(id: &str) -> GraphMutationBatch {
    GraphMutationBatch::new([upsert(id, json!({"value": 1}))])
}

fn payload_ptr(graph: &RedCoreGraphStore, id: &str) -> *const u8 {
    GraphTtl::get_node_including_expired(graph, id)
        .unwrap()
        .properties["payload"]
        .as_str()
        .unwrap()
        .as_ptr()
}

#[test]
fn atomic_node_version_batch_preserves_ttl_and_tombstone_semantics() -> GraphStoreResult<()> {
    let mut store = RedCoreGraphStore::memory();
    let written = store.commit_batch(GraphMutationBatch::new([upsert(
        "expiring",
        json!({(TTL_PROPERTY): 1, "payload": "large".repeat(3000)}),
    )]))?;
    let expired_version = written.writes[0].version;
    let version = BTreeMap::from([("expiring".to_string(), expired_version)]);
    let absent = BTreeMap::from([("expiring".to_string(), ABSENT_NODE_VERSION)]);
    let payload = payload_ptr(&store, "expiring");
    assert!(node_versions_hold(&&store, &version));
    assert!(node_versions_hold(&store, &absent));
    assert!(store.commit_batch_if_node_versions(&version, batch("other"))?);
    assert_eq!(payload_ptr(&store, "expiring"), payload);

    assert!(store.commit_batch_if_node_versions(
        &absent,
        GraphMutationBatch::new([upsert("expiring", json!({"value": 1}))]),
    )?);
    assert!(!node_versions_hold(&store, &version));
    assert!(!node_versions_hold(&store, &absent));

    let live = GraphRead::get_node(&store, "expiring").unwrap().version;
    assert!(store.commit_batch_if_node_versions(
        &BTreeMap::from([("expiring".to_string(), live)]),
        GraphMutationBatch::new([GraphMutation::NodeDelete("expiring".to_string())]),
    )?);
    assert!(!node_versions_hold(
        &store,
        &BTreeMap::from([("expiring".to_string(), live)]),
    ));
    assert!(node_versions_hold(&store, &absent));
    Ok(())
}

#[test]
fn atomic_node_version_batch_checks_final_preparation_before_publication() -> GraphStoreResult<()> {
    let mut graph = RedCoreGraphStore::memory();
    graph.attach_batch_preparer(GraphBatchPreparer::new(|_, batch| {
        let mut batch = batch.clone();
        batch.mutations.push(upsert("derived", json!({"value": 2})));
        Ok(batch)
    }));
    let expected = BTreeMap::from([("target".to_string(), ABSENT_NODE_VERSION)]);
    let cursor = graph.sync_cursor();
    let error = graph
        .commit_batch_if_node_versions_checked(
            &expected,
            batch("target"),
            None,
            |prior, final_batch| {
                assert_eq!(final_batch.mutations.len(), 2);
                assert!(prior.get_node("target")?.is_none());
                assert!(prior.get_node("derived")?.is_none());
                Err(GraphStoreError::new(
                    "checked_batch_refused",
                    "fixture refusal",
                ))
            },
        )
        .unwrap_err();
    assert_eq!(error.code, "checked_batch_refused");
    assert_eq!(graph.sync_cursor(), cursor);
    assert!(graph.get_node("target")?.is_none());
    assert!(graph.get_node("derived")?.is_none());

    let stale_root = batch("target").with_expected_root(Hash::of(b"unknown graph root"));
    assert!(graph
        .commit_batch_if_node_versions_checked(&expected, stale_root, None, |_, _| unreachable!())
        .is_err());

    let (transaction, committed) = graph
        .commit_batch_if_node_versions_checked(
            &expected,
            batch("target"),
            Some(GraphCommitMetadata {
                author: "fixture".into(),
                message: "checked batch".into(),
                timestamp_unix_ms: 123,
            }),
            |_, _| Ok(()),
        )?
        .unwrap();
    assert_eq!(transaction.writes.len(), 2);
    assert_eq!(committed.mutations.len(), 2);
    assert_eq!(
        graph
            .pin_graph_history()?
            .head_revision()?
            .commit()
            .unwrap()
            .author,
        "fixture"
    );
    Ok(())
}

#[test]
fn atomic_node_version_batch_refuses_unowned_backends() -> GraphStoreResult<()> {
    let (mut resident, mut injected) = (
        InMemoryGraphStore::new(),
        RedCoreGraphStore::open_with_chunk_store(
            RedCoreGraphStore::memory().unified_chunk_store(),
            RedCoreOptions::default(),
        )?,
    );
    let expected = BTreeMap::from([("target".to_string(), ABSENT_NODE_VERSION)]);
    for writer in [&mut resident as &mut dyn GraphAtomic, &mut injected] {
        let error = writer
            .commit_node_version_batch_atomic(&expected, batch("target"))
            .unwrap_err();
        assert_eq!(error.code, "node_version_batch_unsupported");
    }
    assert!(resident.get_node("target").is_none());
    assert!(injected.get_node("target")?.is_none());
    Ok(())
}

#[test]
fn atomic_node_version_batch_serializes_conflicting_writers_and_reopens() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("guarded.RR");
    let device = DeviceId::new("node-version test");
    let file = RustyRed::create(&path, &device)?;
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    let duplicate = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default());
    assert!(duplicate.is_err());
    let created = graph.commit_batch(GraphMutationBatch::new([
        upsert("observed", json!({"value": 1})),
        upsert("untouched", json!({"payload": "existing".repeat(5000)})),
    ]))?;
    let guarded_version = created.writes[0].version;
    let observed = BTreeMap::from([
        ("claimed".to_string(), ABSENT_NODE_VERSION),
        ("observed".to_string(), guarded_version),
    ]);
    let unrelated = graph.commit_batch(batch("unrelated"))?;
    let payload = payload_ptr(&graph, "untouched");
    let original_len = std::fs::metadata(&path).unwrap().len();
    let original_cursor = graph.sync_cursor();
    assert!(!graph.commit_batch_if_node_versions(
        &BTreeMap::from([
            ("claimed".to_string(), ABSENT_NODE_VERSION),
            ("observed".to_string(), guarded_version + 1),
        ]),
        batch("mismatch"),
    )?);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), original_len);
    assert_eq!(graph.sync_cursor(), original_cursor);
    assert_eq!(payload_ptr(&graph, "untouched"), payload);

    let writer = std::sync::Mutex::new(graph);
    let start = std::sync::Barrier::new(2);
    let attempt = |candidate| {
        start.wait();
        writer.lock().unwrap().commit_node_version_batch_atomic(
            &observed,
            GraphMutationBatch::new([
                upsert("claimed", json!({"winner": candidate})),
                upsert(candidate, json!({"value": 2})),
            ]),
        )
    };
    let outcomes = std::thread::scope(|scope| {
        let first = scope.spawn(|| attempt("first"));
        let second = scope.spawn(|| attempt("second"));
        Ok::<_, GraphStoreError>([first.join().unwrap()?, second.join().unwrap()?])
    })?;
    assert_ne!(outcomes[0], outcomes[1]);
    let (winner, loser) = if outcomes[0] {
        ("first", "second")
    } else {
        ("second", "first")
    };
    let graph = writer.into_inner().unwrap();
    assert_eq!(payload_ptr(&graph, "untouched"), payload);
    assert_eq!(graph.last_txn_id, unrelated.txn_id + 1);
    let accepted_cursor = graph.sync_cursor();
    drop(graph);
    drop(file);

    let file = RustyRed::open(&path, &device)?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    assert_eq!(
        graph.get_node("claimed")?.unwrap().properties["winner"],
        winner
    );
    assert!(graph.get_node(winner)?.is_some());
    assert!(graph.get_node(loser)?.is_none());
    assert!(graph.get_node("mismatch")?.is_none());
    assert_eq!(graph.sync_cursor(), accepted_cursor);
    Ok(())
}

#[test]
fn atomic_node_version_batch_keeps_uncertain_publication_distinct_from_conflict(
) -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let options = RedCoreOptions {
        durability: RedCoreDurability::AofAlways,
        snapshot_interval_writes: 0,
        strict_acid: true,
    };
    let mut graph = RedCoreGraphStore::open(dir.path(), options.clone())?;
    let prior = graph.commit_batch(batch("existing"))?;
    let version = prior.writes[0].version;
    let expected = BTreeMap::from([
        ("claimed".to_string(), ABSENT_NODE_VERSION),
        ("existing".to_string(), version),
    ]);
    let install = || {
        GraphMutationBatch::new([
            upsert("claimed", json!({"value": 1})),
            upsert("second", json!({"value": 2})),
        ])
    };
    let journal = graph.chunk_store_handle().unwrap();
    journal.inject_root_sync_failure_for_test(true, true);
    let uncertain = graph
        .commit_batch_if_node_versions(&expected, install())
        .unwrap_err();
    assert_eq!(uncertain.code, "chunk_store_journal_poisoned");
    // A stale condition cannot give a definitive answer about a poisoned journal.
    let known_stale = BTreeMap::from([("existing".to_string(), version + 1)]);
    let refused = graph
        .commit_batch_if_node_versions(&known_stale, install())
        .unwrap_err();
    assert_eq!(refused.code, uncertain.code);
    drop(journal);
    drop(graph);

    let mut graph = RedCoreGraphStore::open(dir.path(), options)?;
    assert!(graph.get_node("claimed")?.is_some());
    assert!(graph.get_node("second")?.is_some());
    assert!(!graph.commit_batch_if_node_versions(&expected, install())?);
    assert_eq!(graph.last_txn_id, prior.txn_id + 1);
    Ok(())
}
