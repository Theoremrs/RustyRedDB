use std::sync::Arc;

use rustyred::engine::chunk_store::MemChunkStore;
use rustyred::{
    Database, DatabaseBasis, EdgeRecord, GraphMutation, GraphMutationBatch, NodeRecord, OpenOptions,
};
use serde_json::json;

#[test]
fn genesis_has_a_stable_database_scoped_basis() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value.rr");
    let db = Database::create(&path).unwrap();
    let value = db.value().unwrap();
    let genesis = value.basis().clone();
    assert_eq!(genesis.revision(), 0);
    assert_eq!(genesis.commit(), None);
    assert_eq!(genesis.logical_root(), None);
    assert_eq!(genesis.record_codec_version(), 1);
    assert_eq!(
        genesis.database_id(),
        db.inspect().unwrap().database_id.unwrap()
    );
    assert!(value.get_node("one").unwrap().is_none());
    assert!(value.get_edge("link").unwrap().is_none());
    let bytes = serde_json::to_vec(&genesis).unwrap();
    assert_eq!(
        serde_json::from_slice::<DatabaseBasis>(&bytes).unwrap(),
        genesis
    );

    drop(value);
    drop(db);
    assert_eq!(
        Database::open(&path).unwrap().value().unwrap().basis(),
        &genesis
    );
    let other = Database::create(dir.path().join("other.rr")).unwrap();
    assert_ne!(other.value().unwrap().basis(), &genesis);
}

#[test]
fn a_serialized_basis_requires_a_bounded_native_database_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path().join("basis.rr")).unwrap();
    let mut encoded = serde_json::to_value(db.value().unwrap().basis()).unwrap();
    encoded["database_id"] = json!("");
    assert!(serde_json::from_value::<DatabaseBasis>(encoded.clone()).is_err());
    encoded["database_id"] = json!("x".repeat(257));
    assert!(serde_json::from_value::<DatabaseBasis>(encoded).is_err());
}

#[test]
fn database_value_reads_the_same_records_after_later_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value.rr");
    let mut db = Database::create(&path).unwrap();
    let genesis = db.value().unwrap();
    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(NodeRecord::new("one", ["Part"], json!({"price": 25}))),
        GraphMutation::NodeUpsert(NodeRecord::new("two", ["Part"], json!({"price": 15}))),
        GraphMutation::EdgeUpsert(EdgeRecord::new(
            "link",
            "one",
            "USES",
            "two",
            json!({"qty": 1}),
        )),
    ]))
    .unwrap();
    let first = db.value().unwrap();
    assert_eq!(first.basis().revision(), 1);
    assert!(first.basis().commit().is_some());
    assert!(first.basis().logical_root().is_some());
    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(NodeRecord::new("one", ["Part"], json!({"price": 30}))),
        GraphMutation::EdgeDelete("link".to_owned()),
        GraphMutation::NodeDelete("two".to_owned()),
    ]))
    .unwrap();
    let latest = db.value().unwrap();
    assert_eq!(latest.basis().revision(), 2);
    assert_ne!(latest.basis().commit(), first.basis().commit());
    assert_eq!(
        first.get_node("one").unwrap().unwrap().properties,
        json!({"price": 25})
    );
    assert_eq!(
        first.get_edge("link").unwrap().unwrap().properties,
        json!({"qty": 1})
    );
    assert_eq!(
        latest.get_node("one").unwrap().unwrap().properties,
        json!({"price": 30})
    );
    assert!(latest.get_edge("link").unwrap().is_none());
    assert!(first.get_node("two").unwrap().is_some());
    assert!(latest.get_node("two").unwrap().is_none());
    assert!(genesis.get_node("one").unwrap().is_none());

    let accepted_basis = latest.basis().clone();
    drop(latest);
    drop(first);
    drop(genesis);
    drop(db);
    let reopened = Database::open(&path).unwrap();
    assert_eq!(reopened.value().unwrap().basis(), &accepted_basis);
}

#[test]
fn ttl_is_read_from_the_accepted_revision_until_deleted() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::create(dir.path().join("ttl.rr")).unwrap();
    db.upsert_node(NodeRecord::new(
        "expired",
        ["Part"],
        json!({"_ttl_expires_at_ms": 1}),
    ))
    .unwrap();
    let before_purge = db.value().unwrap();
    assert!(before_purge.get_node("expired").unwrap().is_some());
    assert_eq!(db.engine_mut().unwrap().purge_expired_nodes().unwrap(), 1);
    assert!(before_purge.get_node("expired").unwrap().is_some());
    assert!(db.value().unwrap().get_node("expired").unwrap().is_none());
}

#[test]
fn oversized_record_returns_a_read_budget_error() {
    let dir = tempfile::tempdir().unwrap();
    let options = OpenOptions::new().control_events(false);
    let mut db = Database::create_with(dir.path().join("large.rr"), &options).unwrap();
    db.upsert_node(NodeRecord::new(
        "large",
        ["Document"],
        json!({"body": "a".repeat(4 * 1024 * 1024)}),
    ))
    .unwrap();
    let value = db.value().unwrap();
    assert_eq!(
        value.get_node("large").unwrap_err().code,
        "chunk_read_bound_refused"
    );
    assert!(value.get_node("absent").unwrap().is_none());
}

#[test]
fn active_value_protects_pruned_history_until_its_last_clone_drops() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value.rr");
    let options = OpenOptions::new().keep_history(false);
    let mut db = Database::create_with(&path, &options).unwrap();
    db.upsert_node(NodeRecord::new("one", ["Part"], json!({"price": 25})))
        .unwrap();
    let value = db.value().unwrap();
    let clone = value.clone();
    drop(value);
    db.upsert_node(NodeRecord::new("one", ["Part"], json!({"price": 30})))
        .unwrap();

    let before_compaction = std::fs::read(&path).unwrap();
    #[cfg(feature = "test-fault-injection")]
    let before_requests = db.journal_for_test().chunk_requests_for_test().unwrap();
    assert_eq!(
        db.compact().unwrap_err().code,
        "chunk_store_compaction_retained_readers"
    );
    #[cfg(feature = "test-fault-injection")]
    {
        use rustyred::engine::chunk_store::{ChunkStore, ChunkStoreCompaction};
        let journal = db.journal_for_test();
        assert_eq!(journal.chunk_requests_for_test().unwrap(), before_requests);
        let root = journal.read_root().unwrap();
        assert_eq!(
            journal.compact_reachable(root, &[]).unwrap_err().code,
            "chunk_store_compaction_retained_readers"
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), before_compaction);
    assert_eq!(
        clone.get_node("one").unwrap().unwrap().properties,
        json!({"price": 25})
    );
    drop(db);
    assert_eq!(
        Database::open_with(&path, &options).err().unwrap().code,
        "rr_writer_held"
    );
    assert_eq!(
        clone.get_node("one").unwrap().unwrap().properties,
        json!({"price": 25})
    );
    drop(clone);

    let mut db = Database::open_with(&path, &options).unwrap();
    assert!(db.compact().unwrap().chunks_removed > 0);
    assert_eq!(
        db.value()
            .unwrap()
            .get_node("one")
            .unwrap()
            .unwrap()
            .properties,
        json!({"price": 30})
    );
}

#[test]
fn value_requires_native_writer_authority() {
    let dir = tempfile::tempdir().unwrap();
    let native = dir.path().join("value.rr");
    let _writer = Database::create(&native).unwrap();
    for db in [
        Database::open_read_only(&native).unwrap(),
        Database::in_memory(),
        Database::create_directory(dir.path().join("directory")).unwrap(),
        Database::with_chunk_store(Arc::new(MemChunkStore::new()), &OpenOptions::new()).unwrap(),
    ] {
        assert_eq!(db.value().unwrap_err().code, "database_value_unsupported");
    }
}

#[test]
fn swapped_native_graph_cannot_claim_the_other_databases_basis() {
    let dir = tempfile::tempdir().unwrap();
    let mut left = Database::create(dir.path().join("left.rr")).unwrap();
    let mut right = Database::create(dir.path().join("right.rr")).unwrap();
    std::mem::swap(left.engine_mut().unwrap(), right.engine_mut().unwrap());
    assert_eq!(left.value().unwrap_err().code, "database_value_unsupported");
    assert_eq!(
        right.value().unwrap_err().code,
        "database_value_unsupported"
    );
}

#[cfg(unix)]
#[test]
fn replaced_native_path_refuses_new_values_but_retains_existing_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value.rr");
    let mut db = Database::create(&path).unwrap();
    db.upsert_node(NodeRecord::new("original", ["Part"], json!({})))
        .unwrap();
    let value = db.value().unwrap();
    let replacement = dir.path().join("replacement.rr");
    drop(Database::create(&replacement).unwrap());
    std::fs::rename(&replacement, &path).unwrap();

    assert_eq!(db.value().unwrap_err().code, "chunk_store_journal_replaced");
    assert!(value.get_node("original").unwrap().is_some());
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn acquisition_and_point_reads_use_only_the_pages_they_need() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("many.rr");
    let options = OpenOptions::new().control_events(false);
    let mut db = Database::create_with(&path, &options).unwrap();
    let nodes = (0..1024).map(|i| {
        GraphMutation::NodeUpsert(NodeRecord::new(
            format!("row:{i:04}"),
            ["Row"],
            json!({"i": i}),
        ))
    });
    db.mutate(GraphMutationBatch::new(nodes)).unwrap();
    drop(db);

    let db = Database::open_with(&path, &options).unwrap();
    let journal = db.journal_for_test();
    let before = journal.chunk_requests_for_test().unwrap();
    let value = db.value().unwrap();
    assert_eq!(journal.chunk_requests_for_test().unwrap(), before);
    assert_eq!(
        value.get_node("row:0512").unwrap().unwrap().properties,
        json!({"i": 512})
    );
    let requests = journal.chunk_requests_for_test().unwrap() - before;
    eprintln!("value capture requested no chunks and point lookup requested {requests}");
    assert!(
        (1..=16).contains(&requests),
        "one point read requested {requests} chunks"
    );
}
