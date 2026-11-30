#![cfg(unix)]

use std::fs::{self, OpenOptions as FileOptions};
use std::io::Write;
use std::os::unix::fs::MetadataExt;

use rustyred::engine::chunk_store::{
    ChunkStore, ChunkStoreCatalog, CommitMeta, ROOT_NAME_GRAPH, ROOT_NAME_REDCORE,
};
use rustyred::engine::hash::Hash;
use rustyred::engine::rr_file::RustyRed;
use rustyred::engine::versioned_graph::canonical_leaf_preimage;
use rustyred::{
    Database, DatabaseValue, EdgeRecord, GraphMutation, GraphMutationBatch, NodeRecord, OpenOptions,
};
use serde_json::json;
use theorem_surface_contracts::desktop::DeviceId;

#[test]
fn a_cold_value_refuses_to_capture_during_an_active_writer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value.rr");
    let db = Database::create(&path).unwrap();
    assert_eq!(
        DatabaseValue::open_read_only(&path).unwrap_err().code,
        "rr_writer_held"
    );
    drop(db);
    let genesis = DatabaseValue::open_read_only(&path).unwrap();
    assert_eq!(genesis.basis().revision(), 0);
    assert_eq!(genesis.basis().commit(), None);
    assert!(genesis.get_node("part").unwrap().is_none());
}

#[test]
fn a_cold_value_keeps_its_inode_across_later_history_pruning_and_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("value.rr");
    let options = OpenOptions::new().keep_history(false);
    let mut db = Database::create_with(&path, &options).unwrap();
    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(NodeRecord::new("part", ["Part"], json!({"price": 25}))),
        GraphMutation::NodeUpsert(NodeRecord::new("kit", ["Part"], json!({}))),
        GraphMutation::EdgeUpsert(EdgeRecord::new(
            "link",
            "kit",
            "USES",
            "part",
            json!({"qty": 2}),
        )),
    ]))
    .unwrap();
    let old_basis = db.value().unwrap().basis().clone();
    drop(db);

    let old = DatabaseValue::open_read_only(&path).unwrap();
    assert_eq!(old.basis(), &old_basis);
    let old_inode = fs::metadata(&path).unwrap().ino();
    let mut db = Database::open_with(&path, &options).unwrap();
    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(NodeRecord::new("part", ["Part"], json!({"price": 30}))),
        GraphMutation::EdgeDelete("link".to_owned()),
    ]))
    .unwrap();
    assert!(db.compact().unwrap().chunks_removed > 0);
    assert_ne!(fs::metadata(&path).unwrap().ino(), old_inode);
    drop(db);
    let db = Database::open_with(&path, &options).unwrap();
    assert_eq!(
        db.value()
            .unwrap()
            .get_node("part")
            .unwrap()
            .unwrap()
            .properties,
        json!({"price": 30})
    );
    assert_eq!(
        old.get_node("part").unwrap().unwrap().properties,
        json!({"price": 25})
    );
    assert_eq!(
        old.get_edge("link").unwrap().unwrap().properties,
        json!({"qty": 2})
    );
    drop(db);
    let latest = DatabaseValue::open_read_only(&path).unwrap();
    assert_eq!(latest.basis().revision(), old_basis.revision() + 1);
    assert!(latest.get_edge("link").unwrap().is_none());
}

#[test]
fn cold_values_refuse_a_torn_tail_without_repairing_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("torn.rr");
    drop(Database::create(&path).unwrap());
    let mut file = FileOptions::new().append(true).open(&path).unwrap();
    file.write_all(b"RRCJ").unwrap();
    file.sync_all().unwrap();
    drop(file);
    let before = fs::read(&path).unwrap();
    assert_eq!(
        DatabaseValue::open_read_only(&path).unwrap_err().code,
        "chunk_store_inventory_torn_tail"
    );
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn cold_values_refuse_oversized_redcore_state() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large-state.rr");
    let file = RustyRed::create(&path, &DeviceId::new("fixture")).unwrap();
    let graph = canonical_leaf_preimage(&[]).unwrap();
    let state = vec![0; 4 * 1024 * 1024 + 1];
    let graph_root = Hash::of(&graph);
    let state_root = Hash::of(&state);
    file.store()
        .write(&[(graph_root, &graph), (state_root, &state)])
        .unwrap();
    file.store()
        .commit_catalog_updates(
            &[
                (ROOT_NAME_GRAPH.to_owned(), Some(graph_root)),
                (ROOT_NAME_REDCORE.to_owned(), Some(state_root)),
            ]
            .into(),
            CommitMeta {
                parents: vec![],
                author: "fixture".to_owned(),
                message: "synthetic oversized state".to_owned(),
                timestamp_unix_ms: 0,
                graph_version: 1,
            },
        )
        .unwrap();
    drop(file);
    assert_eq!(
        DatabaseValue::open_read_only(&path).unwrap_err().code,
        "chunk_read_bound_refused"
    );
}

#[test]
fn cold_values_refuse_a_catalog_that_disagrees_with_the_graph_state() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wrong-graph.rr");
    let mut db = Database::create(&path).unwrap();
    db.upsert_node(NodeRecord::new("part", ["Part"], json!({})))
        .unwrap();
    drop(db);
    let file = RustyRed::open(&path, &DeviceId::new("fixture")).unwrap();
    let empty_graph = canonical_leaf_preimage(&[]).unwrap();
    let empty_root = Hash::of(&empty_graph);
    file.store().write(&[(empty_root, &empty_graph)]).unwrap();
    file.store()
        .commit_catalog_updates(
            &[(ROOT_NAME_GRAPH.to_owned(), Some(empty_root))].into(),
            CommitMeta {
                parents: vec![],
                author: "fixture".to_owned(),
                message: "catalog graph differs from state".to_owned(),
                timestamp_unix_ms: 0,
                graph_version: 1,
            },
        )
        .unwrap();
    drop(file);
    assert_eq!(
        DatabaseValue::open_read_only(&path).unwrap_err().code,
        "redcore_journal_graph_root_mismatch"
    );
}
