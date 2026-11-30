use std::collections::BTreeSet;

use rustyred::engine::incremental::{
    apply_delta, edge_fact, install_rules, path_program, present_facts, FactDelta,
    INCREMENTAL_INDEX_LABEL, INCREMENTAL_INDEX_NODE_ID,
};
#[cfg(unix)]
use rustyred::DatabaseValue;
use rustyred::{
    ChangeCursor, ChangeFeedPage, CommandError, CommittedChange, Database, EdgeRecord,
    GraphMutation, GraphMutationBatch, NodeRecord,
};
use serde_json::json;

fn path_set(pairs: &[(&str, &str)]) -> BTreeSet<(String, String)> {
    pairs
        .iter()
        .map(|(from, to)| (from.to_string(), to.to_string()))
        .collect()
}

fn delivered(source: &Database, cursor: &ChangeCursor) -> CommittedChange {
    let ChangeFeedPage::Changes {
        mut transactions, ..
    } = source.change_page(cursor, 1).unwrap()
    else {
        panic!("cursor no longer retained")
    };
    transactions.pop().expect("one committed transaction")
}

fn vertex(id: &str) -> GraphMutation {
    GraphMutation::NodeUpsert(NodeRecord::new(id, ["Vertex"], json!({})))
}

fn link(id: &str, from: &str, to: &str) -> GraphMutation {
    GraphMutation::EdgeUpsert(EdgeRecord::new(id, from, "LINK", to, json!({})))
}

#[test]
fn managed_checkpoint_keeps_paths_and_cursor_at_one_accepted_basis() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("receiver.rr");
    let mut source = Database::create(directory.path().join("source.rr")).unwrap();
    let mut receiver = Database::create(&path).unwrap();
    let genesis = source.capture_changefeed().unwrap().cursor;
    receiver.initialize_path_view(&genesis).unwrap();
    let before = receiver.value().unwrap();
    assert_eq!(
        before
            .path_view_checkpoint()
            .unwrap()
            .unwrap()
            .current_through,
        genesis,
    );
    source
        .mutate(GraphMutationBatch::new([
            vertex("a"),
            vertex("b"),
            link("first", "a", "b"),
            link("duplicate", "a", "b"),
            link("cycle", "b", "a"),
        ]))
        .unwrap();
    let first = delivered(&source, &genesis);
    let receipt = receiver
        .apply_path_view_change(&first)
        .unwrap()
        .receipt()
        .clone();
    assert!(before
        .path_view_checkpoint()
        .unwrap()
        .unwrap()
        .paths
        .is_empty());
    drop(before);
    let cyclic = receiver
        .value()
        .unwrap()
        .path_view_checkpoint()
        .unwrap()
        .unwrap();
    assert_eq!(cyclic.current_through, first.after);
    assert_eq!(
        cyclic.paths,
        path_set(&[("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")])
    );

    source.designate_vector("Vertex", "embedding", 3).unwrap();
    let metadata_cursor = source.capture_changefeed().unwrap().cursor;
    source
        .mutate(GraphMutationBatch::new([GraphMutation::EdgeDelete(
            "first".into(),
        )]))
        .unwrap();
    let second = delivered(&source, &first.after);
    assert_eq!(
        second.after.basis().revision(),
        first.after.basis().revision() + 2
    );
    assert!(matches!(
        receiver.apply_path_view_change(&CommittedChange {
            before: genesis.clone(),
            ..second.clone()
        }),
        Err(CommandError::Rejected(error)) if error.code == "path_view_rebuild_required"
    ));
    receiver.apply_path_view_change(&second).unwrap();
    assert!(matches!(
        receiver.apply_path_view_change(&delivered(&source, &metadata_cursor)),
        Err(CommandError::Conflict(error)) if error.code == "redcore_operation_conflict"
    ));
    assert_eq!(
        receiver
            .value()
            .unwrap()
            .path_view_checkpoint()
            .unwrap()
            .unwrap()
            .paths,
        cyclic.paths,
    );

    source
        .mutate(GraphMutationBatch::new([GraphMutation::EdgeDelete(
            "duplicate".into(),
        )]))
        .unwrap();
    let third = delivered(&source, &second.after);
    drop(receiver);
    #[cfg(unix)]
    let reopened_value = DatabaseValue::open_read_only(&path).unwrap();
    #[cfg(unix)]
    assert_eq!(
        reopened_value
            .path_view_checkpoint()
            .unwrap()
            .unwrap()
            .current_through,
        second.after,
    );
    let mut receiver = Database::open(&path).unwrap();
    assert_eq!(
        receiver.apply_path_view_change(&first).unwrap().receipt(),
        &receipt
    );
    receiver.apply_path_view_change(&third).unwrap();
    let current = receiver
        .value()
        .unwrap()
        .path_view_checkpoint()
        .unwrap()
        .unwrap();
    assert_eq!(current.current_through, third.after);
    assert_eq!(current.paths, path_set(&[("b", "a")]));
    #[cfg(unix)]
    assert_eq!(
        reopened_value
            .path_view_checkpoint()
            .unwrap()
            .unwrap()
            .paths,
        cyclic.paths
    );
    assert_eq!(
        apply_delta(
            receiver.engine_mut().unwrap(),
            &[FactDelta::add(edge_fact("a", "b"))]
        )
        .unwrap_err()
        .code,
        "path_view_direct_write_refused",
    );
    assert_eq!(
        install_rules(receiver.engine_mut().unwrap(), &path_program())
            .unwrap_err()
            .code,
        "path_view_direct_write_refused",
    );
    assert!(present_facts(receiver.engine())
        .unwrap()
        .contains("path(b,a)"));
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn failed_native_publication_keeps_the_complete_old_checkpoint() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("receiver.rr");
    let mut source = Database::create(directory.path().join("source.rr")).unwrap();
    let genesis = source.capture_changefeed().unwrap().cursor;
    source
        .mutate(GraphMutationBatch::new([
            vertex("a"),
            vertex("b"),
            link("ab", "a", "b"),
        ]))
        .unwrap();
    let change = delivered(&source, &genesis);
    {
        let mut receiver = Database::create(&path).unwrap();
        receiver.initialize_path_view(&genesis).unwrap();
        receiver
            .journal_for_test()
            .inject_root_sync_failure_for_test(false, false);
        assert!(matches!(
            receiver.apply_path_view_change(&change),
            Err(CommandError::Rejected(_))
        ));
    }
    let mut receiver = Database::open(path).unwrap();
    let old = receiver
        .value()
        .unwrap()
        .path_view_checkpoint()
        .unwrap()
        .unwrap();
    assert_eq!(old.current_through, genesis);
    assert!(old.paths.is_empty());
    receiver.apply_path_view_change(&change).unwrap();
    let current = receiver
        .value()
        .unwrap()
        .path_view_checkpoint()
        .unwrap()
        .unwrap();
    assert_eq!(current.current_through, change.after);
    assert_eq!(current.paths, path_set(&[("a", "b")]));
}

#[test]
fn legacy_index_remains_readable_and_oversized_owner_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("legacy.rr");
    let mut receiver = Database::create(&path).unwrap();
    install_rules(receiver.engine_mut().unwrap(), &path_program()).unwrap();
    apply_delta(
        receiver.engine_mut().unwrap(),
        &[FactDelta::add(edge_fact("a", "b"))],
    )
    .unwrap();
    assert!(present_facts(receiver.engine())
        .unwrap()
        .contains("path(a,b)"));
    assert!(receiver
        .value()
        .unwrap()
        .path_view_checkpoint()
        .unwrap()
        .is_none());

    drop(receiver);
    #[cfg(unix)]
    assert!(DatabaseValue::open_read_only(&path)
        .unwrap()
        .path_view_checkpoint()
        .unwrap()
        .is_none());
    let mut receiver = Database::open(&path).unwrap();
    assert!(present_facts(receiver.engine())
        .unwrap()
        .contains("path(a,b)"));
    receiver
        .upsert_node(NodeRecord::new(
            INCREMENTAL_INDEX_NODE_ID,
            [INCREMENTAL_INDEX_LABEL],
            json!({"managed_path_view": "x".repeat(600 * 1024)}),
        ))
        .unwrap();
    assert_eq!(
        receiver
            .value()
            .unwrap()
            .path_view_checkpoint()
            .unwrap_err()
            .code,
        "chunk_read_bound_refused"
    );
}

#[test]
fn restore_refuses_corrupt_or_incompatible_checkpoint_state() {
    let directory = tempfile::tempdir().unwrap();
    let source = Database::create(directory.path().join("source.rr")).unwrap();
    let mut receiver = Database::create(directory.path().join("receiver.rr")).unwrap();
    let genesis = source.capture_changefeed().unwrap().cursor;
    receiver.initialize_path_view(&genesis).unwrap();
    let owner = receiver
        .value()
        .unwrap()
        .get_node(INCREMENTAL_INDEX_NODE_ID)
        .unwrap()
        .unwrap();
    let mut incompatible = owner.clone();
    incompatible.properties["managed_path_view"]["format_version"] = json!(2);
    receiver.upsert_node(incompatible).unwrap();
    assert_eq!(
        receiver
            .value()
            .unwrap()
            .path_view_checkpoint()
            .unwrap_err()
            .code,
        "path_view_format_unsupported"
    );

    let mut corrupt = owner;
    corrupt.properties["managed_path_view"]["source_cursor"] = json!("{}");
    receiver.upsert_node(corrupt).unwrap();
    assert_eq!(
        receiver
            .value()
            .unwrap()
            .path_view_checkpoint()
            .unwrap_err()
            .code,
        "path_view_invalid_checkpoint"
    );
}

#[test]
fn endpoint_limit_refuses_before_advancing_the_receipt_or_view() {
    let directory = tempfile::tempdir().unwrap();
    let mut source = Database::create(directory.path().join("source.rr")).unwrap();
    let mut receiver = Database::create(directory.path().join("receiver.rr")).unwrap();
    let genesis = source.capture_changefeed().unwrap().cursor;
    receiver.initialize_path_view(&genesis).unwrap();
    let vertices = ["a", "b", "c", "d", "e", "f", "g", "h"];
    source
        .mutate(GraphMutationBatch::new(
            vertices.iter().map(|id| vertex(id)).chain(
                vertices
                    .windows(2)
                    .map(|pair| link(pair[0], pair[0], pair[1])),
            ),
        ))
        .unwrap();
    let first = delivered(&source, &genesis);
    receiver.apply_path_view_change(&first).unwrap();
    let accepted = receiver.value().unwrap();
    assert_eq!(
        accepted
            .path_view_checkpoint()
            .unwrap()
            .unwrap()
            .paths
            .len(),
        28
    );
    source
        .mutate(GraphMutationBatch::new([vertex("i"), link("hi", "h", "i")]))
        .unwrap();
    let second = delivered(&source, &first.after);
    assert!(matches!(
        receiver.apply_path_view_change(&second),
        Err(CommandError::Rejected(error)) if error.code == "path_view_vertex_limit"
    ));
    assert_eq!(receiver.value().unwrap().basis(), accepted.basis());
}
