use rustyred::{
    ChangeCursor, ChangeFeedPage, Database, EdgeRecord, GraphMutation, GraphMutationBatch,
    GraphRecordChange, NodeRecord,
};
use serde_json::json;

fn node(id: &str, stock: u64) -> NodeRecord {
    NodeRecord::new(id, ["Part"], json!({"stock": stock}))
}

#[test]
fn snapshot_and_cursor_replay_complete_ordered_transactions_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("feed.rr");
    let mut db = Database::create(&path).unwrap();
    db.upsert_node(node("one", 8)).unwrap();
    let captured = db.capture_changefeed().unwrap();
    let cursor: ChangeCursor =
        serde_json::from_slice(&serde_json::to_vec(&captured.cursor).unwrap()).unwrap();
    assert_eq!(cursor.basis(), captured.value.basis());
    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(node("one", 5)),
        GraphMutation::NodeUpsert(node("two", 3)),
        GraphMutation::EdgeUpsert(EdgeRecord::new("link", "one", "USES", "two", json!({}))),
    ]))
    .unwrap();
    db.designate_vector("Part", "embedding", 3).unwrap();
    db.mutate(GraphMutationBatch::new([GraphMutation::NodeDelete(
        "two".into(),
    )]))
    .unwrap();
    assert_eq!(
        captured.value.get_node("one").unwrap().unwrap().properties["stock"],
        8
    );
    let first = db.change_page(&cursor, 1).unwrap();
    let ChangeFeedPage::Changes {
        transactions,
        next,
        has_more: true,
    } = &first
    else {
        panic!("expected first page: {first:?}")
    };
    assert_eq!(transactions.len(), 1);
    assert_eq!(&transactions[0].before, &cursor);
    assert_eq!(&transactions[0].after, next);
    assert_eq!(transactions[0].changes.len(), 5);
    assert_eq!(
        transactions[0]
            .changes
            .iter()
            .filter(|change| matches!(change,
                GraphRecordChange::Node { before: None, after: Some(record), .. }
                    if record.labels.iter().any(|label| label == "ControlEvent")
            ))
            .count(),
        2
    );
    assert!(transactions[0].changes.iter().any(|change| matches!(change, GraphRecordChange::Node { id, before: Some(old), after: Some(new) } if id == "one" && old.properties["stock"] == 8 && new.properties["stock"] == 5)));
    drop(captured);
    db.compact().unwrap();
    drop(db);
    let db = Database::open(&path).unwrap();
    assert_eq!(db.change_page(&cursor, 1).unwrap(), first);
    let second = db.change_page(next, 1).unwrap();
    let ChangeFeedPage::Changes {
        transactions,
        next: end,
        has_more: false,
    } = second
    else {
        panic!("expected last page")
    };
    assert_eq!(transactions.len(), 1);
    assert_eq!(transactions[0].before, *next);
    assert_eq!(transactions[0].after, end);
    assert_eq!(end.basis().revision(), next.basis().revision() + 2);
    assert!(transactions[0].changes.iter().any(|change| matches!(change, GraphRecordChange::Node { id, before: Some(_), after: None } if id == "two")));
    assert!(transactions[0].changes.iter().any(|change| matches!(change, GraphRecordChange::Edge { id, before: Some(_), after: None } if id == "link")));
    assert!(
        matches!(db.change_page(&end, 1).unwrap(), ChangeFeedPage::Changes { transactions, next, has_more: false } if transactions.is_empty() && next == end)
    );
}

#[test]
fn pruning_and_compaction_require_resnapshot_of_an_expired_cursor() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("feed.rr");
    let mut db = Database::create(&path).unwrap();
    db.upsert_node(node("one", 8)).unwrap();
    let old = db.capture_changefeed().unwrap().cursor;
    db.engine_mut().unwrap().set_keep_history(false);
    assert_eq!(
        db.capture_changefeed().unwrap().retention,
        rustyred::ChangeRetention::LatestCommitOnly
    );
    db.upsert_node(node("one", 4)).unwrap();
    assert_eq!(
        db.change_page(&old, 1).unwrap(),
        ChangeFeedPage::ResnapshotRequired
    );
    db.compact().unwrap();
    drop(db);
    let mut db = Database::open(&path).unwrap();
    assert_eq!(
        db.change_page(&old, 1).unwrap(),
        ChangeFeedPage::ResnapshotRequired
    );
    let captured = db.capture_changefeed().unwrap();
    db.upsert_node(node("one", 3)).unwrap();
    assert!(
        matches!(db.change_page(&captured.cursor, 1).unwrap(), ChangeFeedPage::Changes { transactions, .. } if transactions.len() == 1)
    );
}

#[test]
fn oversized_transaction_does_not_discard_a_completed_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::create(dir.path().join("feed.rr")).unwrap();
    let start = db.capture_changefeed().unwrap().cursor;
    db.upsert_node(node("one", 1)).unwrap();
    db.mutate(GraphMutationBatch::new((0..257).map(|i| {
        GraphMutation::NodeUpsert(node(&format!("large:{i}"), 1))
    })))
    .unwrap();
    let ChangeFeedPage::Changes {
        transactions,
        next,
        has_more: true,
    } = db.change_page(&start, 2).unwrap()
    else {
        panic!("expected complete prefix")
    };
    assert_eq!(transactions.len(), 1);
    assert_eq!(next.basis().revision(), 1);
    assert_eq!(
        db.change_page(&next, 1).unwrap_err().code,
        "change_feed_transaction_too_large"
    );
}

#[test]
fn a_page_byte_limit_keeps_the_next_complete_transaction_for_later() {
    let dir = tempfile::tempdir().unwrap();
    let options = rustyred::OpenOptions::new().control_events(false);
    let mut db = Database::create_with(dir.path().join("feed.rr"), &options).unwrap();
    let start = db.capture_changefeed().unwrap().cursor;
    for id in ["first", "second"] {
        db.upsert_node(NodeRecord::new(
            id,
            ["Document"],
            json!({"body": id.repeat(4 * 1024 * 1024)}),
        ))
        .unwrap();
    }
    let ChangeFeedPage::Changes {
        transactions,
        next,
        has_more: true,
    } = db.change_page(&start, 2).unwrap()
    else {
        panic!("expected complete prefix at the byte limit")
    };
    assert_eq!(transactions.len(), 1);
    assert_eq!(next.basis().revision(), 1);
    let ChangeFeedPage::Changes {
        transactions,
        next,
        has_more: false,
    } = db.change_page(&next, 2).unwrap()
    else {
        panic!("expected remaining transaction")
    };
    assert_eq!(transactions.len(), 1);
    assert_eq!(next.basis().revision(), 2);
}

#[test]
fn a_different_database_id_requires_resnapshot() {
    let dir = tempfile::tempdir().unwrap();
    let source = Database::create(dir.path().join("source.rr")).unwrap();
    let other = Database::create(dir.path().join("other.rr")).unwrap();
    let cursor = source.capture_changefeed().unwrap().cursor;
    assert_eq!(
        other.change_page(&cursor, 1).unwrap(),
        ChangeFeedPage::ResnapshotRequired
    );
    assert_eq!(
        Database::in_memory().capture_changefeed().unwrap_err().code,
        "database_value_unsupported"
    );
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn registration_reads_no_chunks_and_a_rejected_publication_is_never_delivered() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::create(dir.path().join("feed.rr")).unwrap();
    db.upsert_node(node("one", 8)).unwrap();
    let before = db.journal_for_test().chunk_requests_for_test().unwrap();
    let start = db.capture_changefeed().unwrap().cursor;
    assert_eq!(
        db.journal_for_test().chunk_requests_for_test().unwrap(),
        before
    );
    db.journal_for_test()
        .inject_root_sync_failure_for_test(false, false);
    assert!(db.upsert_node(node("rejected", 5)).is_err());
    assert!(
        matches!(db.change_page(&start, 1).unwrap(), ChangeFeedPage::Changes { transactions, next, has_more: false } if transactions.is_empty() && next == start)
    );
    db.upsert_node(node("accepted", 6)).unwrap();
    let ChangeFeedPage::Changes { transactions, .. } = db.change_page(&start, 1).unwrap() else {
        panic!("expected accepted transaction")
    };
    assert_eq!(transactions.len(), 1);
    assert!(transactions[0].changes.iter().any(|change| {
        matches!(change, GraphRecordChange::Node { id, before: None, after: Some(_) } if id == "accepted")
    }));
    assert!(!transactions[0].changes.iter().any(|change| {
        matches!(change, GraphRecordChange::Node { id, .. } if id == "rejected")
    }));
}

#[test]
fn a_reopened_metadata_only_basis_can_resume_across_later_metadata_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("feed.rr");
    let mut db = Database::create(&path).unwrap();
    db.designate_vector("Part", "embedding", 3).unwrap();
    drop(db);

    let mut db = Database::open(&path).unwrap();
    let base = db.capture_changefeed().unwrap();
    assert_eq!(base.retention, rustyred::ChangeRetention::RetainedHistory);
    assert_eq!(base.cursor.basis().revision(), 1);
    assert!(base.cursor.basis().commit().is_some());
    db.designate_vector("Part", "other", 2).unwrap();
    assert!(
        matches!(db.change_page(&base.cursor, 1).unwrap(), ChangeFeedPage::Changes { transactions, next, has_more: false } if transactions.is_empty() && next == base.cursor)
    );
    db.upsert_node(node("one", 7)).unwrap();
    let ChangeFeedPage::Changes {
        transactions,
        next,
        has_more: false,
    } = db.change_page(&base.cursor, 1).unwrap()
    else {
        panic!("expected first graph mutation after metadata")
    };
    assert_eq!(transactions[0].before, base.cursor);
    assert_eq!(transactions[0].after, next);
    assert_eq!(next.basis().revision(), 3);
    db.designate_vector("Part", "third", 4).unwrap();
    assert!(
        matches!(db.change_page(&next, 1).unwrap(), ChangeFeedPage::Changes { transactions, next: still, has_more: false } if transactions.is_empty() && still == next)
    );
}

#[test]
fn a_cursor_with_a_different_payload_root_cannot_advance() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::create(dir.path().join("feed.rr")).unwrap();
    db.upsert_node(node("one", 8)).unwrap();
    let start = db.capture_changefeed().unwrap().cursor;
    let mut encoded = serde_json::to_value(&start).unwrap();
    encoded["payload_root"] = json!(rustyred::engine::hash::Hash::of(b"another payload tree"));
    let altered: ChangeCursor = serde_json::from_value(encoded).unwrap();
    assert_eq!(altered.basis(), start.basis());
    db.upsert_node(node("one", 7)).unwrap();
    assert_eq!(
        db.change_page(&altered, 1).unwrap(),
        ChangeFeedPage::ResnapshotRequired
    );
    assert!(
        matches!(db.change_page(&start, 1).unwrap(), ChangeFeedPage::Changes { transactions, .. } if transactions.len() == 1)
    );
}
