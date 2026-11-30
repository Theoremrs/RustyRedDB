use rustyred::engine::hash::Hash;
#[cfg(feature = "test-fault-injection")]
use rustyred::CommandOutcome;
use rustyred::{
    CommandError, CommandResolution, CommandTransition, Database, DatabaseValue, EmbeddedCommand,
    Error, ErrorKind, NodeRecord, OperationId,
};
use serde_json::json;

struct SetValue(u64);

impl EmbeddedCommand for SetValue {
    const NAME: &'static str = "test.set";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        Hash::of(&self.0.to_be_bytes())
    }

    fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        Ok(CommandTransition {
            upserts: vec![NodeRecord::new(
                "counter",
                ["Counter"],
                json!({"n": self.0}),
            )],
            result: self.0.to_be_bytes().to_vec(),
        })
    }
}

struct RefuseReservation(u64);

impl EmbeddedCommand for RefuseReservation {
    const NAME: &'static str = "test.refuse-reservation";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        Hash::of(&self.0.to_be_bytes())
    }

    fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        Err(Error::new(
            ErrorKind::Storage,
            "insufficient_stock",
            format!("cannot reserve {} units", self.0),
        ))
    }

    fn is_terminal_rejection(&self, error: &Error) -> bool {
        error.code == "insufficient_stock"
    }
}

#[test]
fn refused_preview_does_not_bind_the_id_but_inbox_rejection_survives_advancing() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("refused-inbox.rr");
    let mut db = Database::create(&file).unwrap();
    let basis = db.value().unwrap().basis().clone();
    let id = OperationId::new("consumer", "request").unwrap();
    let policy = RefuseReservation(9);
    assert!(matches!(
        db.preview_command(&id, &basis, &policy),
        Err(CommandError::Rejected(_))
    ));
    assert!(db.resolve_operation(&id).unwrap().is_none());
    let refused = db.receive_command(&id, &policy).unwrap_err();
    assert!(
        matches!(&refused, CommandError::Rejected(error) if error.code == "insufficient_stock")
    );
    db.receive_command(
        &OperationId::new("producer", "other").unwrap(),
        &SetValue(1),
    )
    .unwrap();
    drop(db);
    let mut db = Database::open(file).unwrap();
    assert_eq!(db.receive_command(&id, &policy).unwrap_err(), refused);
    assert!(matches!(
        db.receive_command(&id, &RefuseReservation(2)),
        Err(CommandError::Conflict(_))
    ));
    assert!(matches!(
        db.preview_command(&id, &basis, &policy),
        Err(CommandError::Conflict(_))
    ));
}

#[test]
fn terminal_rejection_replays_after_a_later_accepted_revision() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rejected.rr");
    let mut db = Database::create(&path).unwrap();
    let basis = db.value().unwrap().basis().clone();
    let cursor = db.engine().sync_cursor();
    let feed = db.engine().changes_since(&cursor).unwrap();
    let publications = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let observer = publications.clone();
    db.engine_mut().unwrap().attach_commit_observer(
        rustyred::engine::hooks::GraphCommitObserver::new(move |_| {
            observer.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }),
    );
    let id = OperationId::new("producer", "terminal").unwrap();
    let rejection = db
        .commit_command(&id, &basis, &RefuseReservation(10))
        .unwrap_err();
    assert!(
        matches!(&rejection, CommandError::Rejected(error) if error.code == "insufficient_stock")
    );
    assert_eq!(db.value().unwrap().basis(), &basis);
    assert_eq!(db.engine().sync_cursor(), cursor);
    assert_eq!(db.engine().changes_since(&cursor).unwrap(), feed);
    assert_eq!(publications.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert!(db.lookup_operation(&id).is_err());
    let resolved = db.resolve_operation(&id).unwrap().unwrap();
    assert!(
        matches!(&resolved, CommandResolution::Rejected(receipt) if receipt.code == "insufficient_stock")
    );
    let other = OperationId::new("producer", "accepted").unwrap();
    db.engine_mut().unwrap().set_keep_history(false);
    let accepted = db.commit_command(&other, &basis, &SetValue(9)).unwrap();
    assert_eq!(accepted.receipt().revision, basis.revision() + 1);
    assert_eq!(publications.load(std::sync::atomic::Ordering::Relaxed), 1);
    db.compact().unwrap();
    drop(db);

    let mut db = Database::open(&path).unwrap();
    assert_eq!(db.resolve_operation(&id).unwrap(), Some(resolved));
    assert!(matches!(
        db.resolve_operation(&other).unwrap(),
        Some(CommandResolution::Accepted(receipt)) if &receipt == accepted.receipt()
    ));
    assert_eq!(
        db.commit_command(&id, &basis, &RefuseReservation(10))
            .unwrap_err(),
        rejection,
    );
    assert!(matches!(
        db.commit_command(&id, &basis, &RefuseReservation(11)),
        Err(CommandError::Conflict(error)) if error.code == "redcore_operation_conflict"
    ));
    assert_eq!(
        db.value().unwrap().basis().revision(),
        accepted.receipt().revision
    );
}

#[test]
fn stale_malformed_and_retryable_failures_leave_the_key_unbound() {
    struct Failure(ErrorKind);
    impl EmbeddedCommand for Failure {
        const NAME: &'static str = "test.unbound";
        const VERSION: u32 = 1;

        fn argument_digest(&self) -> Hash {
            Hash::of(b"unbound")
        }

        fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
            Err(Error::new(self.0, "test_failure", "retry with fresh input"))
        }

        fn is_terminal_rejection(&self, _: &Error) -> bool {
            self.0 != ErrorKind::Storage
        }
    }

    let directory = tempfile::tempdir().unwrap();
    let mut db = Database::create(directory.path().join("unbound.rr")).unwrap();
    let stale = db.value().unwrap().basis().clone();
    let advanced = OperationId::new("producer", "advanced").unwrap();
    db.commit_command(&advanced, &stale, &SetValue(1)).unwrap();
    let current = db.value().unwrap().basis().clone();
    let id = OperationId::new("producer", "unbound").unwrap();
    assert!(matches!(
        db.commit_command(&id, &stale, &RefuseReservation(3)),
        Err(CommandError::Conflict(error)) if error.code == "command_basis_conflict"
    ));
    for kind in [ErrorKind::Query, ErrorKind::Storage] {
        assert!(matches!(
            db.commit_command(&id, &current, &Failure(kind)),
            Err(CommandError::Rejected(error)) if error.code == "test_failure"
        ));
        assert!(db.resolve_operation(&id).unwrap().is_none());
    }
    assert!(matches!(
        db.commit_command(&id, &current, &Failure(ErrorKind::CommitOutcomeUnknown)),
        Err(CommandError::OutcomeUnknown(error)) if error.code == "test_failure"
    ));
    assert!(db.resolve_operation(&id).unwrap().is_none());
    assert_eq!(db.value().unwrap().basis(), &current);
    db.commit_command(&id, &current, &SetValue(2)).unwrap();
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn ambiguous_terminal_receipt_is_resolved_as_rejection_only_after_reopen() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ambiguous-terminal.rr");
    let mut db = Database::create(&path).unwrap();
    let id = OperationId::new("producer", "ambiguous-terminal").unwrap();
    let basis = db.value().unwrap().basis().clone();
    db.journal_for_test()
        .inject_root_sync_failure_for_test(true, true);
    assert!(matches!(
        db.commit_command(&id, &basis, &RefuseReservation(10)),
        Err(CommandError::OutcomeUnknown(_))
    ));
    assert!(db.resolve_operation(&id).is_err());
    drop(db);

    let mut db = Database::open(path).unwrap();
    assert!(matches!(
        db.resolve_operation(&id).unwrap(),
        Some(CommandResolution::Rejected(receipt)) if receipt.code == "insufficient_stock"
    ));
    assert!(matches!(
        db.commit_command(&id, &basis, &RefuseReservation(10)),
        Err(CommandError::Rejected(error)) if error.code == "insufficient_stock"
    ));
    assert_eq!(db.value().unwrap().basis(), &basis);
}

#[test]
fn lost_reply_resolves_before_basis_check_and_survives_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counter.rr");
    let id = OperationId::new("producer", "42").unwrap();
    let mut db = Database::create(&path).unwrap();
    let initial = db.value().unwrap().basis().clone();
    let accepted = db.commit_command(&id, &initial, &SetValue(4)).unwrap();
    assert_eq!(accepted.receipt().result, 4u64.to_be_bytes());
    let later = OperationId::new("another-producer", "42").unwrap();
    let basis = db.value().unwrap().basis().clone();
    db.commit_command(&later, &basis, &SetValue(8)).unwrap();
    db.compact().unwrap();
    drop(db);

    let mut db = Database::open(path).unwrap();
    let current = db.value().unwrap().basis().clone();
    assert_eq!(
        &db.lookup_operation(&id).unwrap().unwrap(),
        accepted.receipt()
    );
    assert_eq!(
        db.commit_command(&id, &initial, &SetValue(4)).unwrap(),
        accepted
    );
    assert!(matches!(
        db.commit_command(&id, &initial, &SetValue(5)),
        Err(CommandError::Conflict(_))
    ));
    assert!(matches!(
        db.commit_command(&id, &current, &SetValue(4)),
        Err(CommandError::Conflict(_))
    ));
    assert!(matches!(
        db.commit_command(
            &OperationId::new("other", "42").unwrap(),
            &initial,
            &SetValue(4)
        ),
        Err(CommandError::Conflict(_))
    ));
    let value = db.value().unwrap();
    assert_eq!(value.basis(), &current);
    assert_eq!(
        value.get_node("counter").unwrap().unwrap().properties["n"],
        8
    );
}

#[test]
fn another_database_or_reader_cannot_resolve_for_the_writer() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("a.rr");
    let db = Database::create(&first).unwrap();
    let basis = db.value().unwrap().basis().clone();
    let id = OperationId::new("client", "1").unwrap();
    drop(db);
    assert!(Database::open_read_only(&first)
        .unwrap()
        .lookup_operation(&id)
        .is_err());
    let mut second = Database::create(dir.path().join("b.rr")).unwrap();
    assert!(matches!(
        second.commit_command(&id, &basis, &SetValue(4)),
        Err(CommandError::Conflict(_))
    ));
    assert!(second.lookup_operation(&id).unwrap().is_none());
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn unacknowledged_synced_root_resolves_both_domain_and_receipt_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unknown.rr");
    let id = OperationId::new("producer", "1").unwrap();
    let mut db = Database::create(&path).unwrap();
    let initial = db.value().unwrap().basis().clone();
    db.journal_for_test()
        .inject_root_sync_failure_for_test(true, true);
    assert!(matches!(
        db.commit_command(&id, &initial, &SetValue(1)),
        Err(CommandError::OutcomeUnknown(_))
    ));
    assert!(db.lookup_operation(&id).is_err());
    drop(db);
    let mut db = Database::open(path).unwrap();
    let stored = db.lookup_operation(&id).unwrap().unwrap();
    assert_eq!(
        db.commit_command(&id, &initial, &SetValue(1))
            .unwrap()
            .receipt(),
        &stored
    );
    let value = db.value().unwrap();
    assert_eq!(value.basis().revision(), stored.revision);
    assert_eq!(
        value.get_node("counter").unwrap().unwrap().properties["n"],
        1
    );
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn confirmed_rollback_leaves_neither_the_domain_nor_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rollback.rr");
    let mut db = Database::create(&path).unwrap();
    let initial = db.value().unwrap().basis().clone();
    let id = OperationId::new("producer", "1").unwrap();
    db.journal_for_test()
        .inject_root_append_failure_for_test(7, false);
    assert!(matches!(
        db.commit_command(&id, &initial, &SetValue(3)),
        Err(CommandError::Rejected(_))
    ));
    drop(db);
    let mut db = Database::open(path).unwrap();
    assert!(db.lookup_operation(&id).unwrap().is_none());
    let value = db.value().unwrap();
    assert!(value.get_node("counter").unwrap().is_none());
    assert_eq!(&initial, value.basis());
    db.commit_command(&id, &initial, &SetValue(3)).unwrap();
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn cleanup_failure_is_accepted_and_replay_returns_original_receipt() {
    struct SupplyVector;
    impl EmbeddedCommand for SupplyVector {
        const NAME: &'static str = "test.supply.vector";
        const VERSION: u32 = 1;
        fn argument_digest(&self) -> Hash {
            Hash::of(b"unit vector v1")
        }
        fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
            Ok(CommandTransition {
                upserts: vec![NodeRecord::new("n", ["Vector"], json!({"v":[1.0,0.0]}))],
                result: b"ok".to_vec(),
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("maintenance.rr");
    let mut db = Database::create(&path).unwrap();
    db.designate_vector("Vector", "v", 2).unwrap();
    let basis = db.value().unwrap().basis().clone();
    let id = OperationId::new("producer", "1").unwrap();
    db.journal_for_test()
        .inject_claimed_release_failure_for_test();
    let CommandOutcome::CommittedWithMaintenanceFailure { receipt, .. } =
        db.commit_command(&id, &basis, &SupplyVector).unwrap()
    else {
        panic!("the injected postcommit fault must be visible")
    };
    drop(db);
    let mut db = Database::open(path).unwrap();
    assert_eq!(db.lookup_operation(&id).unwrap().unwrap(), receipt);
    assert_eq!(
        db.commit_command(&id, &basis, &SupplyVector)
            .unwrap()
            .receipt(),
        &receipt
    );
    assert_eq!(db.value().unwrap().basis().revision(), receipt.revision);
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn accepted_command_with_stale_mirror_requires_reopen_for_values_and_writes() {
    use std::collections::BTreeMap;

    use rustyred::{GraphMutation, GraphMutationBatch};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mirror-maintenance.rr");
    let mut db = Database::create(&path).unwrap();
    let initial = db.value().unwrap().basis().clone();
    let first = OperationId::new("producer", "baseline").unwrap();
    db.commit_command(&first, &initial, &SetValue(4)).unwrap();
    db.put_file_node("prior-file", "prior.txt", b"accepted payload")
        .unwrap();
    let prior_value = db.value().unwrap();
    let basis = prior_value.basis().clone();
    let prior_cursor = db.engine().sync_cursor();
    let id = OperationId::new("producer", "accepted").unwrap();
    let later = OperationId::new("producer", "blocked").unwrap();
    let blocked = GraphMutationBatch::new([GraphMutation::NodeUpsert(NodeRecord::new(
        "blocked",
        ["Counter"],
        json!({"n": 9}),
    ))]);

    db.engine_mut()
        .unwrap()
        .inject_operation_mirror_failure_for_test();
    let CommandOutcome::CommittedWithMaintenanceFailure { receipt, cause } =
        db.commit_command(&id, &basis, &SetValue(8)).unwrap()
    else {
        panic!("the synced command must remain accepted when mirror updates fail");
    };
    assert_eq!(cause.code, "redcore_injected_operation_mirror_failure");
    assert_eq!(receipt.revision, basis.revision() + 1);
    assert_eq!(receipt.result, 8u64.to_be_bytes());
    let accepted_root = db.journal_for_test().committed_root().unwrap();
    let accepted_chunks = db.journal_for_test().chunk_count().unwrap();
    let reopen_required = "redcore_operation_reopen_required";
    for (operation, error) in [
        ("stats", db.stats().unwrap_err()),
        ("inspect", db.inspect().unwrap_err()),
        ("verify", db.verify().unwrap_err()),
        (
            "query",
            db.query("MATCH (n:Counter) RETURN n", &BTreeMap::new())
                .unwrap_err(),
        ),
        ("file read", db.read_file_node("prior-file").unwrap_err()),
        ("compaction", db.compact().unwrap_err()),
        ("engine mutation access", db.engine_mut().unwrap_err()),
    ] {
        assert_eq!(error.code, reopen_required, "{operation}");
    }
    assert_eq!(
        db.value().unwrap_err().code,
        "redcore_operation_reopen_required"
    );
    assert_eq!(
        db.engine().pin_graph_history().unwrap_err().code,
        "redcore_operation_reopen_required"
    );
    assert_eq!(
        db.engine().changes_since(&prior_cursor).unwrap_err().code,
        "redcore_operation_reopen_required"
    );
    assert_eq!(
        db.engine()
            .vector_search_with_receipt(Some("Counter"), "embedding", &[1.0, 0.0], 1)
            .unwrap_err()
            .code,
        reopen_required
    );
    assert_eq!(
        db.engine()
            .vector_search_fenced("Counter", "embedding", &[1.0, 0.0], 1, None, None)
            .unwrap_err()
            .code,
        reopen_required
    );
    assert_eq!(
        db.mutate(blocked).unwrap_err().code,
        "redcore_operation_reopen_required"
    );
    assert_eq!(
        db.designate_vector("Counter", "embedding", 2)
            .unwrap_err()
            .code,
        "redcore_operation_reopen_required"
    );
    assert_eq!(
        db.put_file_node("blocked-file", "blocked.txt", b"unpublished payload")
            .unwrap_err()
            .code,
        "redcore_operation_reopen_required"
    );
    assert!(matches!(
        db.commit_command(&later, &basis, &SetValue(9)),
        Err(CommandError::Rejected(error)) if error.code == "redcore_operation_reopen_required"
    ));
    assert!(db.lookup_operation(&later).unwrap().is_none());
    assert_eq!(db.lookup_operation(&id).unwrap().unwrap(), receipt);
    assert_eq!(
        db.commit_command(&id, &basis, &SetValue(8))
            .unwrap()
            .receipt(),
        &receipt
    );
    assert_eq!(
        db.journal_for_test().committed_root().unwrap(),
        accepted_root
    );
    assert_eq!(
        db.journal_for_test().chunk_count().unwrap(),
        accepted_chunks
    );
    assert_eq!(
        prior_value.get_node("counter").unwrap().unwrap().properties["n"],
        4
    );

    drop(prior_value);
    drop(db);
    let mut db = Database::open(&path).unwrap();
    assert_eq!(
        db.commit_command(&id, &basis, &SetValue(8))
            .unwrap()
            .receipt(),
        &receipt
    );
    let recovered = db.value().unwrap();
    assert_eq!(recovered.basis().revision(), receipt.revision);
    assert_eq!(recovered.basis().commit(), Some(receipt.commit));
    assert_eq!(
        recovered.get_node("counter").unwrap().unwrap().properties["n"],
        8
    );
    assert!(recovered.get_node("blocked").unwrap().is_none());
    assert!(recovered.get_node("blocked-file").unwrap().is_none());
    assert_eq!(
        db.read_file_node("prior-file").unwrap(),
        b"accepted payload"
    );
    assert!(db.lookup_operation(&later).unwrap().is_none());
}

#[test]
fn process_exit_before_reply_is_recoverable_by_operation_id() {
    const CHILD_PATH: &str = "RUSTYRED_TEST_LOST_REPLY_PATH";
    let id = OperationId::new("checkout", "once").unwrap();
    if let Some(path) = std::env::var_os(CHILD_PATH) {
        let mut db = Database::open(path).unwrap();
        let basis = db.value().unwrap().basis().clone();
        db.commit_command(&id, &basis, &SetValue(12)).unwrap();
        // The caller receives no reply. Skipping destructors also exercises
        // OS writer-lock release on process death.
        std::process::exit(75);
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("crash.rr");
    let basis = Database::create(&path)
        .unwrap()
        .value()
        .unwrap()
        .basis()
        .clone();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "process_exit_before_reply_is_recoverable_by_operation_id",
        ])
        .env(CHILD_PATH, &path)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(75));

    let mut db = Database::open(&path).unwrap();
    let original = db.lookup_operation(&id).unwrap().unwrap();
    assert_eq!(
        &original,
        db.commit_command(&id, &basis, &SetValue(12))
            .unwrap()
            .receipt()
    );
    assert_eq!(db.value().unwrap().basis().revision(), original.revision);
}

#[test]
fn oversized_transition_is_rejected_before_publication() {
    struct Oversized;
    impl EmbeddedCommand for Oversized {
        const NAME: &'static str = "test.oversized";
        const VERSION: u32 = 1;
        fn argument_digest(&self) -> Hash {
            Hash::of(&[])
        }
        fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
            Ok(CommandTransition {
                upserts: vec![NodeRecord::new(
                    "large",
                    ["Record"],
                    json!({"text": "x".repeat(4 * 1024 * 1024)}),
                )],
                result: vec![],
            })
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::create(dir.path().join("budget.rr")).unwrap();
    let basis = db.value().unwrap().basis().clone();
    let id = OperationId::new("producer", "big").unwrap();
    assert!(
        matches!(db.commit_command(&id, &basis, &Oversized), Err(CommandError::Rejected(e)) if e.code == "command_batch_size")
    );
    assert_eq!(&basis, db.value().unwrap().basis());
    assert!(db.lookup_operation(&id).unwrap().is_none());
}
