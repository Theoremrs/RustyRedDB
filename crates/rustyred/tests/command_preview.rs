use std::cell::Cell;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use rustyred::engine::{graph_store::GraphBatchPreparer, hash::Hash};
use rustyred::{
    CommandCandidate, CommandError, CommandTransition, Database, DatabaseValue, EmbeddedCommand,
    Error, ErrorKind, GraphMutation, NodeRecord, OperationId,
};
use serde_json::json;

struct Reserve<'a> {
    effective_time: u64,
    seed: u64,
    policy: u64,
    evaluations: &'a Cell<usize>,
}

impl EmbeddedCommand for Reserve<'_> {
    const NAME: &'static str = "test.reserve";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        let mut bytes = self.effective_time.to_be_bytes().to_vec();
        bytes.extend_from_slice(&self.seed.to_be_bytes());
        bytes.extend_from_slice(&self.policy.to_be_bytes());
        Hash::of(&bytes)
    }

    fn evaluate(&self, value: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        self.evaluations.set(self.evaluations.get() + 1);
        assert_eq!(value.get_node("stock")?.unwrap().properties["available"], 5);
        Ok(CommandTransition {
            upserts: vec![NodeRecord::new(
                "stock",
                ["Part"],
                json!({"available": 2, "effective_time": self.effective_time, "seed": self.seed}),
            )],
            result: self.effective_time.to_be_bytes().to_vec(),
        })
    }

    fn validate_candidate(&self, candidate: &CommandCandidate<'_>) -> Result<(), Error> {
        let stock = candidate.get_node("stock")?.unwrap().properties["available"]
            .as_u64()
            .unwrap();
        let pending = candidate.get_node("intent")?.unwrap().properties["quantity"]
            .as_u64()
            .unwrap();
        if stock + pending != 5 || pending > self.policy {
            return Err(Error::new(
                ErrorKind::Storage,
                "stock_constraint",
                "available and pending stock must agree with the approved policy",
            ));
        }
        Ok(())
    }
}

fn install_intent_policy(db: &mut Database, quantity: u64, preparations: Arc<AtomicUsize>) {
    db.engine_mut()
        .unwrap()
        .attach_batch_preparer(GraphBatchPreparer::new(move |_, batch| {
            preparations.fetch_add(1, Ordering::Relaxed);
            let mut batch = batch.clone();
            let mut intent = NodeRecord::new("intent", ["Intent"], json!({"quantity": quantity}));
            intent.labels = vec!["Intent".into(), " ".into(), "Intent".into()];
            batch.mutations.push(GraphMutation::NodeUpsert(intent));
            Ok(batch)
        }));
}

fn stock_catalog() -> (tempfile::TempDir, Database) {
    let directory = tempfile::tempdir().unwrap();
    let mut db = Database::create(directory.path().join("parts.rr")).unwrap();
    db.upsert_node(NodeRecord::new("stock", ["Part"], json!({"available": 5})))
        .unwrap();
    (directory, db)
}

#[test]
fn preview_publishes_exact_final_candidate_and_retries_through_the_same_receipt() {
    let (directory, mut db) = stock_catalog();
    let path = directory.path().join("parts.rr");
    let id = OperationId::new("warehouse", "order-1").unwrap();
    let basis = db.value().unwrap().basis().clone();
    let evaluations = Cell::new(0);
    let preparations = Arc::new(AtomicUsize::new(0));
    install_intent_policy(&mut db, 3, preparations.clone());
    let command = Reserve {
        effective_time: 900,
        seed: 1,
        policy: 3,
        evaluations: &evaluations,
    };
    let original_bytes = std::fs::read(&path).unwrap();

    let preview = db.preview_command(&id, &basis, &command).unwrap();
    assert_eq!(preview.basis(), &basis);
    assert_eq!(preview.operation(), &id);
    assert_eq!(preview.command_name(), "test.reserve");
    assert_eq!(preview.command_version(), 1);
    assert_eq!(preview.argument_digest(), command.argument_digest());
    assert_eq!(preview.result(), 900u64.to_be_bytes());
    assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
    assert_eq!(db.value().unwrap().basis(), &basis);
    assert!(db.lookup_operation(&id).unwrap().is_none());
    let mutations: Vec<_> = preview.upserts().cloned().collect();
    assert_eq!(mutations.len(), 2);
    assert_eq!(mutations[1].labels, ["Intent"]);
    let digest = preview.request_digest();

    let outcome = db.commit_prepared_command(preview).unwrap();
    let receipt = outcome.receipt();
    assert_eq!(receipt.request_digest, digest);
    assert_eq!(receipt.result, 900u64.to_be_bytes());
    assert_eq!(preparations.load(Ordering::Relaxed), 1);
    let value = db.value().unwrap();
    for expected in mutations {
        let node = value.get_node(&expected.id).unwrap().unwrap();
        assert_eq!(node.labels, expected.labels);
        assert_eq!(node.properties, expected.properties);
    }
    drop(value);
    drop(db);

    let mut db = Database::open(path).unwrap();
    assert_eq!(db.lookup_operation(&id).unwrap().as_ref(), Some(receipt));
    assert_eq!(
        db.commit_command(&id, &basis, &command).unwrap().receipt(),
        receipt
    );
    assert_eq!(evaluations.get(), 1);
}

#[test]
fn changed_explicit_context_requires_a_different_preview_and_cannot_reuse_an_accepted_id() {
    let (_directory, mut db) = stock_catalog();
    let id = OperationId::new("warehouse", "order-1").unwrap();
    let basis = db.value().unwrap().basis().clone();
    install_intent_policy(&mut db, 3, Arc::new(AtomicUsize::new(0)));
    let evaluations = Cell::new(0);
    let draft = Reserve {
        effective_time: 900,
        seed: 1,
        policy: 3,
        evaluations: &evaluations,
    };
    let other = Reserve {
        effective_time: 901,
        seed: 2,
        policy: 4,
        ..draft
    };
    let first = db.preview_command(&id, &basis, &draft).unwrap();
    let second = db.preview_command(&id, &basis, &other).unwrap();
    assert_ne!(first.request_digest(), second.request_digest());
    assert_eq!(second.result(), 901u64.to_be_bytes());
    db.commit_prepared_command(first).unwrap();
    assert!(matches!(
        db.commit_prepared_command(second),
        Err(CommandError::Conflict(error)) if error.code == "redcore_operation_conflict"
    ));
    assert_eq!(evaluations.get(), 2);
}

#[test]
fn changed_preparation_policy_invalidates_a_preview_on_the_same_basis() {
    let (_directory, mut db) = stock_catalog();
    let id = OperationId::new("warehouse", "order-1").unwrap();
    let basis = db.value().unwrap().basis().clone();
    let preparations = Arc::new(AtomicUsize::new(0));
    install_intent_policy(&mut db, 3, preparations.clone());
    let evaluations = Cell::new(0);
    let command = Reserve {
        effective_time: 900,
        seed: 1,
        policy: 3,
        evaluations: &evaluations,
    };
    let old = db.preview_command(&id, &basis, &command).unwrap();
    install_intent_policy(&mut db, 4, preparations);
    assert_eq!(db.value().unwrap().basis(), &basis);
    assert!(matches!(
        db.commit_prepared_command(old),
        Err(CommandError::Conflict(error)) if error.code == "invalid_batch_preparation"
    ));
    assert!(db.lookup_operation(&id).unwrap().is_none());
    assert_eq!(evaluations.get(), 1);
    assert!(matches!(
        db.preview_command(&id, &basis, &command),
        Err(CommandError::Rejected(error)) if error.code == "stock_constraint"
    ));
    assert!(matches!(
        db.commit_command(&id, &basis, &command),
        Err(CommandError::Rejected(error)) if error.code == "stock_constraint"
    ));
    assert_eq!(db.value().unwrap().basis(), &basis);
    assert!(db.lookup_operation(&id).unwrap().is_none());
}

struct Duplicated(bool);

impl EmbeddedCommand for Duplicated {
    const NAME: &'static str = "test.duplicate";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        Hash::of(&[u8::from(self.0)])
    }

    fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        let first = NodeRecord::new("counter", ["Counter"], json!({"n": 1}));
        let mut next = first.clone();
        if self.0 {
            next.properties["n"] = json!(2);
        }
        Ok(CommandTransition {
            upserts: vec![first, next],
            result: Vec::new(),
        })
    }
}

#[test]
fn conflicting_upserts_are_refused_and_identical_ones_normalize() {
    let (_directory, mut db) = stock_catalog();
    let id = OperationId::new("warehouse", "order-1").unwrap();
    let basis = db.value().unwrap().basis().clone();
    assert!(matches!(
        db.preview_command(&id, &basis, &Duplicated(true)),
        Err(CommandError::Rejected(error)) if error.code == "command_conflicting_upserts"
    ));
    assert!(matches!(
        db.commit_command(&id, &basis, &Duplicated(true)),
        Err(CommandError::Rejected(error)) if error.code == "command_conflicting_upserts"
    ));
    assert_eq!(db.value().unwrap().basis(), &basis);
    assert!(db.lookup_operation(&id).unwrap().is_none());

    let preview = db.preview_command(&id, &basis, &Duplicated(false)).unwrap();
    assert_eq!(preview.upserts().count(), 1);
    db.commit_prepared_command(preview).unwrap();
}

#[test]
fn identical_already_accepted_preview_resolves_even_on_a_reopened_writer() {
    let (directory, mut db) = stock_catalog();
    let id = OperationId::new("warehouse", "order-1").unwrap();
    let basis = db.value().unwrap().basis().clone();
    let first = db.preview_command(&id, &basis, &Duplicated(false)).unwrap();
    let retry = db.preview_command(&id, &basis, &Duplicated(false)).unwrap();
    let original = db.commit_prepared_command(first).unwrap();
    drop(db);

    let mut db = Database::open(directory.path().join("parts.rr")).unwrap();
    assert_eq!(db.commit_prepared_command(retry).unwrap(), original);
    assert!(matches!(
        db.preview_command(&id, &basis, &Duplicated(false)),
        Err(CommandError::Conflict(error)) if error.code == "command_already_committed"
    ));
}

struct SupplyVector;

impl EmbeddedCommand for SupplyVector {
    const NAME: &'static str = "test.vector";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        Hash::of(b"unit vector")
    }

    fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        Ok(CommandTransition {
            upserts: vec![NodeRecord::new(
                "vector",
                ["Vector"],
                json!({"v": [1.0, 0.0]}),
            )],
            result: Vec::new(),
        })
    }
}

#[test]
fn preview_refuses_designated_vector_payload_work_without_changing_the_journal() {
    let (directory, mut db) = stock_catalog();
    let id = OperationId::new("warehouse", "with-vector").unwrap();
    db.designate_vector("Vector", "v", 2).unwrap();
    let basis = db.value().unwrap().basis().clone();
    let bytes = std::fs::read(directory.path().join("parts.rr")).unwrap();
    assert!(matches!(
        db.preview_command(&id, &basis, &SupplyVector),
        Err(CommandError::Rejected(error)) if error.code == "command_preview_vector_unsupported"
    ));
    assert_eq!(
        std::fs::read(directory.path().join("parts.rr")).unwrap(),
        bytes
    );
    db.commit_command(&id, &basis, &SupplyVector).unwrap();
    assert!(db.value().unwrap().get_node("vector").unwrap().is_some());
}
