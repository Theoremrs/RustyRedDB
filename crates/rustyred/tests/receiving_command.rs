use std::cell::Cell;

use rustyred::engine::hash::Hash;
use rustyred::{
    CommandError, CommandTransition, Database, DatabaseValue, EmbeddedCommand, Error, NodeRecord,
    OperationId,
};
use serde_json::json;

struct Add<'a> {
    units: u32,
    evaluations: &'a Cell<usize>,
}

impl EmbeddedCommand for Add<'_> {
    const NAME: &'static str = "warehouse.add";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        Hash::of(&self.units.to_be_bytes())
    }

    fn evaluate(&self, value: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        self.evaluations.set(self.evaluations.get() + 1);
        let prior = value
            .get_node("part")?
            .map_or(0, |n| n.properties["n"].as_u64().unwrap());
        let count = prior + u64::from(self.units);
        Ok(CommandTransition {
            upserts: vec![NodeRecord::new("part", ["Part"], json!({"n": count}))],
            result: count.to_be_bytes().to_vec(),
        })
    }
}

#[test]
fn redelivery_after_another_message_and_reopen_returns_original_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("receiver.rr");
    let first = OperationId::new("stockroom", "shipment-1").unwrap();
    let second = OperationId::new("stockroom", "shipment-2").unwrap();
    let calls = Cell::new(0);
    let add = Add {
        units: 4,
        evaluations: &calls,
    };
    let mut db = Database::create(&path).unwrap();
    let initial = db.value().unwrap().basis().clone();
    let original = db.receive_command(&first, &add).unwrap();
    db.receive_command(&second, &add).unwrap();
    db.compact().unwrap();
    drop(db);

    let mut db = Database::open(path).unwrap();
    let after = db.value().unwrap().basis().clone();
    assert_eq!(db.receive_command(&first, &add).unwrap(), original);
    assert_eq!(original.receipt().result, 4u64.to_be_bytes());
    assert_eq!(
        &db.lookup_operation(&first).unwrap().unwrap(),
        original.receipt()
    );
    let changed = Add {
        units: 5,
        evaluations: &calls,
    };
    assert!(matches!(
        db.receive_command(&first, &changed),
        Err(CommandError::Conflict(_))
    ));
    assert!(matches!(
        db.commit_command(&first, &initial, &add),
        Err(CommandError::Conflict(_))
    ));
    assert_eq!(calls.get(), 2);
    let value = db.value().unwrap();
    assert_eq!(value.basis(), &after);
    assert_eq!(value.get_node("part").unwrap().unwrap().properties["n"], 8);
}

#[cfg(feature = "test-fault-injection")]
#[test]
fn unknown_receive_blocks_redelivery_until_authoritative_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unknown.rr");
    let id = OperationId::new("shipping", "retry").unwrap();
    let calls = Cell::new(0);
    let add = Add {
        units: 1,
        evaluations: &calls,
    };
    let mut db = Database::create(&path).unwrap();
    db.journal_for_test()
        .inject_root_sync_failure_for_test(true, true);
    assert!(matches!(
        db.receive_command(&id, &add),
        Err(CommandError::OutcomeUnknown(_))
    ));
    assert!(matches!(
        db.receive_command(&id, &add),
        Err(CommandError::OutcomeUnknown(_))
    ));
    drop(db);
    let mut db = Database::open(path).unwrap();
    let accepted = db.receive_command(&id, &add).unwrap();
    assert_eq!(accepted.receipt().result, 1u64.to_be_bytes());
    assert_eq!(calls.get(), 1);
}
