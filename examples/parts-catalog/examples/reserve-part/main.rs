mod reducer;

use std::error::Error;
use std::num::NonZeroU64;
use std::path::Path;
use std::process::ExitCode;

use rustyred::{
    CommandError, CommandOutcome, CommandReceipt, Database, DatabaseBasis, DatabaseValue,
    NodeRecord, OperationId, PreparedCommand,
};
use serde_json::{json, Value};

use reducer::ReservePart;

const PART_ID: &str = "part:bolt";

fn main() -> ExitCode {
    let Some(path) = std::env::args_os().nth(1) else {
        eprintln!("usage: reserve-part <new-database.rr>");
        return ExitCode::FAILURE;
    };
    match run(Path::new(&path)) {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn fresh_catalog(path: &Path) -> Result<Database, rustyred::Error> {
    let mut db = Database::create(path)?;
    db.upsert_node(NodeRecord::new(
        PART_ID,
        ["Part"],
        json!({"name": "bolt", "sku": "B-1", "available_quantity": 5}),
    ))?;
    Ok(db)
}

fn run(path: &Path) -> Result<Value, Box<dyn Error>> {
    let mut db = fresh_catalog(path)?;
    let before = db.value()?;
    let first = OperationId::new("workshop", "order-1")?;
    let competing = OperationId::new("workshop", "order-2")?;
    let other_scope = OperationId::new("service", "order-1")?;
    let reserve_three = ReservePart {
        part_id: PART_ID,
        quantity: NonZeroU64::new(3).unwrap(),
    };
    let reserve_one = ReservePart {
        quantity: NonZeroU64::new(1).unwrap(),
        ..reserve_three
    };

    let (original, after_first, competing) =
        commit_first_reservation(&mut db, &before, &first, &competing, &reserve_three)?;
    check_competing_reservations(&mut db, after_first.basis(), competing, &reserve_three)?;
    let later = committed(db.commit_command(&other_scope, after_first.basis(), &reserve_one)?);
    assert!(later.revision > original.revision);

    // The basis survives reopening independently of its pinned read value.
    let expected = before.basis().clone();
    drop(before);
    drop(after_first);
    drop(db);

    reopen_and_verify(
        path,
        &first,
        &expected,
        &reserve_three,
        &reserve_one,
        &original,
        &later,
    )
}

fn commit_first_reservation(
    db: &mut Database,
    before: &DatabaseValue,
    first: &OperationId,
    competing: &OperationId,
    command: &ReservePart<'_>,
) -> Result<(CommandReceipt, DatabaseValue, PreparedCommand), Box<dyn Error>> {
    let preview = db.preview_command(first, before.basis(), command)?;
    let competing = db.preview_command(competing, before.basis(), command)?;
    let repeated = db.preview_command(first, before.basis(), command)?;
    assert!(repeated.upserts().eq(preview.upserts()));
    assert_eq!(repeated.result(), preview.result());
    assert_eq!(db.value()?.basis(), before.basis());
    assert!(db.lookup_operation(first)?.is_none());

    let expected_digest = preview.request_digest();
    let expected_result = preview.result().to_vec();
    let expected_upserts: Vec<_> = preview.upserts().cloned().collect();
    let original = committed(db.commit_prepared_command(preview)?);
    assert_eq!(original.request_digest, expected_digest);
    assert_eq!(original.result, expected_result);
    let after_first = db.value()?;
    assert_eq!(after_first.basis().revision(), original.revision);
    assert_eq!(after_first.basis().commit(), Some(original.commit));
    for node in expected_upserts {
        let accepted = after_first
            .get_node(&node.id)?
            .expect("proposed node committed");
        assert_eq!(accepted.labels, node.labels);
        assert_eq!(accepted.properties, node.properties);
    }
    Ok((original, after_first, competing))
}

fn check_competing_reservations(
    db: &mut Database,
    after_first: &DatabaseBasis,
    competing: PreparedCommand,
    command: &ReservePart<'_>,
) -> Result<(), rustyred::Error> {
    let operation = competing.operation().clone();
    assert!(matches!(
        db.commit_prepared_command(competing),
        Err(CommandError::Conflict(error)) if error.code == "command_basis_conflict"
    ));
    assert!(db.lookup_operation(&operation)?.is_none());
    let fresh_competitor = OperationId::new("workshop", "order-3")?;
    assert!(matches!(
        db.preview_command(&fresh_competitor, after_first, command),
        Err(CommandError::Rejected(error)) if error.code == "insufficient_part_stock"
    ));
    assert!(db.resolve_operation(&fresh_competitor)?.is_none());
    assert!(matches!(
        db.commit_command(&fresh_competitor, after_first, command),
        Err(CommandError::Rejected(error)) if error.code == "insufficient_part_stock"
    ));
    assert!(matches!(
        db.resolve_operation(&fresh_competitor)?,
        Some(rustyred::CommandResolution::Rejected(receipt)) if receipt.code == "insufficient_part_stock"
    ));
    assert_eq!(db.value()?.basis(), after_first);
    Ok(())
}

fn reopen_and_verify(
    path: &Path,
    first: &OperationId,
    expected: &DatabaseBasis,
    original_command: &ReservePart<'_>,
    changed_command: &ReservePart<'_>,
    original: &CommandReceipt,
    later: &CommandReceipt,
) -> Result<Value, Box<dyn Error>> {
    let mut db = Database::open(path)?;
    let reopened = db.value()?;
    assert_eq!(db.lookup_operation(first)?.as_ref(), Some(original));
    let retry = committed(db.commit_command(first, expected, original_command)?);
    assert_eq!(&retry, original);
    assert!(matches!(
        db.commit_command(first, expected, changed_command),
        Err(CommandError::Conflict(error)) if error.code == "redcore_operation_conflict"
    ));
    let current = db.value()?;
    assert_eq!(current.basis(), reopened.basis());
    let reservation = accepted_reservation(&current, &retry)?;
    let later_reservation = accepted_reservation(&current, later)?;
    assert_ne!(
        reservation["reservation_id"],
        later_reservation["reservation_id"]
    );
    assert_ne!(
        reservation["fulfillment_intent_id"],
        later_reservation["fulfillment_intent_id"]
    );
    let current_part = current.get_node(PART_ID)?.expect("part still exists");
    assert_eq!(
        current_part.properties,
        json!({"name": "bolt", "sku": "B-1", "available_quantity": 1})
    );

    Ok(json!({
        "commit": original.commit,
        "revision": original.revision,
        "reservation": reservation,
        "current_available_quantity": current_part.properties["available_quantity"],
    }))
}

fn committed(outcome: CommandOutcome) -> CommandReceipt {
    match outcome {
        CommandOutcome::Committed(receipt) => receipt,
        CommandOutcome::CommittedWithMaintenanceFailure { receipt, cause } => {
            eprintln!(
                "commit {} succeeded with a maintenance failure: {cause}",
                receipt.commit
            );
            receipt
        }
        outcome => outcome.receipt().clone(),
    }
}

fn accepted_reservation(
    value: &DatabaseValue,
    receipt: &CommandReceipt,
) -> Result<Value, Box<dyn Error>> {
    let result: Value = serde_json::from_slice(&receipt.result)?;
    let reservation_id = result["reservation_id"].as_str().expect("reservation ID");
    let intent_id = result["fulfillment_intent_id"].as_str().expect("intent ID");
    let reservation = value.get_node(reservation_id)?.expect("stored reservation");
    let intent = value
        .get_node(intent_id)?
        .expect("stored fulfillment intent");
    assert_eq!(reservation.labels, ["Reservation"]);
    assert_eq!(
        reservation.properties,
        json!({"part_id": PART_ID, "quantity": result["quantity"]})
    );
    assert_eq!(intent.labels, ["FulfillmentIntent"]);
    assert_eq!(
        intent.properties,
        json!({"reservation_id": reservation_id, "status": "pending"})
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustyred::EmbeddedCommand;

    #[test]
    fn reopens_and_recovers_the_original_reservation_after_head_advances() {
        let directory = tempfile::tempdir().unwrap();
        let output = run(&directory.path().join("parts.rr")).unwrap();
        assert_eq!(output["reservation"]["part_id"], "part:bolt");
        assert_eq!(output["reservation"]["quantity"], 3);
        assert_eq!(output["reservation"]["available_quantity"], 2);
        assert_eq!(
            output["reservation"]["reservation_id"],
            "reservation:sha256:6fec4948eddcee17e674b98ae79718b510c1bf29d742643801ee3761d481955d"
        );
        assert_eq!(output["current_available_quantity"], 1);
    }

    #[test]
    fn refused_reservation_keeps_its_original_outcome_after_replenishment() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("parts.rr");
        let mut db = fresh_catalog(&path).unwrap();
        let basis = db.value().unwrap().basis().clone();
        let id = OperationId::new("workshop", "order-sold-out").unwrap();
        let command = ReservePart {
            part_id: PART_ID,
            quantity: NonZeroU64::new(6).unwrap(),
        };
        let refusal = db.commit_command(&id, &basis, &command).unwrap_err();
        assert!(
            matches!(&refusal, CommandError::Rejected(error) if error.code == "insufficient_part_stock")
        );
        assert_eq!(db.value().unwrap().basis(), &basis);
        assert!(matches!(
            db.resolve_operation(&id).unwrap(),
            Some(rustyred::CommandResolution::Rejected(_))
        ));
        let mut inventory = db.value().unwrap().get_node(PART_ID).unwrap().unwrap();
        inventory.properties["available_quantity"] = json!(9);
        db.upsert_node(inventory).unwrap();
        drop(db);

        let mut db = Database::open(&path).unwrap();
        let replenished = db.value().unwrap().basis().clone();
        assert_eq!(
            db.commit_command(&id, &basis, &command).unwrap_err(),
            refusal
        );
        assert!(matches!(
            db.commit_command(&id, &replenished, &command),
            Err(CommandError::Conflict(_))
        ));
        let new_order = OperationId::new("workshop", "order-replenished").unwrap();
        db.commit_command(&new_order, &replenished, &command)
            .unwrap();
        assert_eq!(
            db.value()
                .unwrap()
                .get_node(PART_ID)
                .unwrap()
                .unwrap()
                .properties["available_quantity"],
            3
        );
    }

    #[test]
    fn two_previews_for_the_last_stock_can_only_commit_once() {
        let directory = tempfile::tempdir().unwrap();
        let mut db = fresh_catalog(&directory.path().join("parts.rr")).unwrap();
        let basis = db.value().unwrap().basis().clone();
        let first = OperationId::new("workshop", "last-stock-order-1").unwrap();
        let second = OperationId::new("workshop", "last-stock-order-2").unwrap();
        let reserve_all = ReservePart {
            part_id: PART_ID,
            quantity: NonZeroU64::new(5).unwrap(),
        };
        let one = db.preview_command(&first, &basis, &reserve_all).unwrap();
        let two = db.preview_command(&second, &basis, &reserve_all).unwrap();

        db.commit_prepared_command(one).unwrap();
        assert!(matches!(
            db.commit_prepared_command(two),
            Err(CommandError::Conflict(error)) if error.code == "command_basis_conflict"
        ));
        assert!(db.lookup_operation(&second).unwrap().is_none());
        let value = db.value().unwrap();
        assert_eq!(
            value.get_node(PART_ID).unwrap().unwrap().properties["available_quantity"],
            0
        );
        assert!(matches!(
            db.preview_command(&second, value.basis(), &reserve_all),
            Err(CommandError::Rejected(error)) if error.code == "insufficient_part_stock"
        ));
    }

    #[test]
    fn candidate_constraint_refuses_an_extra_reservation_or_intent_added_by_preparation() {
        use rustyred::engine::graph_store::GraphBatchPreparer;
        use rustyred::GraphMutation;

        for label in ["Reservation", "FulfillmentIntent"] {
            let directory = tempfile::tempdir().unwrap();
            let mut db = fresh_catalog(&directory.path().join("parts.rr")).unwrap();
            let basis = db.value().unwrap().basis().clone();
            let id = OperationId::new("workshop", "order-1").unwrap();
            let command = ReservePart {
                part_id: PART_ID,
                quantity: NonZeroU64::new(3).unwrap(),
            };
            let proposal = command.evaluate(&db.value().unwrap(), &id).unwrap();
            let original = proposal
                .upserts
                .into_iter()
                .find(|node| node.labels == [label])
                .unwrap();
            let extra = NodeRecord::new("extra", [label], original.properties);
            db.engine_mut()
                .unwrap()
                .attach_batch_preparer(GraphBatchPreparer::new(move |_, original| {
                    let mut augmented = original.clone();
                    augmented
                        .mutations
                        .push(GraphMutation::NodeUpsert(extra.clone()));
                    Ok(augmented)
                }));
            assert!(matches!(
                db.preview_command(&id, &basis, &command),
                Err(CommandError::Rejected(error)) if error.code == "part_reservation_constraint"
            ));
            assert!(db.lookup_operation(&id).unwrap().is_none());
            assert_eq!(db.value().unwrap().basis(), &basis);
        }
    }

    #[test]
    fn argument_digest_uses_the_utf8_byte_length() {
        let command = ReservePart {
            part_id: "part:bölț",
            quantity: NonZeroU64::new(3).unwrap(),
        };
        assert_eq!(
            command.argument_digest().to_prefixed(),
            "sha256:f52c7498fbed0bc1e3566609f026fbaa04dfd1250655cd43188fbb419a09ea0b"
        );
    }

    #[test]
    fn inventory_proposal_leaves_the_next_parent_for_the_graph_to_assign() {
        let directory = tempfile::tempdir().unwrap();
        let mut db = fresh_catalog(&directory.path().join("parts.rr")).unwrap();
        let before = db.value().unwrap();
        let first = OperationId::new("workshop", "order-1").unwrap();
        let second = OperationId::new("workshop", "order-2").unwrap();
        let command = ReservePart {
            part_id: PART_ID,
            quantity: NonZeroU64::new(1).unwrap(),
        };
        db.commit_command(&first, before.basis(), &command).unwrap();
        let after_first = db.value().unwrap();
        let first_stock = after_first.get_node(PART_ID).unwrap().unwrap();
        db.commit_command(&second, after_first.basis(), &command)
            .unwrap();
        let second_stock = db.value().unwrap().get_node(PART_ID).unwrap().unwrap();

        assert_eq!(
            second_stock.parent_hashes,
            [first_stock.content_hash.unwrap()]
        );
    }

    #[test]
    fn refuses_to_overwrite_existing_reservation_or_intent_ids() {
        for label in ["Reservation", "FulfillmentIntent"] {
            let directory = tempfile::tempdir().unwrap();
            let mut db = fresh_catalog(&directory.path().join("parts.rr")).unwrap();
            let command = ReservePart {
                part_id: PART_ID,
                quantity: NonZeroU64::new(3).unwrap(),
            };
            let operation = OperationId::new("workshop", "order-1").unwrap();
            let proposal = command.evaluate(&db.value().unwrap(), &operation).unwrap();
            let occupied_id = &proposal
                .upserts
                .iter()
                .find(|node| node.labels == [label])
                .unwrap()
                .id;
            db.upsert_node(NodeRecord::new(
                occupied_id,
                ["Existing"],
                json!({"owner": "another operation"}),
            ))
            .unwrap();
            let before = db.value().unwrap();
            let occupied = before.get_node(occupied_id).unwrap().unwrap();

            let refusal = db.commit_command(&operation, before.basis(), &command);
            assert!(matches!(
                refusal,
                Err(CommandError::Rejected(error))
                    if error.code == "part_reservation_identity_exists"
            ));
            assert!(db.lookup_operation(&operation).unwrap().is_none());
            let after = db.value().unwrap();
            assert_eq!(after.basis(), before.basis());
            assert_eq!(after.get_node(occupied_id).unwrap(), Some(occupied));
        }
    }

    #[test]
    fn refuses_inventory_without_a_nonnegative_integer_available_quantity() {
        for stock in [json!(null), json!(-1), json!(0.5), json!("5")] {
            let directory = tempfile::tempdir().unwrap();
            let mut db = fresh_catalog(&directory.path().join("parts.rr")).unwrap();
            db.upsert_node(NodeRecord::new(
                PART_ID,
                ["Part"],
                json!({"available_quantity": stock}),
            ))
            .unwrap();
            let command = ReservePart {
                part_id: PART_ID,
                quantity: NonZeroU64::new(1).unwrap(),
            };
            let operation = OperationId::new("workshop", "order-1").unwrap();
            let before = db.value().unwrap();

            let refusal = db.commit_command(&operation, before.basis(), &command);
            assert!(matches!(
                refusal,
                Err(CommandError::Rejected(error)) if error.code == "invalid_part_stock"
            ));
            assert_eq!(db.value().unwrap().basis(), before.basis());
        }
    }
}
