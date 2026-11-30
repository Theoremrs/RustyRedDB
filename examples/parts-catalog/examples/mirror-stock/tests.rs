use super::*;
use rustyred::{GraphMutation, GraphMutationBatch};

fn part(stock: u64) -> NodeRecord {
    NodeRecord::new(PART, ["Part"], json!({"available_quantity": stock}))
}

fn check(source: &Database, receiver: &Database) {
    let snapshot = source.capture_changefeed().unwrap();
    let output = receiver.value().unwrap().get_node(VIEW).unwrap().unwrap();
    let expected = quantity(snapshot.value.get_node(PART).unwrap().as_ref()).unwrap();
    assert_eq!(output.properties["quantity"], json!(expected));
    assert_eq!(output.properties["cursor"], json!(snapshot.cursor));
}

#[test]
fn duplicate_and_out_of_order_delivery_preserve_checkpoint_and_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut source = Database::create(dir.path().join("source.rr"))?;
    source.upsert_node(part(6))?;
    let path = dir.path().join("view.rr");
    let mut receiver = Database::create(&path)?;
    mirror(&source, &mut receiver)?;
    check(&source, &receiver);
    let start = stored_view(&receiver.value()?)?.unwrap().cursor;

    source.upsert_node(part(0))?;
    source.upsert_node(NodeRecord::new("other", ["Supplier"], json!({})))?;
    source.mutate(GraphMutationBatch::new([GraphMutation::NodeDelete(
        PART.to_owned(),
    )]))?;
    let ChangeFeedPage::Changes { transactions, .. } = source.change_page(&start, 3)? else {
        panic!("expected a retained history")
    };
    let revision = receiver.value()?.basis().revision();
    let first = Advance::from_change(&transactions[0])?;
    let second = Advance::from_change(&transactions[1])?;
    assert!(second.deliver(&mut receiver).is_err());
    assert!(receiver.lookup_operation(&second.id)?.is_none());
    let receipt = receiver
        .receive_command(&first.id, &first)?
        .receipt()
        .clone();
    assert_eq!(
        receiver.value()?.get_node(VIEW)?.unwrap().properties["quantity"],
        0
    );
    drop(receiver);

    let mut receiver = Database::open(path)?;
    second.deliver(&mut receiver)?;
    assert_eq!(
        receiver.receive_command(&first.id, &first)?.receipt(),
        &receipt
    );
    mirror(&source, &mut receiver)?;
    check(&source, &receiver);
    assert_eq!(receiver.value()?.basis().revision(), revision + 3);
    mirror(&source, &mut receiver)?;
    assert_eq!(receiver.value()?.basis().revision(), revision + 3);
    Ok(())
}

#[test]
fn expired_cursor_rebuilds_one_point_and_refuses_a_different_source() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut source = Database::create(dir.path().join("source.rr"))?;
    let mut receiver = Database::create(dir.path().join("view.rr"))?;
    mirror(&source, &mut receiver)?;
    let start = stored_view(&receiver.value()?)?.unwrap().cursor;
    source.engine_mut()?.set_keep_history(false);
    source.upsert_node(part(5))?;
    source.upsert_node(part(9))?;
    assert_eq!(
        source.change_page(&start, 1)?,
        ChangeFeedPage::ResnapshotRequired
    );
    mirror(&source, &mut receiver)?;
    check(&source, &receiver);

    let foreign = Database::create(dir.path().join("different.rr"))?;
    let prior = receiver.value()?.basis().clone();
    assert!(mirror(&foreign, &mut receiver).is_err());
    assert_eq!(receiver.value()?.basis(), &prior);
    Ok(())
}

#[test]
fn oversized_source_transaction_rebuilds_the_selected_point() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut source = Database::create(dir.path().join("source.rr"))?;
    let mut receiver = Database::create(dir.path().join("view.rr"))?;
    mirror(&source, &mut receiver)?;
    let before = stored_view(&receiver.value()?)?.unwrap().cursor;
    let mut rows = vec![GraphMutation::NodeUpsert(part(17))];
    rows.extend((0..257).map(|i| {
        GraphMutation::NodeUpsert(NodeRecord::new(
            format!("other:{i}"),
            ["Supplier"],
            json!({}),
        ))
    }));
    source.mutate(GraphMutationBatch::new(rows))?;
    assert_eq!(
        source.change_page(&before, 1).unwrap_err().code,
        "change_feed_transaction_too_large"
    );
    mirror(&source, &mut receiver)?;
    check(&source, &receiver);
    Ok(())
}
