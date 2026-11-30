use std::error::Error as StdError;
use std::path::Path;

use rustyred::engine::hash::Hash;
use rustyred::{
    ChangeCursor, ChangeFeedPage, ChangeSnapshot, CommandOutcome, CommandTransition,
    CommittedChange, Database, DatabaseValue, EmbeddedCommand, Error, ErrorKind, GraphRecordChange,
    NodeRecord, OperationId,
};
use serde_json::json;

const PART: &str = "part:bolt";
const VIEW: &str = "view:bolt-availability:v1";
type Result<T> = std::result::Result<T, Box<dyn StdError>>;

fn invalid(message: impl ToString) -> Error {
    Error::new(
        ErrorKind::Storage,
        "stock_projection_invalid",
        message.to_string(),
    )
}

// A missing part and zero available units are distinct projection results.
fn quantity(node: Option<&NodeRecord>) -> std::result::Result<Option<u64>, Error> {
    node.filter(|n| n.labels.iter().any(|l| l == "Part"))
        .map(|n| {
            n.properties["available_quantity"]
                .as_u64()
                .ok_or_else(|| invalid("expected nonnegative Part.available_quantity"))
        })
        .transpose()
}

struct StoredView {
    cursor: ChangeCursor,
    quantity: Option<u64>,
}

fn stored_view(value: &DatabaseValue) -> std::result::Result<Option<StoredView>, Error> {
    value
        .get_node(VIEW)?
        .map(|node| {
            if !node.labels.iter().any(|label| label == "StockView") {
                return Err(invalid("projection ID is occupied by a different record"));
            }
            let cursor =
                serde_json::from_value(node.properties["cursor"].clone()).map_err(invalid)?;
            let quantity = node
                .properties
                .get("quantity")
                .ok_or_else(|| invalid("missing stored quantity"))?;
            let quantity = serde_json::from_value(quantity.clone()).map_err(invalid)?;
            Ok(StoredView { cursor, quantity })
        })
        .transpose()
}

enum Stock {
    Keep,
    Set(Option<u64>),
}

struct Advance<'a> {
    before: Option<&'a ChangeCursor>,
    after: &'a ChangeCursor,
    stock: Stock,
    digest: Hash,
    id: OperationId,
}

impl<'a> Advance<'a> {
    fn new(
        before: Option<&'a ChangeCursor>,
        after: &'a ChangeCursor,
        stock: Stock,
    ) -> Result<Self> {
        let update = match stock {
            Stock::Keep => json!(["keep"]),
            Stock::Set(quantity) => json!(["set", quantity]),
        };
        let key = Hash::of(&serde_json::to_vec(after)?);
        let digest = Hash::of(&serde_json::to_vec(&(before, after, update))?);
        Ok(Self {
            before,
            after,
            stock,
            digest,
            id: OperationId::new(VIEW, key.to_string())?,
        })
    }

    fn from_change(change: &'a CommittedChange) -> Result<Self> {
        let mut stock = Stock::Keep;
        for record in &change.changes {
            if let GraphRecordChange::Node { id, after, .. } = record {
                if id == PART {
                    stock = Stock::Set(quantity(after.as_ref())?);
                    break;
                }
            }
        }
        Self::new(Some(&change.before), &change.after, stock)
    }

    fn from_snapshot(
        before: Option<&'a ChangeCursor>,
        snapshot: &'a ChangeSnapshot,
    ) -> Result<Self> {
        if let Some(before) = before {
            let from = before.basis();
            let to = snapshot.cursor.basis();
            if from.database_id() != to.database_id() || from.revision() >= to.revision() {
                return Err(
                    invalid("rebuilding requires a later snapshot of the same source").into(),
                );
            }
        }
        let stock = Stock::Set(quantity(snapshot.value.get_node(PART)?.as_ref())?);
        Self::new(before, &snapshot.cursor, stock)
    }

    fn deliver(&self, receiver: &mut Database) -> Result<()> {
        match receiver.receive_command(&self.id, self)? {
            CommandOutcome::Committed(_) => Ok(()),
            CommandOutcome::CommittedWithMaintenanceFailure { receipt, cause } => {
                Err(format!(
                "receiver accepted operation {} at revision {}, maintenance requires attention: {}",
                receipt.operation.key(), receipt.revision, cause
            )
                .into())
            }
            _ => Err("unrecognized command outcome".into()),
        }
    }
}

impl EmbeddedCommand for Advance<'_> {
    const NAME: &'static str = "parts-catalog.AdvanceBoltAvailability";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        self.digest
    }

    fn evaluate(
        &self,
        db: &DatabaseValue,
        _: &OperationId,
    ) -> std::result::Result<CommandTransition, Error> {
        let stored = stored_view(db)?;
        if stored.as_ref().map(|view| &view.cursor) != self.before {
            return Err(invalid("delivery does not follow the stored source cursor"));
        }
        let stock = match self.stock {
            Stock::Set(quantity) => quantity,
            Stock::Keep => {
                stored
                    .ok_or_else(|| invalid("missing projection"))?
                    .quantity
            }
        };
        let row = NodeRecord::new(
            VIEW,
            ["StockView"],
            json!({"cursor": self.after, "quantity": stock}),
        );
        Ok(CommandTransition {
            upserts: vec![row],
            result: vec![],
        })
    }
}

fn mirror(source: &Database, receiver: &mut Database) -> Result<()> {
    let mut cursor = match stored_view(&receiver.value()?)? {
        Some(view) => view.cursor,
        None => {
            let snapshot = source.capture_changefeed()?;
            Advance::from_snapshot(None, &snapshot)?.deliver(receiver)?;
            snapshot.cursor
        }
    };
    loop {
        let page = match source.change_page(&cursor, 4) {
            Err(error) if error.code == "change_feed_transaction_too_large" => {
                ChangeFeedPage::ResnapshotRequired
            }
            result => result?,
        };
        match page {
            ChangeFeedPage::Changes {
                transactions,
                next,
                has_more,
            } => {
                for change in transactions {
                    Advance::from_change(&change)?.deliver(receiver)?;
                }
                if !has_more {
                    return Ok(());
                }
                cursor = next;
            }
            ChangeFeedPage::ResnapshotRequired => {
                let snapshot = source.capture_changefeed()?;
                Advance::from_snapshot(Some(&cursor), &snapshot)?.deliver(receiver)?;
                return Ok(());
            }
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [source_path, receiver_path] = args.as_slice() else {
        return Err("usage: mirror-stock <source.rr> <receiver.rr>".into());
    };
    let source = Database::open(source_path)?;
    let mut receiver = if Path::new(receiver_path).try_exists()? {
        Database::open(receiver_path)?
    } else {
        Database::create(receiver_path)?
    };
    mirror(&source, &mut receiver)?;
    let row = receiver
        .value()?
        .get_node(VIEW)?
        .ok_or("missing projection")?;
    println!("{}", row.properties);
    Ok(())
}

#[cfg(test)]
mod tests;
