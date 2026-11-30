use std::num::NonZeroU64;

use rustyred::engine::hash::Hash;
use rustyred::{
    CommandTransition, DatabaseValue, EmbeddedCommand, Error, ErrorKind, NodeRecord, OperationId,
};
use serde_json::{json, Value};

pub struct ReservePart<'a> {
    pub part_id: &'a str,
    pub quantity: NonZeroU64,
}

impl EmbeddedCommand for ReservePart<'_> {
    const NAME: &'static str = "parts-catalog.ReservePart";
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        let mut bytes = b"parts-catalog/reserve-part/arguments/v1\0".to_vec();
        append_string(&mut bytes, self.part_id);
        bytes.extend_from_slice(&self.quantity.get().to_be_bytes());
        Hash::of(&bytes)
    }

    fn evaluate(
        &self,
        value: &DatabaseValue,
        operation: &OperationId,
    ) -> Result<CommandTransition, Error> {
        let (part, remaining) = self.decrement_inventory(value)?;
        let [reservation_id, intent_id] = output_node_ids(operation);
        for id in [&reservation_id, &intent_id] {
            if value.get_node(id)?.is_some() {
                return Err(Error::new(
                    ErrorKind::Storage,
                    "part_reservation_identity_exists",
                    format!("node {id} already exists"),
                ));
            }
        }

        let reservation = NodeRecord::new(
            &reservation_id,
            ["Reservation"],
            json!({"part_id": self.part_id, "quantity": self.quantity}),
        );
        let intent = NodeRecord::new(
            &intent_id,
            ["FulfillmentIntent"],
            json!({"reservation_id": reservation_id, "status": "pending"}),
        );
        let result = serde_json::to_vec(&json!({
            "part_id": self.part_id,
            "quantity": self.quantity,
            "available_quantity": remaining,
            "reservation_id": reservation_id,
            "fulfillment_intent_id": intent_id,
        }))
        .map_err(|error| {
            Error::new(
                ErrorKind::Storage,
                "part_reservation_result",
                error.to_string(),
            )
        })?;

        Ok(CommandTransition {
            upserts: vec![part, reservation, intent],
            result,
        })
    }
}

impl ReservePart<'_> {
    fn decrement_inventory(&self, value: &DatabaseValue) -> Result<(NodeRecord, u64), Error> {
        let mut part = value
            .get_node(self.part_id)?
            .filter(|node| node.labels.iter().any(|label| label == "Part"))
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::NotFound,
                    "part_not_found",
                    format!("part {} was not found", self.part_id),
                )
            })?;
        let available = part
            .properties
            .get("available_quantity")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::Storage,
                    "invalid_part_stock",
                    format!(
                        "part {} must have a nonnegative integer available quantity",
                        self.part_id
                    ),
                )
            })?;
        let remaining = available.checked_sub(self.quantity.get()).ok_or_else(|| {
            Error::new(
                ErrorKind::Storage,
                "insufficient_part_stock",
                format!(
                    "part {} has {available} available, requested {}",
                    self.part_id, self.quantity
                ),
            )
        })?;
        part.properties["available_quantity"] = json!(remaining);
        // Let the graph assign the version and immediate parent for this update.
        let updated = NodeRecord::new(part.id, part.labels, part.properties);
        Ok((updated, remaining))
    }
}

fn output_node_ids(operation: &OperationId) -> [String; 2] {
    let mut bytes = b"parts-catalog/reservation/operation/v1\0".to_vec();
    append_string(&mut bytes, operation.namespace());
    append_string(&mut bytes, operation.key());
    let digest = Hash::of(&bytes);
    [
        format!("reservation:{digest}"),
        format!("fulfillment-intent:{digest}"),
    ]
}

fn append_string(bytes: &mut Vec<u8>, field: &str) {
    bytes.extend_from_slice(&(field.len() as u64).to_be_bytes());
    bytes.extend_from_slice(field.as_bytes());
}
