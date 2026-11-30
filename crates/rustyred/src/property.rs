use rustyred_thg_core::symbolic::canonical_json;
use serde::Serialize;
use serde_json::Value;

use crate::{Database, DatabaseValue, Error, ErrorKind, NodeRecord};

/// Name of the existing canonical JSON encoding exposed by the property reader.
/// Object keys sort by UTF-8 bytes, arrays keep their order, and strings keep
/// their Unicode code points. Integers and finite floats retain the graph
/// codec's number spelling, including negative floating-point zero.
pub const PROPERTY_JSON_CODEC_V1: &str = "rustyred.graph-json.v1";

/// A property lookup in the existing graph JSON format. A missing record,
/// missing field, explicit null and an empty value are separate outcomes.
/// Storage and invalid-container failures remain errors.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum PropertyRead {
    NodeMissing,
    FieldMissing,
    Null,
    /// Canonical JSON text preserves the stored number representation through
    /// language bindings. Its bytes are a projection of the existing record.
    #[non_exhaustive]
    Value {
        codec: &'static str,
        #[serde(rename = "canonicalJson")]
        canonical_json: String,
    },
}

impl Database {
    /// Read a named property from the current graph without modifying the
    /// record or its stored codec.
    /// A non-object properties container returns `property_container_not_object`.
    pub fn get_node_property(&self, id: &str, property: &str) -> Result<PropertyRead, Error> {
        self.require_current_graph()?;
        let node = self.engine().get_node(id).map_err(Error::from_storage)?;
        read_property(node.as_ref(), property)
    }
}

impl DatabaseValue {
    /// Read a named property at this retained basis.
    pub fn get_node_property(&self, id: &str, property: &str) -> Result<PropertyRead, Error> {
        let node = self.get_node(id)?;
        read_property(node.as_ref(), property)
    }
}

fn read_property(node: Option<&NodeRecord>, property: &str) -> Result<PropertyRead, Error> {
    let Some(node) = node.filter(|node| !node.tombstone) else {
        return Ok(PropertyRead::NodeMissing);
    };
    let fields = node.properties.as_object().ok_or_else(|| {
        Error::new(
            ErrorKind::Storage,
            "property_container_not_object",
            "node properties must be an object to read a named field",
        )
    })?;
    match fields.get(property) {
        None => Ok(PropertyRead::FieldMissing),
        Some(Value::Null) => Ok(PropertyRead::Null),
        Some(value) => {
            let canonical_json = canonical_json(value).map_err(|message| {
                Error::new(ErrorKind::Storage, "property_json_encoding", message)
            })?;
            Ok(PropertyRead::Value {
                codec: PROPERTY_JSON_CODEC_V1,
                canonical_json,
            })
        }
    }
}
