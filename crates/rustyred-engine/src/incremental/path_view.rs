//! The bounded native checkpoint adapter for the existing counting/DRed index.

use super::{
    decode_index_properties, evaluate_delta, path_program, DerivationIndex, FactDelta, RuleProgram,
    INCREMENTAL_INDEX_LABEL, INCREMENTAL_INDEX_NODE_ID,
};
use crate::hash::Hash;
use crate::incremental::rules::{format_fact, parse_fact, Atom};
use crate::provenance_semiring::ProvenanceSemiringKind;
use crate::{GraphStoreError, GraphStoreResult, NodeRecord};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const OWNER_FIELD: &str = "managed_path_view";
const FORMAT_VERSION: u8 = 1;
const CURSOR_BYTES: usize = 2 * 1024;
pub const MAX_PATH_VIEW_VERTICES: usize = 8;
pub const MAX_PATH_VIEW_ID_BYTES: usize = 24;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Checkpoint {
    format_version: u8,
    source_cursor: String,
    content_hash: Hash,
}

/// Adapts the existing path derivation index to a feed-owned checkpoint.
/// The embedded facade supplies and validates the versioned source cursor.
pub struct ManagedPathIndex {
    index: DerivationIndex,
    source_cursor: String,
}

impl ManagedPathIndex {
    pub fn empty(source_cursor: String) -> GraphStoreResult<Self> {
        validate_cursor_length(&source_cursor)?;
        Ok(Self {
            index: DerivationIndex {
                program: RuleProgram::from_rules(path_program()),
                ..DerivationIndex::default()
            },
            source_cursor,
        })
    }

    pub fn from_owner(node: NodeRecord) -> GraphStoreResult<Option<Self>> {
        let (index, checkpoint) = decode_owner(node)?;
        Ok(checkpoint.map(|checkpoint| Self {
            index,
            source_cursor: checkpoint.source_cursor,
        }))
    }

    pub fn source_cursor(&self) -> &str {
        &self.source_cursor
    }

    pub fn paths(&self) -> BTreeSet<(String, String)> {
        self.index
            .facts
            .keys()
            .filter_map(|id| {
                let atom = parse_fact(id)?;
                let [from, to] = atom.args.try_into().ok()?;
                (atom.predicate == "path").then_some((from, to))
            })
            .collect()
    }

    pub fn advance(
        mut self,
        source_cursor: String,
        base_changes: &[FactDelta],
    ) -> GraphStoreResult<Self> {
        validate_cursor_length(&source_cursor)?;
        if base_changes.len() > 512 {
            return Err(GraphStoreError::new(
                "path_view_transaction_limit",
                "path checkpoint admits up to 512 signed edge changes",
            ));
        }
        let mut vertices = BTreeSet::new();
        let mut edge_weights = BTreeMap::<&str, i128>::new();
        for fact in self.index.facts.values().filter(|fact| fact.base) {
            add_vertices(&mut vertices, fact_atom(&fact.fact_id)?)?;
            edge_weights.insert(fact.fact_id.as_str(), i128::from(fact.multiplicity));
        }
        for change in base_changes {
            let atom = fact_atom(&change.fact_id)?;
            if atom.predicate != "edge" {
                return Err(invalid("a checkpoint input must change a base edge"));
            }
            add_vertices(&mut vertices, atom)?;
            let weight = edge_weights.entry(change.fact_id.as_str()).or_default();
            *weight += i128::from(change.change);
        }
        if edge_weights.values().any(|weight| *weight < 0) {
            return Err(GraphStoreError::new(
                "path_view_rebuild_required",
                "source retracted edge support absent from the checkpoint",
            ));
        }
        evaluate_delta(&mut self.index, base_changes)?;
        self.source_cursor = source_cursor;
        Ok(self)
    }

    pub fn into_owner(self) -> GraphStoreResult<NodeRecord> {
        let content_hash = checkpoint_hash(&self.index, &self.source_cursor)?;
        let Value::Object(mut properties) = serde_json::to_value(self.index).map_err(codec)? else {
            return Err(invalid("derivation index must encode as an object"));
        };
        properties.insert(
            OWNER_FIELD.to_owned(),
            serde_json::to_value(Checkpoint {
                format_version: FORMAT_VERSION,
                source_cursor: self.source_cursor,
                content_hash,
            })
            .map_err(codec)?,
        );
        Ok(NodeRecord::new(
            INCREMENTAL_INDEX_NODE_ID,
            [INCREMENTAL_INDEX_LABEL],
            Value::Object(properties),
        ))
    }
}

pub(super) fn decode_owner(
    node: NodeRecord,
) -> GraphStoreResult<(DerivationIndex, Option<Checkpoint>)> {
    let expires = crate::node_ttl_expires_at_ms(&node).is_some();
    let mut properties = node.properties;
    let checkpoint = properties
        .as_object_mut()
        .and_then(|properties| properties.remove(OWNER_FIELD))
        .map(serde_json::from_value::<Checkpoint>)
        .transpose()
        .map_err(codec)?;
    let index = decode_index_properties(properties)?;
    if let Some(checkpoint) = &checkpoint {
        if checkpoint.format_version != FORMAT_VERSION {
            return Err(GraphStoreError::new(
                "path_view_format_unsupported",
                "managed path checkpoint uses an unsupported format version",
            ));
        }
        if node.id != INCREMENTAL_INDEX_NODE_ID
            || node.labels != [INCREMENTAL_INDEX_LABEL]
            || node.tombstone
            || expires
            || index.program != RuleProgram::from_rules(path_program())
            || index.semiring != ProvenanceSemiringKind::Counting
            || !index.saturation_projections.is_empty()
        {
            return Err(invalid(
                "managed path checkpoint owner or rule program differs",
            ));
        }
        validate_cursor_length(&checkpoint.source_cursor)?;
        if checkpoint.content_hash != checkpoint_hash(&index, &checkpoint.source_cursor)? {
            return Err(invalid("managed path checkpoint digest differs"));
        }
        index.assert_at_rest()?;
        let mut vertices = BTreeSet::new();
        for (id, fact) in &index.facts {
            let atom = fact_atom(id)?;
            if fact.fact_id != *id
                || fact.relation.is_some()
                || fact.base != (atom.predicate == "edge")
                || (fact.base && !fact.justifications.is_empty())
                || (!fact.base && fact.multiplicity != fact.justifications.len() as i64)
            {
                return Err(invalid("managed path checkpoint fact support differs"));
            }
            add_vertices(&mut vertices, atom)?;
        }
    }
    Ok((index, checkpoint))
}

fn checkpoint_hash(index: &DerivationIndex, source_cursor: &str) -> GraphStoreResult<Hash> {
    let content = serde_json::to_vec(&(FORMAT_VERSION, source_cursor, index)).map_err(codec)?;
    Ok(Hash::of(&content))
}

fn validate_cursor_length(source_cursor: &str) -> GraphStoreResult<()> {
    if !(1..=CURSOR_BYTES).contains(&source_cursor.len()) {
        return Err(invalid("managed path checkpoint cursor exceeds its bounds"));
    }
    Ok(())
}

fn fact_atom(id: &str) -> GraphStoreResult<Atom> {
    let atom = parse_fact(id).ok_or_else(|| invalid("invalid managed path fact"))?;
    if !matches!(atom.predicate.as_str(), "edge" | "path")
        || atom.args.len() != 2
        || !atom.args.iter().all(|id| valid_vertex(id))
        || id != format_fact(&atom.predicate, &atom.args)
    {
        return Err(invalid("invalid managed path fact"));
    }
    Ok(atom)
}

pub fn valid_vertex(id: &str) -> bool {
    fn lower_ascii_alphanumeric(byte: u8) -> bool {
        byte.is_ascii_lowercase() || byte.is_ascii_digit()
    }

    (1..=MAX_PATH_VIEW_ID_BYTES).contains(&id.len())
        && id.bytes().next().is_some_and(lower_ascii_alphanumeric)
        && id
            .bytes()
            .all(|byte| lower_ascii_alphanumeric(byte) || matches!(byte, b'-' | b'_' | b':'))
}

fn add_vertices(vertices: &mut BTreeSet<String>, atom: Atom) -> GraphStoreResult<()> {
    vertices.extend(atom.args);
    if vertices.len() > MAX_PATH_VIEW_VERTICES {
        return Err(GraphStoreError::new(
            "path_view_vertex_limit",
            "path checkpoint work spans more than eight vertices",
        ));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> GraphStoreError {
    GraphStoreError::new("path_view_invalid_checkpoint", message)
}

fn codec(error: serde_json::Error) -> GraphStoreError {
    invalid(error.to_string())
}
