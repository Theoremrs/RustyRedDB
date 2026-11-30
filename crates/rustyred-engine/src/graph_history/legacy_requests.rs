//! Compatibility for receipts reachable through an older history root.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{decode, invalid};
use crate::chunk_store::ChunkStore;
use crate::graph::error::GraphStoreResult;
use crate::hash::Hash;
use crate::versioned_graph::{
    graph_tree_entry_from_root_with_limit, GraphObjectKind, GraphProllyTree, StoredProllyNode,
};

const LEGACY_REQUEST_DOMAIN: u8 = 19;
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
// JSON encodes each response byte with at most three digits and a delimiter.
pub(crate) const MAX_RECEIPT_BYTES: usize = 4 * MAX_RESPONSE_BYTES + 512;
pub(crate) const MAX_INDEX_NODE_BYTES: usize = 256 * 1024;
const MAX_INDEX_PATH_BYTES: usize = 8 * 1024 * 1024;

/// An outcome originally recorded in a legacy graph history request index.
/// The fingerprint is the original caller's input identity and the root is
/// its logical graph root. The wire record carries no canonical command ID.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyGraphCommitReceipt {
    pub fingerprint: Hash,
    pub response: Vec<u8>,
    pub txn_id: u64,
    pub root: [u8; 32],
    pub graph_version: u64,
    pub writes: usize,
}

pub(crate) fn decode_receipt(
    address: Hash,
    bytes: &[u8],
    published_through: u64,
) -> GraphStoreResult<LegacyGraphCommitReceipt> {
    if bytes.len() > MAX_RECEIPT_BYTES {
        return Err(invalid(
            "legacy graph request receipt exceeds its byte limit",
        ));
    }
    let receipt: LegacyGraphCommitReceipt = decode(LEGACY_REQUEST_DOMAIN, address, bytes)?;
    if receipt.response.len() > MAX_RESPONSE_BYTES
        || receipt.txn_id == 0
        || receipt.txn_id > published_through
    {
        return Err(invalid(
            "legacy graph request receipt exceeds its response or transaction bounds",
        ));
    }
    Ok(receipt)
}

pub(crate) fn load_receipt_bytes(
    store: &dyn ChunkStore,
    address: Hash,
) -> GraphStoreResult<Arc<[u8]>> {
    store
        .get_bounded(address, MAX_RECEIPT_BYTES)?
        .ok_or_else(|| invalid("legacy graph request receipt is missing"))
}

pub(crate) fn lookup(
    store: &dyn ChunkStore,
    index: &GraphProllyTree,
    published_through: u64,
    key: Hash,
) -> GraphStoreResult<Option<LegacyGraphCommitReceipt>> {
    let (actual, entry) = graph_tree_entry_from_root_with_limit(
        store,
        index.root,
        &key.to_string(),
        MAX_INDEX_PATH_BYTES,
        validate_index_node,
    )?;
    if actual.entries_total != index.entries_total {
        return Err(invalid(
            "legacy graph request index count differs from history root",
        ));
    }
    let Some(entry) = entry else {
        return Ok(None);
    };
    let address = entry.object_hash;
    decode_receipt(
        address,
        &load_receipt_bytes(store, address)?,
        published_through,
    )
    .map(Some)
}

pub(crate) fn validate_index_node(node: &StoredProllyNode) -> GraphStoreResult<()> {
    match node {
        StoredProllyNode::Leaf(entries) => {
            if entries.is_empty() {
                return Err(invalid("legacy graph request index has an empty leaf"));
            }
            for entry in entries {
                if entry.kind != GraphObjectKind::Node || entry.tombstone {
                    return Err(invalid("legacy graph request index entry is not live"));
                }
                validate_key(&entry.key)?;
            }
        }
        StoredProllyNode::Parent(children) => {
            for child in children {
                validate_key(&child.first_key)?;
                validate_key(&child.last_key)?;
            }
        }
    }
    Ok(())
}

fn validate_key(key: &str) -> GraphStoreResult<()> {
    if Hash::parse_prefixed(key).is_ok_and(|address| address.to_string() == key) {
        Ok(())
    } else {
        Err(invalid(
            "legacy graph request index key is not a canonical hash",
        ))
    }
}
