use std::collections::BTreeMap;
use std::sync::Arc;

use crate::chunk_store::ChunkStore;
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;
use crate::versioned_graph::{
    build_prolly_tree_from_entries, build_prolly_tree_incremental,
    graph_tree_entry_from_root_with_limit, GraphObjectKind, GraphProllyTree, GraphTreeEntry,
    StoredProllyNode,
};

const DOMAIN_V1: &[u8] = b"rustyred.operation\0\x01";
const DOMAIN_V2: &[u8] = b"rustyred.operation\0\x02";
const DOMAIN_V3: &[u8] = b"rustyred.operation\0\x03";
const FIXED_BYTES_V1: usize = DOMAIN_V1.len() + 32 * 3 + 8 + 4;
const POSITION_BYTES: usize = 32 + 8 + 8;
const MAX_RECEIPT_BYTES: usize = FIXED_BYTES_V1 + POSITION_BYTES + MAX_OPERATION_RESULT_BYTES;
const MAX_REJECTION_CODE_BYTES: usize = 256;
const MAX_REJECTION_MESSAGE_BYTES: usize = 4096;

/// Aggregate decoded tree bytes read along one operation lookup path. This
/// also caps each individual operation-index chunk decoded during compaction.
pub(crate) const MAX_OPERATION_INDEX_READ_BYTES: usize = 1024 * 1024;

/// Maximum size of the opaque command result retained by the native engine.
pub const MAX_OPERATION_RESULT_BYTES: usize = 1024 * 1024;

/// A locally accepted command result, retained independently of graph history.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredOperation {
    pub request_digest: Hash,
    pub result: Vec<u8>,
    /// Original logical graph commit, even if its historical snapshot was reclaimed.
    pub commit_id: Hash,
    pub txn_id: u64,
    /// A maintenance failure observed by the accepting call. Durable lookups
    /// return the original receipt with this field set to `None`.
    pub maintenance_failure: Option<GraphStoreError>,
}

/// The original graph position and write count captured with an accepted command.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OperationPosition {
    pub sync_root: [u8; 32],
    pub graph_version: u64,
    pub writes: u64,
}

/// The durable receipt returned by the prepared command entry points.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredPreparedOperation {
    pub operation: StoredOperation,
    /// Version 1 receipts predate this position and return `None` on replay.
    pub position: Option<OperationPosition>,
}

/// A durable terminal refusal of this exact request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoredOperationRejection {
    pub request_digest: Hash,
    pub code: String,
    pub message: String,
}

impl StoredOperationRejection {
    pub(crate) fn acceptance_error(self) -> GraphStoreError {
        GraphStoreError::new(
            "redcore_operation_terminal_rejection",
            format!("{}: {}", self.code, self.message),
        )
    }
}

/// Authoritative outcome for a recorded operation key.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StoredOperationResolution {
    Accepted(StoredPreparedOperation),
    Rejected(StoredOperationRejection),
}

impl StoredOperationResolution {
    pub fn request_digest(&self) -> Hash {
        match self {
            Self::Accepted(receipt) => receipt.operation.request_digest,
            Self::Rejected(rejection) => rejection.request_digest,
        }
    }

    pub(crate) fn acceptance(self) -> GraphStoreResult<StoredPreparedOperation> {
        match self {
            Self::Accepted(receipt) => Ok(receipt),
            Self::Rejected(rejection) => Err(rejection.acceptance_error()),
        }
    }
}

/// Proposal and its receipt slot. The publication path fills the latter only
/// after the journal acknowledges its catalog barrier.
pub(crate) struct OperationPublication {
    pub key: Hash,
    pub request_digest: Hash,
    pub result: Vec<u8>,
    pub prior_index: Option<GraphProllyTree>,
    pub prior_catalog: Option<Hash>,
    pub writes: Option<usize>,
    pub accepted: Option<StoredPreparedOperation>,
}

impl OperationPublication {
    pub fn record_writes(&mut self, count: usize) {
        if let Some(writes) = self.writes.as_mut() {
            *writes = count;
        }
    }

    pub fn stage(
        &self,
        store: &dyn ChunkStore,
        commit_id: Hash,
        txn_id: u64,
        position: Option<OperationPosition>,
    ) -> GraphStoreResult<Hash> {
        if self.result.len() > MAX_OPERATION_RESULT_BYTES {
            return Err(result_too_large());
        }
        let length = u32::try_from(self.result.len()).map_err(|_| result_too_large())?;
        let fixed_bytes = FIXED_BYTES_V1 + position.map_or(0, |_| POSITION_BYTES);
        let mut bytes = Vec::with_capacity(fixed_bytes + self.result.len());
        bytes.extend_from_slice(if position.is_some() {
            DOMAIN_V2
        } else {
            DOMAIN_V1
        });
        bytes.extend_from_slice(self.key.as_bytes());
        bytes.extend_from_slice(self.request_digest.as_bytes());
        bytes.extend_from_slice(commit_id.as_bytes());
        bytes.extend_from_slice(&txn_id.to_be_bytes());
        if let Some(position) = position {
            bytes.extend_from_slice(&position.sync_root);
            bytes.extend_from_slice(&position.graph_version.to_be_bytes());
            bytes.extend_from_slice(&position.writes.to_be_bytes());
        }
        bytes.extend_from_slice(&length.to_be_bytes());
        bytes.extend_from_slice(&self.result);
        stage_record(store, self.prior_index.as_ref(), self.key, &bytes)
    }

    pub fn accept(
        &mut self,
        commit_id: Hash,
        txn_id: u64,
        position: Option<OperationPosition>,
    ) -> &mut StoredOperation {
        let receipt = self.accepted.insert(StoredPreparedOperation {
            operation: StoredOperation {
                request_digest: self.request_digest,
                result: std::mem::take(&mut self.result),
                commit_id,
                txn_id,
                maintenance_failure: None,
            },
            position,
        });
        &mut receipt.operation
    }
}

pub(crate) fn stage_rejection(
    store: &dyn ChunkStore,
    prior_index: Option<&GraphProllyTree>,
    key: Hash,
    rejection: &StoredOperationRejection,
) -> GraphStoreResult<Hash> {
    let code = rejection.code.as_bytes();
    let message = rejection.message.as_bytes();
    if code.is_empty()
        || code.len() > MAX_REJECTION_CODE_BYTES
        || message.len() > MAX_REJECTION_MESSAGE_BYTES
    {
        return Err(GraphStoreError::new(
            "redcore_operation_rejection_invalid",
            "terminal rejection requires a 1–256 byte code and a message of at most 4096 bytes",
        ));
    }
    let mut bytes = Vec::with_capacity(DOMAIN_V3.len() + 64 + 2 + 4 + code.len() + message.len());
    bytes.extend_from_slice(DOMAIN_V3);
    bytes.extend_from_slice(key.as_bytes());
    bytes.extend_from_slice(rejection.request_digest.as_bytes());
    bytes.extend_from_slice(&(code.len() as u16).to_be_bytes());
    bytes.extend_from_slice(&(message.len() as u32).to_be_bytes());
    bytes.extend_from_slice(code);
    bytes.extend_from_slice(message);
    stage_record(store, prior_index, key, &bytes)
}

fn stage_record(
    store: &dyn ChunkStore,
    prior_index: Option<&GraphProllyTree>,
    key: Hash,
    bytes: &[u8],
) -> GraphStoreResult<Hash> {
    let address = Hash::of(bytes);
    store.write(&[(address, bytes)])?;
    // The catalog supplies the record type. Native operation entries use the
    // existing Prolly leaf layout with the fixed `Node` tag.
    let entry = GraphTreeEntry {
        key: key.to_string(),
        kind: GraphObjectKind::Node,
        object_hash: address,
        tombstone: false,
    };
    let tree = match prior_index {
        Some(prior) => {
            build_prolly_tree_incremental(
                store,
                prior,
                &BTreeMap::from([(entry.key.clone(), entry)]),
            )?
            .tree
        }
        None => build_prolly_tree_from_entries(store, vec![entry])?,
    };
    Ok(tree.root)
}

pub(crate) fn result_too_large() -> GraphStoreError {
    GraphStoreError::new(
        "redcore_operation_result_too_large",
        format!("command result exceeds {MAX_OPERATION_RESULT_BYTES} bytes"),
    )
}

fn validate_index_entry(entry: &GraphTreeEntry) -> GraphStoreResult<()> {
    if entry.kind != GraphObjectKind::Node || entry.tombstone {
        return Err(integrity_error("invalid operation index entry type"));
    }
    validate_index_key(&entry.key)
}

fn validate_index_key(key: &str) -> GraphStoreResult<()> {
    Hash::parse_prefixed(key)
        .map(|_| ())
        .map_err(|err| integrity_error(err.message))
}

pub(crate) fn validate_index_node(node: &StoredProllyNode) -> GraphStoreResult<()> {
    match node {
        StoredProllyNode::Leaf(entries) => {
            if entries.is_empty() {
                return Err(integrity_error(
                    "published operation index contains an empty leaf",
                ));
            }
            for entry in entries {
                validate_index_entry(entry)?;
            }
        }
        StoredProllyNode::Parent(children) => {
            for child in children {
                validate_index_key(&child.first_key)?;
                validate_index_key(&child.last_key)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn load_index_bytes(
    store: &dyn ChunkStore,
    address: Hash,
) -> GraphStoreResult<Arc<[u8]>> {
    store
        .get_bounded(address, MAX_OPERATION_INDEX_READ_BYTES)?
        .ok_or_else(|| integrity_error(format!("operation index chunk {address} is missing")))
}

pub(crate) fn load_operation_bytes(
    store: &dyn ChunkStore,
    address: Hash,
) -> GraphStoreResult<Arc<[u8]>> {
    store
        .get_bounded(address, MAX_RECEIPT_BYTES)?
        .ok_or_else(|| integrity_error(format!("operation receipt {address} is missing")))
}

pub(crate) fn lookup_operation(
    store: &dyn ChunkStore,
    root: Hash,
    key: Hash,
) -> GraphStoreResult<(GraphProllyTree, Option<StoredOperationResolution>)> {
    let (index, entry) = graph_tree_entry_from_root_with_limit(
        store,
        root,
        &key.to_string(),
        MAX_OPERATION_INDEX_READ_BYTES,
        validate_index_node,
    )?;
    let Some(entry) = entry else {
        return Ok((index, None));
    };
    let bytes = load_operation_bytes(store, entry.object_hash)?;
    let receipt = match decode_operation(entry.object_hash, &bytes, key)? {
        DecodedOperation::Accepted {
            request_digest,
            commit_id,
            txn_id,
            result,
            position,
        } => StoredOperationResolution::Accepted(StoredPreparedOperation {
            operation: StoredOperation {
                request_digest,
                result: result.to_vec(),
                commit_id,
                txn_id,
                maintenance_failure: None,
            },
            position,
        }),
        DecodedOperation::Rejected {
            request_digest,
            code,
            message,
        } => StoredOperationResolution::Rejected(StoredOperationRejection {
            request_digest,
            code: code.to_owned(),
            message: message.to_owned(),
        }),
    };
    Ok((index, Some(receipt)))
}

pub(crate) fn validate_operation(address: Hash, bytes: &[u8], key: Hash) -> GraphStoreResult<()> {
    decode_operation(address, bytes, key).map(|_| ())
}

enum DecodedOperation<'a> {
    Accepted {
        request_digest: Hash,
        commit_id: Hash,
        txn_id: u64,
        result: &'a [u8],
        position: Option<OperationPosition>,
    },
    Rejected {
        request_digest: Hash,
        code: &'a str,
        message: &'a str,
    },
}

fn decode_operation(
    address: Hash,
    bytes: &[u8],
    expected_key: Hash,
) -> GraphStoreResult<DecodedOperation<'_>> {
    if bytes.len() > MAX_RECEIPT_BYTES || Hash::of(bytes) != address {
        return Err(integrity_error(format!(
            "invalid operation receipt at {address}"
        )));
    }
    let (bytes, version) = if let Some(bytes) = bytes.strip_prefix(DOMAIN_V1) {
        (bytes, 1)
    } else if let Some(bytes) = bytes.strip_prefix(DOMAIN_V2) {
        (bytes, 2)
    } else if let Some(bytes) = bytes.strip_prefix(DOMAIN_V3) {
        (bytes, 3)
    } else {
        return Err(integrity_error("unrecognized operation receipt format"));
    };
    let (key, bytes) = split_field::<32>(bytes)?;
    if Hash::from_bytes(*key) != expected_key {
        return Err(integrity_error(
            "operation receipt key differs from index key",
        ));
    }
    let (request_digest, bytes) = split_field::<32>(bytes)?;
    let request_digest = Hash::from_bytes(*request_digest);
    if version == 3 {
        return decode_rejection(request_digest, bytes);
    }
    let (commit_id, bytes) = split_field::<32>(bytes)?;
    let (txn, bytes) = split_field::<8>(bytes)?;
    let (position, bytes) = if version == 2 {
        let (root, bytes) = split_field::<32>(bytes)?;
        let (version, bytes) = split_field::<8>(bytes)?;
        let (writes, bytes) = split_field::<8>(bytes)?;
        let position = OperationPosition {
            sync_root: *root,
            graph_version: u64::from_be_bytes(*version),
            writes: u64::from_be_bytes(*writes),
        };
        (Some(position), bytes)
    } else {
        (None, bytes)
    };
    let (len, result) = split_field::<4>(bytes)?;
    let txn_id = u64::from_be_bytes(*txn);
    let declared = u32::from_be_bytes(*len) as usize;
    if declared > MAX_OPERATION_RESULT_BYTES || declared != result.len() || txn_id == 0 {
        return Err(integrity_error(
            "invalid operation receipt transaction or result length",
        ));
    }
    Ok(DecodedOperation::Accepted {
        request_digest,
        commit_id: Hash::from_bytes(*commit_id),
        txn_id,
        result,
        position,
    })
}

fn decode_rejection(request_digest: Hash, bytes: &[u8]) -> GraphStoreResult<DecodedOperation<'_>> {
    let (code_len, bytes) = split_field::<2>(bytes)?;
    let (message_len, bytes) = split_field::<4>(bytes)?;
    let code_len = usize::from(u16::from_be_bytes(*code_len));
    let message_len = u32::from_be_bytes(*message_len) as usize;
    if code_len == 0
        || code_len > MAX_REJECTION_CODE_BYTES
        || message_len > MAX_REJECTION_MESSAGE_BYTES
        || bytes.len() != code_len + message_len
    {
        return Err(integrity_error("invalid terminal rejection lengths"));
    }
    let (code, message) = bytes.split_at(code_len);
    let code = std::str::from_utf8(code).map_err(|_| integrity_error("invalid rejection code"))?;
    let message =
        std::str::from_utf8(message).map_err(|_| integrity_error("invalid rejection message"))?;
    Ok(DecodedOperation::Rejected {
        request_digest,
        code,
        message,
    })
}

fn split_field<const N: usize>(bytes: &[u8]) -> GraphStoreResult<(&[u8; N], &[u8])> {
    bytes
        .split_first_chunk()
        .ok_or_else(|| integrity_error("truncated operation receipt"))
}

fn integrity_error(message: impl Into<String>) -> GraphStoreError {
    GraphStoreError::new("redcore_operation_integrity", message)
}
