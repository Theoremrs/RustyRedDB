//! Read compatibility for the paged RedCore mutation-log tail. Individual
//! entries use the existing inline codec and pages use the canonical Prolly
//! index. A descriptor separately records the first retained cursor position,
//! since the first page can still hold an expired prefix.

use std::sync::Arc;

use theorem_surface_contracts::sync::MutationLogEntry;

use crate::chunk_store::ChunkStore;
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;
use crate::mutation_log::{MutationLog, MAX_MUTATION_LOG_ENTRIES};
use crate::versioned_graph::{
    collect_tree_entries_bounded, GraphObjectKind, GraphProllyTree, GraphTreeEntry,
    StoredProllyNode,
};

const DESCRIPTOR_BYTES: usize = 104;
const PAGE_HEADER_BYTES: usize = 46;
const ENTRIES_PER_PAGE: u64 = 32;
const MAX_PAGE_BYTES: usize = 64 * 1024 * 1024;
// The oldest page can retain a prefix from a previous full window.
const MAX_PAGE_TOTAL_BYTES: usize =
    2 * MAX_PAGE_BYTES + MAX_MUTATION_LOG_ENTRIES * PAGE_HEADER_BYTES;
/// Fixed-size page keys and the 10,000-entry retention bound fit in this
/// decoded Prolly budget, including internal nodes.
pub(crate) const MAX_INDEX_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct MutationLogPages {
    pub(crate) index: GraphProllyTree,
    pub(crate) page_bytes: usize,
    retained: usize,
    base_txn: u64,
    base_root: [u8; 32],
    first_txn: u64,
    first_sequence: u64,
}

impl MutationLogPages {
    pub(crate) fn decode(bytes: &[u8]) -> GraphStoreResult<Self> {
        let bytes: &[u8; DESCRIPTOR_BYTES] = bytes
            .try_into()
            .map_err(|_| invalid("paged mutation log descriptor must be 104 bytes"))?;
        // The fixed descriptor length above establishes every field range.
        let retained = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        let pages = u32::from_le_bytes(bytes[76..80].try_into().unwrap()) as usize;
        let page_bytes = usize::try_from(u64::from_le_bytes(bytes[80..88].try_into().unwrap()))
            .map_err(|_| invalid("paged mutation log byte count exceeds usize"))?;
        let first_sequence = u64::from_le_bytes(bytes[88..96].try_into().unwrap());
        let first_txn = u64::from_le_bytes(bytes[96..104].try_into().unwrap());
        if retained > MAX_MUTATION_LOG_ENTRIES
            || pages > retained
            || (retained == 0) != (pages == 0)
            || page_bytes < pages * PAGE_HEADER_BYTES
            || page_bytes > MAX_PAGE_TOTAL_BYTES
            || (pages == 0 && (page_bytes != 0 || first_sequence != 0 || first_txn != 0))
        {
            return Err(invalid(
                "paged mutation log descriptor exceeds its format bounds",
            ));
        }
        Ok(Self {
            index: GraphProllyTree {
                root: Hash::from_bytes(bytes[44..76].try_into().unwrap()),
                entries_total: pages,
            },
            page_bytes,
            retained,
            base_txn: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            base_root: bytes[8..40].try_into().unwrap(),
            first_txn,
            first_sequence,
        })
    }

    pub(crate) fn load(&self, store: &dyn ChunkStore) -> GraphStoreResult<MutationLog> {
        let mut log = MutationLog {
            log_base_txn_id: self.base_txn,
            log_base_root: self.base_root,
            entries: Vec::with_capacity(self.retained),
        };
        self.visit_retained(store, |entry| log.entries.push(entry))?;
        Ok(log)
    }

    pub(crate) fn verify(&self, store: &dyn ChunkStore) -> GraphStoreResult<()> {
        self.visit_retained(store, |_| {})
    }

    fn visit_retained(
        &self,
        store: &dyn ChunkStore,
        mut visit: impl FnMut(MutationLogEntry),
    ) -> GraphStoreResult<()> {
        let pages =
            collect_tree_entries_bounded(store, &self.index, MAX_INDEX_BYTES, validate_index)?;
        let retained_from = (self.first_txn, self.first_sequence);
        let mut remaining_bytes = self.page_bytes;
        let mut seen = 0;
        let mut previous_position = None;
        for (index, page) in pages.into_iter().enumerate() {
            let bytes = load_page_bytes(store, page.object_hash, remaining_bytes)?;
            remaining_bytes -= bytes.len();
            let entries = decode_page(&page, &bytes)?;
            let skip = entries.partition_point(|entry| position(entry) < retained_from);
            if (index != 0 && skip != 0)
                || skip == entries.len()
                || entries.len() - skip > self.retained - seen
                || (index == 0 && position(&entries[skip]) != retained_from)
            {
                return Err(invalid(
                    "paged mutation log's retained range differs from its descriptor",
                ));
            }
            for entry in entries.into_iter().skip(skip) {
                let next_position = position(&entry);
                if previous_position.is_some_and(|previous| previous >= next_position) {
                    return Err(invalid("mutation page entries are out of order"));
                }
                previous_position = Some(next_position);
                visit(entry);
                seen += 1;
            }
        }
        if remaining_bytes != 0 || seen != self.retained {
            return Err(invalid(
                "paged mutation log totals differ from its descriptor",
            ));
        }
        Ok(())
    }
}

pub(crate) fn validate_index(node: &StoredProllyNode) -> GraphStoreResult<()> {
    match node {
        StoredProllyNode::Leaf(entries) => {
            for entry in entries {
                if entry.kind != GraphObjectKind::Node || entry.tombstone || !valid_key(&entry.key)
                {
                    return Err(invalid(
                        "mutation page index leaf has a malformed key, kind, or tombstone",
                    ));
                }
            }
        }
        StoredProllyNode::Parent(children) => {
            for child in children {
                if !valid_key(&child.first_key) || !valid_key(&child.last_key) {
                    return Err(invalid("mutation page index separator has a malformed key"));
                }
            }
        }
    }
    Ok(())
}

fn valid_key(key: &str) -> bool {
    let Some((txn, bucket)) = key
        .strip_prefix("mutation/")
        .and_then(|tail| tail.split_once('/'))
    else {
        return false;
    };
    let valid_segment = |segment: &str| {
        segment.len() == 16
            && segment
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    valid_segment(txn) && valid_segment(bucket)
}

pub(crate) fn load_page_bytes(
    store: &dyn ChunkStore,
    address: Hash,
    remaining_bytes: usize,
) -> GraphStoreResult<Arc<[u8]>> {
    let bytes = store
        .get_bounded(address, remaining_bytes.min(MAX_PAGE_BYTES))?
        .ok_or_else(|| invalid("retained mutation page is missing"))?;
    if bytes.len() > remaining_bytes.min(MAX_PAGE_BYTES) {
        return Err(invalid("retained mutation page exceeds its byte budget"));
    }
    if Hash::of(&bytes) != address {
        return Err(invalid("retained mutation page address mismatch"));
    }
    Ok(bytes)
}

fn decode_page(entry: &GraphTreeEntry, bytes: &[u8]) -> GraphStoreResult<Vec<MutationLogEntry>> {
    if bytes.len() < PAGE_HEADER_BYTES || !bytes.starts_with(&[19, 1]) {
        return Err(invalid("mutation page has a malformed header"));
    }
    // The page header carries the inline log entry count.
    let count = u32::from_le_bytes(bytes[42..PAGE_HEADER_BYTES].try_into().unwrap());
    if !(1..=ENTRIES_PER_PAGE).contains(&u64::from(count)) {
        return Err(invalid("mutation page must contain one to 32 entries"));
    }
    let page = MutationLog::decode_tail(&bytes[2..])?;
    let first = &page.entries[0];
    let txn = first.txn_id;
    let bucket = first.sequence / ENTRIES_PER_PAGE;
    if page.log_base_txn_id != txn
        || page.log_base_root != first.root
        || entry.key != format!("mutation/{txn:016x}/{bucket:016x}")
        || page
            .entries
            .iter()
            .any(|entry| entry.txn_id != txn || entry.sequence / ENTRIES_PER_PAGE != bucket)
        || page
            .entries
            .windows(2)
            .any(|pair| pair[0].sequence >= pair[1].sequence)
    {
        return Err(invalid(
            "mutation page entries differ from their ordered index key or header",
        ));
    }
    Ok(page.entries)
}

fn position(entry: &MutationLogEntry) -> (u64, u64) {
    (entry.txn_id, entry.sequence)
}

fn invalid(message: &str) -> GraphStoreError {
    GraphStoreError::new("redcore_mutation_log_tree_invalid", message)
}
