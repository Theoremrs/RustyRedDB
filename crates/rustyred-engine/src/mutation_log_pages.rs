//! Paged retention for the RedCore mutation log. Individual
//! entries use the existing inline codec and pages use the canonical Prolly
//! index. A descriptor separately records the first retained cursor position,
//! since the first page can still hold an expired prefix.

use std::{collections::BTreeMap, sync::Arc};

use theorem_surface_contracts::sync::MutationLogEntry;

use crate::chunk_store::ChunkStore;
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;
use crate::mutation_log::{MutationLog, MAX_MUTATION_LOG_ENTRIES};
use crate::versioned_graph::{
    build_prolly_tree_from_entries, build_prolly_tree_incremental, canonical_leaf_preimage,
    collect_tree_entries_bounded, drop_tree_prefix, graph_tree_entry, GraphObjectKind,
    GraphProllyTree, GraphTreeEntry, StoredProllyNode,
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

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(DESCRIPTOR_BYTES);
        bytes.extend(self.base_txn.to_le_bytes());
        bytes.extend(self.base_root);
        bytes.extend((self.retained as u32).to_le_bytes());
        bytes.extend(self.index.root.as_bytes());
        bytes.extend((self.index.entries_total as u32).to_le_bytes());
        bytes.extend((self.page_bytes as u64).to_le_bytes());
        bytes.extend(self.first_sequence.to_le_bytes());
        bytes.extend(self.first_txn.to_le_bytes());
        bytes
    }

    fn load(&self, store: &dyn ChunkStore) -> GraphStoreResult<(MutationLog, usize)> {
        let mut log = MutationLog {
            log_base_txn_id: self.base_txn,
            log_base_root: self.base_root,
            entries: Vec::with_capacity(self.retained),
        };
        let index_bytes = self.visit_retained(store, |entry| log.entries.push(entry))?;
        Ok((log, index_bytes))
    }

    pub(crate) fn verify(&self, store: &dyn ChunkStore) -> GraphStoreResult<()> {
        self.visit_retained(store, |_| {}).map(|_| ())
    }

    fn visit_retained(
        &self,
        store: &dyn ChunkStore,
        mut visit: impl FnMut(MutationLogEntry),
    ) -> GraphStoreResult<usize> {
        let (pages, index_bytes) =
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
        Ok(index_bytes)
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
    let bucket = page_position(first);
    if page.log_base_txn_id != first.txn_id
        || page.log_base_root != first.root
        || entry.key != page_key(bucket)
        || page
            .entries
            .iter()
            .any(|entry| page_position(entry) != bucket)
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

/// A mounted v7 log keeps its retained entries in a queue so prefix expiry
/// and post-publication append do not copy the unchanged window.
#[derive(Debug)]
pub(crate) struct PagedMutationLog {
    pages: MutationLogPages,
    index_bytes_upper: usize,
    pub(crate) entries: std::collections::VecDeque<MutationLogEntry>,
}

pub(crate) struct PagedMutationAppend {
    pub(crate) pages: MutationLogPages,
    index_bytes_upper: usize,
    expire: usize,
    append: Vec<MutationLogEntry>,
}

impl PagedMutationLog {
    pub(crate) fn recover(
        pages: MutationLogPages,
        store: &dyn ChunkStore,
    ) -> GraphStoreResult<Self> {
        let (log, index_bytes_upper) = pages.load(store)?;
        Ok(Self {
            pages,
            index_bytes_upper,
            entries: log.entries.into(),
        })
    }

    pub(crate) fn base_root(&self) -> [u8; 32] {
        self.pages.base_root
    }

    pub(crate) fn install(&mut self, update: PagedMutationAppend) {
        self.entries.drain(..update.expire);
        self.entries.extend(update.append);
        self.pages = update.pages;
        self.index_bytes_upper = update.index_bytes_upper;
    }

    pub(crate) fn stage_append(
        &self,
        store: &dyn ChunkStore,
        mut append: Vec<MutationLogEntry>,
        head: Hash,
        transaction: u64,
        keep_history: bool,
    ) -> GraphStoreResult<PagedMutationAppend> {
        if !keep_history {
            let index = build_prolly_tree_from_entries(store, Vec::new())?;
            return Ok(PagedMutationAppend {
                pages: MutationLogPages {
                    index,
                    page_bytes: 0,
                    retained: 0,
                    base_txn: transaction.saturating_add(1),
                    base_root: *head.as_bytes(),
                    first_txn: 0,
                    first_sequence: 0,
                },
                index_bytes_upper: canonical_leaf_preimage(&[])?.len(),
                expire: self.entries.len(),
                append: Vec::new(),
            });
        }
        if append.is_empty() {
            return Ok(PagedMutationAppend {
                pages: self.pages.clone(),
                index_bytes_upper: self.index_bytes_upper,
                expire: 0,
                append,
            });
        }
        if append.iter().any(|entry| entry.txn_id != transaction)
            || append
                .windows(2)
                .any(|pair| position(&pair[0]) >= position(&pair[1]))
            || self
                .entries
                .back()
                .is_some_and(|latest| latest.txn_id >= transaction)
        {
            return Err(invalid(
                "new mutation entries must advance the retained transactions",
            ));
        }
        let expire = self
            .entries
            .len()
            .saturating_sub(MAX_MUTATION_LOG_ENTRIES.saturating_sub(append.len()));
        let expire_from_append = append.len().saturating_sub(MAX_MUTATION_LOG_ENTRIES);
        append.drain(..expire_from_append);

        let (index, mut page_bytes) = self.retire_pages(store, expire)?;
        let mut upserts = BTreeMap::new();
        let mut unpaged = append.as_slice();
        while let Some(first) = unpaged.first() {
            let bucket = page_position(first);
            let split = unpaged.partition_point(|entry| page_position(entry) == bucket);
            let (entries, next) = unpaged.split_at(split);
            unpaged = next;
            let bytes = encode_page(entries)?;
            page_bytes = page_bytes
                .checked_add(bytes.len())
                .filter(|total| *total <= MAX_PAGE_TOTAL_BYTES)
                .ok_or_else(|| {
                    invalid("appended mutation page exceeds the retained byte budget")
                })?;
            let address = Hash::of(&bytes);
            store.write(&[(address, &bytes)])?;
            let key = page_key(bucket);
            upserts.insert(
                key.clone(),
                GraphTreeEntry {
                    key,
                    kind: GraphObjectKind::Node,
                    object_hash: address,
                    tombstone: false,
                },
            );
        }
        let old_index_upper = if expire == self.entries.len() {
            canonical_leaf_preimage(&[])?.len()
        } else {
            self.index_bytes_upper
        };
        let update = build_prolly_tree_incremental(store, &index, &upserts)?;
        let index = update.tree;
        // Prefix trimming cannot enlarge the index. Count every new chunk
        // without credit for replaced chunks. Only a saturated estimate
        // requires an exact bounded reread before publication.
        let mut index_bytes_upper = update
            .tree_chunks
            .iter()
            .fold(old_index_upper, |total, chunk| {
                total.saturating_add(chunk.bytes.len())
            });
        if index_bytes_upper > MAX_INDEX_BYTES {
            (_, index_bytes_upper) =
                collect_tree_entries_bounded(store, &index, MAX_INDEX_BYTES, validate_index)?;
        }
        let first =
            self.entries.get(expire).or(append.first()).ok_or_else(|| {
                invalid("nonempty mutation append lost its first retained position")
            })?;
        let (base_txn, base_root) = if self.entries.is_empty() || expire != 0 {
            (first.txn_id, first.root)
        } else {
            (self.pages.base_txn, self.pages.base_root)
        };
        Ok(PagedMutationAppend {
            pages: MutationLogPages {
                index,
                page_bytes,
                retained: self.entries.len() - expire + append.len(),
                base_txn,
                base_root,
                first_txn: first.txn_id,
                first_sequence: first.sequence,
            },
            index_bytes_upper,
            expire,
            append,
        })
    }

    fn retire_pages(
        &self,
        store: &dyn ChunkStore,
        expire: usize,
    ) -> GraphStoreResult<(GraphProllyTree, usize)> {
        if expire == 0 {
            return Ok((self.pages.index.clone(), self.pages.page_bytes));
        }
        let Some(first_retained) = self.entries.get(expire) else {
            return Ok((build_prolly_tree_from_entries(store, Vec::new())?, 0));
        };
        let first_retained_bucket = page_position(first_retained);
        let mut previous = None;
        let mut page_bytes = self.pages.page_bytes;
        for entry in self.entries.iter().take(expire) {
            let bucket = page_position(entry);
            if Some(bucket) == previous || bucket == first_retained_bucket {
                continue;
            }
            previous = Some(bucket);
            let key = page_key(bucket);
            let page = graph_tree_entry(store, &self.pages.index, &key)?
                .ok_or_else(|| invalid("expired mutation page is missing from its index"))?;
            let bytes = load_page_bytes(store, page.object_hash, page_bytes)?;
            page_bytes -= bytes.len();
        }
        let index = if previous.is_some() {
            drop_tree_prefix(store, &self.pages.index, &page_key(first_retained_bucket))?
        } else {
            self.pages.index.clone()
        };
        Ok((index, page_bytes))
    }
}

fn encode_page(entries: &[MutationLogEntry]) -> GraphStoreResult<Vec<u8>> {
    let first = entries
        .first()
        .ok_or_else(|| invalid("cannot encode an empty mutation page"))?;
    let log = MutationLog {
        log_base_txn_id: first.txn_id,
        log_base_root: first.root,
        entries: entries.to_vec(),
    };
    let mut bytes = vec![19, 1];
    bytes.extend(log.encode_tail()?);
    if bytes.len() > MAX_PAGE_BYTES {
        return Err(invalid(
            "encoded mutation page exceeds the page byte budget",
        ));
    }
    Ok(bytes)
}

fn page_position(entry: &MutationLogEntry) -> (u64, u64) {
    (entry.txn_id, entry.sequence / ENTRIES_PER_PAGE)
}

fn page_key((txn, bucket): (u64, u64)) -> String {
    format!("mutation/{txn:016x}/{bucket:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk_store::MemChunkStore;
    use theorem_surface_contracts::sync::MutationKind;

    fn batch(transaction: u64, count: usize) -> Vec<MutationLogEntry> {
        let root = *Hash::of(&transaction.to_le_bytes()).as_bytes();
        (0..count)
            .map(|sequence| MutationLogEntry {
                txn_id: transaction,
                root,
                kind: MutationKind::NodeUpserted,
                id: format!("synthetic-{transaction}-{sequence}"),
                labels: vec!["Example".into()],
                changed_props: vec![],
                tenant: String::new(),
                committed_at_ms: 0,
                sequence: sequence as u64,
            })
            .collect()
    }

    #[test]
    fn v7_staged_mutation_page_expiry_keeps_partial_page_then_removes_expired_key(
    ) -> GraphStoreResult<()> {
        let store = MemChunkStore::new();
        let head = Hash::of(b"fixture");
        let log = MutationLog::empty_after(head, 0);
        let empty_index = build_prolly_tree_from_entries(&store, Vec::new())?;
        let mut log = PagedMutationLog {
            pages: MutationLogPages {
                index: empty_index,
                page_bytes: 0,
                retained: 0,
                base_txn: log.log_base_txn_id,
                base_root: log.log_base_root,
                first_txn: 0,
                first_sequence: 0,
            },
            index_bytes_upper: canonical_leaf_preimage(&[])?.len(),
            entries: Default::default(),
        };
        let initial =
            log.stage_append(&store, batch(1, MAX_MUTATION_LOG_ENTRIES), head, 1, true)?;
        assert!(log.entries.is_empty());
        log.install(initial);
        let (original, _) = collect_tree_entries_bounded(
            &store,
            &log.pages.index,
            MAX_INDEX_BYTES,
            validate_index,
        )?;
        assert!(original.len() > 200);

        let partial = log.stage_append(&store, batch(2, 1), head, 2, true)?;
        assert_eq!(partial.pages.first_sequence, 1);
        let partial_first =
            graph_tree_entry(&store, &partial.pages.index, &original[0].key)?.unwrap();
        assert_eq!(partial_first, original[0]);
        log.install(partial);

        let chunks_before = store.chunk_count()?;
        let expired = log.stage_append(&store, batch(3, 31), head, 3, true)?;
        assert!(store.chunk_count()? - chunks_before <= 10);
        assert_eq!(expired.pages.first_sequence, 32);
        let (current, _) = collect_tree_entries_bounded(
            &store,
            &expired.pages.index,
            MAX_INDEX_BYTES,
            validate_index,
        )?;
        assert_eq!(current[..original.len() - 1], original[1..]);
        assert!(graph_tree_entry(&store, &expired.pages.index, &original[0].key)?.is_none());
        log.install(expired);
        let descriptor = MutationLogPages::decode(&log.pages.encode())?;
        let recovered = PagedMutationLog::recover(descriptor, &store)?;
        assert_eq!(recovered.entries, log.entries);
        assert_eq!(recovered.entries.len(), MAX_MUTATION_LOG_ENTRIES);

        log.index_bytes_upper = MAX_INDEX_BYTES;
        let measured = log.stage_append(&store, batch(4, 1), head, 4, true)?;
        assert!(measured.index_bytes_upper < MAX_INDEX_BYTES);
        log.install(measured);

        let dropped = log.stage_append(&store, batch(5, 1), head, 5, false)?;
        assert!(dropped.pages.load(&store)?.0.entries.is_empty());
        log.install(dropped);
        assert!(log.entries.is_empty());
        assert_eq!(log.pages.index.entries_total, 0);
        Ok(())
    }
}
