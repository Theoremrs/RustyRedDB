//! Bounded, forward reads from RedCore's accepted graph history.

use super::{
    decode_legacy_roots, invalid, point_edge, point_node, transaction_key, GraphHistoryCoverage,
    GraphHistoryEntry, GraphHistoryRoot, GraphRevisionRoots, StoredHistoryRoot,
};
use crate::chunk_store::ChunkStore;
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::graph::record::{EdgeRecord, NodeRecord};
use crate::hash::Hash;
use crate::versioned_graph::{
    graph_payload_at_with_reader, graph_tree_entry_with_reader, graph_tree_range_with_reader,
    CompiledGraphPack, GraphObjectKind, GraphPayloadRecord, GraphProllyTree, GraphTreeEntry,
    ProllyReader,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Maximum number of whole transactions delivered per page.
pub const MAX_GRAPH_FEED_TRANSACTIONS: usize = 32;
const MAX_PAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_TRANSACTION_RECORDS: usize = 256;

type FeedReader<'a> = ProllyReader<'a, dyn ChunkStore + 'a>;

/// An accepted graph position within one native database lineage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphFeedPosition {
    pub transaction: u64,
    pub commit: Option<Hash>,
    pub logical_root: Option<Hash>,
    pub payload_root: Option<Hash>,
}

impl GraphFeedPosition {
    pub(crate) const GENESIS: Self = Self {
        transaction: 0,
        commit: None,
        logical_root: None,
        payload_root: None,
    };
}

/// The before and after live records for one changed key. A logical deletion
/// has no live after record. TTL remains stored data until durable deletion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphRecordChange {
    Node {
        id: String,
        before: Option<NodeRecord>,
        after: Option<NodeRecord>,
    },
    Edge {
        id: String,
        before: Option<EdgeRecord>,
        after: Option<EdgeRecord>,
    },
}

/// One complete transaction and its ordered record deltas.
#[derive(Debug)]
pub struct RetainedGraphTransaction {
    pub after: GraphFeedPosition,
    pub changes: Vec<GraphRecordChange>,
}

/// A bounded page taken from one accepted history head.
#[derive(Debug)]
pub struct RetainedGraphPage {
    pub transactions: Vec<RetainedGraphTransaction>,
    pub has_more: bool,
}

pub(crate) fn read_page(
    store: &dyn ChunkStore,
    history: Option<Hash>,
    head: GraphFeedPosition,
    after: GraphFeedPosition,
    limit: usize,
) -> GraphStoreResult<Option<RetainedGraphPage>> {
    if !(1..=MAX_GRAPH_FEED_TRANSACTIONS).contains(&limit) {
        return Err(GraphStoreError::new(
            "change_feed_page_limit",
            "page limit must be 1..=32 transactions",
        ));
    }
    if after.transaction > head.transaction {
        return Ok(None);
    }
    let mut page = RetainedGraphPage {
        transactions: Vec::new(),
        has_more: false,
    };
    if after == head {
        return Ok(Some(page));
    }
    let Some(history) = history else {
        // Only metadata can advance a RedCore transaction without a new
        // logical graph commit. An old header with unknown ancestry is a gap.
        return Ok((after.commit == head.commit
            && after.logical_root == head.logical_root
            && after.payload_root == head.payload_root)
            .then_some(page));
    };
    let mut reader = ProllyReader::bounded(store, MAX_PAGE_BYTES);
    let root = GraphHistoryRoot::from_bytes(history, &fetch(&mut reader, history)?)?;
    if Some(root.head_commit) != head.commit || root.head_transaction > head.transaction {
        return Err(invalid("graph history head disagrees with accepted graph"));
    }
    let Some(mut prior) = locate_cursor(&mut reader, &root, after)? else {
        return Ok(None);
    };
    let mut previous_commit = after.commit;
    while previous_commit != Some(root.head_commit) && page.transactions.len() < limit {
        let previous_transaction = prior.as_ref().map_or(0, |roots| roots.transaction);
        let result = next_transaction(&mut reader, &root, previous_transaction);
        let entry = match result {
            Ok(entry) => entry,
            Err(error) => return finish_budgeted_page(page, error),
        };
        if entry.roots.transaction <= after.transaction {
            return Ok(None);
        }
        if entry.commit.parent_commits.first().copied() != previous_commit {
            return Err(invalid("retained graph feed crossed a broken parent link"));
        }
        let changes = match graph_record_changes(&mut reader, prior.as_ref(), &entry) {
            Ok(changes) => changes,
            Err(error) => return finish_budgeted_page(page, error),
        };
        previous_commit = Some(entry.roots.logical_commit);
        page.transactions.push(RetainedGraphTransaction {
            after: position(&entry.roots),
            changes,
        });
        prior = Some(entry.roots);
    }
    let terminal = previous_commit == Some(root.head_commit);
    if terminal
        && prior.as_ref().is_none_or(|roots| {
            roots.transaction != root.head_transaction
                || Some(roots.logical_tree.root) != head.logical_root
                || Some(roots.payload_tree.root) != head.payload_root
        })
    {
        return Err(invalid(
            "last retained transaction disagrees with the accepted graph",
        ));
    }
    page.has_more = !terminal;
    Ok(Some(page))
}

pub(crate) fn retained_graph_unavailable() -> GraphStoreError {
    GraphStoreError::new(
        "retained_graph_unavailable",
        "the requested graph position is outside the available retained history",
    )
}

/// Exact point selection shares the feed's authenticated index/entry reader,
/// with strict position equality and a check against both history indexes.
pub(crate) fn read_retained_node(
    reader: &mut FeedReader<'_>,
    history: Option<Hash>,
    mounted_transaction: u64,
    descriptors: Option<(&CompiledGraphPack, &GraphProllyTree)>,
    expected: Option<GraphFeedPosition>,
    id: &str,
) -> GraphStoreResult<(GraphFeedPosition, Option<NodeRecord>)> {
    let Some(history) = history else {
        if descriptors.is_none() && expected.is_none_or(|basis| basis == GraphFeedPosition::GENESIS)
        {
            return Ok((GraphFeedPosition::GENESIS, None));
        }
        return Err(retained_graph_unavailable());
    };
    let root = StoredHistoryRoot::from_bytes(history, &fetch(reader, history)?)?.graph;
    let (pack, payload_tree) =
        descriptors.ok_or_else(|| invalid("graph history has no accepted graph descriptors"))?;
    if root.head_commit != pack.commit.commit_hash || root.head_transaction > mounted_transaction {
        return Err(invalid("graph history head disagrees with accepted graph"));
    }
    let indexed_head = GraphFeedPosition {
        transaction: root.head_transaction,
        commit: Some(root.head_commit),
        logical_root: Some(pack.tree.root),
        payload_root: Some(payload_tree.root),
    };
    let selected = expected.unwrap_or(indexed_head);
    let (Some(commit), Some(_), Some(_)) = (
        selected.commit,
        selected.logical_root,
        selected.payload_root,
    ) else {
        return Err(retained_graph_unavailable());
    };
    let first = match &root.coverage {
        GraphHistoryCoverage::Since {
            first_transaction, ..
        } => *first_transaction,
        _ => 1,
    };
    if selected.transaction == 0
        || selected.transaction < first
        || selected.transaction > root.head_transaction
    {
        return Err(retained_graph_unavailable());
    }
    let Some((address, entry)) = lookup_commit_entry(reader, &root, commit)? else {
        if selected == indexed_head {
            return Err(invalid("indexed head is missing from the commit index"));
        }
        return Err(retained_graph_unavailable());
    };
    if position(&entry.roots) != selected {
        if selected == indexed_head {
            return Err(invalid(
                "indexed head position disagrees with accepted graph",
            ));
        }
        return Err(retained_graph_unavailable());
    }
    if selected == indexed_head
        && !entry.roots.matches_graph_descriptors(
            pack.manifest.graph_version,
            &pack.tree,
            payload_tree,
        )
    {
        return Err(invalid(
            "retained head descriptors differ from the accepted graph",
        ));
    }
    let transaction = graph_tree_entry_with_reader(
        reader,
        &root.by_transaction,
        &transaction_key(selected.transaction),
    )?
    .ok_or_else(|| invalid("retained commit is missing from the transaction index"))?;
    validate_index_entry(&transaction)?;
    if transaction.object_hash != address {
        return Err(invalid("retained commit and transaction indexes disagree"));
    }
    let node = point_node(graph_payload_at_with_reader(
        reader,
        &entry.roots.logical_tree,
        &entry.roots.payload_tree,
        entry.roots.graph_version,
        &format!("node/{id}"),
        true,
    )?)?;
    Ok((selected, node.filter(|record| !record.tombstone)))
}

fn locate_cursor(
    reader: &mut FeedReader<'_>,
    root: &GraphHistoryRoot,
    after: GraphFeedPosition,
) -> GraphStoreResult<Option<Option<GraphRevisionRoots>>> {
    let Some(commit) = after.commit else {
        return Ok((after == GraphFeedPosition::GENESIS
            && matches!(root.coverage, GraphHistoryCoverage::Complete)
            && root.legacy_boundary.is_none())
        .then_some(None));
    };
    let roots = match lookup_commit_entry(reader, root, commit)? {
        Some((_, entry)) => (entry.roots.transaction <= after.transaction).then_some(entry.roots),
        // Metadata-only transactions can preserve a logical commit before the
        // first history entry. This legacy descriptor identifies the same
        // graph, and the first retained successor checks the cursor's cut.
        None => root
            .legacy_boundary
            .map(|address| decode_legacy_roots(address, &fetch(reader, address)?))
            .transpose()?,
    };
    Ok(roots
        .filter(|roots| {
            roots.logical_commit == commit
                && Some(roots.logical_tree.root) == after.logical_root
                && Some(roots.payload_tree.root) == after.payload_root
        })
        .map(Some))
}

fn lookup_commit_entry(
    reader: &mut FeedReader<'_>,
    root: &GraphHistoryRoot,
    commit: Hash,
) -> GraphStoreResult<Option<(Hash, GraphHistoryEntry)>> {
    let Some(index) = graph_tree_entry_with_reader(reader, &root.by_commit, &commit.to_string())?
    else {
        return Ok(None);
    };
    let entry = read_entry(reader, &index)?;
    if entry.roots.logical_commit != commit || entry.roots.transaction > root.head_transaction {
        return Err(invalid("feed commit index points at a different header"));
    }
    Ok(Some((index.object_hash, entry)))
}

fn next_transaction(
    reader: &mut FeedReader<'_>,
    root: &GraphHistoryRoot,
    after: u64,
) -> GraphStoreResult<GraphHistoryEntry> {
    let start = transaction_key(
        after
            .checked_add(1)
            .ok_or_else(|| invalid("graph feed transaction counter overflow"))?,
    );
    let before = root.head_transaction.checked_add(1).map(transaction_key);
    let index = graph_tree_range_with_reader(
        reader,
        &root.by_transaction,
        Some(&start),
        before.as_deref(),
        1,
        false,
    )?
    .pop()
    .ok_or_else(|| invalid("retained transaction index ends before its declared head"))?;
    let entry = read_entry(reader, &index)?;
    if index.key != transaction_key(entry.roots.transaction)
        || entry.roots.transaction <= after
        || entry.roots.transaction > root.head_transaction
    {
        return Err(invalid("retained feed transaction index/header mismatch"));
    }
    Ok(entry)
}

fn read_entry(
    reader: &mut FeedReader<'_>,
    index: &GraphTreeEntry,
) -> GraphStoreResult<GraphHistoryEntry> {
    validate_index_entry(index)?;
    GraphHistoryEntry::from_bytes(index.object_hash, &fetch(reader, index.object_hash)?)
}

fn validate_index_entry(index: &GraphTreeEntry) -> GraphStoreResult<()> {
    if index.tombstone || index.kind != GraphObjectKind::Node {
        return Err(invalid("invalid retained feed index tag"));
    }
    Ok(())
}

fn fetch(reader: &mut FeedReader<'_>, address: Hash) -> GraphStoreResult<Arc<[u8]>> {
    reader
        .fetch_chunk(address)?
        .ok_or_else(|| invalid(format!("retained feed chunk {address} is missing")))
}

fn position(roots: &GraphRevisionRoots) -> GraphFeedPosition {
    GraphFeedPosition {
        transaction: roots.transaction,
        commit: Some(roots.logical_commit),
        logical_root: Some(roots.logical_tree.root),
        payload_root: Some(roots.payload_tree.root),
    }
}

fn graph_record_changes(
    reader: &mut FeedReader<'_>,
    prior: Option<&GraphRevisionRoots>,
    entry: &GraphHistoryEntry,
) -> GraphStoreResult<Vec<GraphRecordChange>> {
    if entry.changed_object_keys.len() > MAX_TRANSACTION_RECORDS {
        return Err(GraphStoreError::new(
            "change_feed_transaction_too_large",
            "one transaction changes more than 256 graph records",
        ));
    }
    entry
        .changed_object_keys
        .iter()
        .map(|key| {
            let before = prior
                .map(|roots| read_graph_record(reader, roots, key))
                .transpose()?
                .flatten();
            let after = read_graph_record(reader, &entry.roots, key)?;
            if before.is_none() && after.is_none() {
                return Err(invalid("retained feed key has no before or after payload"));
            }
            if let Some(id) = key.strip_prefix("node/") {
                Ok(GraphRecordChange::Node {
                    id: id.to_owned(),
                    before: point_node(before)?.filter(|record| !record.tombstone),
                    after: point_node(after)?.filter(|record| !record.tombstone),
                })
            } else if let Some(id) = key.strip_prefix("edge/") {
                Ok(GraphRecordChange::Edge {
                    id: id.to_owned(),
                    before: point_edge(before)?.filter(|record| !record.tombstone),
                    after: point_edge(after)?.filter(|record| !record.tombstone),
                })
            } else {
                Err(invalid("retained feed key is outside the graph namespaces"))
            }
        })
        .collect()
}

fn read_graph_record(
    reader: &mut FeedReader<'_>,
    roots: &GraphRevisionRoots,
    key: &str,
) -> GraphStoreResult<Option<GraphPayloadRecord>> {
    graph_payload_at_with_reader(
        reader,
        &roots.logical_tree,
        &roots.payload_tree,
        roots.graph_version,
        key,
        false,
    )
}

fn finish_budgeted_page(
    mut page: RetainedGraphPage,
    error: GraphStoreError,
) -> GraphStoreResult<Option<RetainedGraphPage>> {
    if !matches!(
        error.code.as_str(),
        "chunk_read_bound_refused" | "change_feed_transaction_too_large"
    ) {
        return Err(error);
    }
    if page.transactions.is_empty() {
        return Err(GraphStoreError::new(
            "change_feed_transaction_too_large",
            error.message,
        ));
    }
    page.has_more = true;
    Ok(Some(page))
}
