use rustyred_thg_core::graph_history::GraphFeedPosition;
use rustyred_thg_core::hash::Hash;
use serde::{Deserialize, Serialize};

pub use rustyred_thg_core::graph_history::{
    GraphRecordChange, MAX_GRAPH_FEED_TRANSACTIONS as MAX_CHANGE_FEED_TRANSACTIONS,
};

use crate::{Database, DatabaseBasis, DatabaseValue, Error};

/// Save this position to replay changes after the same native `.RR` graph basis.
/// Serializing a cursor does not pin the history it names.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChangeCursor {
    basis: DatabaseBasis,
    payload_root: Option<Hash>,
}

impl ChangeCursor {
    pub fn basis(&self) -> &DatabaseBasis {
        &self.basis
    }

    /// The full retained record tree address for this position.
    pub fn payload_root(&self) -> Option<Hash> {
        self.payload_root
    }
}

/// A retained value and its matching exclusive resume position.
/// The `value` holds the ordinary writer read lease for as long as it lives.
#[derive(Clone, Debug)]
pub struct ChangeSnapshot {
    pub value: DatabaseValue,
    pub cursor: ChangeCursor,
    pub retention: ChangeRetention,
}

/// The current writer's graph-history policy at snapshot acquisition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChangeRetention {
    /// Subsequent writes by this writer retain prior graph history. Changing
    /// the policy or reopening with history pruning can expire saved cursors.
    RetainedHistory,
    /// Each graph mutation leaves only its own history entry. Even the next
    /// graph commit can make this cursor require a new snapshot.
    LatestCommitOnly,
}

/// One fully published graph mutation transaction from a native `.RR` file.
/// Database ID, accepted transaction, commit and payload root in `after`
/// identify replays.
/// `changes` lists net live record transitions in canonical graph key order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommittedChange {
    pub before: ChangeCursor,
    pub after: ChangeCursor,
    pub changes: Vec<GraphRecordChange>,
}

/// The durable result of attempting to continue from a saved position.
#[derive(Clone, Debug, PartialEq)]
pub enum ChangeFeedPage {
    Changes {
        transactions: Vec<CommittedChange>,
        /// The last fully delivered position, or the supplied cursor for an empty page.
        next: ChangeCursor,
        /// More retained transactions followed at the moment of this call.
        has_more: bool,
    },
    /// The source cannot prove continuity from the supplied cursor. Acquire a fresh snapshot.
    ResnapshotRequired,
}

impl Database {
    /// Capture a native `.RR` value and feed cursor at one accepted graph basis.
    /// This performs no graph scan or subscription registration write.
    pub fn capture_changefeed(&self) -> Result<ChangeSnapshot, Error> {
        let value = self.value()?;
        let cursor = ChangeCursor {
            basis: value.basis().clone(),
            payload_root: value.payload_root(),
        };
        let retention = if self.engine().keep_history() {
            ChangeRetention::RetainedHistory
        } else {
            ChangeRetention::LatestCommitOnly
        };
        Ok(ChangeSnapshot {
            value,
            cursor,
            retention,
        })
    }

    /// Read up to 32 whole transactions after `cursor` on the writable native
    /// `.RR` graph. Each call fetches at most 32 MiB of journal chunk data. A
    /// transaction with more than 256 changed records or one that cannot fit
    /// the byte budget returns `change_feed_transaction_too_large` when it is
    /// first on the page. A completed prefix can be saved before retrying.
    ///
    /// A page retains no background subscription or queued results. Replaying
    /// an earlier cursor can return the same transaction identities. Persist
    /// each accepted cursor with the consumer's applied data. Graph metadata
    /// revisions can fall between graph mutations without emitting a change.
    /// History pruning, a foreign database or a divergent history can require a
    /// new snapshot. Hold the snapshot value to protect its records from
    /// compaction while reading them, and drop it when those reads finish.
    pub fn change_page(
        &self,
        cursor: &ChangeCursor,
        limit: usize,
    ) -> Result<ChangeFeedPage, Error> {
        // Keeping the current value alive protects the journal while following
        // ancestry and reading historical payloads for this bounded call.
        let current = self.value()?;
        let head = current.basis();
        let after = cursor.basis();
        if after.database_id() != head.database_id()
            || after.record_codec_version() != head.record_codec_version()
        {
            return Ok(ChangeFeedPage::ResnapshotRequired);
        }
        let after = GraphFeedPosition {
            transaction: after.revision(),
            commit: after.commit(),
            logical_root: after.logical_root(),
            payload_root: cursor.payload_root(),
        };
        let Some(page) = self
            .engine()
            .read_retained_graph_changes(after, limit)
            .map_err(Error::from_storage)?
        else {
            return Ok(ChangeFeedPage::ResnapshotRequired);
        };
        let mut next = cursor.clone();
        let transactions = page
            .transactions
            .into_iter()
            .map(|transaction| {
                let after = ChangeCursor {
                    basis: head.at_feed_position(transaction.after),
                    payload_root: transaction.after.payload_root,
                };
                let before = std::mem::replace(&mut next, after.clone());
                CommittedChange {
                    before,
                    after,
                    changes: transaction.changes,
                }
            })
            .collect();
        Ok(ChangeFeedPage::Changes {
            transactions,
            next,
            has_more: page.has_more,
        })
    }
}
