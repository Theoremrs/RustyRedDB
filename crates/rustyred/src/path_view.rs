use std::collections::{BTreeMap, BTreeSet};

use rustyred_thg_core::hash::Hash;
use rustyred_thg_core::incremental::path_view::{valid_vertex, ManagedPathIndex};
use rustyred_thg_core::incremental::{edge_fact, FactDelta, INCREMENTAL_INDEX_NODE_ID};
use rustyred_thg_core::rr_file::RR_MAX_DATABASE_ID_LEN;
use rustyred_thg_core::versioned_graph::GRAPH_PAYLOAD_FORMAT_VERSION;

use crate::{
    ChangeCursor, CommandError, CommandOutcome, CommandTransition, CommittedChange, Database,
    DatabaseValue, EdgeRecord, EmbeddedCommand, Error, ErrorKind, GraphRecordChange, OperationId,
};

pub use rustyred_thg_core::incremental::path_view::{
    MAX_PATH_VIEW_ID_BYTES, MAX_PATH_VIEW_VERTICES,
};

const CHECKPOINT_READ_BYTES: usize = 512 * 1024;
const MAX_CHANGE_RECORDS: usize = 256;
const MAX_EDGE_ID_BYTES: usize = 256;
const OPERATION_NAMESPACE: &str = "rustyred.incremental.path-view.v1";

/// Reachability pairs and their source position at the same accepted receiver basis.
/// Paths have positive length. A cycle can make a vertex reachable from itself.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PathViewCheckpoint {
    pub current_through: ChangeCursor,
    pub paths: BTreeSet<(String, String)>,
}

impl DatabaseValue {
    /// Read one feed-managed path checkpoint and its full source cursor.
    ///
    /// The point read admits up to 512 KiB of cumulative journal chunk data,
    /// including graph tree pages and the checkpoint node. An absent or legacy
    /// incremental index returns `None`. Malformed managed state refuses restore.
    pub fn path_view_checkpoint(&self) -> Result<Option<PathViewCheckpoint>, Error> {
        let Some(index) = checkpoint_owner(self)?
            .map(ManagedPathIndex::from_owner)
            .transpose()
            .map_err(Error::from_storage)?
            .flatten()
        else {
            return Ok(None);
        };
        let cursor = checkpoint_cursor(&index)?;
        validate_receiver(&cursor, self.basis().database_id())?;
        Ok(Some(PathViewCheckpoint {
            current_through: cursor,
            paths: index.paths(),
        }))
    }
}

impl Database {
    /// Initialize an empty path view on the exclusive native receiver writer.
    ///
    /// Supply the captured genesis cursor of a different native source database.
    /// This profile supports one managed path view on an unused incremental
    /// index. If source history becomes unavailable, rebuild from genesis on a
    /// fresh receiver with complete retained history. A nonempty snapshot is
    /// outside this profile. Managed state uses the incremental index's reserved
    /// graph node. Raw administrative mutations or older writers can invalidate
    /// it, and both must leave that node under this adapter's ownership.
    /// The `rustyred.incremental.path-view.v1` operation namespace is also reserved.
    pub fn initialize_path_view(
        &mut self,
        source_genesis: &ChangeCursor,
    ) -> Result<CommandOutcome, CommandError> {
        validate_cursor(source_genesis).map_err(CommandError::Rejected)?;
        if source_genesis.basis().revision() != 0 {
            return Err(CommandError::Rejected(view_error(
                "path_view_rebuild_required",
                "the bounded path view requires a source genesis cursor",
            )));
        }
        self.publish_path_view(None, source_genesis, &[])
    }

    /// Apply one complete delivered source transaction to the managed path view.
    ///
    /// The application supplies the same trusted or authenticated source feed
    /// on replay. Cursor hashes identify a transaction and provide no source
    /// authentication. Read each new page from the saved `current_through`
    /// cursor. The full recorded predecessor must match to advance. Replay the
    /// original transaction to recover its receipt. After an unknown publication,
    /// close the receiver writer handles, reopen, and submit the same delivery.
    /// Source metadata revisions can fall between delivered transactions, so
    /// transaction numbers can skip.
    ///
    /// The view follows all live directed edges, ignores other graph data, and
    /// counts parallel edges as separate base support. The current state and
    /// changed edge endpoints together may span up to eight vertices, each
    /// with a 1–24 byte lowercase ASCII identifier. The first byte must be a
    /// letter or digit. Later bytes may also be `-`, `_` or `:`. The input
    /// transaction may include up to 256 record changes. Edge identities
    /// may contain up to 256 UTF-8 bytes.
    pub fn apply_path_view_change(
        &mut self,
        change: &CommittedChange,
    ) -> Result<CommandOutcome, CommandError> {
        validate_cursor(&change.before).map_err(CommandError::Rejected)?;
        validate_cursor(&change.after).map_err(CommandError::Rejected)?;
        let before = change.before.basis();
        let after = change.after.basis();
        if before.database_id() != after.database_id() || before.revision() >= after.revision() {
            return Err(CommandError::Rejected(view_error(
                "path_view_rebuild_required",
                "source transaction crosses databases or does not advance its cursor",
            )));
        }
        let deltas = edge_deltas(&change.changes).map_err(CommandError::Rejected)?;
        self.publish_path_view(Some(&change.before), &change.after, &deltas)
    }

    fn publish_path_view(
        &mut self,
        before: Option<&ChangeCursor>,
        after: &ChangeCursor,
        deltas: &[FactDelta],
    ) -> Result<CommandOutcome, CommandError> {
        let after_encoded =
            serde_json::to_string(after).map_err(|error| CommandError::Rejected(codec(error)))?;
        let operation = OperationId::new(
            OPERATION_NAMESPACE,
            Hash::of(after_encoded.as_bytes()).to_string(),
        )
        .map_err(CommandError::Rejected)?;
        let args = serde_json::to_vec(&(before, after, deltas))
            .map_err(|error| CommandError::Rejected(codec(error)))?;
        self.receive_command(
            &operation,
            &PathViewCommand {
                before,
                after,
                after_encoded,
                deltas,
                digest: Hash::of(&args),
            },
        )
    }
}

struct PathViewCommand<'a> {
    before: Option<&'a ChangeCursor>,
    after: &'a ChangeCursor,
    after_encoded: String,
    deltas: &'a [FactDelta],
    digest: Hash,
}

impl EmbeddedCommand for PathViewCommand<'_> {
    const NAME: &'static str = OPERATION_NAMESPACE;
    const VERSION: u32 = 1;

    fn argument_digest(&self) -> Hash {
        self.digest
    }

    fn evaluate(&self, value: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        validate_receiver(self.after, value.basis().database_id())?;
        let owner = checkpoint_owner(value)?;
        let index = match self.before {
            None => {
                if owner.is_some() {
                    return Err(view_error(
                        "path_view_owner_in_use",
                        "the receiver's incremental index is already in use",
                    ));
                }
                ManagedPathIndex::empty(self.after_encoded.clone()).map_err(Error::from_storage)?
            }
            Some(before) => {
                let Some(index) = owner
                    .map(ManagedPathIndex::from_owner)
                    .transpose()
                    .map_err(Error::from_storage)?
                    .flatten()
                else {
                    return Err(view_error(
                        "path_view_rebuild_required",
                        "the receiver has no managed path checkpoint",
                    ));
                };
                if checkpoint_cursor(&index)? != *before {
                    return Err(view_error(
                        "path_view_rebuild_required",
                        "source predecessor differs from the checkpoint's current cursor",
                    ));
                }
                index
                    .advance(self.after_encoded.clone(), self.deltas)
                    .map_err(Error::from_storage)?
            }
        };
        Ok(CommandTransition {
            upserts: vec![index.into_owner().map_err(Error::from_storage)?],
            result: self.after_encoded.as_bytes().to_vec(),
        })
    }
}

fn checkpoint_owner(value: &DatabaseValue) -> Result<Option<crate::NodeRecord>, Error> {
    value.get_node_with_byte_limit(INCREMENTAL_INDEX_NODE_ID, CHECKPOINT_READ_BYTES)
}

fn checkpoint_cursor(index: &ManagedPathIndex) -> Result<ChangeCursor, Error> {
    let cursor = serde_json::from_str(index.source_cursor()).map_err(codec)?;
    validate_cursor(&cursor)?;
    Ok(cursor)
}

fn validate_cursor(cursor: &ChangeCursor) -> Result<(), Error> {
    let basis = cursor.basis();
    let rooted = basis.revision() != 0;
    if !(1..=RR_MAX_DATABASE_ID_LEN).contains(&basis.database_id().len())
        || basis.record_codec_version() != GRAPH_PAYLOAD_FORMAT_VERSION
        || basis.commit().is_some() != rooted
        || basis.logical_root().is_some() != rooted
        || cursor.payload_root().is_some() != rooted
    {
        return Err(view_error(
            "path_view_source_invalid",
            "source cursor has an unsupported codec or incomplete graph basis",
        ));
    }
    Ok(())
}

fn validate_receiver(cursor: &ChangeCursor, receiver_id: &str) -> Result<(), Error> {
    if cursor.basis().database_id() == receiver_id {
        return Err(view_error(
            "path_view_source_invalid",
            "a path view requires a source distinct from the receiver",
        ));
    }
    Ok(())
}

fn edge_deltas(changes: &[GraphRecordChange]) -> Result<Vec<FactDelta>, Error> {
    if changes.len() > MAX_CHANGE_RECORDS {
        return Err(view_error(
            "path_view_transaction_limit",
            "path view admits up to 256 record changes per transaction",
        ));
    }
    let mut weights = BTreeMap::<String, i64>::new();
    for change in changes {
        let GraphRecordChange::Edge { id, before, after } = change else {
            continue;
        };
        let before = before
            .as_ref()
            .map(|record| edge_identity(id, record))
            .transpose()?;
        let after = after
            .as_ref()
            .map(|record| edge_identity(id, record))
            .transpose()?;
        if before == after {
            continue;
        }
        if let Some(before) = before {
            *weights.entry(before).or_default() -= 1;
        }
        if let Some(after) = after {
            *weights.entry(after).or_default() += 1;
        }
    }
    Ok(weights
        .into_iter()
        .filter(|(_, change)| *change != 0)
        .map(|(fact_id, change)| FactDelta { fact_id, change })
        .collect())
}

fn edge_identity(id: &str, record: &EdgeRecord) -> Result<String, Error> {
    if !(1..=MAX_EDGE_ID_BYTES).contains(&id.len())
        || record.tombstone
        || record.id != id
        || !valid_vertex(&record.from_id)
        || !valid_vertex(&record.to_id)
    {
        return Err(view_error(
            "path_view_source_invalid",
            "source edge identity or endpoint is outside the path view profile",
        ));
    }
    Ok(edge_fact(&record.from_id, &record.to_id))
}

fn codec(error: serde_json::Error) -> Error {
    view_error("path_view_invalid_checkpoint", error.to_string())
}

fn view_error(code: &'static str, message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Storage, code, message)
}
