use std::fmt;
use std::path::Path;
use std::sync::Arc;

use rustyred_thg_core::graph_history::{GraphFeedPosition, PinnedGraphHead};
use rustyred_thg_core::hash::Hash;
use rustyred_thg_core::journal::JournalReadLease;
use rustyred_thg_core::rr_file::{RustyRed, RR_MAX_DATABASE_ID_LEN};
use rustyred_thg_core::versioned_graph::GRAPH_PAYLOAD_FORMAT_VERSION;
use rustyred_thg_core::{EdgeRecord, NodeRecord};
use serde::{Deserialize, Deserializer, Serialize};
use theorem_surface_contracts::desktop::DatabaseId;

use crate::Error;

/// Identity of an accepted graph revision on a native database's main ref.
/// A basis can be saved or compared independently of its live read handle.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DatabaseBasis {
    #[serde(deserialize_with = "deserialize_database_id")]
    database_id: DatabaseId,
    revision: u64,
    commit: Option<Hash>,
    logical_root: Option<Hash>,
    record_codec_version: u8,
}

impl DatabaseBasis {
    /// Identity recorded in the native file header.
    pub fn database_id(&self) -> &str {
        self.database_id.as_str()
    }

    /// The accepted graph transaction number. Genesis is transaction zero.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The accepted logical commit identity, if a graph root was published.
    pub fn commit(&self) -> Option<Hash> {
        self.commit
    }

    /// The logical graph tree address, if a graph root was published.
    pub fn logical_root(&self) -> Option<Hash> {
        self.logical_root
    }

    /// The graph payload format used to decode point reads at this basis.
    pub fn record_codec_version(&self) -> u8 {
        self.record_codec_version
    }

    pub(crate) fn at_feed_position(&self, position: GraphFeedPosition) -> Self {
        Self {
            database_id: self.database_id.clone(),
            revision: position.transaction,
            commit: position.commit,
            logical_root: position.logical_root,
            record_codec_version: self.record_codec_version,
        }
    }
}

fn deserialize_database_id<'de, D: Deserializer<'de>>(decoder: D) -> Result<DatabaseId, D::Error> {
    let id = DatabaseId::deserialize(decoder)?;
    if (1..=RR_MAX_DATABASE_ID_LEN).contains(&id.as_str().len()) {
        Ok(id)
    } else {
        Err(serde::de::Error::custom(
            "database id length outside the native header bounds",
        ))
    }
}

/// An immutable read handle at one accepted graph revision.
///
/// Point reads load the required graph tree pages and at most one record.
/// Each lookup allows up to 4 MiB of chunk data and returns
/// `chunk_read_bound_refused` if that limit would be exceeded.
/// Clones share their source's retention. A writer-captured value protects
/// the journal from compaction and holds the writer claim after the original
/// database handle drops. A cold value retains the read-only file descriptor.
/// Keep a [`DatabaseBasis`] alone when only the revision identity is needed.
#[derive(Clone)]
pub struct DatabaseValue {
    inner: Arc<DatabaseValueInner>,
}

struct DatabaseValueInner {
    basis: DatabaseBasis,
    revision: Option<PinnedGraphHead>,
    _lease: Option<JournalReadLease>,
}

impl fmt::Debug for DatabaseValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DatabaseValue")
            .field("basis", self.basis())
            .finish_non_exhaustive()
    }
}

impl DatabaseValue {
    pub(crate) const POINT_READ_BYTE_LIMIT: usize = 4 * 1024 * 1024;
    const SNAPSHOT_METADATA_BYTE_LIMIT: usize = 4 * 1024 * 1024;

    /// Open an accepted graph basis without mounting a resident graph.
    ///
    /// Requires a Unix filesystem with advisory locks and atomic rename. A
    /// shared lock excludes writers during a strict journal scan. An active
    /// writer returns `rr_writer_held`. Opening reads the file and indexes up
    /// to 65,536 distinct chunks, including unreferenced chunks. A file over that
    /// limit returns `chunk_store_snapshot_index_limit`.
    ///
    /// The scan checks journal frames with up to 64 MiB of stored and decoded
    /// payload each, plus 51 bytes of framing on disk. Validation may hold
    /// multiple buffers and reads directly named roots during the scan.
    /// Consecutive commits naming the same catalog share a check under this
    /// lock. The last catalog and its named roots are checked before unlock.
    /// The selected catalog and RedCore state then have a 4 MiB limit each when
    /// resolving the basis. Later reads use the captured descriptor while
    /// writers may append, prune history and compact.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self, Error> {
        let (database_id, revision) = RustyRed::open_graph_snapshot(
            path,
            Self::SNAPSHOT_METADATA_BYTE_LIMIT,
            Self::POINT_READ_BYTE_LIMIT,
        )
        .map_err(Error::from_storage)?;
        Ok(Self::new(&database_id, revision, None))
    }

    pub(crate) fn new(
        database_id: &DatabaseId,
        revision: Option<PinnedGraphHead>,
        lease: Option<JournalReadLease>,
    ) -> Self {
        let roots = revision.as_ref();
        let basis = DatabaseBasis {
            database_id: database_id.clone(),
            revision: roots.map_or(0, PinnedGraphHead::transaction),
            commit: roots.map(PinnedGraphHead::logical_commit),
            logical_root: roots.map(PinnedGraphHead::logical_root),
            record_codec_version: GRAPH_PAYLOAD_FORMAT_VERSION,
        };
        Self {
            inner: Arc::new(DatabaseValueInner {
                basis,
                revision,
                _lease: lease,
            }),
        }
    }

    /// The database and revision identity of every read on this handle.
    pub fn basis(&self) -> &DatabaseBasis {
        &self.inner.basis
    }

    pub(crate) fn payload_root(&self) -> Option<Hash> {
        self.inner
            .revision
            .as_ref()
            .map(PinnedGraphHead::payload_root)
    }

    /// Read one node. An absent or deleted node returns `None`. The node's
    /// stored expiration is visible until a deletion is committed.
    pub fn get_node(&self, id: &str) -> Result<Option<NodeRecord>, Error> {
        self.get_node_with_byte_limit(id, Self::POINT_READ_BYTE_LIMIT)
    }

    pub(crate) fn get_node_with_byte_limit(
        &self,
        id: &str,
        byte_limit: usize,
    ) -> Result<Option<NodeRecord>, Error> {
        let Some(revision) = &self.inner.revision else {
            return Ok(None);
        };
        revision
            .get_node_with_byte_limit(id, byte_limit)
            .map(|node| node.filter(|node| !node.tombstone))
            .map_err(Error::from_storage)
    }

    /// Read one edge. An absent or deleted edge returns `None`.
    pub fn get_edge(&self, id: &str) -> Result<Option<EdgeRecord>, Error> {
        let Some(revision) = &self.inner.revision else {
            return Ok(None);
        };
        revision
            .get_edge(id)
            .map(|edge| edge.filter(|edge| !edge.tombstone))
            .map_err(Error::from_storage)
    }
}
