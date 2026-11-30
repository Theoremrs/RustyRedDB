//! Embedded Rusty Red.
//!
//! [`Database`] is the supported entry point. It creates a native `.RR` file,
//! runs read-only Cypher, and commits typed graph mutations to the native
//! RedCore store. Lower-level modules stay available on
//! [`rustyred_thg_core`] and [`rustyred_thg_query`] for callers that already
//! know those types.
//!
//! Opening a database does not create a project, choose an embedding model,
//! or contact the network. Vector values are whatever the caller stores.

mod changefeed;
mod command;
mod database;
mod error;
mod options;
mod path_view;
mod property;
mod query;
mod value;

pub use changefeed::{
    ChangeCursor, ChangeFeedPage, ChangeRetention, ChangeSnapshot, CommittedChange,
    GraphRecordChange, MAX_CHANGE_FEED_TRANSACTIONS,
};
pub use command::{
    CommandCandidate, CommandDurability, CommandError, CommandOutcome, CommandReceipt,
    CommandRejectionReceipt, CommandResolution, CommandTransition, EmbeddedCommand, OperationId,
    PreparedCommand,
};
pub use database::{Database, Inspection, MigrationReport};
pub use error::{Error, ErrorBody, ErrorKind};
pub use options::OpenOptions;
pub use path_view::{PathViewCheckpoint, MAX_PATH_VIEW_ID_BYTES, MAX_PATH_VIEW_VERTICES};
pub use property::{PropertyRead, PROPERTY_JSON_CODEC_V1};
pub use query::QueryResult;
pub use value::{DatabaseBasis, DatabaseValue};

/// Existing engine modules and primitives, without a second dependency identity.
pub use rustyred_thg_core as engine;

pub use rustyred_thg_core::{
    CompactionReport, EdgeRecord, GraphMutation, GraphMutationBatch, GraphStats, GraphStoreError,
    GraphTransaction, NodeRecord, RedCoreDurability, RedCoreGraphStore, RedCoreOptions,
    VerifyReport,
};
pub use rustyred_thg_query::{execute_read, parse_cypher_pest, CypherError, CypherGraph};

#[cfg(feature = "fulltext")]
pub use rustyred_thg_core::fulltext_store::FullTextHit;
