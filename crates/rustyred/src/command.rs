//! Reliable, single-writer commands on the native graph catalog.

use std::{error, fmt, io};

use rustyred_thg_core::{
    graph_store::{StoredOperation, StoredOperationRejection, StoredOperationResolution},
    hash::Hash,
};
use serde::Serialize;

use crate::{
    Database, DatabaseBasis, DatabaseValue, Error, ErrorKind, GraphMutation, GraphMutationBatch,
    NodeRecord,
};

const MAX_NAME_BYTES: usize = 256;

/// Producer-local identity within one native database. Both components use
/// their exact UTF-8 bytes. The caller reuses this identity across attempts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct OperationId {
    namespace: String,
    key: String,
}

impl OperationId {
    /// Each component must contain 1–256 UTF-8 bytes.
    pub fn new(namespace: impl Into<String>, key: impl Into<String>) -> Result<Self, Error> {
        let id = Self {
            namespace: namespace.into(),
            key: key.into(),
        };
        validate_name(id.namespace())?;
        validate_name(id.key())?;
        Ok(id)
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    fn scoped_key(&self, database_id: &str) -> Hash {
        framed_hash(
            b"rustyred.operation-key.v1",
            &[
                database_id.as_bytes(),
                self.namespace.as_bytes(),
                self.key.as_bytes(),
            ],
        )
    }
}

fn validate_name(name: &str) -> Result<(), Error> {
    if (1..=MAX_NAME_BYTES).contains(&name.len()) {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::Storage,
            "command_invalid_identifier",
            "command identifiers must contain 1 to 256 UTF-8 bytes",
        ))
    }
}

// Domain-separated preimage: fixed domain, NUL, then u64 BE length and
// exact bytes per field. Every variable input has a bounded representation.
fn framed_hash(domain: &[u8], fields: &[&[u8]]) -> Hash {
    let mut bytes = domain.to_vec();
    bytes.push(0);
    for field in fields {
        bytes.extend_from_slice(&(field.len() as u64).to_be_bytes());
        bytes.extend_from_slice(field);
    }
    Hash::of(&bytes)
}

/// Trusted, deterministic native reducer. Supply time, random seeds and policy
/// versions as explicit command arguments. Change VERSION when semantics change.
/// Evaluation may read the supplied immutable value and produce data only.
/// The host owns the Rust code, its cost, and the correctness of its argument codec.
pub trait EmbeddedCommand {
    /// Stable UTF-8 command name, 1–256 bytes.
    const NAME: &'static str;
    /// Semantic version of the evaluator and its argument encoding.
    const VERSION: u32;
    /// Hash of the canonical encoding of all semantically relevant arguments.
    fn argument_digest(&self) -> Hash;
    /// Evaluate the candidate state without network, clock or other effects.
    fn evaluate(&self, value: &DatabaseValue, id: &OperationId)
        -> Result<CommandTransition, Error>;

    /// Identify a deterministic domain-policy refusal returned by `evaluate`
    /// that should bind this request permanently. Only storage-kind domain
    /// errors are eligible. Syntax, resource, freshness, and uncertain errors
    /// remain retryable according to their own contracts.
    fn is_terminal_rejection(&self, _error: &Error) -> bool {
        false
    }
}

/// One embedded graph transaction. Store external work as an intent record in
/// the upserts. One command admits 1–128 nodes, up to one MiB of node data
/// measured by its compact JSON encoding, and one MiB of opaque result bytes.
#[derive(Debug)]
pub struct CommandTransition {
    pub upserts: Vec<NodeRecord>,
    pub result: Vec<u8>,
}

// Count encoded bytes without holding a second copy of the mutation batch.
struct RemainingBytes(usize);

impl io::Write for RemainingBytes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or_else(|| io::Error::from(io::ErrorKind::FileTooLarge))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl CommandTransition {
    fn into_batch(self) -> Result<(GraphMutationBatch, Vec<u8>), Error> {
        if !(1..=128).contains(&self.upserts.len()) {
            return Err(Error::new(
                ErrorKind::Storage,
                "command_batch_size",
                "embedded commands require 1 to 128 node upserts",
            ));
        }
        serde_json::to_writer(RemainingBytes(1024 * 1024), &self.upserts).map_err(|err| {
            Error::new(
                ErrorKind::Storage,
                "command_batch_size",
                format!("could not encode the node upserts within one MiB: {err}"),
            )
        })?;
        let batch =
            GraphMutationBatch::new(self.upserts.into_iter().map(GraphMutation::NodeUpsert));
        Ok((batch, self.result))
    }
}

/// The storage barrier required and satisfied by an accepted command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum CommandDurability {
    /// Synced native graph catalog in the exclusively mounted file.
    LocalDurable,
}

/// Stable evidence for one acceptance. The database identity and producer's
/// operation key, together, name the operation even after the head advances.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct CommandReceipt {
    pub database_id: String,
    pub operation: OperationId,
    pub request_digest: Hash,
    pub revision: u64,
    pub commit: Hash,
    pub result: Vec<u8>,
    pub durability: CommandDurability,
}

impl CommandReceipt {
    fn from_stored(database_id: &str, id: &OperationId, stored: StoredOperation) -> Self {
        Self {
            database_id: database_id.to_owned(),
            operation: id.clone(),
            request_digest: stored.request_digest,
            revision: stored.txn_id,
            commit: stored.commit_id,
            result: stored.result,
            durability: CommandDurability::LocalDurable,
        }
    }
}

/// Durable evidence that an exact request was refused by a terminal policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct CommandRejectionReceipt {
    pub database_id: String,
    pub operation: OperationId,
    pub request_digest: Hash,
    pub code: String,
    pub message: String,
}

impl CommandRejectionReceipt {
    fn into_error(self) -> Error {
        Error::new(ErrorKind::Storage, self.code, self.message)
    }
}

/// The outcome bound to an operation identity by the native writer.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CommandResolution {
    Accepted(CommandReceipt),
    Rejected(CommandRejectionReceipt),
}

impl CommandResolution {
    fn from_stored(
        db: &str,
        id: &OperationId,
        stored: StoredOperationResolution,
    ) -> Result<Self, Error> {
        match stored {
            StoredOperationResolution::Accepted(receipt) => Ok(Self::Accepted(
                CommandReceipt::from_stored(db, id, receipt.operation),
            )),
            StoredOperationResolution::Rejected(rejection) => {
                Ok(Self::Rejected(CommandRejectionReceipt {
                    database_id: db.to_owned(),
                    operation: id.clone(),
                    request_digest: rejection.request_digest,
                    code: rejection.code,
                    message: rejection.message,
                }))
            }
            _ => Err(Error::new(
                ErrorKind::Storage,
                "redcore_operation_integrity",
                "unrecognized operation resolution",
            )),
        }
    }
}

/// Both outcomes are accepted. A maintenance fault belongs to this invocation.
/// Resolve the durable receipt by identity and reconcile maintenance separately.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CommandOutcome {
    Committed(CommandReceipt),
    CommittedWithMaintenanceFailure {
        receipt: CommandReceipt,
        cause: Error,
    },
}

impl CommandOutcome {
    pub fn receipt(&self) -> &CommandReceipt {
        match self {
            Self::Committed(receipt) | Self::CommittedWithMaintenanceFailure { receipt, .. } => {
                receipt
            }
        }
    }
}

/// A definite refusal or an unresolved prior/attempted publication.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CommandError {
    /// The command produced no domain write. A recorded terminal rejection
    /// returns its original reason.
    Rejected(Error),
    /// Expected basis differs or this key already belongs to another request.
    Conflict(Error),
    /// The authoritative lookup or publication could not establish the outcome.
    /// Close all writer handles and resolve the original key on reopen.
    OutcomeUnknown(Error),
}

impl CommandError {
    fn detail(&self) -> &Error {
        match self {
            Self::Rejected(e) | Self::Conflict(e) | Self::OutcomeUnknown(e) => e,
        }
    }

    fn publication(error: rustyred_thg_core::GraphStoreError) -> Self {
        let error = Error::from_storage(error);
        if error.kind == ErrorKind::CommitOutcomeUnknown
            || matches!(
                error.code.as_str(),
                "redcore_operation_integrity"
                    | "chunk_store_journal_replaced"
                    | "chunk_store_journal_lock_poisoned"
            )
        {
            Self::OutcomeUnknown(error)
        } else if matches!(
            error.code.as_str(),
            "redcore_operation_conflict"
                | "chunk_store_catalog_precondition_failed"
                | "stale_write_base"
        ) {
            Self::Conflict(error)
        } else {
            Self::Rejected(error)
        }
    }
}
impl fmt::Display for CommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let disposition = match self {
            Self::Rejected(_) => "rejected",
            Self::Conflict(_) => "conflict",
            Self::OutcomeUnknown(_) => "outcome unknown",
        };
        write!(f, "{disposition}: {}", self.detail())
    }
}
impl error::Error for CommandError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        Some(self.detail())
    }
}

fn request_digest(
    key: Hash,
    basis: &DatabaseBasis,
    name: &str,
    version: u32,
    arguments: Hash,
) -> Hash {
    let commit = basis.commit();
    let tree = basis.logical_root();
    framed_hash(
        b"rustyred.command-request.v1",
        &[
            key.as_bytes(),
            basis.database_id().as_bytes(),
            &basis.revision().to_be_bytes(),
            commit
                .as_ref()
                .map_or(&[][..], |id| id.as_bytes().as_slice()),
            tree.as_ref().map_or(&[][..], |id| id.as_bytes().as_slice()),
            &[basis.record_codec_version()],
            name.as_bytes(),
            &version.to_be_bytes(),
            arguments.as_bytes(),
        ],
    )
}

fn replay_operation(
    db: &str,
    id: &OperationId,
    digest: Hash,
    stored: StoredOperationResolution,
) -> Result<CommandOutcome, CommandError> {
    if stored.request_digest() != digest {
        return Err(CommandError::Conflict(Error::new(
            ErrorKind::Storage,
            "redcore_operation_conflict",
            "operation is already bound to a different request",
        )));
    }
    match CommandResolution::from_stored(db, id, stored).map_err(CommandError::OutcomeUnknown)? {
        CommandResolution::Accepted(receipt) => Ok(CommandOutcome::Committed(receipt)),
        CommandResolution::Rejected(rejection) => {
            Err(CommandError::Rejected(rejection.into_error()))
        }
    }
}

impl Database {
    /// Read acceptance evidence through the exclusive writer. A terminal
    /// rejection is returned as its original error. Use `resolve_operation`
    /// to distinguish a recorded rejection from a read failure.
    pub fn lookup_operation(&self, id: &OperationId) -> Result<Option<CommandReceipt>, Error> {
        match self.resolve_operation(id)? {
            Some(CommandResolution::Accepted(receipt)) => Ok(Some(receipt)),
            Some(CommandResolution::Rejected(rejection)) => Err(rejection.into_error()),
            None => Ok(None),
        }
    }

    /// Resolve the operation through the exclusive native writer. A healthy
    /// authoritative miss permits a fresh attempt. An uncertain journal or
    /// unreadable receipt returns an error.
    pub fn resolve_operation(&self, id: &OperationId) -> Result<Option<CommandResolution>, Error> {
        let db = self.reliable_writer_id()?;
        self.engine()
            .lookup_committed_operation_resolution(id.scoped_key(db))
            .map_err(Error::from_storage)?
            .map(|stored| CommandResolution::from_stored(db, id, stored))
            .transpose()
    }

    /// Apply one reliable local command or return its original recorded outcome.
    /// The expected basis is part of the request, including on retries.
    /// Accepted and terminally rejected keys have no time expiry.
    pub fn commit_command<C: EmbeddedCommand>(
        &mut self,
        id: &OperationId,
        expected: &DatabaseBasis,
        command: &C,
    ) -> Result<CommandOutcome, CommandError> {
        let db = self.reliable_writer_id().map_err(CommandError::Rejected)?;
        validate_name(C::NAME).map_err(CommandError::Rejected)?;
        let key = id.scoped_key(db);
        let digest = request_digest(
            key,
            expected,
            C::NAME,
            C::VERSION,
            command.argument_digest(),
        );
        if let Some(stored) = self
            .engine()
            .lookup_committed_operation_resolution(key)
            .map_err(|e| CommandError::OutcomeUnknown(Error::from_storage(e)))?
        {
            return replay_operation(db, id, digest, stored);
        }

        let value = self.value().map_err(CommandError::Rejected)?;
        if value.basis() != expected {
            return Err(CommandError::Conflict(Error::new(
                ErrorKind::Storage,
                "command_basis_conflict",
                "the expected database basis differs from the current writer",
            )));
        }
        let observed = self.engine().sync_cursor();
        let evaluated = command.evaluate(&value, id);
        drop(value);
        let transition = match evaluated {
            Ok(transition) => transition,
            Err(error) if error.kind == ErrorKind::CommitOutcomeUnknown => {
                return Err(CommandError::OutcomeUnknown(error));
            }
            Err(error)
                if error.kind == ErrorKind::Storage && command.is_terminal_rejection(&error) =>
            {
                let stored = self
                    .engine_mut()
                    .map_err(CommandError::Rejected)?
                    .record_operation_rejection(
                        key,
                        observed,
                        StoredOperationRejection {
                            request_digest: digest,
                            code: error.code,
                            message: error.message,
                        },
                    )
                    .map_err(CommandError::publication)?;
                return replay_operation(expected.database_id(), id, digest, stored);
            }
            Err(error) => return Err(CommandError::Rejected(error)),
        };
        let (mutations, result) = transition.into_batch().map_err(CommandError::Rejected)?;
        let mut stored = self
            .engine_mut()
            .map_err(CommandError::Rejected)?
            .commit_operation(key, digest, result, mutations)
            .map_err(CommandError::publication)?;
        let maintenance = stored.maintenance_failure.take();
        let receipt = CommandReceipt::from_stored(expected.database_id(), id, stored);
        Ok(match maintenance {
            Some(error) => CommandOutcome::CommittedWithMaintenanceFailure {
                receipt,
                cause: Error::from_storage(error),
            },
            None => CommandOutcome::Committed(receipt),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_one_operation_and_request_preimages_are_stable() {
        // Generated independently with Python hashlib and big-endian lengths.
        let id = OperationId::new("warehouse", "part/1").unwrap();
        let key = id.scoped_key("db-a");
        assert_eq!(
            key.to_string(),
            "sha256:68724fef3ac518fb3c8910d2a615f584d40dbe8509beb49b81ee84f66b22037c"
        );
        let basis = serde_json::from_value(serde_json::json!({
            "database_id":"db-a", "revision":0, "commit":null,
            "logical_root":null, "record_codec_version":1
        }))
        .unwrap();
        let digest = request_digest(key, &basis, "test.set", 1, Hash::of(&4u64.to_be_bytes()));
        assert_eq!(
            digest.to_string(),
            "sha256:adc23e168366802232953c975cfd910a5a53f3f9bb63e2231963622d826b10c1"
        );
    }
}
