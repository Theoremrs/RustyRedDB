use rustyred_thg_core::graph_store::PreparedGraphBatch;
use rustyred_thg_core::hash::Hash;

use super::{
    request_digest, validate_name, validate_upsert_size, CommandError, CommandOutcome,
    CommandReceipt, CommandTransition, EmbeddedCommand, OperationId,
};
use crate::{Database, DatabaseBasis, DatabaseValue, Error, ErrorKind, GraphMutation, NodeRecord};

/// A bounded overlay of the normalized domain upserts over the fixed input
/// value. Graph publication assigns storage versions, lineage and generated
/// control events. Constraints concern domain records and explicit inputs.
/// Direct commits can encode submitted designated vectors as payload references
/// during publication.
pub struct CommandCandidate<'a> {
    before: &'a DatabaseValue,
    operation: &'a OperationId,
    graph: &'a PreparedGraphBatch,
}

impl CommandCandidate<'_> {
    pub fn before(&self) -> &DatabaseValue {
        self.before
    }

    pub fn operation(&self) -> &OperationId {
        self.operation
    }

    pub fn upserts(&self) -> impl ExactSizeIterator<Item = &NodeRecord> {
        command_upserts(self.graph)
    }

    pub fn get_node(&self, id: &str) -> Result<Option<NodeRecord>, Error> {
        if let Some(node) = self.upserts().find(|node| node.id == id) {
            return Ok((!node.tombstone).then(|| node.clone()));
        }
        self.before.get_node(id)
    }
}

#[derive(Debug)]
pub(super) struct PreparedTransition {
    graph: PreparedGraphBatch,
    result: Vec<u8>,
}

/// Validated proposal for one invocation on one live native writer. Its
/// certificate is single-use, process-local and invalidated by a changed
/// basis or preparation policy. Preview acquires no reservation.
#[derive(Debug)]
pub struct PreparedCommand {
    basis: DatabaseBasis,
    operation: OperationId,
    command_name: &'static str,
    command_version: u32,
    argument_digest: Hash,
    request_digest: Hash,
    transition: PreparedTransition,
}

impl PreparedCommand {
    pub fn basis(&self) -> &DatabaseBasis {
        &self.basis
    }

    pub fn operation(&self) -> &OperationId {
        &self.operation
    }

    pub fn command_name(&self) -> &str {
        self.command_name
    }

    pub fn command_version(&self) -> u32 {
        self.command_version
    }

    pub fn argument_digest(&self) -> Hash {
        self.argument_digest
    }

    pub fn request_digest(&self) -> Hash {
        self.request_digest
    }

    /// The final normalized domain upserts, including preparation-derived
    /// nodes. Graph publication assigns versions, ancestry and control events.
    pub fn upserts(&self) -> impl ExactSizeIterator<Item = &NodeRecord> {
        command_upserts(&self.transition.graph)
    }

    pub fn result(&self) -> &[u8] {
        &self.transition.result
    }
}

fn command_upserts(graph: &PreparedGraphBatch) -> impl ExactSizeIterator<Item = &NodeRecord> {
    graph
        .batch()
        .mutations
        .iter()
        .map(|mutation| match mutation {
            GraphMutation::NodeUpsert(node) => node,
            _ => unreachable!("typed command preparation accepts node upserts only"),
        })
}

impl Database {
    /// Evaluate a typed command against this writer's expected basis. Apply
    /// the real graph preparer and validate the final candidate without
    /// publishing, acquiring vector payloads or allocating a receipt.
    ///
    /// This preview admits ordinary node changes. Designated vector writes
    /// require transactional payload preparation through [`Database::commit_command`].
    /// Accepted operation IDs resolve through [`Database::lookup_operation`].
    pub fn preview_command<C: EmbeddedCommand>(
        &self,
        id: &OperationId,
        expected: &DatabaseBasis,
        command: &C,
    ) -> Result<PreparedCommand, CommandError> {
        let db = self.reliable_writer_id().map_err(CommandError::Rejected)?;
        validate_name(C::NAME).map_err(CommandError::Rejected)?;
        let key = id.scoped_key(db);
        let arguments = command.argument_digest();
        let digest = request_digest(key, expected, C::NAME, C::VERSION, arguments);
        if self.resolve_command_retry(db, id, key, digest)?.is_some() {
            return Err(CommandError::Conflict(Error::new(
                ErrorKind::Storage,
                "command_already_committed",
                "the operation already has a committed receipt",
            )));
        }
        let value = self.current_command_value(Some(expected))?;
        let transition = self.evaluate_and_prepare(id, &value, command, true)?;
        Ok(PreparedCommand {
            basis: expected.clone(),
            operation: id.clone(),
            command_name: C::NAME,
            command_version: C::VERSION,
            argument_digest: arguments,
            request_digest: digest,
            transition,
        })
    }

    /// Consume a preview and atomically publish its exact prepared mutations
    /// and result. A new acceptance requires the same writer, preparation
    /// policy and basis. A matching accepted operation resolves its receipt
    /// before checking those conditions. Storage can still refuse publication.
    pub fn commit_prepared_command(
        &mut self,
        prepared: PreparedCommand,
    ) -> Result<CommandOutcome, CommandError> {
        let db = self.reliable_writer_id().map_err(CommandError::Rejected)?;
        let PreparedCommand {
            basis,
            operation,
            request_digest: digest,
            transition,
            ..
        } = prepared;
        if basis.database_id() != db {
            return Err(basis_conflict());
        }
        let key = operation.scoped_key(db);
        if let Some(receipt) = self.resolve_command_retry(db, &operation, key, digest)? {
            return Ok(CommandOutcome::Committed(receipt));
        }
        self.current_command_value(Some(&basis))?;
        self.publish_prepared_operation(basis.database_id(), &operation, key, digest, transition)
    }

    pub(super) fn resolve_command_retry(
        &self,
        database_id: &str,
        id: &OperationId,
        key: Hash,
        digest: Hash,
    ) -> Result<Option<CommandReceipt>, CommandError> {
        let stored = self
            .engine()
            .lookup_committed_operation(key)
            .map_err(|error| CommandError::OutcomeUnknown(Error::from_storage(error)))?;
        match stored {
            Some(stored) if stored.request_digest != digest => {
                Err(CommandError::Conflict(Error::new(
                    ErrorKind::Storage,
                    "redcore_operation_conflict",
                    "operation already accepted a different request",
                )))
            }
            _ => Ok(stored.map(|stored| CommandReceipt::from_stored(database_id, id, stored))),
        }
    }

    pub(super) fn current_command_value(
        &self,
        expected: Option<&DatabaseBasis>,
    ) -> Result<DatabaseValue, CommandError> {
        let value = self.value().map_err(CommandError::Rejected)?;
        if expected.is_some_and(|basis| value.basis() != basis) {
            return Err(basis_conflict());
        }
        Ok(value)
    }

    pub(super) fn evaluate_and_prepare<C: EmbeddedCommand>(
        &self,
        id: &OperationId,
        value: &DatabaseValue,
        command: &C,
        require_previewable: bool,
    ) -> Result<PreparedTransition, CommandError> {
        let (batch, result) = command
            .evaluate(value, id)
            .and_then(CommandTransition::into_batch)
            .map_err(CommandError::Rejected)?;
        let graph = self
            .engine()
            .prepare_operation_batch(batch, require_previewable)
            .map_err(|error| CommandError::Rejected(Error::from_storage(error)))?;
        let candidate = CommandCandidate {
            before: value,
            operation: id,
            graph: &graph,
        };
        validate_upsert_size(&candidate.upserts().collect::<Vec<_>>())
            .and_then(|()| command.validate_candidate(&candidate))
            .map_err(CommandError::Rejected)?;
        Ok(PreparedTransition { graph, result })
    }

    pub(super) fn publish_prepared_operation(
        &mut self,
        database_id: &str,
        id: &OperationId,
        key: Hash,
        digest: Hash,
        transition: PreparedTransition,
    ) -> Result<CommandOutcome, CommandError> {
        let mut stored = self
            .engine_mut()
            .map_err(CommandError::Rejected)?
            .commit_prepared_operation(key, digest, transition.result, transition.graph)
            .map_err(CommandError::publication)?;
        let maintenance = stored.maintenance_failure.take();
        let receipt = CommandReceipt::from_stored(database_id, id, stored);
        Ok(match maintenance {
            Some(error) => CommandOutcome::CommittedWithMaintenanceFailure {
                receipt,
                cause: Error::from_storage(error),
            },
            None => CommandOutcome::Committed(receipt),
        })
    }
}

fn basis_conflict() -> CommandError {
    CommandError::Conflict(Error::new(
        ErrorKind::Storage,
        "command_basis_conflict",
        "the expected database basis differs from the current writer",
    ))
}
