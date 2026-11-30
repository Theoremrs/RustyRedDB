//! Versioned native extensions registered by the existing plugin owner.

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::sync::Arc;

use rustyred_thg_derivation::{AlgebraDescriptor, DeterminismPolicy, EqualityPolicy};
use serde::{Deserialize, Serialize};

use super::{normalize_plugin_command, PluginRegistry, RustyRedPlugin};
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;

const MAX_OPERATORS: usize = 64;
const MAX_PORTS: usize = 16;
const MAX_IDENTIFIER_BYTES: usize = 128;

/// Exact native module identity recorded with queued or replayable inputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionPin {
    pub module: String,
    pub version: NonZeroU32,
    pub implementation: Hash,
}

/// An operator pin includes both its contract and its implementation link.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperatorPin {
    pub extension: ExtensionPin,
    pub operator: String,
    pub version: NonZeroU32,
    pub contract: Hash,
}

/// The existing execution owner selected by the embedder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorRole {
    Query,
    Reducer,
    DerivedView,
    Encoder,
    Index,
    Maintenance,
}

/// The evaluation order and effect scope admitted by that owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Evaluation {
    PureAtAcceptedBasis,
    ProposesChangesAtAcceptedBasis,
    OwnerManaged,
}

impl OperatorRole {
    pub const fn evaluation(self) -> Evaluation {
        match self {
            Self::Query | Self::DerivedView => Evaluation::PureAtAcceptedBasis,
            Self::Reducer => Evaluation::ProposesChangesAtAcceptedBasis,
            Self::Encoder | Self::Index | Self::Maintenance => Evaluation::OwnerManaged,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultSemantics {
    Exact,
    Approximate,
    Partial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IncrementalCapability {
    Stateless,
    Recompute,
    InsertOnly,
    Retractable,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fallback {
    Reference,
    Refuse,
}

/// Limits the owning adapter must enforce before scheduling trusted native code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ResourceLimits {
    pub input_bytes: NonZeroU32,
    pub output_bytes: NonZeroU32,
    pub cooperative_cancellation: bool,
}

/// Content addresses of the conformance artifacts the embedder can verify.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LawEvidence {
    pub deterministic_examples: Hash,
    pub property_cases: Hash,
    pub reference_parity: Option<Hash>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LawContract {
    pub algebra: &'static AlgebraDescriptor,
    pub evidence: Option<LawEvidence>,
}

/// Type identities and checkpoint codecs use versioned names supplied by their
/// existing owners. Descriptor registration has no value codec of its own.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OperatorDescriptor {
    pub name: String,
    pub version: NonZeroU32,
    pub role: OperatorRole,
    pub input_types: Vec<String>,
    pub output_type: String,
    pub result: ResultSemantics,
    pub incremental: IncrementalCapability,
    pub checkpoint_codec: Option<String>,
    pub limits: ResourceLimits,
    pub laws: Option<LawContract>,
    pub fallback: Fallback,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExtensionDescriptor {
    schema_version: u8,
    pub pin: ExtensionPin,
    pub operators: Vec<OperatorDescriptor>,
}

impl ExtensionDescriptor {
    pub fn new(pin: ExtensionPin, operators: Vec<OperatorDescriptor>) -> Self {
        Self {
            schema_version: 1,
            pin,
            operators,
        }
    }

    fn validate(&self, plugin_name: &str) -> GraphStoreResult<()> {
        if self.pin.module != plugin_name || !identifier(plugin_name) {
            return Err(error(
                "extension_identity_invalid",
                "extension module must match the plugin name",
            ));
        }
        if !(1..=MAX_OPERATORS).contains(&self.operators.len()) {
            return Err(error(
                "extension_operator_limit",
                "invalid extension operator count",
            ));
        }
        let mut names = BTreeSet::new();
        for operator in &self.operators {
            if !identifier(&operator.name) || !names.insert(&operator.name) {
                return Err(error(
                    "extension_operator_invalid",
                    "invalid or duplicate operator name",
                ));
            }
            if operator.input_types.len() > MAX_PORTS
                || !operator.input_types.iter().all(|name| identifier(name))
                || !identifier(&operator.output_type)
                || operator
                    .checkpoint_codec
                    .as_ref()
                    .is_some_and(|name| !identifier(name))
            {
                return Err(error(
                    "extension_type_invalid",
                    "invalid operator types or checkpoint codec",
                ));
            }
            if matches!(
                operator.incremental,
                IncrementalCapability::InsertOnly | IncrementalCapability::Retractable
            ) && operator.checkpoint_codec.is_none()
            {
                return Err(error(
                    "extension_checkpoint_required",
                    "incremental state requires a checkpoint codec",
                ));
            }
            if let Some(contract) = &operator.laws {
                let algebra = contract.algebra;
                if !identifier(algebra.name)
                    || algebra.compatibility_tokens.len() > MAX_PORTS
                    || !algebra
                        .compatibility_tokens
                        .iter()
                        .all(|name| identifier(name))
                    || matches!(algebra.equality, EqualityPolicy::ApproximateFloat { absolute_tolerance }
                        if !absolute_tolerance.is_finite() || absolute_tolerance <= 0.0 || algebra.content_identity_safe)
                {
                    return Err(error(
                        "extension_law_invalid",
                        "invalid algebra law descriptor",
                    ));
                }
            }
        }
        Ok(())
    }
}

fn contract_digest(descriptor: &OperatorDescriptor) -> GraphStoreResult<Hash> {
    let value = serde_json::to_value(descriptor).map_err(|_| {
        error(
            "extension_contract_invalid",
            "operator contract cannot be encoded",
        )
    })?;
    let canonical = crate::symbolic::canonical_json(&value).map_err(|_| {
        error(
            "extension_contract_invalid",
            "operator contract cannot be encoded",
        )
    })?;
    Ok(Hash::of(
        format!("rustyred.extension-operator.v1\0{canonical}").as_bytes(),
    ))
}

fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_IDENTIFIER_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-/".contains(&byte))
}

fn unavailable() -> GraphStoreError {
    error(
        "extension_pin_unavailable",
        "the pinned operator contract is unavailable",
    )
}

fn error(code: &'static str, message: &'static str) -> GraphStoreError {
    GraphStoreError::new(code, message)
}

#[derive(Clone, Debug)]
pub(super) struct RegisteredExtension {
    descriptor: ExtensionDescriptor,
    owner: usize,
}

/// A pinned operator and its registered plugin instance. Call the existing
/// typed execution owner for the operator's role after resolution.
#[derive(Debug)]
pub struct AdmittedOperator<'a> {
    pin: &'a OperatorPin,
    descriptor: &'a OperatorDescriptor,
    owner: &'a dyn RustyRedPlugin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReorderAdmission {
    Exact,
    Reference,
}

impl AdmittedOperator<'_> {
    pub fn descriptor(&self) -> &OperatorDescriptor {
        self.descriptor
    }

    pub fn owner(&self) -> &dyn RustyRedPlugin {
        self.owner
    }

    pub fn pin(&self) -> &OperatorPin {
        self.pin
    }

    /// Check the exact laws needed to reorder the primary binary operation.
    /// The embedder verifies finite qualification evidence for this operator
    /// pin before it selects the optional execution path.
    pub fn admit_exact_reordering(
        &self,
        verify_evidence: impl FnOnce(&OperatorPin, &LawEvidence) -> bool,
    ) -> GraphStoreResult<ReorderAdmission> {
        let descriptor = self.descriptor;
        if let Some(contract) = &descriptor.laws {
            let algebra = contract.algebra;
            let operation = algebra.laws.primary;
            if matches!(
                descriptor.role,
                OperatorRole::Query | OperatorRole::DerivedView
            ) && descriptor.result == ResultSemantics::Exact
                && algebra.equality == EqualityPolicy::Exact
                && algebra.determinism == DeterminismPolicy::OrderIndependent
                && algebra.content_identity_safe
                && operation.closed
                && operation.associative
                && operation.commutative
                && contract.evidence.as_ref().is_some_and(|evidence| {
                    evidence.reference_parity.is_some() && verify_evidence(self.pin, evidence)
                })
            {
                return Ok(ReorderAdmission::Exact);
            }
        }
        match descriptor.fallback {
            Fallback::Reference => Ok(ReorderAdmission::Reference),
            Fallback::Refuse => Err(error(
                "extension_rewrite_refused",
                "exact reordering is not admitted",
            )),
        }
    }
}

impl PluginRegistry {
    /// Activate a single exact module version for this registry. Existing
    /// command aliases remain a legacy path; pinned resolution retains the
    /// explicitly registered plugin instance even across legacy registration.
    pub fn register_extension(
        &mut self,
        plugin: impl RustyRedPlugin + 'static,
        descriptor: ExtensionDescriptor,
    ) -> GraphStoreResult<()> {
        let name = plugin.name();
        descriptor.validate(name)?;
        if self
            .plugins
            .iter()
            .any(|registered| registered.name() == name)
        {
            return Err(error(
                "extension_already_registered",
                "plugin identity is already registered",
            ));
        }
        let plugin = Arc::new(plugin);
        let operations = plugin.operations();
        let mut commands = BTreeSet::new();
        if operations.len() > MAX_OPERATORS {
            return Err(error(
                "extension_operator_limit",
                "invalid legacy operation count",
            ));
        }
        for operation in &operations {
            let names = [operation.command, operation.operation]
                .into_iter()
                .chain(operation.aliases.iter().copied());
            if operation.aliases.len() > MAX_PORTS {
                return Err(error(
                    "extension_operator_limit",
                    "invalid legacy alias count",
                ));
            }
            let mut operation_commands = BTreeSet::new();
            for name in names {
                if !identifier(name) {
                    return Err(error(
                        "extension_operation_conflict",
                        "invalid legacy command",
                    ));
                }
                operation_commands.insert(normalize_plugin_command(name));
            }
            if operation_commands
                .iter()
                .any(|key| self.operations.contains_key(key) || !commands.insert(key.clone()))
            {
                return Err(error(
                    "extension_operation_conflict",
                    "legacy command is already registered",
                ));
            }
        }
        let owner = self.plugins.len();
        self.register_with_operations(plugin, operations);
        self.extensions
            .insert(name, RegisteredExtension { descriptor, owner });
        Ok(())
    }

    pub fn extension(&self, module: &str) -> Option<&ExtensionDescriptor> {
        self.extensions
            .get(module)
            .map(|registered| &registered.descriptor)
    }

    /// Construct the exact pin to persist with a new input.
    pub fn operator_pin(&self, module: &str, name: &str) -> GraphStoreResult<OperatorPin> {
        let extension = self.extension(module).ok_or_else(unavailable)?;
        let operator = extension
            .operators
            .iter()
            .find(|item| item.name == name)
            .ok_or_else(unavailable)?;
        Ok(OperatorPin {
            extension: extension.pin.clone(),
            operator: operator.name.clone(),
            version: operator.version,
            contract: contract_digest(operator)?,
        })
    }

    /// Resolve a persisted input against its exact implementation, operator
    /// version and role before the embedder invokes its existing dispatcher.
    pub fn resolve_operator<'a>(
        &'a self,
        pin: &'a OperatorPin,
        role: OperatorRole,
    ) -> GraphStoreResult<AdmittedOperator<'a>> {
        let registered = self
            .extensions
            .get(pin.extension.module.as_str())
            .filter(|registered| registered.descriptor.pin == pin.extension)
            .ok_or_else(|| {
                error(
                    "extension_pin_unavailable",
                    "the pinned extension implementation is unavailable",
                )
            })?;
        let descriptor = registered
            .descriptor
            .operators
            .iter()
            .find(|operator| operator.name == pin.operator && operator.version == pin.version)
            .ok_or_else(|| {
                error(
                    "extension_pin_unavailable",
                    "the pinned operator version is unavailable",
                )
            })?;
        if contract_digest(descriptor)? != pin.contract {
            return Err(unavailable());
        }
        if descriptor.role != role {
            return Err(error(
                "extension_role_mismatch",
                "the operator has a different execution role",
            ));
        }
        Ok(AdmittedOperator {
            pin,
            descriptor,
            owner: self.plugins[registered.owner].as_ref(),
        })
    }
}
