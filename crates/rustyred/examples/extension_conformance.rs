//! A trusted native reducer and a derived view through versioned plugin admission.
//! Run with `cargo run -p rustyred --example extension_conformance`.

use std::{error::Error as StdError, num::NonZeroU32, path::Path};

use rustyred::engine::{
    hash::Hash,
    plugin::{
        resolve_algebra_token, ExtensionDescriptor, ExtensionPin, Fallback, IncrementalCapability,
        LawContract, LawEvidence, OperatorDescriptor, OperatorPin, OperatorRole, PluginRegistry,
        ReorderAdmission, ResourceLimits, ResultSemantics, RustyRedPlugin,
    },
};
use rustyred::{
    CommandTransition, Database, DatabaseValue, EmbeddedCommand, Error, NodeRecord, OperationId,
};
use serde_json::json;

const SIGNALS: [&str; 2] = ["signal:primary", "signal:backup"];
const VERSION: NonZeroU32 = NonZeroU32::MIN;
const VIEW: &str = "example.any_signal";

#[derive(Debug)]
struct SignalsPlugin;

impl RustyRedPlugin for SignalsPlugin {
    fn name(&self) -> &'static str {
        "example.signals"
    }
}

fn register(pin: ExtensionPin, laws: Option<LawContract>, fallback: Fallback) -> PluginRegistry {
    let limits = ResourceLimits {
        input_bytes: NonZeroU32::new(128).unwrap(),
        output_bytes: NonZeroU32::new(16).unwrap(),
        cooperative_cancellation: false,
    };
    let mut registry = PluginRegistry::new();
    registry
        .register_extension(
            SignalsPlugin,
            ExtensionDescriptor::new(
                pin,
                vec![
                    OperatorDescriptor {
                        name: SetSignal::NAME.into(),
                        version: VERSION,
                        role: OperatorRole::Reducer,
                        input_types: vec!["example.signal-command/v1".into()],
                        output_type: "example.signal-active/v1".into(),
                        result: ResultSemantics::Exact,
                        incremental: IncrementalCapability::Unsupported,
                        checkpoint_codec: None,
                        limits,
                        laws: None,
                        fallback: Fallback::Refuse,
                    },
                    OperatorDescriptor {
                        name: VIEW.into(),
                        version: VERSION,
                        role: OperatorRole::DerivedView,
                        input_types: vec!["example.signal-state/v1".into()],
                        output_type: "example.signal-active/v1".into(),
                        result: ResultSemantics::Exact,
                        incremental: IncrementalCapability::Recompute,
                        checkpoint_codec: None,
                        limits,
                        laws,
                        fallback,
                    },
                ],
            ),
        )
        .unwrap();
    registry
}

fn module_pin(implementation: &[u8]) -> ExtensionPin {
    ExtensionPin {
        module: SignalsPlugin.name().into(),
        version: VERSION,
        implementation: Hash::of(implementation),
    }
}

struct SetSignal {
    pin: OperatorPin,
    signal: &'static str,
    active: bool,
}

impl EmbeddedCommand for SetSignal {
    const NAME: &'static str = "example.set_signal";
    const VERSION: u32 = VERSION.get();

    fn argument_digest(&self) -> Hash {
        let request = (&self.pin, self.signal, self.active);
        Hash::of(&serde_json::to_vec(&request).expect("bounded signal input can be serialized"))
    }

    fn evaluate(&self, _: &DatabaseValue, _: &OperationId) -> Result<CommandTransition, Error> {
        Ok(CommandTransition {
            upserts: vec![NodeRecord::new(
                self.signal,
                ["Signal"],
                json!({"active": self.active}),
            )],
            result: vec![u8::from(self.active)],
        })
    }
}

fn reference(values: &[bool]) -> bool {
    values.iter().any(|value| *value)
}

fn reordered(values: &[bool]) -> bool {
    values.iter().rev().any(|value| *value)
}

fn evaluate_view(value: &DatabaseValue, admission: ReorderAdmission) -> Result<bool, Error> {
    let mut active = [false; SIGNALS.len()];
    for (slot, signal) in active.iter_mut().zip(SIGNALS) {
        *slot = value
            .get_node(signal)?
            .and_then(|node| node.properties["active"].as_bool())
            .unwrap_or(false);
    }
    Ok(match admission {
        ReorderAdmission::Reference => reference(&active),
        ReorderAdmission::Exact => reordered(&active),
    })
}

fn qualify_boolean_or() -> LawEvidence {
    let values = [false, true];
    let mut properties = Vec::new();
    let mut parity = Vec::new();
    assert!(!reference(&[false, false]));
    assert!(reference(&[false, true]));
    for a in values {
        assert_eq!(reference(&[false, a]), a);
        assert_eq!(reference(&[a, false]), a);
        for b in values {
            assert_eq!(reference(&[a, b]), reference(&[b, a]));
            for c in values {
                let left = reference(&[reference(&[a, b]), c]);
                let right = reference(&[a, reference(&[b, c])]);
                assert_eq!(left, right);
                let sample = [a, b, c];
                assert_eq!(reference(&sample), reordered(&sample));
                properties.extend(sample.map(u8::from));
                properties.push(u8::from(left));
                parity.push(u8::from(reference(&sample)));
            }
        }
    }
    LawEvidence {
        deterministic_examples: Hash::of(&[0, 0, 0, 0, 1, 1]),
        property_cases: Hash::of(&properties),
        reference_parity: Some(Hash::of(&parity)),
    }
}

fn run(path: &Path) -> Result<(), Box<dyn StdError>> {
    // The example embeds its Rust implementation. Use a digest of the
    // packaged implementation in a deployed embedder.
    let extension_pin = module_pin(include_bytes!("extension_conformance.rs"));
    let evidence = qualify_boolean_or();
    let registry = register(
        extension_pin.clone(),
        Some(LawContract {
            algebra: resolve_algebra_token("boolean").unwrap(),
            evidence: Some(evidence),
        }),
        Fallback::Reference,
    );
    let pin = registry.operator_pin(&extension_pin.module, SetSignal::NAME)?;
    let encoded = serde_json::to_vec(&pin)?;
    let pending: OperatorPin = serde_json::from_slice(&encoded)?;
    let mut db = Database::create(path)?;
    let admitted = registry.resolve_operator(&pending, OperatorRole::Reducer)?;
    assert_eq!(admitted.owner().name(), "example.signals");
    let before = db.value()?.basis().clone();
    let id = OperationId::new("example.signals", "primary-on")?;
    let command = SetSignal {
        pin: admitted.pin().clone(),
        signal: SIGNALS[0],
        active: true,
    };
    let accepted = db.commit_command(&id, &before, &command)?;
    assert_eq!(accepted.receipt().result, vec![1]);
    assert_eq!(db.commit_command(&id, &before, &command)?, accepted);
    drop(db);

    let db = Database::open(path)?;
    let value = db.value()?;
    let pin = registry.operator_pin(&extension_pin.module, VIEW)?;
    let view = registry.resolve_operator(&pin, OperatorRole::DerivedView)?;
    let fallback = view.admit_exact_reordering(|_, _| false)?;
    let exact = view.admit_exact_reordering(|operator, declared| {
        operator == &pin && *declared == qualify_boolean_or()
    })?;
    assert_eq!(fallback, ReorderAdmission::Reference);
    assert_eq!(exact, ReorderAdmission::Exact);
    assert!(evaluate_view(&value, fallback)?);
    assert_eq!(
        evaluate_view(&value, fallback)?,
        evaluate_view(&value, exact)?
    );
    println!(
        "Registered reducer and derived view verified at revision {}",
        value.basis().revision()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn StdError>> {
    let directory = tempfile::tempdir()?;
    run(&directory.path().join("extensions.rr"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_extension_runs_in_a_native_database() {
        let directory = tempfile::tempdir().unwrap();
        run(&directory.path().join("extensions.rr")).unwrap();
    }

    #[test]
    fn missing_and_approximate_laws_follow_the_declared_fallback() {
        let module = module_pin(b"implementation");
        let registry = register(module.clone(), None, Fallback::Reference);
        let pin = registry.operator_pin(&module.module, VIEW).unwrap();
        let operator = registry
            .resolve_operator(&pin, OperatorRole::DerivedView)
            .unwrap();
        assert_eq!(
            operator
                .admit_exact_reordering(|_, _| panic!("no evidence should be verified"))
                .unwrap(),
            ReorderAdmission::Reference
        );

        let registry = register(
            module.clone(),
            Some(LawContract {
                algebra: resolve_algebra_token("tropical").unwrap(),
                evidence: Some(qualify_boolean_or()),
            }),
            Fallback::Refuse,
        );
        let pin = registry.operator_pin(&module.module, VIEW).unwrap();
        let operator = registry
            .resolve_operator(&pin, OperatorRole::DerivedView)
            .unwrap();
        assert_eq!(
            operator
                .admit_exact_reordering(|_, _| true)
                .unwrap_err()
                .code,
            "extension_rewrite_refused"
        );
    }

    #[test]
    fn invalid_registration_leaves_the_plugin_registry_unchanged() {
        let module = module_pin(b"implementation");
        let registry = register(module.clone(), None, Fallback::Reference);
        let mut invalid = registry.extension(&module.module).unwrap().clone();
        invalid.operators.push(invalid.operators[0].clone());
        let mut fresh = PluginRegistry::new();
        assert_eq!(
            fresh
                .register_extension(SignalsPlugin, invalid)
                .unwrap_err()
                .code,
            "extension_operator_invalid"
        );
        assert!(fresh.plugins().is_empty());
        assert!(fresh.extension(&module.module).is_none());
        let pin = registry
            .operator_pin(&module.module, SetSignal::NAME)
            .unwrap();
        assert_eq!(
            fresh
                .resolve_operator(&pin, OperatorRole::Reducer)
                .unwrap_err()
                .code,
            "extension_pin_unavailable"
        );
    }

    #[test]
    fn upgraded_implementation_cannot_resolve_an_old_input_or_reuse_its_operation() {
        let first = module_pin(b"first implementation");
        let registry = register(first.clone(), None, Fallback::Reference);
        let old_pin = registry
            .operator_pin(&first.module, SetSignal::NAME)
            .unwrap();
        let pending: OperatorPin =
            serde_json::from_slice(&serde_json::to_vec(&old_pin).unwrap()).unwrap();
        let old = registry
            .resolve_operator(&pending, OperatorRole::Reducer)
            .unwrap();
        assert_eq!(
            registry
                .resolve_operator(&pending, OperatorRole::DerivedView)
                .unwrap_err()
                .code,
            "extension_role_mismatch"
        );

        let mut changed_contract = registry.extension(&first.module).unwrap().clone();
        changed_contract.operators[0].input_types[0] = "example.other-command/v2".into();
        let mut changed_registry = PluginRegistry::new();
        changed_registry
            .register_extension(SignalsPlugin, changed_contract)
            .unwrap();
        assert_eq!(
            changed_registry
                .resolve_operator(&pending, OperatorRole::Reducer)
                .unwrap_err()
                .code,
            "extension_pin_unavailable"
        );

        let directory = tempfile::tempdir().unwrap();
        let mut db = Database::create(directory.path().join("upgrade.rr")).unwrap();
        let basis = db.value().unwrap().basis().clone();
        let id = OperationId::new("signals", "submitted").unwrap();
        let command = SetSignal {
            pin: old.pin().clone(),
            signal: SIGNALS[0],
            active: true,
        };
        db.commit_command(&id, &basis, &command).unwrap();

        let replacement = module_pin(b"replacement implementation");
        let registry = register(replacement.clone(), None, Fallback::Reference);
        assert_eq!(
            registry
                .resolve_operator(&pending, OperatorRole::Reducer)
                .unwrap_err()
                .code,
            "extension_pin_unavailable"
        );
        let new_pin = registry
            .operator_pin(&replacement.module, SetSignal::NAME)
            .unwrap();
        let new = registry
            .resolve_operator(&new_pin, OperatorRole::Reducer)
            .unwrap();
        let new_command = SetSignal {
            pin: new.pin().clone(),
            ..command
        };
        assert!(matches!(
            db.commit_command(&id, &basis, &new_command),
            Err(rustyred::CommandError::Conflict(_))
        ));
    }
}
