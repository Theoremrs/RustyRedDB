# Versioned native extensions

`rustyred::engine::plugin::PluginRegistry` registers a trusted
`RustyRedPlugin` together with its versioned semantic descriptor.
The descriptor records the plugin ID, version and implementation SHA-256,
and names each operator's version, input and output type IDs, execution role,
result semantics, incremental capability, checkpoint codec and resource
limits. Existing value and checkpoint owners define those type and codec IDs.
The role determines whether execution reads an accepted basis, proposes a
change at that basis, or runs under the existing encoder, index or
maintenance owner. The embedder enforces the registered resource contract
through that owner.

Serialize the `OperatorPin` with queued work and resolve it against the
registry before dispatch. Resolution checks the plugin ID, module version,
implementation hash, operator ID and version, the canonical operator contract
digest and the caller's expected role.
The registry holds one admitted version per module. Reconstructing it with an
upgrade refuses old pins whose implementation is unavailable. An embedder can
retain the old implementation for pending inputs or schedule explicitly
versioned new work. When the extension submits a reliable command, include the
pin in its argument digest so accepted request identities also distinguish
the revisions. The existing reliable command owner still handles publication.

Algebra claims use the existing `AlgebraDescriptor`. Exact primary-operation
reordering requires closure, association, commutation, order-independent
evaluation, exact equality and safe content identity. The embedder must verify
example, property and reference parity evidence for the same operator pin
before selecting that execution path. Missing or unsupported evidence uses
the operator's declared reference path or refusal. Finite conformance examples
qualify the tested domain. Reference execution is an explicit capability of
the embedding owner.

Run the native example and its tests from the workspace root.

```sh
cargo run --locked -p rustyred --example extension_conformance
cargo test --locked -p rustyred --example extension_conformance
```

The example records a signal through `EmbeddedCommand`, reopens the real
`.RR` file, and reads a Boolean derived view from one accepted database
value. It checks deterministic examples, the finite Boolean input domain and
parity between reference and reordered evaluation. The tests also cover
fallback, rejection of incomplete registrations and refusal of a pending
pin after an implementation change.
