# API contract

Frozen against the engine types in this extract.

| Method | Behavior |
| --- | --- |
| `Database::create` / `create_with` | Creates a `.RR` file and a writer claim. Existing path: `ErrorKind::AlreadyExists` (`rr_already_exists`). |
| `OpenOptions` | `device_name` is the claim's writer identity. `control_events(false)` stops the `ControlEvent` node a write would add. `keep_history(false)` keeps only the current state, with no revision history or `changes_since` log. The choices belong to the handle and are not stored in the file. |
| `Database::open` / `open_with` | Opens an existing file for write. Missing path: `ErrorKind::NotFound` (`not_found`), and no file is created. Second writer: `rr_writer_held`. |
| `Database::open_read_only` | No claim. Mutations return `read_only`. Verify and query do not publish. |
| `Database::in_memory` | Empty graph, no file. |
| `Database::create_directory` / `open_directory` | Directory journal. Same already-exists and not-found rules, applied to `redcore.journal`. |
| `Database::query` | `parse_cypher_pest`, read classification, `execute_read`. Parameters are a `BTreeMap`, not interpolated text. Write clauses return `cypher_write_unsupported`. |
| `Database::mutate` / `upsert_node` | `RedCoreGraphStore::commit_batch` / `upsert_node`. A created record also stores a `ControlEvent` node unless the handle was opened with `control_events(false)`. A fresh database has none. |
| `Database::put_file_node` / `read_file_node` | Existing file-manifest payload path. |
| `Database::designate_vector` | Existing designation. A later write of the wrong width is `dimension_mismatch`. Nothing is designated at create. A designated value is stored as a content-addressed payload reference (`content_id`, `dimension`), not left as the original JSON array. |
| `Database::designate_fulltext` / `fulltext_search` | `fulltext` feature. A BM25 index over the given fields of one label, each with a boost. The index is saved in the file with each commit and read back on open. It is rebuilt from the nodes only when it missed a commit, and a writable open then saves the rebuilt index. A search with no designation is `fulltext_not_designated`. |
| `Database::compact` | Rewrites the `.RR` file without the chunks no committed root reaches. Every recorded revision stays readable. A commit that lands during the walk makes it refuse and leave the file as it was. Directory and read-only handles are refused. |
| `Database::verify` | `RedCoreGraphStore::verify`. It does not call `rebuild_indexes`. |
| `Database::migrate_journal` | `migrate_journal_to_rr`. Source bytes stay put. |
| `Database::engine` | The `RedCoreGraphStore`. This is the advanced API, not a second database. |

`Ok` from `mutate` means the engine published the commit. Post-commit pin cleanup does not flip that into an error. The engine test `redcore_postcommit_vector_pin_cleanup_failure_does_not_fail_durable_transaction` is the witness. This crate does not retry a failed commit.

Cypher here is the existing read dialect: `MATCH`, `WHERE`, `RETURN`, path patterns, and the unsupported-construct list from `rustyred-thg-query`. It is not full openCypher, SQL, or GraphQL. `RETURN n.id` reads a property named `id`. The node identity is on the node value (`RETURN n`, field `id`).

Full-text and spatial indexes are explicit (`fulltext` on the facade, `tantivy` and `s2` on the engine, H3 by default). They are not built just because a string or a coordinate was stored.

Package version `0.1.0-beta.2` is not the file format version. The file format is version 1.

The beta.2 candidate distinguishes an indeterminate durability outcome:
`ErrorKind::CommitOutcomeUnknown` retains `chunk_store_journal_poisoned`,
including when vector-pin cleanup also fails. The commit may have landed.
Close all handles, reopen and reconcile the operation identity before retrying;
the facade never retries automatically. CLI reports the stable JSON code and
uses exit status 6 with a reconciliation diagnostic on stderr. Ordinary
prepublication failures and known committed postcommit cleanup are separate.

`rustyred::engine` reexports the retained low-level API rather than duplicating
its types. Full-text/spatial/time/history operations remain explicit; the
outside-workspace consumer exercises those primitives as well as the facade.

The advanced physical-log `FoldGraphStore::commit_batch` returns a durable
`FoldGraphTransaction` even when postappend fold materialization fails. Its
optional `maintenance_failure` records the actual committed log position and
bounded cause. New mutations and checked pins then refuse until the owner is
reopened/reconciled. Infallible low-level fold reads may still show the previous
materialization; `pin_current` labels the actual graph position, never the
newer log tip. Trait write adapters that cannot return the richer receipt use
`committed_fold_maintenance_failed`, with the durable position available through
`maintenance_failure()`. This is a known committed outcome, never an invitation
to repeat the operation.

For explicit physical operation logs, an append error is precommit only after
truncate plus sync confirms rollback. Otherwise
`PhysicalLogError::CommitOutcomeUnknown { position, op_digest, cause }` poisons
the handle: append, proposal replay and verification require reopen. The fold
adapter retains this as `fold_commit_outcome_unknown`, distinct from known
committed `committed_fold_maintenance_failed`. Reopen reconstructs the durable
digest index; an already landed digest replays at its original position without
appending a duplicate record.

## Native retained values and reliable commands

On a writable native file, `Database::value` captures the main graph's accepted transaction and immutable logical and payload tree descriptors. `get_node` and `get_edge` resolve a single key under a cumulative 4 MiB storage-read budget. An oversized lookup returns an error. Genesis has revision zero and no graph commit. A writer-captured value holds the file's writer claim and defers compaction, including on handles that prune history. Release the last clone to compact or reopen the writer. A cloned `DatabaseBasis` is sufficient for a retry. Capturing a value on an open writer reads no database-wide snapshot. Opening the native writer still performs the existing recovery of the resident graph.

On Unix, `DatabaseValue::open_read_only(path)` captures a value without constructing the resident graph. The reader requires a quiescent writer during capture. It takes a shared lock, scans and checks the journal on that descriptor, releases the lock and retains the original inode. Later writers can append, prune and replace the file through compaction while the value reads its original records. A competing writer yields `rr_writer_held`. A torn tail yields an error and the reader leaves the file intact.

Cold capture scans the physical journal and indexes at most 65,536 distinct chunks, including unreachable chunks. Exceeding that limit returns `chunk_store_snapshot_index_limit`. Journal validation processes one physical frame at a time under the existing frame limits and can hold multiple buffers. After the scan, capture reads at most 4 MiB each for the selected catalog and graph state. Each subsequent point lookup retains its 4 MiB cumulative budget. Cold-open latency grows with journal length. The ordinary `Database::open_read_only` interface retains its existing concurrent-reader semantics.

`Database::commit_command` runs a trusted Rust `EmbeddedCommand` against the supplied basis. An operation ID has two exact UTF-8 components (producer namespace and key) scoped to the file's database ID. Each component and the command name allow 1–256 bytes. The request digest binds that identity, the expected basis, command name/version and the command's canonical argument digest. The reducer implementer must bind every effective input, including policy, time and seed when used, and change the version for incompatible semantics. Its evaluator can also be called on a retained value for a proposal. Engine preparation and the publication barrier occur on commit.

One transition contains 1–128 node upserts with up to one MiB of compact JSON node data and one MiB of result bytes. An intent is an ordinary application record in the same batch. Only a successful local catalog barrier accepts the transition. The trusted caller owns any subsequent dispatch and its external outcome.

| Result | Action |
| --- | --- |
| `Committed` | Save the original receipt, including its scoped ID, request digest, logical commit, transaction, result and local durability. |
| `CommittedWithMaintenanceFailure` | The same receipt is durable. Reconcile the reported maintenance condition. A stale writer mirror requires reopen. |
| `Rejected` | This invocation did not publish. Inspect its structured reason. A changed request uses a fresh identity. |
| `Conflict` | A fresh request supplied a stale/foreign basis, the catalog comparison lost, or the key belongs to a different accepted request. |
| `OutcomeUnknown` | Close the writer and values, reopen, and resolve the original ID before executing again. |

If an accepted command fails to update the resident graph, current facade reads, new writes and compaction return `redcore_operation_reopen_required`. Previously captured values retain their original revisions. The infallible access-mode and diagnostic surfaces (`is_writable`, `vector_designation_count` and raw resident reads through `engine`) describe the open handle or its resident materialization.

`lookup_operation` returns authoritative acceptance or absence on an exclusive native writer with a usable journal, including when the resident graph requires reopen. Readers and other backends return explicit errors. A same-ID retry checks its accepted digest **before** the expected basis. It returns the original receipt after later commits, reopen, history pruning or compaction. The index retains accepted keys and results for the life of this database history. Rejections allocate no receipt. Restoring an older file or independently forking a copy creates a different history and requires separate authority reconciliation. Browser, Node, hosted services and the physical-log adapter have separate qualification gates.

Use `Database::receive_command` when the sender can identify a message and its contents but only the receiver knows its current basis. It uses the same durable operation index and publication barrier. The first delivery evaluates on the current receiver value. The request digest binds the receiver-scoped operation ID, command name/version and canonical arguments. The reducer must check any ordering requirement, such as a previous source cursor, and publish the new cursor with its domain changes. Identical redelivery returns the original receipt. Reusing the ID with different arguments or switching between receiving and fixed-basis commands returns a conflict. A sender acknowledges delivery in its own transaction after the receiver accepts.

The [parts example](../examples/parts-catalog/README.md) checks reservation, stock, intent and retry through the public interface.
