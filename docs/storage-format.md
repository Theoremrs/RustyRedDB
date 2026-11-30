# Storage format

A native database is one file.

- Magic: `THEORRDB` (8 bytes)
- Header length: 4096
- Format version: 1
- Capability version: 1
- Body: the same journal frame stream as `redcore.journal`, starting at offset 4096

`Database::create` writes that file and composes `RedCoreGraphStore` over its chunk store. The graph, its catalog, and content-addressed payloads live in the file. After every writable handle is dropped, copying the file copies the database.

The writer claim is an `flock` on the file plus an in-process owner. A clone of the chunk-store `Arc` keeps the claim. Read-only opens use `ScanMode::ReadOnly` and do not truncate a torn tail. Writable opens repair a torn tail. A second writable open returns `rr_writer_held`.

Reads are pinned to the catalog recovered at open. They are not a live view of another process's later commits.

Directory deployments stay a directory: `redcore.journal` plus whatever payload files that layout already used. `Database::migrate_journal` copies a journal into a new `.RR` file and leaves the source bytes unchanged. It does not migrate unrelated historical AOF distributions.

Compaction refuses a reachable set that omits the current catalog or any named root (`chunk_store_compaction_live_root_omitted`). It does not drop a root it cannot account for.

Temporary lock state is the flock, not a second authoritative file. Do not copy a file while a writer still has it open.

`object_store` is compiled with its `aws` feature because the history publisher names `AmazonS3Builder`. Create, open, query, and verify of a local file do not construct that client.

## Legacy cold records

The cold-store importer reads historical JSON objects and graph packs. The SHA-256-qualified files contain Zstandard records. The older flat files accept raw JSON or Zstandard. The reader caps each encoded record at 65 MiB and each decoded record and decoder window at 64 MiB, matching the native journal's chunk budgets. Legacy addresses and graph commitments are checked before importing a record. The original files remain available for rollback.

A v1 pack restore admits up to 1,024 distinct packs and 128 MiB of decoded input across the tip and its ancestors. Shared ancestors count once. Once validation succeeds, the importer publishes the entire ancestry in one object-index catalog update. An operator can choose higher limits with `DiskObjectStore::with_legacy_pack_restore_budget`. That setting retains the per-record limits and the maximum parent depth of 256.

A cold-store facade opened with a legacy directory requires bounded chunk reads for typed objects and packs. The backing store admits the catalog, its named roots, the object index and typed payloads before fetching their bytes. Backends without that capability return an explicit error.
