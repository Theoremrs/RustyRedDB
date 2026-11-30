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

`RustyRed::open_portable_graph_snapshot` reads a complete canonical `.RR` from
an already selected, retained `LogFile`. It verifies the same identity block,
strict physical journal and root catalogs as the native point reader. Opening
is bounded by the source length and frame count, and each encoded frame must
fit inside the physical extent before allocation. A cumulative mount decode
budget charges declared decoded bytes before frame allocation, including
re-reads for duplicate frames, catalog checks and graph descriptors. Mount
reports the charged bytes. Existing frame, index and descriptor bounds also
apply. A retained point read uses the verified index and its own cumulative
chunk-byte limit. The caller owns
generation selection and must exclude mutation and reclamation for the
lifetime of the point reader.

Directory deployments stay a directory: `redcore.journal` plus whatever payload files that layout already used. `Database::migrate_journal` copies a journal into a new `.RR` file and leaves the source bytes unchanged. It does not migrate unrelated historical AOF distributions.

Compaction refuses a reachable set that omits the current catalog or any named root (`chunk_store_compaction_live_root_omitted`). It does not drop a root it cannot account for.

Temporary lock state is the flock, not a second authoritative file. Do not copy a file while a writer still has it open.

`object_store` is compiled with its `aws` feature because the history publisher names `AmazonS3Builder`. Create, open, query, and verify of a local file do not construct that client.

## Process-local chunk retention

An in-memory store or writable native journal can retain an admitted chunk for a named owner until a caller-supplied monotonic `RetainedChunkDeadline`. Native targets use the standard monotonic clock and browser targets use `web-time`. Clones of the same store share the pins. A retained read checks the owner, the deadline and the byte limit under the storage lock. The read fails after expiry even if another root or pin still retains the chunk. Unsupported backends refuse explicitly.

Each store admits up to 1,024 retained pins. Acquisition and compaction reclaim expired entries under the storage lock. At the limit, acquisition refuses without evicting active pins. Compaction preserves active pins.

Owners can release their pins early. The pins end when the store is closed and are never written to disk. Ordinary pending pins, keyed publication pins and transaction claims keep their independent lifetimes. Writers continue to use those publication pins until the outcome is known. A journal with an unresolved durability barrier requires reopening before compaction.

## Native accepted command records

Reliable commands add the optional catalog root `operations` on first acceptance. The existing graph, RedCore and applicable secondary roots plus the new index root use one conditional catalog publication. The existing header, graph commit preimage and graph record encodings remain format 1 where previously defined. Ordinary legacy operations preserve the named-root map.

The root is an existing ordered Prolly tree keyed by the canonical prefixed hash of the scoped operation. A leaf entry uses the existing node tag, a clear tombstone bit, and a hash of the receipt bytes. Each receipt begins with ASCII `rustyred.operation`, a zero byte and a version byte. Three raw 32-byte hashes follow (scoped key, request digest, accepted logical graph commit), then the big-endian u64 transaction number. Version 2 adds the original 32-byte sync root, big-endian u64 graph version and big-endian u64 write count at that position. Both versions finish with a big-endian u32 result length and that many result bytes. The result limit is 1 MiB. Version 1 remains readable and supplies its original acceptance without position fields.

Prepared graph commands and explicit no-ops write version 2 through the exclusively opened native `.RR` or directory journal. An explicit no-op advances the durable transaction and records a distinct logical commit with zero changed keys and no graph event. It keeps the installed tree and graph version. An initial no-op establishes an empty tree. A matching retry returns the original receipt before checking the current basis. The logical commit hash is independent of the receipt index, so a pruned historical graph can keep its original command receipt. Compaction walks the operation index and verifies each typed record. Compactors refuse journals with receipt versions they cannot read.

An embedded reducer may opt a deterministic domain-policy rejection into durable recording. The writer stores version 3 in the same operations tree through a conditional catalog publication. After the domain and version, version 3 stores the raw 32-byte scoped key and 32-byte request digest, a big-endian u16 code length and u32 message length, then both UTF-8 fields. Codes are 1–256 bytes and messages are at most 4096 bytes. This receipt has no graph transaction, logical commit or feed entry. `resolve_operation` gives the original acceptance or terminal rejection. Matching retries reuse that outcome and changed digests conflict. Malformed requests or transitions, stale bases and ordinary evaluation failures leave the identity unbound. Resolve uncertain publications on reopen. Fresh terminal rejection recording refuses paged v7 retention before staging any chunks, preserving the mounted file's existing rollback compatibility.

The scoped key and request preimages each start with an ASCII domain and a zero byte. Each remaining field has an unsigned 64-bit big-endian byte length followed by its exact bytes.

| Domain | Ordered fields |
| --- | --- |
| `rustyred.operation-key.v1` | UTF-8 file database ID, namespace, key |
| `rustyred.command-request.v1` | Raw scoped key hash, UTF-8 expected database ID, big-endian u64 expected transaction, optional raw logical commit, optional raw logical tree root, one-byte record codec version, UTF-8 reducer name, big-endian u32 reducer version, raw argument digest |

Absent hashes occupy zero-length fields. No receipt expiry, epoch reset, provider execution or cross-owner transaction is encoded. Older compaction walkers refuse the unknown root. Use a reader/writer that understands `operations` after the first command, and retain the accepted file and receipt history across any rollback. No automatic conversion of earlier databases is required.

The low-level graph engine supports the same `operations` index on an exclusively opened directory journal. The caller supplies the operation key and request fingerprint for its own database authority. The engine checks the active journal and directory lock identities before lookup. The file-scoped `Database` command API continues to use the native file's embedded database identity.

## Native RedCore retention compatibility

The journal frame format and native file header are independent of the RedCore state version. Standalone RedCore writes version 5 for newly created databases and reads versions 1 through 5. An existing version 7 database keeps its format on subsequent commits. Its fixed 104-byte descriptor replaces the inline mutation log after the optional logical history root. Version 6 remains reserved for the browser page-manifest format.

The version 7 descriptor stores the base transaction, base root, retained count, mutation index root, page count, decoded page byte total, first retained sequence, and first retained transaction, in that order. Unsigned integers are little-endian. Counts are u32, transaction and sequence positions and byte totals are u64, and roots are raw 32-byte hashes. The Prolly index uses `mutation/{transaction:016x}/{bucket:016x}` keys, with lowercase hexadecimal digits and 32 sequence positions per bucket. Each leaf names a page at the hash of its bytes. A page begins with domain 19 and version 1, followed by the existing inline log codec. The first page may retain a physical prefix that precedes the first retained position.

A native mount reconstructs at most 10,000 retained entries. Reads admit up to 8 MiB of decoded index chunks, 64 MiB per page, and 128 MiB plus 460,000 bytes across pages. Native compaction preserves the typed index and its pages after validating the complete retained window. Corrupt or missing retained data prevents mount and compaction. A cold point reader only decodes the descriptor because it reads individual graph records.

A version 7 commit writes newly retained pages, removes expired page keys and publishes the updated descriptor through the same catalog commit as the graph. Partial expiry preserves the oldest page until all its entries expire. Changes requested before a partially retained transaction report truncation. Failed staging and confirmed publication rollback leave the previously accepted retention window authoritative. If publication is indeterminate, reopen the journal before deciding which window was accepted. An index byte estimate normally covers the touched spines and triggers a bounded index reread when it reaches its limit. Version 7 retention compatibility applies to files with supported catalog roots and history codecs.

## Legacy graph request history

Native files can carry an older request index in the optional `by_request` field of their history root. The history root and its Prolly index use their existing encodings. Each index key is a canonical prefixed hash. A live node-tagged entry points to a receipt with domain 19 and version 1 followed by canonical JSON. The receipt records the original fingerprint, response bytes, transaction, logical tree root, graph version and write count. The receipt carries no indexed key or canonical command identity.

Standalone preserves this index when extending or restarting logical history. Compaction follows the typed index and receipt chunks even when the history containing the original graph revision has expired. The engine's mounted read API returns the original receipt through its legacy key. It has an 8 MiB index path budget and a 1 MiB response limit. Legacy receipt access observes the mounted view. Canonical commands continue to record acceptance in the `operations` catalog root.

### Raw History pack index, version 1

A namespace can store multiple uncompressed logical chunks in one immutable object. The manifest owner retains the SHA-256 address of a separate index. The existing content-addressed publisher stores both objects under its normal namespace prefix. Publishing an index does not advance a database revision.

| Bytes | Value |
| --- | --- |
| 0–7 | ASCII `RRPACKI` followed by the version byte `0x01` |
| 8–39 | Raw 32-byte SHA-256 of the complete physical pack |
| 40–43 | Little-endian unsigned 32-bit number of unique logical chunks |
| Next 40 bytes per entry | Raw 32-byte logical SHA-256 followed by its uncompressed length as a little-endian unsigned 64-bit integer |

Entries are strictly ordered by raw logical digest. The physical pack concatenates their original bytes in that same order, without separators or padding. An entry begins at the checked sum of all preceding lengths. An empty logical chunk is valid. An empty index, duplicate digest, unsupported version, or trailing index data is invalid. Readers verify the index digest before parsing and the individual logical digest after a bounded range read.

This profile admits up to 4,096 input chunks and 64 MiB per pack, including repeated inputs when enforcing the publisher's work budget. Identical duplicate inputs share one entry. The batch reader admits at most 64 chunk IDs and checks the entire requested byte budget before issuing a range request. A partial upload may leave unreferenced immutable objects. The manifest owner retains accepted objects and resolves publication separately.

### Guarded multipart copy

The opt-in native `history_object_store::S3GuardedMultipartPublisher` copies
by the expected SHA-256 address. Pin the source size, strong ETag and optional
version with `S3CompatibleChunkPublisher::pin_multipart_source`. Each source
range requests that exact version and ETag and checks both in the response.
The caller's byte budget and the 64 MiB History ceiling apply to the copy.
Sequential five-MiB ranges use one part buffer at a time and verify the full
digest before completing the destination upload.

The completion client signs `If-None-Match: *` and accepts only a multipart
completion request. The destination is verified by length and SHA-256 before
issuing a `MultipartCopyReceipt`. `committed_version` comes from a successful
completion and a subsequent verified read of that exact version, including when
the current version holds identical bytes. A retry or uncertain completion can
recover matching bytes as `AlreadyPresent` with content evidence only. Absence
leaves the publication outcome unresolved. The catalog owner remains responsible
for accepting the object into a catalog.

Before initiating a new upload, the publisher requests authenticated multipart
inventory for the exact destination key. It requests at most one entry and
refuses pending, truncated or unverifiable inventory. Inventory, initiation
and completion control responses are each capped at 16 KiB. Each initiation
uses a single request. A lost initiation reply
returns `InitiationUnresolved` and blocks new uploads in that publisher and its
clones. The destination can still be checked for existing verified content.
After owner loss a new publisher checks the same key's inventory before
attempting an upload. A missing destination and even temporarily empty
inventory cannot settle a request still in flight.

A source or completion failure attempts to abort its exact upload. If the
abort is unresolved, `CleanupUnresolved` returns a scope-bound upload handle
and any independently verified content evidence. A publisher reopened for the
same endpoint, bucket and prefix can retry `abort_upload` with that handle.
When a task is canceled after initiation, its publisher retains the exact
handle and holds new uploads until cleanup is confirmed. The next fresh attempt
returns that handle. Losing the publisher or process can leave an invisible
upload without a returned handle. The publisher leaves unknown uploads to the
provider's finite stale multipart expiry or an authorized operator's exact-ID
reconciliation.

Admit this profile only with an exclusive admission owner for the entire
prefix, a verified finite provider expiry for abandoned uploads, and qualified
conditional completion, version reads and multipart inventory on the deployed
account, region and origin. The owner must bound outstanding attempts across
keys and reconcile an uncertain predecessor before resuming admission. The
bounded list and initiation are distinct S3 requests, so independent publisher
instances need coordination by that owner. The disposable MinIO fixture
exercises exact-key inventory and abandoned upload expiry on an isolated
server. This evidence applies to the tested MinIO profile.

## Legacy cold records

The cold-store importer reads historical JSON objects and graph packs. The SHA-256-qualified files contain Zstandard records. The older flat files accept raw JSON or Zstandard. The reader caps each encoded record at 65 MiB and each decoded record and decoder window at 64 MiB, matching the native journal's chunk budgets. Legacy addresses and graph commitments are checked before importing a record. The original files remain available for rollback.

A v1 pack restore admits up to 1,024 distinct packs and 128 MiB of decoded input across the tip and its ancestors. Shared ancestors count once. Once validation succeeds, the importer publishes the entire ancestry in one object-index catalog update. An operator can choose higher limits with `DiskObjectStore::with_legacy_pack_restore_budget`. That setting retains the per-record limits and the maximum parent depth of 256.

A cold-store facade opened with a legacy directory requires bounded chunk reads for typed objects and packs. The backing store admits the catalog, its named roots, the object index and typed payloads before fetching their bytes. Backends without that capability return an explicit error.
