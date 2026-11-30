# @rustyreddb/browser

Embedded Rusty Red for the browser. A `Database` is one graph in this origin's private file system (OPFS), held by a dedicated worker the package starts. There is no server.

```js
import { open } from '@rustyreddb/browser'

const db = await open('notes')
await db.mutate({
  upsertNodes: [{ id: 'note:a', labels: ['Note'], properties: { title: 'Garden' } }],
})
const stop = db.subscribe({ method: 'queryNodes', args: { label: 'Note' } }, (notes) => {
  console.log(notes.length) // now, and again after a commit that changes the result
})
await db.query('MATCH (n:Note) RETURN n.title AS title') // { columns, rows, truncated }
stop()
await db.close()
```

Every call returns a promise. A failure rejects with a `RustyRedError` whose `code` is the database's stable error code, such as `cypher_write_unsupported` or `database_closed`.

- `mutate(batch)` commits one batch atomically. Deletes apply before upserts, and deleting a node deletes its edges.
- `getNode`, `getEdge`, `queryNodes` (label, property equality, a string prefix in byte order) and `neighbors` read the graph directly.
- `getNodeProperty(id, property)` reports `nodeMissing`, `fieldMissing`, `null` or `value`. A value carries `canonicalJson` text in the `rustyred.graph-json.v1` codec. Non-object properties return `property_container_not_object`.
- `query(cypher, params)` runs the read-only Cypher dialect described in `docs/api-contract.md`.
- `subscribe(read, next)` keeps one of those reads current. The worker runs every subscribed read again after each commit and calls `next` only when the result differs.
- `inMemory()` gives a graph with no file. `remove(name)` deletes a database that is not open.

The names and shapes are those of `@rustyreddb/node`, made asynchronous.

## What it does not do

- **One page holds the file.** The browser gives one exclusive handle to a database's file, so a second plain `open` of the same name, in this tab or another, rejects with `chunk_store_browser_storage` until the first is closed. Open with `shared: true` to use one database from several pages; see below.
- **No full-text search.** `designateFulltext` and `fulltextSearch` are the Node binding's. The engine's index is built with Tantivy, whose default features do not build for `wasm32-unknown-unknown`.
- **No `compact()`, so the file only grows.** The engine's browser store refuses reclamation: OPFS has no atomic rename to replace the file with. Measured in Chromium over 200 small nodes, each one-node commit added about 7 KB with `controlEvents` and `keepHistory` off, and about 100 KB with both on. Open with both off for data that is rewritten often.
- **Projection storage.** `open()` uses the browser's `redcore.chunks` format. Canonical `.RR` files have a separate read-only snapshot binding below.

It needs a browser with OPFS synchronous access handles in workers.

## Several pages, one database

```js
const db = await open('notes', { shared: true })
```

Every page of the origin that opens a name this way uses one database. The page that holds the Web Lock for the name opens the file and answers the others over a `BroadcastChannel`; a write from any page reaches every page's subscriptions. When that page closes the database, or its tab goes, the next page in the lock's queue opens the file and the others send again what had not been answered and what they keep subscribed. `db.owner` says whether this page holds the file now.

A call the last holder committed but did not get to answer is made again by the next. A batch of upserts and deletes commits the same state the second time.

## Bundlers

The client starts its worker with `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`, which Vite and webpack 5 follow. To make the worker yourself, pass it, or a function that makes it: `open('notes', { worker: () => new Worker(...) })`, running `@rustyreddb/browser/worker`. A shared database makes its worker only when this page comes to hold the file, so give it the function. To serve the wasm module from somewhere else, pass `wasm`.

## Read an existing canonical snapshot

In a dedicated worker, import the optional canonical reader and initialize its
Wasm module.

```js
import init, { CanonicalSnapshot } from '@rustyreddb/browser/canonical'

await init()
const snapshot = await CanonicalSnapshot.openExisting('snapshots', 'notes.RR', JSON.stringify({
  sourceBytes: 1 << 20,
  frames: 256,
  mountDecodeBytes: 4 << 20,
  stateBytes: 64 << 10,
  pointBytes: 64 << 10,
}))
try {
  console.log(JSON.parse(snapshot.getNode('note:a')))
} finally {
  snapshot.free()
}
```

Supply the explicit OPFS directory and filename of the complete, quiescent
canonical `.RR` or immutable export. The reader acquires and retains the
existing file's exclusive sync access handle. An absent path remains absent.
Keep the generation selected for the reader's lifetime.

The limit keys are `sourceBytes`, `frames`, `mountDecodeBytes`, `stateBytes`
and `pointBytes`. `basis()` returns the database and physical, catalog, logical
and payload roots as JSON text. It also reports the `mountDecodedBytes`
charged during open. `getNode(id)` returns one node or JSON `null`.

The mount checks source size and frame count and charges each frame's declared
decoded bytes before payload allocation or decompression. Re-reading a frame to
validate a duplicate, catalog, or graph descriptor consumes the same mount
budget. Subsequent point reads use the captured index and their separate
cumulative point limit.

The browser oracle can include this profile by installing TypeScript 5.9.3
alongside Playwright and setting `RUSTYRED_CANONICAL_FIXTURE` to the disposable
file produced by `cargo run --locked -p rustyred-wasm
--example canonical_snapshot_fixture -- /path/to/fixture.RR` before running
`npm run oracle`. The oracle packs and installs the npm package into a
temporary consumer and resolves the canonical entry there.

## Building

```text
npm run build      # cargo build for wasm32-unknown-unknown, then wasm-bindgen into ./pkg
npm run oracle     # runs the database in headless Chromium: a page reload, and three pages sharing one
```

The build needs Rust 1.96.1 with the `wasm32-unknown-unknown` target and `wasm-bindgen-cli` 0.2.127, the version the workspace pins. The oracle needs Playwright with a Chromium it can launch.
