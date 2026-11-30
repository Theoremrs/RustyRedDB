# Parts catalog

Run the parts and suppliers example from the repository root.

```sh
cargo run --locked -p parts-catalog -- parts.rr
```

Run the reservation scenario with a path for a new local database.

```sh
cargo run --locked -p parts-catalog --example reserve-part -- reservations.rr
```

The scenario starts with five bolts. Two requests each preview a reservation for
three against the same database basis. The first prepared command commits and
the second conflicts on its old basis. Requesting three again with a fresh
operation ID on the new basis fails the stock check. A preview leaves that ID
available. Submitting the request records the stock refusal and its original
reason without advancing the graph or emitting a fulfillment intent. A later
restock can satisfy a new request. A separate namespace can
then reserve one bolt using the same operation key as the first request. After reopening the
database, retrying the first request with its original basis recovers the
commit and result that recorded two bolts remaining. The current stock is one
bolt. Reusing the first operation ID with a different quantity conflicts.

`ReservePart` takes a part ID and a positive quantity. Its evaluator proposes
the inventory update, a reservation node, a fulfillment intent node, and the
serialized JSON result together. `Database::preview_command` evaluates against
the fixed value, runs graph preparation and checks the complete candidate. The
preview reports its basis, command version, digests, upserts and result.
`Database::commit_prepared_command` consumes the reviewed candidate. The same
native writer, basis and preparation policy are required for fresh acceptance.
One local commit records the graph updates and the original result. The
scenario ends with the intent stored as pending.

Version 1 hashes the UTF-8 part ID with a big-endian 64-bit byte-length prefix,
followed by the quantity as a big-endian 64-bit integer. The SHA-256 input starts
with the NUL-terminated tag `parts-catalog/reserve-part/arguments/v1`.
The two graph IDs use the same SHA-256 digest of the NUL-terminated tag
`parts-catalog/reservation/operation/v1` and the length-prefixed namespace and
key in that order. The reducer refuses any live node at either generated ID.

### Mirror the bolt stock into a second database

Run `cargo run -p parts-catalog --example mirror-stock -- catalog.rr stock-view.rr` after creating the source with the reservation example. The program creates or resumes a receiver-owned view of `part:bolt`. A stored quantity of zero means the part exists with no available stock. A null quantity means the part is absent. Both native files must be available for exclusive mounting.

The first run captures the part and its source cursor together. Later runs read whole committed transactions from that cursor. Each delivered update saves its output, cursor and receipt in one receiver transaction. If retention expires or a transaction exceeds the page budget, the program rebuilds from one point read in a later snapshot of the same source. A different source or a rewind requires an explicit choice of receiver. Each database can be reopened independently.
