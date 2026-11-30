include!("tests/foundation.rs");
include!("tests/durability.rs");
include!("tests/indexes_and_ttl.rs");
include!("tests/live_substrate.rs");
include!("tests/rr_file.rs");
include!("tests/browser_storage.rs");
include!("tests/rr_migration.rs");

#[path = "tests/index_designation_memory.rs"]
mod index_designation_memory;
