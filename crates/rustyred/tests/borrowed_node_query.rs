use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;

use rustyred::{Database, NodeRecord};
use serde_json::json;

const BODY_BYTES: usize = 256 * 1024;

thread_local! {
    static BODY_ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: allocation requests are forwarded unchanged. The test counts large
// allocations on the query's calling thread using allocation-free storage.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_body_allocations(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_body_allocations(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_body_allocations(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn count_body_allocations(size: usize) {
    if size >= BODY_BYTES {
        let _ = BODY_ALLOCATIONS.try_with(|counter| {
            if let Some(count) = counter.get() {
                counter.set(Some(count + 1));
            }
        });
    }
}

fn measure<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    assert_eq!(
        BODY_ALLOCATIONS.with(|counter| counter.replace(Some(0))),
        None
    );
    let result = operation();
    let allocations = BODY_ALLOCATIONS
        .with(|counter| counter.replace(None))
        .unwrap();
    (result, allocations)
}

#[test]
fn node_queries_do_not_copy_unprojected_properties() {
    let mut db = Database::in_memory();
    for (scope, rank) in [("a", 3), ("a", 2), ("a", 1), ("a", 0), ("b", 9)] {
        db.upsert_node(NodeRecord::new(
            format!("{scope}:{rank}"),
            ["Item"],
            json!({
                "scope": scope,
                "rank": rank,
                "name": format!("item-{rank}"),
                "body": "x".repeat(BODY_BYTES),
            }),
        ))
        .unwrap();
    }
    let expired = NodeRecord::new(
        "a:expired",
        ["Item"],
        json!({"scope": "a", "rank": 9, "_ttl_expires_at_ms": 1}),
    );
    db.upsert_node(expired).unwrap();
    let params = BTreeMap::from([("scope".to_owned(), json!("a"))]);

    let (aggregate, allocations) = measure(|| {
        db.query(
            "MATCH (n:Item {scope: $scope}) WHERE n.rank >= 1 RETURN count(n) AS total, sum(n.rank) AS sum",
            &params,
        )
        .unwrap()
    });
    assert_eq!(aggregate.columns, ["total", "sum"]);
    assert_eq!(aggregate.rows, vec![vec![json!(3), json!(6)]]);
    assert!(!aggregate.truncated);
    assert_eq!(allocations, 0, "aggregate copied unprojected properties");

    let (projection, allocations) = measure(|| {
        db.query(
            "MATCH (n:Item {scope: $scope}) WHERE n.rank >= 1 RETURN n.name AS name ORDER BY n.rank DESC SKIP 1 LIMIT 2",
            &params,
        )
        .unwrap()
    });
    assert_eq!(projection.columns, ["name"]);
    assert_eq!(
        projection.rows,
        vec![vec![json!("item-2")], vec![json!("item-1")]]
    );
    assert!(!projection.truncated);
    assert_eq!(allocations, 0, "projection copied unprojected properties");

    let whole_body = db
        .query(
            "MATCH (n:Item {scope: $scope, rank: 3}) RETURN n.body AS body",
            &params,
        )
        .unwrap();
    assert_eq!(whole_body.rows, vec![vec![json!("x".repeat(BODY_BYTES))]]);
}

#[cfg(unix)]
#[test]
fn reopened_query_reads_the_new_revision_while_a_cold_value_retains_the_old_one() {
    use rustyred::{DatabaseValue, GraphMutation, GraphMutationBatch};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parts.RR");
    let part = |id: &str, stock: u64| {
        NodeRecord::new(
            id,
            ["Part"],
            json!({"stock": stock, "description": "x".repeat(BODY_BYTES)}),
        )
    };
    let mut db = Database::create(&path).unwrap();
    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(part("widget", 2)),
        GraphMutation::NodeUpsert(part("spare", 3)),
    ]))
    .unwrap();
    let first_basis = db.value().unwrap().basis().clone();
    drop(db);
    let first = DatabaseValue::open_read_only(&path).unwrap();
    assert_eq!(first.basis(), &first_basis);

    let mut db = Database::open(&path).unwrap();
    db.upsert_node(part("widget", 7)).unwrap();
    let second_basis = db.value().unwrap().basis().clone();
    assert_eq!(second_basis.revision(), first_basis.revision() + 1);
    drop(db);

    let db = Database::open_read_only(&path).unwrap();
    let (result, allocations) = measure(|| {
        db.query(
            "MATCH (p:Part) RETURN count(p) AS parts, sum(p.stock) AS stock",
            &BTreeMap::new(),
        )
        .unwrap()
    });
    assert_eq!(result.columns, ["parts", "stock"]);
    assert_eq!(result.rows, vec![vec![json!(2), json!(10)]]);
    assert!(!result.truncated);
    assert_eq!(
        allocations, 0,
        "reopened query copied unselected descriptions"
    );
    drop(db);

    let second = DatabaseValue::open_read_only(&path).unwrap();
    assert_eq!(second.basis(), &second_basis);
    assert_eq!(
        second.get_node("widget").unwrap().unwrap().properties["stock"],
        7
    );
    assert_eq!(
        first.get_node("widget").unwrap().unwrap().properties["stock"],
        2
    );
    assert_eq!(first.basis(), &first_basis);
}
