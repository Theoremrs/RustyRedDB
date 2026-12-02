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

#[test]
fn selective_filter_over_candidate_budget_does_not_report_empty_untruncated() {
    use rustyred::{ErrorKind, GraphMutation, GraphMutationBatch};

    let mut db = Database::in_memory();
    let batch = GraphMutationBatch::new((0..=10_001usize).map(|rank| {
        GraphMutation::NodeUpsert(NodeRecord::new(
            format!("item-{rank:05}"),
            ["Item"],
            json!({ "rank": rank }),
        ))
    }));
    db.mutate(batch).unwrap();
    let params = BTreeMap::new();

    for query in [
        "MATCH (n:Item) WHERE n.rank > 10000 RETURN n.rank",
        "MATCH (n:Item) WHERE n.rank > 10000 RETURN count(n) AS total, sum(n.rank) AS sum",
        "MATCH (n:Item) WHERE n.rank >= 9998 RETURN n.rank ORDER BY n.rank DESC",
    ] {
        let err = db.query(query, &params).expect_err(&format!(
            "over-budget selective filter `{query}` must refuse incomplete coverage instead of returning empty + untruncated"
        ));
        assert_eq!(err.kind, ErrorKind::Query, "query: {query}");
        assert_eq!(err.code, "exactness_budget_exceeded", "query: {query}");
    }

    let complete_projection = db
        .query_with_limit(
            "MATCH (n:Item) WHERE n.rank > 10000 RETURN n.rank",
            &params,
            10_002,
        )
        .unwrap();
    assert_eq!(complete_projection.rows, vec![vec![json!(10_001)]]);
    assert!(!complete_projection.truncated);

    let complete_aggregate = db
        .query_with_limit(
            "MATCH (n:Item) WHERE n.rank > 10000 RETURN count(n) AS total, sum(n.rank) AS sum",
            &params,
            10_002,
        )
        .unwrap();
    assert_eq!(complete_aggregate.rows, vec![vec![json!(1), json!(10_001)]]);
    assert!(!complete_aggregate.truncated);

    let complete_ordered = db
        .query_with_limit(
            "MATCH (n:Item) WHERE n.rank >= 9999 RETURN n.rank ORDER BY n.rank DESC",
            &params,
            10_002,
        )
        .unwrap();
    assert_eq!(
        complete_ordered.rows,
        vec![vec![json!(10_001)], vec![json!(10_000)], vec![json!(9_999)]]
    );
    assert!(!complete_ordered.truncated);
}

#[test]
fn selective_filter_budget_boundary_preserves_borrowed_zero_copy() {
    use rustyred::{ErrorKind, GraphMutation, GraphMutationBatch};

    let mut db = Database::in_memory();
    let batch = GraphMutationBatch::new((0..10_000usize).map(|rank| {
        let props = if matches!(rank, 0 | 5_000 | 9_998 | 9_999) {
            json!({ "rank": rank, "description": "x".repeat(BODY_BYTES) })
        } else {
            json!({ "rank": rank })
        };
        GraphMutation::NodeUpsert(NodeRecord::new(format!("item-{rank:05}"), ["Item"], props))
    }));
    db.mutate(batch).unwrap();
    let params = BTreeMap::new();

    // Exactly at budget (10,000 candidates): complete, exact, and zero >=256 KiB copies.
    let (projection, allocations) = measure(|| {
        db.query("MATCH (n:Item) WHERE n.rank > 9998 RETURN n.rank", &params)
            .unwrap()
    });
    assert_eq!(projection.rows, vec![vec![json!(9_999)]]);
    assert!(!projection.truncated);
    assert_eq!(allocations, 0, "at-budget projection copied descriptions");

    let (empty, allocations) = measure(|| {
        db.query("MATCH (n:Item) WHERE n.rank > 10000 RETURN n.rank", &params)
            .unwrap()
    });
    assert!(empty.rows.is_empty());
    assert!(!empty.truncated);
    assert_eq!(allocations, 0, "at-budget empty filter copied descriptions");

    let (aggregate, allocations) = measure(|| {
        db.query(
            "MATCH (n:Item) WHERE n.rank >= 9998 RETURN count(n) AS total, sum(n.rank) AS sum",
            &params,
        )
        .unwrap()
    });
    assert_eq!(aggregate.rows, vec![vec![json!(2), json!(19_997)]]);
    assert!(!aggregate.truncated);
    assert_eq!(allocations, 0, "at-budget aggregate copied descriptions");

    let (ordered, allocations) = measure(|| {
        db.query(
            "MATCH (n:Item) WHERE n.rank >= 9998 RETURN n.rank ORDER BY n.rank DESC",
            &params,
        )
        .unwrap()
    });
    assert_eq!(ordered.rows, vec![vec![json!(9_999)], vec![json!(9_998)]]);
    assert!(!ordered.truncated);
    assert_eq!(allocations, 0, "at-budget ordering copied descriptions");

    // One beyond budget (10,001 candidates): refuses without copying unselected descriptions.
    db.upsert_node(NodeRecord::new(
        "item-10000",
        ["Item"],
        json!({ "rank": 10_000, "description": "x".repeat(BODY_BYTES) }),
    ))
    .unwrap();
    for query in [
        "MATCH (n:Item) WHERE n.rank > 9999 RETURN n.rank",
        "MATCH (n:Item) WHERE n.rank > 10000 RETURN n.rank",
        "MATCH (n:Item) WHERE n.rank >= 9999 RETURN count(n) AS total, sum(n.rank) AS sum",
        "MATCH (n:Item) WHERE n.rank >= 9999 RETURN n.rank ORDER BY n.rank DESC",
    ] {
        let (outcome, allocations) = measure(|| db.query(query, &params));
        let err = outcome.expect_err(&format!("one-beyond-budget `{query}` must refuse"));
        assert_eq!(err.kind, ErrorKind::Query, "query: {query}");
        assert_eq!(err.code, "exactness_budget_exceeded", "query: {query}");
        assert_eq!(
            allocations, 0,
            "one-beyond-budget `{query}` copied unselected descriptions"
        );
    }
}
