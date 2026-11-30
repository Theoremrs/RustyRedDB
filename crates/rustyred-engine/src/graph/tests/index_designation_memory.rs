use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use serde_json::json;

use crate::{InMemoryGraphStore, NodeRecord, RedCoreGraphStore};

const UNRELATED_RECORDS: usize = 24;
const PAYLOAD_BYTES: usize = 256 * 1024;
const ALLOCATION_BUDGET: usize = 64 * 1024;

thread_local! {
    static REQUESTED: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: allocations and frees are forwarded unchanged to the system. The
// counter uses allocation-free thread-local storage.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller supplies a valid layout.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: this pointer and layout came from the system allocator.
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller supplies the original allocation and a valid size.
        let pointer = unsafe { System.realloc(pointer, layout, size) };
        if !pointer.is_null() {
            record(size);
        }
        pointer
    }
}

fn record(size: usize) {
    let _ = REQUESTED.try_with(|count| {
        if let Some(bytes) = count.get() {
            count.set(Some(bytes.saturating_add(size)));
        }
    });
}

// Counts successful requests from this thread, including reallocations. The
// operation's setup and work on other test threads are outside the sample.
fn requested_bytes(operation: impl FnOnce()) -> usize {
    REQUESTED.with(|count| {
        assert_eq!(count.replace(Some(0)), None);
        operation();
        count.replace(None).unwrap()
    })
}

fn unrelated_records() -> impl Iterator<Item = NodeRecord> {
    (0..UNRELATED_RECORDS).map(|index| {
        NodeRecord::new(
            format!("other:{index}"),
            ["Other"],
            json!({ "payload": "x".repeat(PAYLOAD_BYTES) }),
        )
    })
}

#[test]
fn cached_memory_document_page_bounds_candidate_and_payload_allocations() {
    let mut store = InMemoryGraphStore::new();
    let long_id = "document".repeat(20);
    for number in 0..512 {
        store
            .upsert_node(NodeRecord::new(
                format!("{long_id}:{number:04}"),
                ["MemoryDocument"],
                json!({"tenant_slug": "a", "status": "active", "updated_at": format!("{number:04}")}),
            ))
            .unwrap();
    }
    for number in 512..536 {
        store
            .upsert_node(NodeRecord::new(
                format!("{long_id}:{number:04}"),
                ["MemoryDocument"],
                json!({
                    "tenant_slug": "a",
                    "status": "deleted",
                    "updated_at": format!("{number:04}"),
                    "content": "x".repeat(PAYLOAD_BYTES),
                }),
            ))
            .unwrap();
    }
    let expected_id = format!("{long_id}:0511");
    let query = crate::MemoryDocumentQuery::tenant("a").with_limit(1);
    store
        .try_memory_documents_by_updated_at(query.clone())
        .unwrap();
    let measure = |query| {
        requested_bytes(|| {
            let result = store.try_memory_documents_by_updated_at(query).unwrap();
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].id, expected_id);
        })
    };

    let status_page_bytes = measure(query.clone().with_status("active"));
    let all_statuses_page_bytes = measure(query);
    eprintln!("memory document page allocations status={status_page_bytes}B all_statuses={all_statuses_page_bytes}B");
    assert!(status_page_bytes <= ALLOCATION_BUDGET && all_statuses_page_bytes <= ALLOCATION_BUDGET);
}

#[test]
fn recovered_vector_designation_does_not_copy_unrelated_records() {
    let mut baseline = InMemoryGraphStore::new();
    for (id, embedding) in [("doc:a", [1, 0]), ("doc:b", [0, 1]), ("doc:gone", [1, 1])] {
        baseline
            .upsert_node(NodeRecord::new(
                id,
                ["Doc"],
                json!({ "embedding": embedding }),
            ))
            .unwrap();
    }
    let mut gone = baseline.get_node("doc:gone").unwrap().clone();
    gone.tombstone = true;
    baseline.upsert_node(gone).unwrap();

    let mut populated = baseline.clone();
    for node in unrelated_records() {
        populated.upsert_node(node).unwrap();
    }
    let owned_snapshot_bytes = requested_bytes(|| {
        assert_eq!(populated.snapshot().nodes.len(), 3 + UNRELATED_RECORDS);
    });
    assert!(owned_snapshot_bytes >= UNRELATED_RECORDS * PAYLOAD_BYTES);

    let baseline_bytes = requested_bytes(|| {
        baseline
            .install_vector_designation("Doc", "embedding", 2)
            .unwrap();
    });
    let populated_bytes = requested_bytes(|| {
        populated
            .install_vector_designation("Doc", "embedding", 2)
            .unwrap();
    });
    eprintln!(
        "vector install requested {baseline_bytes} bytes without unrelated records and {populated_bytes} with them; owned snapshot requested {owned_snapshot_bytes}"
    );
    assert!(
        populated_bytes.saturating_sub(baseline_bytes) < ALLOCATION_BUDGET,
        "unrelated records increased designation allocations from {baseline_bytes} to {populated_bytes} bytes"
    );

    assert_eq!(
        populated
            .vector_index_shape("Doc", "embedding")
            .unwrap()
            .point_count,
        2
    );
    assert_eq!(
        populated
            .vector_search(Some("Doc"), "embedding", &[0.0, 1.0], 1)
            .unwrap()[0]
            .0,
        "doc:b"
    );
}

#[test]
fn repeated_ordered_designation_leaves_the_graph_and_transaction_unchanged() {
    let mut graph = RedCoreGraphStore::memory();
    graph
        .upsert_node(NodeRecord::new("doc:a", ["Doc"], json!({ "score": 2 })))
        .unwrap();
    for node in unrelated_records() {
        graph.upsert_node(node).unwrap();
    }
    graph.designate_ordered_property("Doc", "score").unwrap();
    let first = graph.status();

    let repeat_bytes = requested_bytes(|| {
        graph.designate_ordered_property("Doc", "score").unwrap();
    });
    eprintln!("repeat ordered designation requested {repeat_bytes} bytes");
    assert!(
        repeat_bytes < ALLOCATION_BUDGET,
        "repeat requested {repeat_bytes} bytes"
    );
    assert_eq!(graph.status().last_txn_id, first.last_txn_id);
    assert_eq!(graph.status().graph_version, first.graph_version);
    assert_eq!(graph.ordered_designations().len(), 1);
}

#[test]
fn relational_discovery_and_id_reads_leave_cold_payloads_borrowed() {
    use crate::{AccessMethodRegistry, EdgeRecord, GraphRead, RelationalLens};

    fn measure(payload_bytes: usize) -> (usize, usize) {
        let mut graph = RedCoreGraphStore::memory();
        graph
            .upsert_node(NodeRecord::new("hot", ["Item"], json!({"score": 7})))
            .unwrap();
        graph
            .upsert_node(NodeRecord::new(
                "cold",
                ["ArchiveEntry"],
                json!({
                    "body": "x".repeat(payload_bytes), "nested": ["y".repeat(payload_bytes)]
                }),
            ))
            .unwrap();
        graph
            .upsert_edge(EdgeRecord::new(
                "cold-edge",
                "hot",
                "Link",
                "cold",
                json!({"body": "z".repeat(payload_bytes)}),
            ))
            .unwrap();
        let mut expected_nodes = Vec::new();
        let mut expected_edges = Vec::new();
        let owned = requested_bytes(|| {
            expected_nodes.extend(graph.live_node_records().into_iter().map(|node| node.id));
            expected_edges.extend(graph.live_edge_records().into_iter().map(|edge| edge.id));
            expected_nodes.sort();
            expected_edges.sort();
        });
        let borrowed = requested_bytes(|| {
            let lens =
                RelationalLens::from_graph_with_access_methods(&graph, AccessMethodRegistry::new())
                    .unwrap();
            assert_eq!(lens.relation("nodes").unwrap().row_ids(), expected_nodes);
            assert_eq!(lens.relation("edges").unwrap().row_ids(), expected_edges);
            let archive = lens.relation("archive_entry").unwrap();
            assert!(archive
                .schema
                .columns
                .iter()
                .any(|column| column.name == "body"));
            assert!(!archive
                .schema
                .columns
                .iter()
                .any(|column| column.name == "nested"));
            assert_eq!(
                lens.relation("item")
                    .unwrap()
                    .get("hot")
                    .unwrap()
                    .properties["score"],
                7
            );
        });
        (borrowed, owned)
    }

    let (small, _) = measure(1);
    let (large, owned) = measure(1024 * 1024);
    assert!(owned >= 3 * 1024 * 1024);
    eprintln!("relational discovery, ids and hot lookup allocated {small} / {large} bytes (owned enumeration requested {owned})");
    assert!(large.saturating_sub(small) < ALLOCATION_BUDGET);
}

#[test]
fn indexed_relational_query_allocations_follow_matching_rows() {
    use crate::{
        execute_query, Predicate, Projection, QueryIr, QueryRelation, RelationalLens, ScalarValue,
    };

    fn measure(cold_rows: usize) -> usize {
        let mut graph = InMemoryGraphStore::new();
        graph
            .upsert_node(NodeRecord::new(
                "hot",
                ["Item"],
                json!({"owner": "mine", "kind": "hot"}),
            ))
            .unwrap();
        for row in 0..cold_rows {
            graph
                .upsert_node(NodeRecord::new(
                    format!("cold-{row}"),
                    ["Item"],
                    json!({"owner": "theirs", "kind": "cold"}),
                ))
                .unwrap();
        }
        let lens = RelationalLens::bind(&graph).unwrap();
        let query = QueryIr {
            relations: vec![QueryRelation {
                alias: "i".into(),
                relation: "item".into(),
                predicates: vec![
                    Predicate::Equals {
                        column: "owner".into(),
                        value: ScalarValue::String("mine".into()),
                    },
                    Predicate::Equals {
                        column: "kind".into(),
                        value: ScalarValue::String("hot".into()),
                    },
                ],
            }],
            projection: vec![Projection {
                alias: "i".into(),
                column: "id".into(),
            }],
            ..Default::default()
        };
        requested_bytes(|| {
            let result = execute_query(&lens, query).unwrap();
            assert_eq!(result.rows.len(), 1);
            assert_eq!(result.rows[0].values["i.id"].as_str(), Some("hot"));
            assert!(result.trace.used_roaring_bitmaps);
            assert_eq!(result.trace.full_relation_scans, 0);
            assert_eq!(result.trace.bitmap_intersections, 1);
        })
    }

    let small = measure(16);
    let large = measure(2048);
    eprintln!("two-filter indexed query allocated {small} / {large} bytes");
    assert!(large.saturating_sub(small) < ALLOCATION_BUDGET);
}

#[test]
fn scoped_relational_index_build_visits_only_selected_row_bodies() {
    use crate::{
        execute_query, Predicate, Projection, QueryIr, QueryRelation, RelationalLens, ScalarValue,
    };

    fn query(relation: &str, tag: &str) -> QueryIr {
        QueryIr {
            relations: vec![QueryRelation {
                alias: "r".into(),
                relation: relation.into(),
                predicates: vec![Predicate::Equals {
                    column: "tag".into(),
                    value: ScalarValue::String(tag.into()),
                }],
            }],
            projection: vec![Projection {
                alias: "r".into(),
                column: "id".into(),
            }],
            ..Default::default()
        }
    }

    let measure = |size| {
        let mut graph = InMemoryGraphStore::new();
        graph
            .upsert_node(NodeRecord::new("hot", ["Active"], json!({"tag":"yes"})))
            .unwrap();
        graph
            .upsert_node(NodeRecord::new(
                "cold",
                ["ArchiveEntry"],
                json!({"tag":"other", "body":"x".repeat(size)}),
            ))
            .unwrap();
        requested_bytes(|| {
            let lens =
                RelationalLens::for_relations(&graph, &["Active".into(), "active".into()]).unwrap();
            let result = execute_query(&lens, query("active", "yes")).unwrap();
            assert_eq!(result.rows[0].values["r.id"].as_str(), Some("hot"));
            assert_eq!(result.trace.full_relation_scans, 0);
            assert!(lens.relation("archive_entry").is_some());
        })
    };
    let small = measure(1);
    let large = measure(3 * 1024 * 1024);
    eprintln!("scoped index open and query allocated {small} / {large} bytes");
    assert!(large.saturating_sub(small) < ALLOCATION_BUDGET);

    let mut graph = InMemoryGraphStore::new();
    graph
        .upsert_node(NodeRecord::new(
            "shared",
            ["Active", "Archive"],
            json!({"tag":"old"}),
        ))
        .unwrap();
    let mut lens = RelationalLens::for_relations(graph, &["active".into()]).unwrap();
    let other = execute_query(&lens, query("archive", "old")).unwrap();
    assert_eq!(other.trace.full_relation_scans, 1);
    assert_eq!(other.rows[0].values["r.id"].as_str(), Some("shared"));
    {
        let mut graph = lens.graph_mut();
        graph
            .upsert_node(NodeRecord::new(
                "shared",
                ["Active", "Archive"],
                json!({"tag":"new"}),
            ))
            .unwrap();
    }
    assert!(execute_query(&lens, query("active", "old"))
        .unwrap()
        .rows
        .is_empty());
    let fresh = execute_query(&lens, query("active", "new")).unwrap();
    assert_eq!(fresh.trace.full_relation_scans, 0);
    assert_eq!(fresh.rows[0].values["r.id"].as_str(), Some("shared"));
    let mut row = lens.relation("archive").unwrap().get("shared").unwrap();
    row.values
        .insert("tag".into(), ScalarValue::String("updated".into()));
    row.properties["tag"] = json!("updated");
    lens.upsert_row(row).unwrap();
    let updated = execute_query(&lens, query("active", "updated")).unwrap();
    assert_eq!(updated.trace.full_relation_scans, 0);
    assert_eq!(updated.rows[0].values["r.id"].as_str(), Some("shared"));
    assert!(execute_query(&lens, query("active", "new"))
        .unwrap()
        .rows
        .is_empty());
}

#[test]
fn limited_node_queries_borrow_their_candidate_ids() {
    use crate::NodeQuery;

    fn measure(unrelated: usize) -> [usize; 3] {
        let mut graph = InMemoryGraphStore::new();
        for index in 0..=unrelated {
            let mut record =
                NodeRecord::new(format!("row-{index:04}"), ["Item"], Default::default());
            record.properties["owner"] = if index == 0 { "selected" } else { "other" }.into();
            graph.upsert_node(record).unwrap();
        }
        [
            NodeQuery::default().with_limit(1),
            NodeQuery::label("Item").with_limit(1),
            NodeQuery::label("Item")
                .with_property("owner", "selected".into())
                .with_limit(1),
        ]
        .map(|query| {
            requested_bytes(|| {
                let rows = graph.query_nodes(query);
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].id, "row-0000");
            })
        })
    }

    let small = measure(16);
    let large = measure(2048);
    eprintln!("one-row queries allocated {small:?} / {large:?} bytes");
    for (small, large) in small.into_iter().zip(large) {
        assert!(
            large <= small + 4096,
            "candidate allocation grew from {small} to {large}"
        );
    }
}
