use std::collections::BTreeSet;
use std::path::Path;

use rustyred::engine::{GraphResidency, VectorSearchBackend, VectorSearchCoverage};
use rustyred::{Database, GraphMutation, GraphMutationBatch, NodeRecord};
use serde_json::json;

const LABEL: &str = "SearchPoint";
const PROPERTY: &str = "embedding";
const QUERY: [f32; 2] = [1.0, 0.0];

fn point(index: usize) -> NodeRecord {
    let y = if index == 0 {
        0.0
    } else {
        (index.min(31) + 1) as f32
    };
    NodeRecord::new(
        format!("point:{index:04}"),
        [LABEL],
        json!({ "embedding": [1.0, y] }),
    )
}

fn seed(path: &Path, count: usize) -> Database {
    let mut db = Database::create(path).unwrap();
    db.designate_vector(LABEL, PROPERTY, QUERY.len()).unwrap();
    db.mutate(GraphMutationBatch::new(
        (0..count).map(|index| GraphMutation::NodeUpsert(point(index))),
    ))
    .unwrap();
    db
}

#[test]
fn native_ann_tracks_accepted_retractions_and_generation_replacement() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("vectors.rr");
    let mut db = seed(&path, 80);
    let first = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert!(first.approximate);
    assert_eq!(first.coverage, VectorSearchCoverage::DesignatedIndex);
    assert_eq!(first.search.work.backend, VectorSearchBackend::Turbovec);
    assert_eq!(first.search.work.indexed_points, 80);
    assert_eq!(first.fence.graph_high_water, db.engine().sync_cursor());
    let deleted = db.engine().get_node("point:0000").unwrap().unwrap();
    let retracted = db.engine().get_node("point:0001").unwrap().unwrap();
    let direct = BTreeSet::from([deleted.id.clone(), retracted.id.clone()]);
    let before = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 2, Some(&direct), Some(first.fence))
        .unwrap();
    assert_eq!(before.search.hits.len(), 2);

    db.mutate(GraphMutationBatch::new([
        GraphMutation::NodeDelete(deleted.id.clone()),
        GraphMutation::NodeUpsert(NodeRecord::new(retracted.id.clone(), [LABEL], json!({}))),
    ]))
    .unwrap();
    db.engine_mut().unwrap().readmit_node(retracted).unwrap();
    let exact_live = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 2, Some(&direct), None)
        .unwrap();
    assert!(exact_live.search.hits.is_empty());
    let stale = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, Some(first.fence))
        .unwrap_err();
    assert_eq!(stale.code, "vector_index_basis_changed");
    assert_eq!(stale.cursor, Some(db.engine().sync_cursor()));
    let current = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert_eq!(current.fence.generation(), first.fence.generation());
    assert!(current.fence.graph_high_water.txn_id > first.fence.graph_high_water.txn_id);
    assert!(current.approximate);
    assert_eq!(current.search.work.indexed_points, 78);
    assert!(current
        .search
        .hits
        .iter()
        .all(|(id, _)| !direct.contains(id)));

    let mut future = current.fence;
    future.graph_high_water.txn_id += 1;
    assert_eq!(
        db.engine()
            .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, Some(future))
            .unwrap_err()
            .code,
        "vector_index_lag"
    );
    db.engine_mut()
        .unwrap()
        .clear_vector_property(LABEL, PROPERTY)
        .unwrap();
    db.designate_vector(LABEL, PROPERTY, QUERY.len()).unwrap();
    let replaced = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert_ne!(replaced.fence.generation(), current.fence.generation());
    assert_eq!(
        db.engine()
            .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, Some(current.fence))
            .unwrap_err()
            .code,
        "vector_index_generation_changed"
    );

    drop(db);
    let db = Database::open(&path).unwrap();
    let reopened = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert_eq!(
        reopened.fence.graph_high_water,
        replaced.fence.graph_high_water
    );
    assert_ne!(reopened.fence.generation(), replaced.fence.generation());
    assert_eq!(reopened.search.work.indexed_points, 78);
    assert!(reopened
        .search
        .hits
        .iter()
        .all(|(id, _)| !direct.contains(id)));
}

#[test]
fn cold_eviction_draws_back_coverage_and_old_records_cannot_reenter_current_ann() {
    let directory = tempfile::tempdir().unwrap();
    let mut db = seed(&directory.path().join("vectors.rr"), 80);
    let first = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    let evicted = db
        .engine_mut()
        .unwrap()
        .evict_node("point:0000")
        .unwrap()
        .unwrap();
    assert_eq!(
        db.engine()
            .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, Some(first.fence))
            .unwrap_err()
            .code,
        "vector_index_residency_changed"
    );
    let resident = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert_eq!(
        resident.fence.graph_high_water,
        first.fence.graph_high_water
    );
    assert_eq!(resident.coverage, VectorSearchCoverage::ResidentIndex);
    assert_eq!(resident.cold_nodes, 1);
    assert_eq!(resident.search.work.indexed_points, 79);
    assert!(resident.search.hits.iter().all(|(id, _)| id != &evicted.id));

    db.engine_mut()
        .unwrap()
        .readmit_node(evicted.clone())
        .unwrap();
    let full = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert_eq!(full.coverage, VectorSearchCoverage::DesignatedIndex);
    assert_eq!(full.search.work.indexed_points, 80);
    db.mutate(GraphMutationBatch::new([GraphMutation::NodeDelete(
        evicted.id.clone(),
    )]))
    .unwrap();
    db.engine_mut()
        .unwrap()
        .evict_node(&evicted.id)
        .unwrap()
        .unwrap();
    assert_eq!(
        db.engine_mut()
            .unwrap()
            .readmit_node(evicted.clone())
            .unwrap_err()
            .code,
        "redcore_cold_readmission_stale"
    );
    assert_eq!(
        db.engine_mut()
            .unwrap()
            .readmit_node(point(1000))
            .unwrap_err()
            .code,
        "redcore_cold_readmission_stale"
    );
    let current = db
        .engine()
        .vector_search_fenced(LABEL, PROPERTY, &QUERY, 8, None, None)
        .unwrap();
    assert!(current.search.hits.iter().all(|(id, _)| id != &evicted.id));
}

#[cfg(target_os = "linux")]
mod fixed_work {
    use super::*;
    use serde_json::Value;
    use std::process::Command;
    use std::time::Instant;

    const HOT_POINTS: usize = 6;
    const SMALL_CORPUS: usize = 128;
    const LARGE_CORPUS: usize = 1152;
    const PROBE: &str = "fixed_work::measure_vector_probe";

    fn proc_value(file: &str, field: &str) -> u64 {
        std::fs::read_to_string(file)
            .unwrap()
            .lines()
            .find_map(|line| {
                line.strip_prefix(field)
                    .and_then(|value| value.split_whitespace().next())
                    .map(|value| value.parse().unwrap())
            })
            .unwrap()
    }

    #[test]
    #[ignore = "invoked in a fresh process by the fixed hot work test"]
    fn measure_vector_probe() {
        let path = std::env::var_os("RUSTYRED_VECTOR_PROBE_PATH").expect("probe database path");
        let read_before = proc_value("/proc/self/io", "rchar:");
        let started = Instant::now();
        let mut db = Database::open(path).unwrap();
        let startup_ns = started.elapsed().as_nanos() as u64;
        let startup_rchar = proc_value("/proc/self/io", "rchar:") - read_before;
        let startup_peak_rss_kib = proc_value("/proc/self/status", "VmHWM:");
        let initial = db
            .engine()
            .vector_search_fenced(LABEL, PROPERTY, &QUERY, 3, None, None)
            .unwrap();
        let corpus_points = initial.search.work.indexed_points;
        assert!(initial.approximate);
        let start_eviction = Instant::now();
        for index in HOT_POINTS..corpus_points {
            db.engine_mut()
                .unwrap()
                .evict_node(&format!("point:{index:04}"))
                .unwrap()
                .unwrap();
        }
        let eviction_ns = start_eviction.elapsed().as_nanos() as u64;
        let candidates = (0..HOT_POINTS)
            .map(|index| format!("point:{index:04}"))
            .collect::<BTreeSet<_>>();
        let base = db
            .engine()
            .vector_search_fenced(LABEL, PROPERTY, &QUERY, 3, Some(&candidates), None)
            .unwrap();
        assert_eq!(base.coverage, VectorSearchCoverage::CandidateSubset);
        assert!(!base.approximate);
        assert_eq!(base.search.work.distance_evaluations, HOT_POINTS);
        assert_eq!(base.search.work.accelerated_candidates, 0);
        assert_eq!(base.search.work.indexed_points, HOT_POINTS);
        assert_eq!(base.cold_nodes, corpus_points - HOT_POINTS);
        assert_eq!(base.fence.graph_high_water, initial.fence.graph_high_water);

        let mut observations = [0; 32];
        let read_before = proc_value("/proc/self/io", "rchar:");
        for elapsed in &mut observations {
            let start = Instant::now();
            let receipt = db
                .engine()
                .vector_search_fenced(
                    LABEL,
                    PROPERTY,
                    &QUERY,
                    3,
                    Some(&candidates),
                    Some(base.fence),
                )
                .unwrap();
            *elapsed = start.elapsed().as_nanos() as u64;
            assert_eq!(receipt.search, base.search);
        }
        let hot_rchar = proc_value("/proc/self/io", "rchar:") - read_before;
        observations.sort_unstable();
        let metrics = json!({
            "corpus_points": corpus_points,
            "hot_indexed_points": base.search.work.indexed_points,
            "cold_nodes": base.cold_nodes,
            "eviction_ns": eviction_ns,
            "distance_evaluations": base.search.work.distance_evaluations,
            "returned_matches": base.search.hits,
            "startup_ns": startup_ns,
            "startup_read_chars": startup_rchar,
            "startup_peak_rss_kib": startup_peak_rss_kib,
            "hot_current_rss_kib": proc_value("/proc/self/status", "VmRSS:"),
            "hot_peak_rss_kib": proc_value("/proc/self/status", "VmHWM:"),
            "hot_read_chars": hot_rchar,
            "hot_p95_ns": observations[(observations.len() * 95).div_ceil(100) - 1],
        });
        println!("ANN_FIXED_WORK {metrics}");
    }

    fn measure(path: &Path) -> Value {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                PROBE,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("RUSTYRED_VECTOR_PROBE_PATH", path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let line = text
            .lines()
            .find_map(|line| {
                line.split_once("ANN_FIXED_WORK ")
                    .map(|(_, payload)| payload)
            })
            .unwrap();
        serde_json::from_str(line).unwrap()
    }

    #[test]
    fn the_same_hot_work_is_preserved_across_a_larger_corpus() {
        let directory = tempfile::tempdir().unwrap();
        let small = directory.path().join("small.rr");
        let large = directory.path().join("large.rr");
        drop(seed(&small, SMALL_CORPUS));
        drop(seed(&large, LARGE_CORPUS));
        let small = measure(&small);
        let large = measure(&large);
        println!("ANN_BASELINE {small}");
        println!("ANN_LARGER_CORPUS {large}");
        assert_eq!(small["corpus_points"], SMALL_CORPUS);
        assert_eq!(large["corpus_points"], LARGE_CORPUS);
        assert_eq!(small["cold_nodes"], SMALL_CORPUS - HOT_POINTS);
        assert_eq!(large["cold_nodes"], LARGE_CORPUS - HOT_POINTS);
        assert_eq!(small["hot_indexed_points"], HOT_POINTS);
        assert_eq!(large["hot_indexed_points"], HOT_POINTS);
        assert_eq!(small["distance_evaluations"], HOT_POINTS);
        assert_eq!(large["distance_evaluations"], HOT_POINTS);
        assert_eq!(small["returned_matches"], large["returned_matches"]);
    }
}
