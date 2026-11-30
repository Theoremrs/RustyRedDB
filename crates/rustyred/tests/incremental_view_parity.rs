use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rustyred::engine::incremental::{
    apply_delta, edge_fact, install_rules, path_fact, path_program, present_facts, supported_fact,
    FactDelta,
};
use rustyred::Database;

fn expected_paths(edges: &BTreeMap<(&str, &str), i64>) -> BTreeSet<String> {
    let mut adjacency: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (&(from, to), &count) in edges {
        if count > 0 {
            adjacency.entry(from).or_default().push(to);
        }
    }
    let mut paths = BTreeSet::new();
    for (&from, targets) in &adjacency {
        let mut reached = BTreeSet::new();
        let mut queue = VecDeque::from(targets.clone());
        while let Some(to) = queue.pop_front() {
            if reached.insert(to) {
                paths.insert(path_fact(from, to));
                queue.extend(adjacency.get(to).into_iter().flatten().copied());
            }
        }
    }
    paths
}

#[test]
fn d_red_matches_recomputation_at_complete_native_transactions_and_reopen() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("view.rr");
    let mut db = Database::create(&file).unwrap();
    install_rules(db.engine_mut().unwrap(), &path_program()).unwrap();
    let mut edges = BTreeMap::new();
    let transactions = [
        vec![
            ("a", "b", 1),
            ("a", "b", 1),
            ("b", "c", 1),
            ("c", "a", 1),
            ("c", "d", 1),
        ],
        vec![("a", "b", -1)],
        vec![("a", "b", -1), ("a", "b", 1)],
        vec![("a", "d", 1), ("a", "d", -1)],
        ["e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"]
            .into_iter()
            .map(|leaf| ("d", leaf, 1))
            .collect(),
        vec![("a", "b", -1)],
    ];
    for (position, transaction) in transactions.into_iter().enumerate() {
        let before = expected_paths(&edges);
        for &(from, to, change) in &transaction {
            *edges.entry((from, to)).or_insert(0) += change;
        }
        let input = transaction
            .into_iter()
            .map(|(from, to, change)| FactDelta {
                fact_id: edge_fact(from, to),
                change,
            })
            .collect::<Vec<_>>();
        let delta = apply_delta(db.engine_mut().unwrap(), &input).unwrap();
        let after = expected_paths(&edges);
        assert_eq!(
            delta.added,
            after.difference(&before).cloned().collect::<Vec<_>>(),
            "added at transaction {position}"
        );
        assert_eq!(
            delta.removed,
            before.difference(&after).cloned().collect::<Vec<_>>(),
            "removed at transaction {position}"
        );
        let expected = after
            .into_iter()
            .chain(
                edges
                    .iter()
                    .filter(|(_, count)| **count > 0)
                    .map(|(&(from, to), _)| edge_fact(from, to)),
            )
            .collect::<BTreeSet<_>>();
        assert_eq!(
            present_facts(db.engine()).unwrap(),
            expected,
            "view after transaction {position}"
        );
        if position == 2 || position == 5 {
            drop(db);
            db = Database::open(&file).unwrap();
            assert_eq!(
                present_facts(db.engine()).unwrap(),
                expected,
                "reopened view after transaction {position}"
            );
        }
    }
    assert!(!present_facts(db.engine())
        .unwrap()
        .contains(&path_fact("a", "a")));
}

#[test]
fn signed_changes_cancel_at_the_i64_boundary_and_overflow_refuses_publication() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("view.rr");
    let mut db = Database::create(&file).unwrap();
    install_rules(db.engine_mut().unwrap(), &path_program()).unwrap();
    let edge = edge_fact("a", "b");
    apply_delta(
        db.engine_mut().unwrap(),
        &[FactDelta {
            fact_id: edge.clone(),
            change: i64::MAX,
        }],
    )
    .unwrap();
    let cancelled = apply_delta(
        db.engine_mut().unwrap(),
        &[FactDelta::add(&edge), FactDelta::remove(&edge)],
    )
    .unwrap();
    assert!(cancelled.added.is_empty() && cancelled.removed.is_empty());
    assert_eq!(
        supported_fact(db.engine(), &edge)
            .unwrap()
            .unwrap()
            .multiplicity,
        i64::MAX
    );
    let before = db.value().unwrap().basis().clone();
    let error = apply_delta(
        db.engine_mut().unwrap(),
        &[FactDelta::add(edge_fact("a", "0")), FactDelta::add(&edge)],
    )
    .unwrap_err();
    assert_eq!(error.code, "incremental_multiplicity_overflow");
    assert_eq!(db.value().unwrap().basis(), &before);
    drop(db);
    let db = Database::open(&file).unwrap();
    assert_eq!(db.value().unwrap().basis(), &before);
    assert_eq!(
        supported_fact(db.engine(), &edge)
            .unwrap()
            .unwrap()
            .multiplicity,
        i64::MAX
    );
    assert!(!present_facts(db.engine())
        .unwrap()
        .contains(&path_fact("a", "0")));
}
