use super::*;
use crate::reachability::{
    compact_committed_reachable, compact_committed_reachable_with_limits, CoreReachabilityCodec,
    ReachabilityLimits,
};
use theorem_surface_contracts::desktop::DeviceId;

enum FixtureLayout {
    V7,
    EmptyV7,
    ReservedV6,
    WrongPageKey,
    MissingPage,
    ShortByteBudget,
    TooManyEntries,
}

#[test]
fn v7_rejects_terminal_receipt_publication_without_rewriting() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("terminal-v7.RR");
    v7_fixture(&path, FixtureLayout::V7)?;
    let bytes = std::fs::read(&path).unwrap();
    let file = RustyRed::open(&path, &DeviceId::new("v7 terminal test"))?;
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    let expected = graph.sync_cursor();
    let key = Hash::of(b"v7 refusal");
    let error = graph
        .record_operation_rejection(
            key,
            expected,
            StoredOperationRejection {
                request_digest: Hash::of(b"request rejected"),
                code: "test_policy".into(),
                message: "the request failed a terminal domain rule".into(),
            },
        )
        .unwrap_err();
    assert_eq!(error.code, "redcore_terminal_rejection_v7_unsupported");
    assert!(graph.lookup_committed_operation_resolution(key)?.is_none());
    assert_eq!(graph.sync_cursor(), expected);
    drop(graph);
    drop(file);
    assert_eq!(std::fs::read(path).unwrap(), bytes);
    Ok(())
}

/// Create a synthetic native file using the v5 writer, then change only the
/// RedCore state's retention layout using the on-disk v7 wire fields.
fn v7_fixture(
    path: &Path,
    layout: FixtureLayout,
) -> GraphStoreResult<(Hash, SyncCursor, MutationLog, Vec<Hash>)> {
    let file = RustyRed::create(path, &DeviceId::new("fixture"))?;
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    let record = |n| {
        NodeRecord::new(
            format!("synthetic:{n:03}"),
            ["Example"],
            serde_json::json!({}),
        )
    };
    graph.commit_batch(GraphMutationBatch::new(
        (0..33).map(|n| GraphMutation::NodeUpsert(record(n))),
    ))?;
    let cursor = graph.sync_cursor();
    graph.upsert_node(record(33))?;
    let store = file.store();
    let before = RootCatalog::from_bytes(&store.get(store.read_root()?.unwrap())?.unwrap())?;
    let state = store.get(before.get(ROOT_NAME_REDCORE).unwrap())?.unwrap();
    assert_eq!(&state[..2], &[7, 5]);
    let RetainedMutationLog::Inline(inline_log) = &graph.mutation_log else {
        panic!("fresh native file must use v5");
    };
    let mut log = inline_log.clone();
    let inline = log.encode_tail()?;
    assert!(state.ends_with(&inline));

    let mut entries = Vec::new();
    let mut decoded_bytes = 0_u64;
    let mut page_addresses = Vec::new();
    let groups = if matches!(layout, FixtureLayout::EmptyV7) {
        Vec::new()
    } else {
        vec![&log.entries[..32], &log.entries[32..33], &log.entries[33..]]
    };
    for (index, page) in groups.into_iter().enumerate() {
        let first = &page[0];
        let page_log = MutationLog {
            log_base_txn_id: first.txn_id,
            log_base_root: first.root,
            entries: page.to_vec(),
        };
        let mut bytes = vec![19, 1];
        bytes.extend(page_log.encode_tail()?);
        decoded_bytes += bytes.len() as u64;
        let address = Hash::of(&bytes);
        page_addresses.push(address);
        let missing = matches!(layout, FixtureLayout::MissingPage) && index == 1;
        if !missing {
            store.write(&[(address, &bytes)])?;
        }
        let bucket = if matches!(layout, FixtureLayout::WrongPageKey) && index == 1 {
            2
        } else {
            first.sequence / 32
        };
        entries.push(GraphTreeEntry {
            key: format!("mutation/{:016x}/{bucket:016x}", first.txn_id),
            kind: GraphObjectKind::Node,
            object_hash: address,
            tombstone: false,
        });
    }
    let index = build_prolly_tree_from_entries(store.as_ref(), entries)?;

    // The first immutable page can retain an expired prefix. Descriptor
    // position (txn, sequence) determines where the public log begins.
    if matches!(layout, FixtureLayout::EmptyV7) {
        log = MutationLog::empty_after(graph.sync_root, graph.last_txn_id);
    } else {
        log.entries.drain(..2);
    }
    if matches!(layout, FixtureLayout::ShortByteBudget) {
        decoded_bytes -= 1;
    }
    let mut v7 = state[..state.len() - inline.len()].to_vec();
    v7[1] = if matches!(layout, FixtureLayout::ReservedV6) {
        6
    } else {
        7
    };
    v7.extend(log.log_base_txn_id.to_le_bytes());
    v7.extend(log.log_base_root);
    let retained_count = if matches!(layout, FixtureLayout::TooManyEntries) {
        u32::MAX
    } else {
        log.entries.len() as u32
    };
    v7.extend(retained_count.to_le_bytes());
    v7.extend(index.root.as_bytes());
    v7.extend((index.entries_total as u32).to_le_bytes());
    v7.extend(decoded_bytes.to_le_bytes());
    v7.extend(
        log.entries
            .first()
            .map_or(0, |entry| entry.sequence)
            .to_le_bytes(),
    );
    v7.extend(
        log.entries
            .first()
            .map_or(0, |entry| entry.txn_id)
            .to_le_bytes(),
    );
    let state_address = Hash::of(&v7);
    store.write(&[(state_address, &v7)])?;
    let catalog = store.commit_catalog_updates(
        &BTreeMap::from([(ROOT_NAME_REDCORE.into(), Some(state_address))]),
        CommitMeta {
            parents: vec![],
            author: "compatibility fixture".into(),
            message: "install v7 retention pages".into(),
            timestamp_unix_ms: 1,
            graph_version: graph.store.version,
        },
    )?;
    page_addresses.push(index.root);
    Ok((catalog.catalog_root, cursor, log, page_addresses))
}

#[test]
fn v7_native_retention_reopens_and_survives_compaction() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("retention.RR");
    let (catalog, cursor, log, addresses) = v7_fixture(&path, FixtureLayout::V7)?;
    let expected_changes = log
        .entries
        .iter()
        .filter(|entry| entry.txn_id > cursor.txn_id)
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(expected_changes.len(), 1);
    let assert_read = |file: &RustyRed| {
        let graph = RedCoreGraphStore::open_native_file(file, RedCoreOptions::default())?;
        let RetainedMutationLog::Paged(retention) = &graph.mutation_log else {
            panic!("v7 mount must recover its paged log");
        };
        assert!(retention.entries.iter().eq(&log.entries));
        let before_partial_transaction = SyncCursor {
            root: graph.sync_cursor().root,
            txn_id: cursor.txn_id - 1,
        };
        assert!(matches!(
            graph.changes_since(&before_partial_transaction)?,
            ChangesSince::Truncated { .. }
        ));
        assert!(graph.get_node("synthetic:033")?.is_some());
        assert!(matches!(
            graph.changes_since(&cursor)?,
            ChangesSince::Changes { entries, .. } if entries == expected_changes
        ));
        Ok::<(), GraphStoreError>(())
    };
    let before = std::fs::read(&path).unwrap();
    let (_, cold) = RustyRed::open_graph_snapshot(&path, 1024 * 1024, 1024 * 1024)?;
    let cold = cold.expect("v7 has a cold graph head");
    assert!(cold.get_node("synthetic:033")?.is_some());
    drop(cold);
    assert_read(&RustyRed::open_read_only(&path)?)?;
    assert_eq!(std::fs::read(&path).unwrap(), before);

    let file = RustyRed::open(&path, &DeviceId::new("test"))?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    assert_eq!(file.store().read_root()?, Some(catalog));
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let limited = compact_committed_reachable_with_limits(
        file.store().as_ref(),
        &CoreReachabilityCodec,
        ReachabilityLimits::new(10_000, 2),
    )
    .unwrap_err();
    assert_eq!(limited.code, "reachability_depth_limit_exceeded");
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let report = compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec)?;
    for address in addresses {
        assert!(report.reachability.reachable.contains(&address));
        assert!(file.store().get(address)?.is_some());
    }
    drop(graph);
    drop(file);

    assert_read(&RustyRed::open_read_only(path)?)?;
    Ok(())
}

#[test]
fn v7_native_empty_retention_preserves_the_graph() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty-retention.RR");
    let (_, cursor, log, addresses) = v7_fixture(&path, FixtureLayout::EmptyV7)?;
    assert_eq!(addresses.len(), 1);
    let file = RustyRed::open(&path, &DeviceId::new("test"))?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    let RetainedMutationLog::Paged(retention) = &graph.mutation_log else {
        panic!("v7 mount must recover its paged log");
    };
    assert!(retention.entries.iter().eq(&log.entries));
    assert!(matches!(
        graph.changes_since(&cursor)?,
        ChangesSince::Truncated { .. }
    ));
    let report = compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec)?;
    assert!(report.reachability.reachable.contains(&addresses[0]));
    drop(graph);
    drop(file);

    let file = RustyRed::open_read_only(path)?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    let RetainedMutationLog::Paged(retention) = &graph.mutation_log else {
        panic!("v7 mount must recover its paged log");
    };
    assert!(retention.entries.iter().eq(&log.entries));
    assert!(graph.get_node("synthetic:033")?.is_some());
    Ok(())
}

#[test]
fn v7_native_retention_refuses_bad_pages_and_reserved_v6_without_rewriting() -> GraphStoreResult<()>
{
    let dir = tempfile::tempdir().unwrap();
    for (axis, layout) in [
        FixtureLayout::ReservedV6,
        FixtureLayout::WrongPageKey,
        FixtureLayout::MissingPage,
        FixtureLayout::ShortByteBudget,
        FixtureLayout::TooManyEntries,
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path().join(format!("refused-{axis}.RR"));
        let (catalog, _, _, _) = v7_fixture(&path, layout)?;
        let before = std::fs::read(&path).unwrap();
        let file = RustyRed::open(&path, &DeviceId::new("test"))?;
        let open = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default());
        let open_error = open.err().expect("malformed retention must fail open");
        let compact_error =
            compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec)
                .expect_err("malformed retention must fail compaction");
        if axis == 0 {
            assert_eq!(open_error.code, "redcore_journal_state_format_mismatch");
            assert_eq!(compact_error.code, open_error.code);
        } else {
            for error in [open_error, compact_error] {
                assert!(
                    matches!(
                        error.code.as_str(),
                        "redcore_mutation_log_tree_invalid" | "chunk_read_bound_refused"
                    ),
                    "{error}"
                );
            }
        }
        assert_eq!(file.store().read_root()?, Some(catalog));
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }
    Ok(())
}

#[test]
fn v7_native_append_reuses_old_pages_and_reopens() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append-retention.RR");
    let (_, _, _, mut old_pages) = v7_fixture(&path, FixtureLayout::V7)?;
    old_pages.pop(); // The previous index root is allowed to change.

    let file = RustyRed::open(&path, &DeviceId::new("test"))?;
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    let before = graph.sync_cursor();
    #[cfg(feature = "test-fault-injection")]
    {
        let root_before = file.store().read_root()?;
        file.store().inject_root_append_failure_for_test(0, false);
        assert_eq!(
            graph
                .upsert_node(NodeRecord::new(
                    "failed-append",
                    ["Example"],
                    serde_json::json!({})
                ))
                .unwrap_err()
                .code,
            "chunk_store_injected_append_failure"
        );
        assert_eq!(file.store().read_root()?, root_before);
        assert_eq!(graph.sync_cursor(), before);
        assert!(
            matches!(graph.changes_since(&before)?, ChangesSince::Changes { entries, .. } if entries.is_empty())
        );
    }

    graph.upsert_node(NodeRecord::new(
        "synthetic:034",
        ["Example"],
        serde_json::json!({}),
    ))?;
    let after = graph.sync_cursor();
    let store = file.store();
    let catalog = RootCatalog::from_bytes(&store.get(store.read_root()?.unwrap())?.unwrap())?;
    let state = store.get(catalog.get(ROOT_NAME_REDCORE).unwrap())?.unwrap();
    assert_eq!(&state[..2], &[7, 7]);
    let walk = compact_committed_reachable(store.as_ref(), &CoreReachabilityCodec)?;
    for page in old_pages {
        assert!(walk.reachability.reachable.contains(&page));
    }
    drop(graph);
    drop(file);

    let file = RustyRed::open_read_only(path)?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    assert!(
        matches!(graph.changes_since(&before)?, ChangesSince::Changes { cursor, entries } if cursor == after && entries.len() == 1 && entries[0].id == "synthetic:034")
    );
    Ok(())
}
