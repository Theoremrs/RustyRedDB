use super::*;
use serde_json::json;
use theorem_surface_contracts::desktop::DeviceId;

const READ_BYTES: usize = 4 * 1024 * 1024;

fn write(graph: &mut RedCoreGraphStore, value: i64) -> GraphStoreResult<GraphTransaction> {
    graph.commit_batch(GraphMutationBatch::new([GraphMutation::NodeUpsert(
        NodeRecord::new("selected", ["Example"], json!({"value": value})),
    )]))
}

fn read(
    graph: &RedCoreGraphStore,
    expected: Option<GraphFeedPosition>,
) -> GraphStoreResult<(GraphFeedPosition, i64)> {
    let (position, record) = graph.read_retained_graph_node(expected, "selected", READ_BYTES)?;
    Ok((
        position,
        record.unwrap().properties["value"].as_i64().unwrap(),
    ))
}

#[test]
fn retained_node_uses_indexed_head_and_rejects_a_real_retention_floor() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let mut graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default())?;
    graph.set_control_events(false);
    assert_eq!(
        graph.read_retained_graph_node(None, "selected", READ_BYTES)?,
        (GraphFeedPosition::GENESIS, None),
    );
    write(&mut graph, 1)?;
    let (first, _) = read(&graph, None)?;
    write(&mut graph, 2)?;
    let (second, _) = read(&graph, None)?;
    graph.designate_ordered_property("Example", "value")?;
    let gap = graph.sync_cursor().txn_id;
    assert_eq!(gap, second.transaction + 1);
    let fabricated = GraphFeedPosition {
        transaction: gap,
        ..second
    };
    assert_eq!(read(&graph, None)?, (second, 2));
    assert_eq!(read(&graph, Some(first))?, (first, 1));
    assert_eq!(
        read(&graph, Some(fabricated)).unwrap_err().code,
        "retained_graph_unavailable",
    );
    drop(graph);

    let mut graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default())?;
    assert_eq!(read(&graph, None)?, (second, 2));
    let third = write(&mut graph, 3)?;
    assert!(third.txn_id > gap);
    assert_eq!(read(&graph, Some(second))?, (second, 2));
    assert_eq!(
        read(&graph, Some(fabricated)).unwrap_err().code,
        "retained_graph_unavailable"
    );

    graph.set_keep_history(false);
    let fourth = write(&mut graph, 4)?;
    let (floor, value) = read(&graph, None)?;
    assert_eq!(floor.transaction, fourth.txn_id);
    assert_eq!(value, 4);
    assert_eq!(
        read(&graph, Some(second)).unwrap_err().code,
        "retained_graph_unavailable"
    );
    assert_eq!(read(&graph, Some(floor))?, (floor, 4));
    graph
        .chunk_store_handle()
        .unwrap()
        .check_compaction_readers()?;
    Ok(())
}

#[test]
fn retained_node_native_file_charges_selected_chunks_and_checks_the_exact_basis(
) -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("points.RR");
    let device = DeviceId::new("retained node test");
    let file = RustyRed::create(&path, &device)?;
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    graph.set_control_events(false);
    assert_eq!(
        graph.read_retained_graph_node(Some(GraphFeedPosition::GENESIS), "selected", READ_BYTES)?,
        (GraphFeedPosition::GENESIS, None),
    );
    graph.commit_batch(GraphMutationBatch::new([
        GraphMutation::NodeUpsert(NodeRecord::new(
            "selected",
            ["Example"],
            json!({"value": 7}),
        )),
        GraphMutation::NodeUpsert(NodeRecord::new(
            "unrelated",
            ["Example"],
            json!({"body": "large".repeat(900_000)}),
        )),
    ]))?;
    let (point, value) = read(&graph, None)?;
    assert_eq!(value, 7);
    let forged = GraphFeedPosition {
        payload_root: Some(Hash::of(b"other payload")),
        ..point
    };
    assert_eq!(
        read(&graph, Some(forged)).unwrap_err().code,
        "retained_graph_unavailable",
    );
    assert_eq!(
        graph.read_retained_graph_node(Some(point), "absent", READ_BYTES)?,
        (point, None),
    );
    let mut minimum = 1;
    let mut maximum = 16 * 1024;
    assert!(graph
        .read_retained_graph_node(Some(point), "selected", maximum)?
        .1
        .is_some());
    while minimum < maximum {
        let budget = minimum + (maximum - minimum) / 2;
        match graph.read_retained_graph_node(Some(point), "selected", budget) {
            Ok(_) => maximum = budget,
            Err(error) if error.code == "chunk_read_bound_refused" => minimum = budget + 1,
            Err(error) => return Err(error),
        }
    }
    assert!(graph
        .read_retained_graph_node(Some(point), "selected", minimum)?
        .1
        .is_some());
    assert_eq!(
        graph
            .read_retained_graph_node(Some(point), "selected", minimum - 1)
            .unwrap_err()
            .code,
        "chunk_read_bound_refused",
    );
    assert!(
        graph
            .pin_graph_head(minimum - 1)?
            .unwrap()
            .get_node("selected")?
            .is_some(),
        "a point-only allowance must be insufficient once history and catalog are charged"
    );
    assert_eq!(
        graph
            .read_retained_graph_node(Some(point), "unrelated", usize::MAX)
            .unwrap_err()
            .code,
        "chunk_read_bound_refused",
    );
    assert_eq!(
        graph
            .read_retained_graph_node(Some(point), &"a".repeat(4097), READ_BYTES)
            .unwrap_err()
            .code,
        "retained_graph_node_id_invalid",
    );
    file.store().check_compaction_readers()?;
    graph.delete_node("selected")?;
    assert!(graph
        .read_retained_graph_node(None, "selected", READ_BYTES)?
        .1
        .is_none());
    assert_eq!(read(&graph, Some(point))?, (point, 7));
    drop(graph);
    drop(file);

    let file = RustyRed::open_read_only(&path)?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    assert_eq!(
        read(&graph, Some(point)).unwrap_err().code,
        "retained_graph_unsupported"
    );
    Ok(())
}

#[test]
fn retained_node_refuses_unowned_and_headerless_mounts() -> GraphStoreResult<()> {
    let graph = RedCoreGraphStore::memory();
    assert_eq!(
        read(&graph, None).unwrap_err().code,
        "retained_graph_unsupported"
    );
    let dir = tempfile::tempdir().unwrap();
    let mut graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default())?;
    write(&mut graph, 1)?;
    let (previous, _) = read(&graph, None)?;
    graph.publish_v4_state_layout_for_tests()?;
    drop(graph);

    let graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default())?;
    assert!(graph.history_root.is_none());
    assert!(graph.last_txn_id > 0);
    assert_eq!(
        read(&graph, None).unwrap_err().code,
        "retained_graph_unavailable"
    );
    assert_eq!(
        read(&graph, Some(previous)).unwrap_err().code,
        "retained_graph_unavailable"
    );
    let backend = graph.unified_chunk_store();
    drop(graph);
    let injected = RedCoreGraphStore::open_with_chunk_store(backend, RedCoreOptions::default())?;
    assert_eq!(
        read(&injected, None).unwrap_err().code,
        "retained_graph_unsupported"
    );
    Ok(())
}

#[test]
fn retained_node_checks_catalog_ownership_and_both_history_indexes() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let options = RedCoreOptions::default();
    let mut graph = RedCoreGraphStore::open(dir.path(), options.clone())?;
    write(&mut graph, 1)?;
    let (position, _) = read(&graph, None)?;
    let journal = graph.chunk_store_handle().unwrap();
    let mut history = load_history_root(journal.as_ref(), graph.history_root.unwrap())?.graph;
    history.by_transaction = history.by_commit.clone();
    let history = history.to_bytes()?;
    let history_address = Hash::of(&history);
    let state = journal.get(graph.catalog_graph_state.unwrap())?.unwrap();
    let mut state = RedCoreJournalState::from_bytes(&state)?;
    state.history_root = Some(history_address);
    let state_bytes = state.to_bytes()?;
    let state_address = Hash::of(&state_bytes);
    journal.write(&[(history_address, &history), (state_address, &state_bytes)])?;
    journal.commit_catalog_updates(
        &BTreeMap::from([(ROOT_NAME_REDCORE.to_string(), Some(state_address))]),
        CommitMeta {
            parents: Vec::new(),
            author: "test writer".into(),
            message: "install mismatched history indexes".into(),
            timestamp_unix_ms: 1,
            graph_version: state.graph_version,
        },
    )?;
    assert_eq!(
        read(&graph, Some(position)).unwrap_err().code,
        "retained_graph_reopen_required",
    );
    drop(journal);
    drop(graph);

    let reopened = RedCoreGraphStore::open(dir.path(), options)?;
    assert_eq!(
        read(&reopened, Some(position)).unwrap_err().code,
        "graph_history_integrity",
    );
    Ok(())
}

#[test]
fn retained_node_rejects_an_authenticated_payload_from_a_newer_version() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let mut graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default())?;
    graph.set_control_events(false);
    let commit = write(&mut graph, 1)?;
    let mut node = graph.get_node("selected")?.unwrap();
    node.version = commit.graph_version + 1;
    let payload = GraphPayloadRecord::Node(node);
    let bytes = canonical_graph_payload_preimage(&payload)?;
    let address = Hash::of(&bytes);
    let journal = graph.chunk_store_handle().unwrap();
    journal.write(&[(address, &bytes)])?;
    let payload_tree = build_prolly_tree_from_entries(
        journal.as_ref(),
        vec![GraphTreeEntry {
            key: payload.key(),
            kind: GraphObjectKind::Node,
            object_hash: address,
            tombstone: false,
        }],
    )?;
    let mut reader = ProllyReader::bounded(journal.as_ref() as &dyn ChunkStore, READ_BYTES);
    let error = crate::versioned_graph::graph_payload_at_with_reader(
        &mut reader,
        &graph.current_pack.as_ref().unwrap().tree,
        &payload_tree,
        commit.graph_version,
        &payload.key(),
        true,
    )
    .unwrap_err();
    assert_eq!(error.code, "graph_payload_version_mismatch");
    Ok(())
}

#[test]
fn retained_node_compares_the_version_and_complete_tree_descriptors() -> GraphStoreResult<()> {
    let dir = tempfile::tempdir().unwrap();
    let mut graph = RedCoreGraphStore::open(dir.path(), RedCoreOptions::default())?;
    graph.set_control_events(false);
    write(&mut graph, 1)?;
    let revision = graph.revision_roots()?.unwrap();
    let (pack, payload) = graph.published_graph_descriptors()?.unwrap();
    let version = pack.manifest.graph_version;
    assert!(revision.matches_graph_descriptors(version, &pack.tree, payload));
    assert!(!revision.matches_graph_descriptors(version + 1, &pack.tree, payload));
    let mut other_tree = pack.tree.clone();
    other_tree.entries_total += 1;
    assert!(!revision.matches_graph_descriptors(version, &other_tree, payload));
    let mut other_payload = payload.clone();
    other_payload.entries_total += 1;
    assert!(!revision.matches_graph_descriptors(version, &pack.tree, &other_payload));
    Ok(())
}
