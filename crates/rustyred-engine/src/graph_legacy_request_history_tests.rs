use super::*;
use crate::graph_history::LegacyGraphCommitReceipt;
use crate::reachability::{compact_committed_reachable, CoreReachabilityCodec};
use theorem_surface_contracts::desktop::DeviceId;

enum LegacyRequestFixture {
    Valid,
    Tombstone,
    FutureTransaction,
}

fn install_legacy_request_history(
    file: &RustyRed,
    fixture: LegacyRequestFixture,
) -> GraphStoreResult<(Hash, LegacyGraphCommitReceipt)> {
    let mut graph = RedCoreGraphStore::open_native_file(file, RedCoreOptions::default())?;
    graph.upsert_node(NodeRecord::new("one", ["Example"], serde_json::json!({})))?;
    let accepted = graph.sync_cursor();
    let accepted_version = graph.current_pack.as_ref().unwrap().commit.graph_version;
    graph.upsert_node(NodeRecord::new("two", ["Example"], serde_json::json!({})))?;
    let store = file.store();

    // The legacy payload has no indexed key or logical commit ID. Construct its
    // exact wire bytes independently of the compatibility decoder.
    #[derive(Serialize)]
    struct Receipt<'a> {
        fingerprint: Hash,
        response: &'a [u8],
        txn_id: u64,
        root: [u8; 32],
        graph_version: u64,
        writes: usize,
    }
    let expected = LegacyGraphCommitReceipt {
        fingerprint: Hash::of(b"fixture fingerprint"),
        response: vec![0, 19, 128, 255],
        txn_id: accepted.txn_id,
        root: accepted.root,
        graph_version: accepted_version,
        writes: 1,
    };
    let mut bytes = vec![19, 1];
    bytes.extend(
        serde_json::to_vec(&Receipt {
            fingerprint: expected.fingerprint,
            response: &expected.response,
            txn_id: if matches!(fixture, LegacyRequestFixture::FutureTransaction) {
                graph.sync_cursor().txn_id + 1
            } else {
                expected.txn_id
            },
            root: expected.root,
            graph_version: expected.graph_version,
            writes: expected.writes,
        })
        .unwrap(),
    );
    let receipt = Hash::of(&bytes);
    store.write(&[(receipt, &bytes)])?;
    let key = Hash::of(b"fixture key");
    let index = build_prolly_tree_from_entries(
        store.as_ref(),
        vec![GraphTreeEntry {
            key: key.to_string(),
            kind: GraphObjectKind::Node,
            object_hash: receipt,
            tombstone: matches!(fixture, LegacyRequestFixture::Tombstone),
        }],
    )?;

    let catalog = RootCatalog::from_bytes(&store.get(store.read_root()?.unwrap())?.unwrap())?;
    let state_bytes = store.get(catalog.get(ROOT_NAME_REDCORE).unwrap())?.unwrap();
    let mut state = RedCoreJournalState::from_bytes(&state_bytes)?;
    let prior = store.get(state.history_root.unwrap())?.unwrap();
    let body = std::str::from_utf8(&prior[2..]).unwrap();
    let split = body.find("\"head_commit\":").unwrap();
    let descriptor = serde_json::to_string(&index).unwrap();
    let mut history = prior[..2].to_vec();
    history.extend_from_slice(
        format!(
            "{}\"by_request\":{descriptor},{}",
            &body[..split],
            &body[split..]
        )
        .as_bytes(),
    );
    let history_address = Hash::of(&history);
    store.write(&[(history_address, &history)])?;
    state.history_root = Some(history_address);
    let state = state.to_bytes()?;
    let address = Hash::of(&state);
    store.write(&[(address, &state)])?;
    store.commit_catalog_updates(
        &BTreeMap::from([(ROOT_NAME_REDCORE.into(), Some(address))]),
        CommitMeta {
            parents: vec![],
            author: "synthetic fixture".into(),
            message: "attach legacy request history".into(),
            timestamp_unix_ms: 1,
            graph_version: graph.store.version,
        },
    )?;
    Ok((key, expected))
}

#[test]
fn legacy_request_history_is_preserved_by_native_commits_history_restart_and_compaction(
) -> GraphStoreResult<()> {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("legacy-requests.RR");
    let file = RustyRed::create(&path, &DeviceId::new("test"))?;
    let (key, expected) = install_legacy_request_history(&file, LegacyRequestFixture::Valid)?;
    let mut graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    assert_eq!(
        graph.legacy_graph_commit_receipt(key)?,
        Some(expected.clone())
    );
    assert!(graph
        .legacy_graph_commit_receipt(Hash::of(b"missing"))?
        .is_none());
    graph.upsert_node(NodeRecord::new("three", ["Example"], serde_json::json!({})))?;
    assert_eq!(
        graph.legacy_graph_commit_receipt(key)?,
        Some(expected.clone())
    );
    graph.set_keep_history(false);
    graph.upsert_node(NodeRecord::new("four", ["Example"], serde_json::json!({})))?;
    assert_eq!(
        graph.legacy_graph_commit_receipt(key)?,
        Some(expected.clone())
    );
    let report = compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec)?;
    assert!(report.compaction.chunks_removed > 0);
    drop(graph);
    drop(file);

    let file = RustyRed::open_read_only(&path)?;
    let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
    assert_eq!(graph.legacy_graph_commit_receipt(key)?, Some(expected));
    assert!(graph.get_node("four")?.is_some());
    Ok(())
}

#[test]
fn invalid_legacy_request_history_blocks_receipt_read_and_compaction() -> GraphStoreResult<()> {
    let temp = tempfile::tempdir().unwrap();
    for (n, fixture) in [
        LegacyRequestFixture::Tombstone,
        LegacyRequestFixture::FutureTransaction,
    ]
    .into_iter()
    .enumerate()
    {
        let path = temp.path().join(format!("invalid-{n}.RR"));
        let file = RustyRed::create(&path, &DeviceId::new("test"))?;
        let (key, _) = install_legacy_request_history(&file, fixture)?;
        let graph = RedCoreGraphStore::open_native_file(&file, RedCoreOptions::default())?;
        let read = graph.legacy_graph_commit_receipt(key).unwrap_err();
        assert_eq!(read.code, "graph_history_integrity");
        let before = std::fs::read(&path).unwrap();
        let compact =
            compact_committed_reachable(file.store().as_ref(), &CoreReachabilityCodec).unwrap_err();
        assert_eq!(compact.code, read.code);
        assert_eq!(std::fs::read(path).unwrap(), before);
    }
    Ok(())
}
