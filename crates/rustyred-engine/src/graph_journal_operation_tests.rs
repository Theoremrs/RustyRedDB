use super::*;

fn durable_options() -> RedCoreOptions {
    RedCoreOptions {
        durability: RedCoreDurability::AofAlways,
        snapshot_interval_writes: 0,
        strict_acid: true,
    }
}

fn batch() -> GraphMutationBatch {
    GraphMutationBatch::new([GraphMutation::NodeUpsert(NodeRecord::new(
        "directory:one",
        ["Example"],
        serde_json::json!({"count": 1}),
    ))])
}

#[test]
fn directory_journal_reopens_an_authoritative_operation_and_refuses_injected_mounts(
) -> GraphStoreResult<()> {
    let directory = tempfile::tempdir().unwrap();
    let key = Hash::of(b"synthetic tenant-scoped directory command");
    let digest = Hash::of(b"synthetic directory request digest");
    let mut graph = RedCoreGraphStore::open(directory.path(), durable_options())?;
    assert!(graph.lookup_committed_operation(key)?.is_none());
    let accepted = graph.commit_operation(key, digest, b"accepted".to_vec(), batch())?;
    assert!(accepted.maintenance_failure.is_none());
    assert_eq!(
        graph.get_node("directory:one")?.unwrap().properties["count"],
        1
    );
    let backend = graph.unified_chunk_store();
    drop(graph);

    let injected = RedCoreGraphStore::open_with_chunk_store(backend, durable_options())?;
    assert_eq!(
        injected.lookup_committed_operation(key).unwrap_err().code,
        "redcore_operation_unsupported"
    );
    drop(injected);

    let mut graph = RedCoreGraphStore::open(directory.path(), durable_options())?;
    assert_eq!(
        graph.lookup_committed_operation(key)?,
        Some(accepted.clone())
    );
    let before = graph.sync_cursor();
    let retry =
        graph.commit_operation(key, digest, b"unused".to_vec(), GraphMutationBatch::new([]))?;
    assert_eq!(retry, accepted);
    assert_eq!(graph.sync_cursor(), before);
    Ok(())
}

#[test]
fn directory_journal_poisoned_publication_requires_reopen_before_lookup() -> GraphStoreResult<()> {
    let directory = tempfile::tempdir().unwrap();
    let key = Hash::of(b"synthetic directory ambiguous write");
    let digest = Hash::of(b"synthetic directory ambiguous input");
    let mut graph = RedCoreGraphStore::open(directory.path(), durable_options())?;
    let journal = graph.chunk_store_handle().unwrap();
    journal.inject_root_sync_failure_for_test(true, true);
    let uncertain = graph
        .commit_operation(key, digest, b"result".to_vec(), batch())
        .unwrap_err();
    assert_eq!(uncertain.code, "chunk_store_journal_poisoned");
    let lookup = graph.lookup_committed_operation(key).unwrap_err();
    assert_eq!(lookup.code, uncertain.code);
    drop(journal);
    drop(graph);

    let graph = RedCoreGraphStore::open(directory.path(), durable_options())?;
    let accepted = graph
        .lookup_committed_operation(key)?
        .expect("the root was synced");
    assert_eq!(accepted.request_digest, digest);
    assert_eq!(accepted.result, b"result");
    assert!(graph.get_node("directory:one")?.is_some());
    Ok(())
}

#[test]
fn directory_journal_refuses_authoritative_lookup_after_an_owner_path_is_replaced(
) -> GraphStoreResult<()> {
    let key = Hash::of(b"synthetic detached directory operation");
    let digest = Hash::of(b"synthetic detached directory input");
    for file in [REDCORE_LOCK_FILE, "redcore.lock", REDCORE_JOURNAL_FILE] {
        let directory = tempfile::tempdir().unwrap();
        let mut graph = RedCoreGraphStore::open(directory.path(), durable_options())?;
        graph.commit_operation(key, digest, Vec::new(), batch())?;
        let path = directory.path().join(file);
        std::fs::rename(&path, directory.path().join("previous-file")).unwrap();
        std::fs::write(&path, "").unwrap();
        let error = graph.lookup_committed_operation(key).unwrap_err();
        assert_eq!(error.code, "chunk_store_journal_replaced", "{file}");
    }
    Ok(())
}
