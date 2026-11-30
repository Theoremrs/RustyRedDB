use super::*;
use object_store::memory::InMemory;

#[test]
fn inconsistent_response_lengths_and_digests_are_refused() {
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let store = InMemory::new();
        let path = Path::from("test");
        store.put(&path, "data".into()).await.unwrap();
        for (claimed, expected_code) in [
            (3, "history_chunk_range_invalid"),
            (5, "history_chunk_range_invalid"),
            (4, "history_chunk_hash_mismatch"),
        ] {
            let mut response = store.get(&path).await.unwrap();
            response.range = 0..claimed;
            response.meta.size = claimed;
            let err = collect_verified(response, 0..claimed, Hash::of(b"other"), 5)
                .await
                .unwrap_err();
            assert_eq!(err.code, expected_code);
        }
        let mut response = store.get(&path).await.unwrap();
        response.range = 0..u64::MAX;
        response.meta.size = u64::MAX;
        let err = collect_verified(response, 0..u64::MAX, Hash::of(b"data"), 5)
            .await
            .unwrap_err();
        assert_eq!(err.code, "history_chunk_read_limit");
    });
}
