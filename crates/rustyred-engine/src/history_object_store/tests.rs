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

#[test]
fn indexed_raw_pack_refuses_malformed_bytes_and_prefetch_is_bounded() {
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let publisher = S3CompatibleChunkPublisher {
            store: Arc::new(InMemory::new()),
            prefix: "scope".into(),
        };
        let chunks: &[&[u8]] = &[b"alpha", b"", b"beta"];
        let id = publisher.publish_raw_pack(chunks).await.unwrap();
        let index = publisher.load_raw_pack(id).await.unwrap().unwrap();
        assert_eq!(
            id,
            publisher
                .publish_raw_pack(&[b"beta", b"", b"alpha", b"beta"])
                .await
                .unwrap()
        );
        let selected = [Hash::of(b"beta"), Hash::of(b""), Hash::of(b"alpha")];
        assert_eq!(
            publisher
                .prefetch_raw_pack(&index, &selected, 9)
                .await
                .unwrap(),
            [b"beta".to_vec(), Vec::new(), b"alpha".to_vec()]
        );
        assert_eq!(
            publisher
                .prefetch_raw_pack(&index, &selected, 8)
                .await
                .unwrap_err()
                .code,
            "history_pack_limit"
        );
        assert_eq!(
            publisher
                .prefetch_raw_pack(&index, &[Hash::of(b""); 65], 0)
                .await
                .unwrap_err()
                .code,
            "history_pack_limit"
        );
        let bytes = publisher
            .get_verified_bounded(id, 1024)
            .await
            .unwrap()
            .unwrap();
        let mut malformed = bytes.clone();
        malformed[7] = 2;
        let mut repeated = bytes.clone();
        repeated.copy_within(44..76, 84);
        let mut excessive = bytes.clone();
        excessive[76..84].copy_from_slice(&u64::MAX.to_le_bytes());
        let mut truncated = bytes.clone();
        truncated.pop();
        for corrupt in [malformed, repeated, excessive, truncated] {
            let address = Hash::of(&corrupt);
            publisher.put_if_absent(address, &corrupt).await.unwrap();
            assert!(publisher.load_raw_pack(address).await.is_err());
        }
        publisher.delete_owned(index.pack_address()).await.unwrap();
        assert_eq!(
            publisher
                .prefetch_raw_pack(&index, &selected, 9)
                .await
                .unwrap_err()
                .code,
            "history_pack_invalid"
        );
    });
}

#[test]
fn a_conflicting_object_is_verified_before_issuing_a_receipt() {
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let store = Arc::new(InMemory::new());
        let publisher = S3CompatibleChunkPublisher {
            store: store.clone(),
            prefix: "fault-fixture".to_owned(),
        };
        let bytes = b"admitted";
        let address = Hash::of(bytes);
        let path = publisher.path_for(address).unwrap();
        for corrupt in ["rejected", "too long to match"] {
            store.put(&path, corrupt.into()).await.unwrap();
            assert!(matches!(
                publisher.create_or_verify(address, bytes).await,
                Err(ChunkPublicationError::Integrity(_))
            ));
        }
        assert!(matches!(
            publisher.create_or_verify(address, b"other").await,
            Err(ChunkPublicationError::Refused(_))
        ));
    });
}
