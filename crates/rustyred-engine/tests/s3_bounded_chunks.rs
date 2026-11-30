use rustyred_thg_core::{
    ChunkPublishDisposition, Hash, PublishByChunkHash, S3CompatibleChunkPublisher,
};
use std::error::Error;
use std::time::{SystemTime, UNIX_EPOCH};

/// The caller provisions a disposable bucket and supplies the endpoint and owned prefix.
#[test]
#[ignore = "requires a disposable S3-compatible bucket"]
fn production_client_creates_verifies_and_reads_exact_pack_ranges() -> Result<(), Box<dyn Error>> {
    let prefix = std::env::var("RUSTYRED_S3_TEST_PREFIX")?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let publisher = S3CompatibleChunkPublisher::from_env(format!("{prefix}/{nonce}"))?;
    let pack = vec![b'x'; 1024 * 1024];
    let address = Hash::of(&pack);
    let range = 32768..32772;
    let chunk = Hash::of(b"xxxx");
    tokio::runtime::Runtime::new()?.block_on(async {
        let created = publisher.put_if_absent(address, &pack).await?;
        assert_eq!(created.disposition, ChunkPublishDisposition::Published);
        let repeated = publisher.put_if_absent(address, &pack).await?;
        assert_eq!(
            repeated.disposition,
            ChunkPublishDisposition::AlreadyPresent
        );
        assert_eq!(repeated.e_tag, created.e_tag);
        assert!(publisher.get_verified_bounded(address, 4).await.is_err());
        assert_eq!(
            publisher
                .get_verified_range(address, range.clone(), chunk, 4)
                .await?
                .as_deref(),
            Some(&b"xxxx"[..])
        );
        let wrong = publisher
            .get_verified_range(address, range.clone(), Hash::of(b"yyyy"), 4)
            .await
            .unwrap_err();
        assert_eq!(wrong.code, "history_chunk_hash_mismatch");
        let over = publisher
            .get_verified_range(address, range, chunk, 3)
            .await
            .unwrap_err();
        assert_eq!(over.code, "history_chunk_read_limit");
        let end = pack.len() as u64;
        assert!(publisher
            .get_verified_range(address, end - 2..end + 2, chunk, 4)
            .await
            .is_err());
        assert_eq!(
            publisher
                .get_verified_range(address, end..end, Hash::of(&[]), 0)
                .await?,
            Some(Vec::new())
        );
        assert!(publisher
            .get_verified_range(address, end + 1..end + 1, Hash::of(&[]), 0)
            .await
            .is_err());
        assert_eq!(
            publisher.get_verified_bounded(address, pack.len()).await?,
            Some(pack)
        );
        assert!(publisher.delete_owned(address).await?);
        assert_eq!(
            publisher
                .get_verified_range(address, 0..4, chunk, 4)
                .await?,
            None
        );
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
#[ignore = "requires a disposable S3-compatible bucket"]
fn independently_reopened_pack_index_resolves_only_requested_chunks() -> Result<(), Box<dyn Error>>
{
    let prefix = std::env::var("RUSTYRED_S3_TEST_PREFIX")?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let prefix = format!("{prefix}/indexed-{nonce}");
    tokio::runtime::Runtime::new()?.block_on(async {
        let cold = vec![19; 4 * 1024 * 1024];
        let index_address = S3CompatibleChunkPublisher::from_env(&prefix)?
            .publish_raw_pack(&[&cold, b"hot", b"second"])
            .await?;
        let reader = S3CompatibleChunkPublisher::from_env(&prefix)?;
        let index = reader
            .load_raw_pack(index_address)
            .await?
            .expect("published index");
        let values = reader
            .prefetch_raw_pack(&index, &[Hash::of(b"second"), Hash::of(b"hot")], 9)
            .await?;
        assert_eq!(values, [b"second".to_vec(), b"hot".to_vec()]);
        let repeated = reader
            .publish_raw_pack(&[b"second", &cold, b"hot", b"second"])
            .await?;
        assert_eq!(repeated, index_address);
        assert!(reader.delete_owned(index.pack_address()).await?);
        assert!(reader.delete_owned(index_address).await?);
        Ok::<(), Box<dyn Error>>(())
    })
}
