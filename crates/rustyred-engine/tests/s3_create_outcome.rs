use rustyred_thg_core::{
    ChunkPublicationError, ChunkPublishDisposition, Hash, S3CompatibleChunkPublisher,
};
use std::error::Error;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
#[ignore = "requires disposable S3 and a local dropped-response fixture"]
fn unknown_conditional_create_resolves_to_the_original_verified_bytes() -> Result<(), Box<dyn Error>>
{
    let prefix = std::env::var("RUSTYRED_S3_TEST_PREFIX")?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let prefix = format!("{prefix}/lost-{nonce}");
    let direct = S3CompatibleChunkPublisher::from_env(&prefix)?;
    let relay = S3CompatibleChunkPublisher::new(
        std::env::var("RUSTYRED_S3_DROP_ACK_ENDPOINT")?,
        std::env::var("AWS_REGION")?,
        std::env::var("AWS_BUCKET_NAME")?,
        std::env::var("AWS_ACCESS_KEY_ID")?,
        std::env::var("AWS_SECRET_ACCESS_KEY")?,
        &prefix,
    )?;
    let bytes = b"one accepted conditional upload";
    let address = Hash::of(bytes);
    tokio::runtime::Runtime::new()?.block_on(async {
        assert!(matches!(relay.create_or_verify(address, b"wrong").await, Err(ChunkPublicationError::Refused(_))));
        let error = relay.create_or_verify(address, bytes).await.unwrap_err();
        assert!(matches!(error, ChunkPublicationError::Unknown { address: observed, .. } if observed == address));
        assert_eq!(direct.get_verified_bounded(address, bytes.len()).await?.as_deref(), Some(&bytes[..]));
        let receipt = direct.create_or_verify(address, bytes).await?;
        assert_eq!(receipt.disposition, ChunkPublishDisposition::AlreadyPresent);
        Ok::<(), Box<dyn Error>>(())
    })
}
