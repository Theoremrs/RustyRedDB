#![cfg(not(target_arch = "wasm32"))]

use object_store::aws::AmazonS3Builder;
use object_store::multipart::MultipartStore;
use object_store::path::Path;
use object_store::ObjectStore;
use rustyred_thg_core::hash::Hash;
use rustyred_thg_core::history_object_store::{
    ChunkPublicationError, MultipartCopyError, S3CompatibleChunkPublisher,
    S3GuardedMultipartPublisher,
};
use std::env;
use std::error::Error;

#[test]
#[ignore = "requires the bounded-s3 disposable MinIO fixture and an abort-denied user"]
fn exported_handle_aborts_only_its_upload() -> Result<(), Box<dyn Error>> {
    tokio::runtime::Runtime::new()?.block_on(async {
        let endpoint = env::var("AWS_ENDPOINT_URL_S3")?;
        assert!(endpoint.starts_with("http://127.0.0.1:"));
        let region = env::var("AWS_REGION")?;
        let bucket = env::var("AWS_BUCKET_NAME")?;
        let access = env::var("AWS_ACCESS_KEY_ID")?;
        let secret = env::var("AWS_SECRET_ACCESS_KEY")?;
        let denied_access = env::var("RUSTYRED_S3_MULTIPART_NO_ABORT_KEY")?;
        let denied_secret = env::var("RUSTYRED_S3_MULTIPART_NO_ABORT_SECRET")?;
        let run = format!("{}/guarded-multipart", env::var("RUSTYRED_S3_TEST_PREFIX")?);
        let prefix = format!("{run}/external-abort");
        let source = S3CompatibleChunkPublisher::new(
            &endpoint, &region, &bucket, &access, &secret, format!("{run}/external-source"),
        )?;
        let publisher = S3GuardedMultipartPublisher::new(
            &endpoint, &region, &bucket, &denied_access, &denied_secret, &prefix,
        )?;

        // Fixture administration uses the independent S3 client. The consumer
        // gets only the exported publisher and its typed cleanup handle.
        let admin = AmazonS3Builder::new()
            .with_endpoint(&endpoint)
            .with_allow_http(true)
            .with_region(&region)
            .with_bucket_name(&bucket)
            .with_access_key_id(&access)
            .with_secret_access_key(&secret)
            .build()?;
        let address = Hash::of(b"advertised bytes");
        let source_path = Path::parse(source.key_for(address))?;
        admin.put(&source_path, "different fixture bytes".into()).await?;
        let pin = source.pin_multipart_source(address, 64).await?.unwrap();
        let error = publisher.copy_from(&source, &pin, 64).await.unwrap_err();
        let MultipartCopyError::CleanupUnresolved { handle, destination: None, operation, .. } = error else {
            panic!("expected exact cleanup handle after denied abort, got {error}");
        };
        assert!(matches!(*operation, ChunkPublicationError::Integrity(_)));
        assert_eq!(handle.address(), address);

        let path = Path::parse(publisher.destination().key_for(address))?;
        let other_id = admin.create_multipart(&path).await?;
        assert_ne!(handle.upload_id(), other_id);
        let wrong_scope = S3GuardedMultipartPublisher::new(
            &endpoint, &region, &bucket, &access, &secret, format!("{run}/unrelated"),
        )?;
        assert_eq!(wrong_scope.abort_upload(&handle).await.unwrap_err().code,
            "history_multipart_cleanup_scope");
        let reopened = S3GuardedMultipartPublisher::new(
            &endpoint, &region, &bucket, &access, &secret, &prefix,
        )?;
        reopened.abort_upload(&handle).await?;
        reopened.abort_upload(&handle).await?;
        assert!(admin.put_part(&path, &handle.upload_id().to_owned(), 0, "gone".into()).await.is_err());
        admin.put_part(&path, &other_id, 0, "still active".into()).await?;
        admin.abort_multipart(&path, &other_id).await?;
        assert!(reopened.destination().get_verified_bounded(address, 64).await?.is_none());
        admin.delete(&source_path).await?;
        println!("exported cleanup handle aborted exactly one of two same-key uploads from a reopened publisher");
        println!("fixture_cleanup_multipart_key={path}");
        Ok(())
    })
}
