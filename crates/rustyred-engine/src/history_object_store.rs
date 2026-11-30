//! Content-addressed History publishing over an S3-compatible object store.

use crate::fold::history::{HistoryFold, HistoryInterval};
use crate::graph::error::{GraphStoreError, GraphStoreResult};
use crate::hash::Hash;
use async_trait::async_trait;
use futures_util::TryStreamExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path;
use object_store::{
    Error as ObjectStoreError, GetOptions, GetRange, GetResult, ObjectStore, PutMode, PutOptions,
};
use std::collections::BTreeSet;
use std::env;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// Default byte budget for an individual History object read.
pub const DEFAULT_HISTORY_READ_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChunkPublishReceipt {
    pub address: Hash,
    pub key: String,
    pub disposition: ChunkPublishDisposition,
    pub e_tag: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkPublishDisposition {
    Published,
    AlreadyPresent,
}

/// Failure of a conditional immutable create. Only a verified receipt is
/// affirmative evidence that this namespace can resolve the requested bytes.
#[derive(Debug, thiserror::Error)]
pub enum ChunkPublicationError {
    /// Local validation failed before submitting any write.
    #[error("{0}")]
    Refused(GraphStoreError),
    /// The returned object or response failed the required length or digest checks.
    #[error("{0}")]
    Integrity(GraphStoreError),
    /// The store may have accepted the bytes. Replaying the same content
    /// address and payload will either verify the object or return a new error.
    #[error("immutable publication at {address} is unresolved: {cause}")]
    Unknown {
        address: Hash,
        cause: GraphStoreError,
    },
}

impl From<ChunkPublicationError> for GraphStoreError {
    fn from(error: ChunkPublicationError) -> Self {
        match error {
            ChunkPublicationError::Refused(error) | ChunkPublicationError::Integrity(error) => {
                error
            }
            ChunkPublicationError::Unknown { .. } => {
                GraphStoreError::new("history_chunk_publication_unknown", error.to_string())
            }
        }
    }
}

#[async_trait]
pub trait PublishByChunkHash: Send + Sync {
    async fn put_if_absent(
        &self,
        address: Hash,
        bytes: &[u8],
    ) -> GraphStoreResult<ChunkPublishReceipt>;

    async fn get_verified(&self, address: Hash) -> GraphStoreResult<Option<Vec<u8>>>;

    async fn delete_owned(&self, address: Hash) -> GraphStoreResult<bool>;
}

#[derive(Clone)]
pub struct S3CompatibleChunkPublisher {
    store: Arc<dyn ObjectStore>,
    prefix: String,
}

impl fmt::Debug for S3CompatibleChunkPublisher {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("S3CompatibleChunkPublisher")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

impl S3CompatibleChunkPublisher {
    pub fn new(
        endpoint: impl Into<String>,
        region: impl Into<String>,
        bucket: impl Into<String>,
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
        prefix: impl Into<String>,
    ) -> GraphStoreResult<Self> {
        let (builder, _) = path_style_builder(
            endpoint.into(),
            region.into(),
            bucket.into(),
            access_key_id.into(),
            secret_access_key.into(),
        )?;
        let prefix = canonical_prefix(prefix.into())?;
        let store = builder.build().map_err(object_store_error)?;
        Ok(Self {
            store: Arc::new(store),
            prefix,
        })
    }

    pub fn from_env(prefix: impl Into<String>) -> GraphStoreResult<Self> {
        Self::new(
            required_env("AWS_ENDPOINT_URL_S3")?,
            env::var("AWS_REGION")
                .or_else(|_| env::var("AWS_DEFAULT_REGION"))
                .map_err(|_| missing_env("AWS_REGION or AWS_DEFAULT_REGION"))?,
            env::var("AWS_BUCKET_NAME").map_err(|_| missing_env("AWS_BUCKET_NAME"))?,
            env::var("AWS_ACCESS_KEY_ID").map_err(|_| missing_env("AWS_ACCESS_KEY_ID"))?,
            env::var("AWS_SECRET_ACCESS_KEY").map_err(|_| missing_env("AWS_SECRET_ACCESS_KEY"))?,
            prefix,
        )
    }

    pub fn key_for(&self, address: Hash) -> String {
        let prefixed = address.to_prefixed();
        let digest = prefixed
            .strip_prefix("sha256:")
            .expect("Hash always renders with sha256 prefix");
        format!("{}/sha256/{digest}", self.prefix)
    }

    /// Read a complete chunk under a caller-selected byte budget. Missing objects
    /// return `None`. A short response, excessive length or a digest mismatch is an error.
    pub async fn get_verified_bounded(
        &self,
        address: Hash,
        max_bytes: usize,
    ) -> GraphStoreResult<Option<Vec<u8>>> {
        let path = self.path_for(address)?;
        let response = match self.store.get(&path).await {
            Ok(response) => response,
            Err(ObjectStoreError::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(object_store_error(error)),
        };
        let full = 0..response.meta.size;
        collect_verified(response, full, address, max_bytes)
            .await
            .map(Some)
    }

    /// Read one raw (uncompressed) logical chunk from a physical pack. The caller
    /// supplies the pack address, byte range and logical digest from its accepted
    /// immutable index. The read never fetches the surrounding pack to verify a slice.
    pub async fn get_verified_range(
        &self,
        pack: Hash,
        range: Range<u64>,
        chunk: Hash,
        max_bytes: usize,
    ) -> GraphStoreResult<Option<Vec<u8>>> {
        checked_length(&range, max_bytes)?;
        let path = self.path_for(pack)?;
        if range.is_empty() {
            let meta = match self.store.head(&path).await {
                Ok(meta) => meta,
                Err(ObjectStoreError::NotFound { .. }) => return Ok(None),
                Err(error) => return Err(object_store_error(error)),
            };
            if range.start > meta.size {
                return Err(invalid_range());
            }
            require_address(chunk, &[])?;
            return Ok(Some(Vec::new()));
        }
        let options = GetOptions {
            range: Some(GetRange::Bounded(range.clone())),
            ..Default::default()
        };
        let response = match self.store.get_opts(&path, options).await {
            Ok(response) => response,
            Err(ObjectStoreError::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(object_store_error(error)),
        };
        collect_verified(response, range, chunk, max_bytes)
            .await
            .map(Some)
    }

    /// Create content once or verify a previously created object.
    /// Any transport failure after dispatch leaves the result unresolved,
    /// including failure to read a conflicting object.
    pub async fn create_or_verify(
        &self,
        address: Hash,
        bytes: &[u8],
    ) -> Result<ChunkPublishReceipt, ChunkPublicationError> {
        require_address(address, bytes).map_err(ChunkPublicationError::Refused)?;
        let path = self
            .path_for(address)
            .map_err(ChunkPublicationError::Refused)?;
        let unresolved = |error| ChunkPublicationError::Unknown {
            address,
            cause: object_store_error(error),
        };
        let options = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        let (disposition, e_tag) = match self
            .store
            .put_opts(&path, bytes.to_vec().into(), options)
            .await
        {
            Ok(result) => (ChunkPublishDisposition::Published, result.e_tag),
            Err(ObjectStoreError::AlreadyExists { .. }) => {
                let response = self.store.get(&path).await.map_err(unresolved)?;
                let e_tag = response.meta.e_tag.clone();
                let expected = 0..bytes.len() as u64;
                if response.meta.size != expected.end {
                    return Err(ChunkPublicationError::Integrity(invalid_range()));
                }
                verify_existing(response, bytes, address).await?;
                (ChunkPublishDisposition::AlreadyPresent, e_tag)
            }
            Err(error) => return Err(unresolved(error)),
        };
        Ok(ChunkPublishReceipt {
            address,
            key: path.to_string(),
            disposition,
            e_tag,
        })
    }

    fn path_for(&self, address: Hash) -> GraphStoreResult<Path> {
        Path::parse(self.key_for(address)).map_err(object_store_error)
    }
}

#[async_trait]
impl PublishByChunkHash for S3CompatibleChunkPublisher {
    async fn put_if_absent(
        &self,
        address: Hash,
        bytes: &[u8],
    ) -> GraphStoreResult<ChunkPublishReceipt> {
        self.create_or_verify(address, bytes)
            .await
            .map_err(Into::into)
    }

    async fn get_verified(&self, address: Hash) -> GraphStoreResult<Option<Vec<u8>>> {
        self.get_verified_bounded(address, DEFAULT_HISTORY_READ_BYTES)
            .await
    }

    async fn delete_owned(&self, address: Hash) -> GraphStoreResult<bool> {
        let path = self.path_for(address)?;
        match self.store.delete(&path).await {
            Ok(()) => Ok(true),
            Err(ObjectStoreError::NotFound { .. }) => Ok(false),
            Err(error) => Err(object_store_error(error)),
        }
    }
}

pub async fn publish_history_interval(
    publisher: &impl PublishByChunkHash,
    history: &HistoryFold,
    interval: &HistoryInterval,
) -> GraphStoreResult<Vec<ChunkPublishReceipt>> {
    let mut receipts = Vec::new();
    let mut seen = BTreeSet::new();
    for address in &interval.chunk_hashes {
        if !seen.insert(*address) {
            continue;
        }
        let bytes = history.chunk_bytes(*address).map_err(|error| {
            GraphStoreError::new("history_chunk_read_failed", error.to_string())
        })?;
        let bytes = bytes.ok_or_else(|| {
            GraphStoreError::new(
                "history_chunk_missing",
                format!("History interval references missing chunk {address}"),
            )
        })?;
        receipts.push(publisher.put_if_absent(*address, &bytes).await?);
    }
    Ok(receipts)
}

// The submitter's bytes already hashed to the requested address. Comparing
// each response frame with that slice avoids a second full allocation.
async fn verify_existing(
    response: GetResult,
    expected: &[u8],
    address: Hash,
) -> Result<(), ChunkPublicationError> {
    if response.range != (0..expected.len() as u64) {
        return Err(ChunkPublicationError::Integrity(invalid_range()));
    }
    let mut remaining = expected;
    let mut stream = response.into_stream();
    while let Some(part) =
        stream
            .try_next()
            .await
            .map_err(|error| ChunkPublicationError::Unknown {
                address,
                cause: object_store_error(error),
            })?
    {
        remaining = remaining.strip_prefix(part.as_ref()).ok_or_else(|| {
            ChunkPublicationError::Integrity(GraphStoreError::new(
                "history_chunk_hash_mismatch",
                "stored bytes differ from the submitted content address",
            ))
        })?;
    }
    if !remaining.is_empty() {
        return Err(ChunkPublicationError::Integrity(invalid_range()));
    }
    Ok(())
}

fn invalid_range() -> GraphStoreError {
    GraphStoreError::new(
        "history_chunk_range_invalid",
        "store response does not cover the exact chunk range",
    )
}

fn checked_length(range: &Range<u64>, max_bytes: usize) -> GraphStoreResult<usize> {
    let length = range
        .end
        .checked_sub(range.start)
        .ok_or_else(invalid_range)?;
    usize::try_from(length)
        .ok()
        .filter(|len| *len <= max_bytes)
        .ok_or_else(|| {
            GraphStoreError::new(
                "history_chunk_read_limit",
                format!("chunk requires {length} bytes, budget is {max_bytes}"),
            )
        })
}

async fn collect_verified(
    response: GetResult,
    expected: Range<u64>,
    address: Hash,
    max_bytes: usize,
) -> GraphStoreResult<Vec<u8>> {
    let length = checked_length(&expected, max_bytes)?;
    if response.range != expected || response.meta.size < expected.end {
        return Err(invalid_range());
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| {
        GraphStoreError::new(
            "history_chunk_read_limit",
            "cannot allocate the requested chunk budget",
        )
    })?;
    let mut stream = response.into_stream();
    while let Some(part) = stream.try_next().await.map_err(object_store_error)? {
        if part.len() > length - bytes.len() {
            return Err(invalid_range());
        }
        bytes.extend_from_slice(&part);
    }
    if bytes.len() != length {
        return Err(invalid_range());
    }
    require_address(address, &bytes)?;
    Ok(bytes)
}

fn canonical_prefix(prefix: String) -> GraphStoreResult<String> {
    let prefix = prefix.trim().trim_matches('/').to_string();
    if prefix.is_empty() {
        return Err(GraphStoreError::new(
            "history_publish_prefix_empty",
            "History publish prefix must be non-empty",
        ));
    }
    Path::parse(&prefix).map_err(object_store_error)?;
    Ok(prefix)
}

fn path_style_builder(
    endpoint: String,
    region: String,
    bucket: String,
    access_key_id: String,
    secret_access_key: String,
) -> GraphStoreResult<(AmazonS3Builder, String)> {
    let endpoint = required(endpoint, "S3 endpoint")?;
    let region = required(region, "S3 region")?;
    let bucket = required(bucket, "S3 bucket")?;
    let access_key_id = required(access_key_id, "S3 access key id")?;
    let secret_access_key = required(secret_access_key, "S3 secret access key")?;
    let builder = AmazonS3Builder::new()
        .with_allow_http(endpoint.starts_with("http://"))
        .with_endpoint(endpoint)
        .with_region(&region)
        .with_bucket_name(bucket)
        .with_access_key_id(access_key_id)
        .with_secret_access_key(secret_access_key)
        .with_virtual_hosted_style_request(false);
    Ok((builder, region))
}

fn required(value: String, field: &str) -> GraphStoreResult<String> {
    if value.trim().is_empty() {
        Err(GraphStoreError::new(
            "history_s3_config_missing",
            format!("{field} must be non-empty"),
        ))
    } else {
        Ok(value)
    }
}

fn required_env(name: &str) -> GraphStoreResult<String> {
    env::var(name).map_err(|_| missing_env(name))
}

fn missing_env(name: &str) -> GraphStoreError {
    GraphStoreError::new(
        "history_s3_env_missing",
        format!("required environment variable {name} is absent"),
    )
}

fn require_address(address: Hash, bytes: &[u8]) -> GraphStoreResult<()> {
    let actual = Hash::of(bytes);
    if actual == address {
        Ok(())
    } else {
        Err(GraphStoreError::new(
            "history_chunk_hash_mismatch",
            format!("History chunk hashes to {actual}, expected {address}"),
        ))
    }
}

fn object_store_error(error: impl ToString) -> GraphStoreError {
    GraphStoreError::new("history_object_store_error", error.to_string())
}

#[cfg(test)]
mod tests;

mod raw_pack;
pub use raw_pack::RawPackIndex;

#[cfg(not(target_arch = "wasm32"))]
mod multipart;
#[cfg(not(target_arch = "wasm32"))]
pub use multipart::{
    MultipartCopyError, MultipartCopyReceipt, MultipartSourcePin, MultipartUploadHandle,
    S3GuardedMultipartPublisher,
};
