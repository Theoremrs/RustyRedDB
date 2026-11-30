//! Read-through multipart copy with a pinned source and a create-only destination.

use super::{
    canonical_prefix, invalid_range, object_store_error, path_style_builder, ChunkPublicationError,
    ChunkPublishDisposition, ChunkPublishReceipt, GetOptions, GetRange, GraphStoreError,
    GraphStoreResult, Hash, ObjectStore, ObjectStoreError, Path, S3CompatibleChunkPublisher,
    DEFAULT_HISTORY_READ_BYTES,
};
use async_trait::async_trait;
use futures_util::TryStreamExt;
use object_store::aws::{AmazonS3, AmazonS3Builder, AwsAuthorizer, AwsCredentialProvider};
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpRequestBody,
    HttpResponse, HttpResponseBody, HttpService, ReqwestConnector,
};
use object_store::multipart::{MultipartStore, PartId};
use object_store::{ClientOptions, MultipartId, PutResult, RetryConfig};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::sync::Arc;
use tokio::sync::Mutex;
use url::Url;

const PART_BYTES: u64 = 5 * 1024 * 1024;
const CONTROL_RESPONSE_BYTES: usize = 16 * 1024;

/// The source generation to request at every range read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultipartSourcePin {
    pub address: Hash,
    pub size: u64,
    pub e_tag: String,
    pub version: Option<String>,
}

/// Content evidence plus the exact accepted generation when the provider returned one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultipartCopyReceipt {
    pub publication: ChunkPublishReceipt,
    /// Present only after a successful completion and verification by its version ID.
    pub committed_version: Option<String>,
}

/// The destination and exact upload to abort after a failed cleanup.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultipartUploadHandle {
    scope: Arc<MultipartScope>,
    address: Hash,
    upload_id: MultipartId,
}

impl MultipartUploadHandle {
    pub fn address(&self) -> Hash {
        self.address
    }

    pub fn upload_id(&self) -> &str {
        &self.upload_id
    }
}

/// Failure to publish or to settle an upload's exact cleanup.
#[derive(Debug, thiserror::Error)]
pub enum MultipartCopyError {
    #[error(transparent)]
    Publication(#[from] ChunkPublicationError),
    /// The server may have created an upload, but returned no usable upload ID.
    #[error("multipart initiation at {address} is unresolved: {cause}")]
    InitiationUnresolved {
        address: Hash,
        cause: GraphStoreError,
    },
    #[error("cleanup of multipart upload {} at {} is unresolved: {cleanup}", handle.upload_id(), handle.address())]
    CleanupUnresolved {
        handle: MultipartUploadHandle,
        /// A verified destination, if observed independently after a failed completion.
        destination: Option<ChunkPublishReceipt>,
        operation: Box<ChunkPublicationError>,
        cleanup: GraphStoreError,
    },
}

/// Opt-in publisher for S3 profiles qualified for conditional multipart completion.
#[derive(Clone)]
pub struct S3GuardedMultipartPublisher {
    destination: S3CompatibleChunkPublisher,
    parts: AmazonS3,
    initiation: AmazonS3,
    completion: AmazonS3,
    scope: Arc<MultipartScope>,
    inventory: HttpClient,
    region: String,
    admission: Arc<Mutex<MultipartAdmission>>,
}

enum MultipartAdmission {
    Ready,
    InitiationUnresolved,
    UploadUnresolved(MultipartUploadHandle),
}

#[derive(Debug, Eq, PartialEq)]
struct MultipartScope {
    bucket_url: Url,
    key_prefix: String,
}

#[derive(Deserialize)]
#[serde(rename = "ListMultipartUploadsResult", rename_all = "PascalCase")]
struct MultipartInventory {
    bucket: String,
    prefix: String,
    is_truncated: bool,
    #[serde(default, rename = "Upload")]
    uploads: Vec<InventoryUpload>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct InventoryUpload {
    key: String,
    upload_id: String,
}

impl S3CompatibleChunkPublisher {
    /// Capture a strong ETag, size and optional version for an existing source.
    /// This records metadata. `copy_from` verifies the actual SHA-256 before completion.
    pub async fn pin_multipart_source(
        &self,
        address: Hash,
        byte_limit: u64,
    ) -> GraphStoreResult<Option<MultipartSourcePin>> {
        let path = self.path_for(address)?;
        let meta = match self.store.head(&path).await {
            Ok(meta) => meta,
            Err(ObjectStoreError::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(object_store_error(error)),
        };
        let pin = MultipartSourcePin {
            address,
            size: meta.size,
            e_tag: meta.e_tag.ok_or_else(source_pin_invalid)?,
            version: meta.version,
        };
        validate_pin(&pin, byte_limit)?;
        Ok(Some(pin))
    }
}

impl S3GuardedMultipartPublisher {
    /// Open a dedicated prefix controlled by one admission owner. The profile
    /// must provide authoritative multipart inventory and a finite provider
    /// lifecycle for abandoned uploads in this prefix.
    pub fn new(
        endpoint: impl Into<String>,
        region: impl Into<String>,
        bucket: impl Into<String>,
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
        prefix: impl Into<String>,
    ) -> GraphStoreResult<Self> {
        let prefix = canonical_prefix(prefix.into())?;
        let endpoint = endpoint.into();
        let bucket = bucket.into();
        let (builder, region) = path_style_builder(
            endpoint.clone(),
            region.into(),
            bucket.clone(),
            access_key_id.into(),
            secret_access_key.into(),
        )?;
        let bucket_url = multipart_bucket_url(&endpoint, &bucket)?;
        let scope = Arc::new(MultipartScope {
            bucket_url,
            key_prefix: format!("{prefix}/sha256/"),
        });
        let inventory = ReqwestConnector::default()
            .connect(&ClientOptions::new().with_allow_http(endpoint.starts_with("http://")))
            .map_err(object_store_error)?;
        let parts = builder.clone().build().map_err(object_store_error)?;
        let initiation = single_attempt_initiation(builder.clone())
            .with_http_connector(BoundedControlConnector)
            .build()
            .map_err(object_store_error)?;
        let completion = builder
            .with_http_connector(CompletionConnector {
                credentials: parts.credentials().clone(),
                region: region.clone(),
            })
            .build()
            .map_err(object_store_error)?;
        Ok(Self {
            destination: S3CompatibleChunkPublisher {
                store: Arc::new(parts.clone()),
                prefix,
            },
            parts,
            initiation,
            completion,
            scope,
            inventory,
            region,
            admission: Arc::new(Mutex::new(MultipartAdmission::Ready)),
        })
    }

    pub fn destination(&self) -> &S3CompatibleChunkPublisher {
        &self.destination
    }

    /// Retry aborting only the upload named by a cleanup error from this scope.
    /// The same destination configuration can be reopened before calling this.
    pub async fn abort_upload(&self, handle: &MultipartUploadHandle) -> GraphStoreResult<()> {
        if self.scope != handle.scope {
            return Err(GraphStoreError::new(
                "history_multipart_cleanup_scope",
                "upload handle belongs to a different destination scope",
            ));
        }
        let mut admission = self.admission.lock().await;
        self.abort_exact(handle).await?;
        if matches!(&*admission, MultipartAdmission::UploadUnresolved(active) if active == handle) {
            *admission = MultipartAdmission::Ready;
        }
        Ok(())
    }

    async fn abort_exact(&self, handle: &MultipartUploadHandle) -> GraphStoreResult<()> {
        let path = self.destination.path_for(handle.address)?;
        match self.parts.abort_multipart(&path, &handle.upload_id).await {
            Ok(()) | Err(ObjectStoreError::NotFound { .. }) => Ok(()),
            Err(error) => Err(object_store_error(error)),
        }
    }

    /// Publish the exact pinned source bytes under their SHA-256. Sequential
    /// five-MiB requests hold one part at a time. The full digest is verified
    /// while the parts are still invisible, before create-only completion.
    /// A retry verifies the destination before attempting another upload.
    pub async fn copy_from(
        &self,
        source: &S3CompatibleChunkPublisher,
        pin: &MultipartSourcePin,
        byte_limit: u64,
    ) -> Result<MultipartCopyReceipt, MultipartCopyError> {
        validate_pin(pin, byte_limit).map_err(ChunkPublicationError::Refused)?;
        let address = pin.address;
        let path = self
            .destination
            .path_for(address)
            .map_err(ChunkPublicationError::Refused)?;
        // Hold the admission slot through the operation. Clones share it.
        let mut admission = self.admission.lock().await;
        if let Some(receipt) = self.verify_destination(&path, pin, None).await? {
            return Ok(content_receipt(receipt));
        }
        let source_path = source
            .path_for(address)
            .map_err(ChunkPublicationError::Refused)?;
        match &*admission {
            MultipartAdmission::Ready => {}
            MultipartAdmission::InitiationUnresolved => {
                return Err(ChunkPublicationError::Refused(GraphStoreError::new(
                    "history_multipart_initiation_unresolved",
                    "new uploads are held after an unresolved initiation",
                ))
                .into());
            }
            MultipartAdmission::UploadUnresolved(handle) => {
                return Err(MultipartCopyError::CleanupUnresolved {
                    handle: handle.clone(),
                    destination: None,
                    operation: Box::new(unknown(
                        handle.address,
                        "prior multipart operation ended without confirmation",
                    )),
                    cleanup: GraphStoreError::new(
                        "history_multipart_cleanup_pending",
                        "settle the prior upload before starting another",
                    ),
                });
            }
        }
        self.require_empty_inventory(&path).await?;
        // A dropped future while waiting for Create also leaves admission held.
        *admission = MultipartAdmission::InitiationUnresolved;
        let upload_id = self
            .initiation
            .create_multipart(&path)
            .await
            .map_err(|error| MultipartCopyError::InitiationUnresolved {
                address,
                cause: object_store_error(error),
            })?;
        if upload_id.is_empty() {
            return Err(MultipartCopyError::InitiationUnresolved {
                address,
                cause: GraphStoreError::new(
                    "history_multipart_upload_id",
                    "provider did not return a usable upload ID",
                ),
            });
        }
        let handle = MultipartUploadHandle {
            scope: self.scope.clone(),
            address,
            upload_id,
        };
        // Keep the exact ID in the admission slot when this future is canceled.
        *admission = MultipartAdmission::UploadUnresolved(handle.clone());
        let parts = match self
            .upload_verified_parts(source, &source_path, pin, &path, &handle.upload_id)
            .await
        {
            Ok(parts) => parts,
            Err(error) => {
                return self.cleanup(&mut admission, handle, error, None).await;
            }
        };
        match self
            .completion
            .complete_multipart(&path, &handle.upload_id, parts)
            .await
        {
            Ok(written) => {
                *admission = MultipartAdmission::Ready;
                let committed_version = generation(&written).map(str::to_owned);
                let Some(mut receipt) = self.verify_destination(&path, pin, Some(&written)).await?
                else {
                    return Err(unknown(address, "accepted destination is not visible").into());
                };
                receipt.disposition = ChunkPublishDisposition::Published;
                Ok(MultipartCopyReceipt {
                    publication: receipt,
                    committed_version,
                })
            }
            Err(error) => {
                let observed = self.verify_destination(&path, pin, None).await;
                let (operation, destination) = match observed {
                    Err(failure @ ChunkPublicationError::Integrity(_)) => (failure, None),
                    Err(failure) => (
                        unknown(address, format!("complete: {error}; verify: {failure}")),
                        None,
                    ),
                    Ok(destination) => (unknown(address, error), destination),
                };
                self.cleanup(&mut admission, handle, operation, destination)
                    .await
            }
        }
    }

    async fn require_empty_inventory(&self, path: &Path) -> Result<(), ChunkPublicationError> {
        let inventory = self.list_uploads(path).await.map_err(|error| {
            ChunkPublicationError::Refused(GraphStoreError::new(
                "history_multipart_inventory",
                format!("multipart admission could not verify scope inventory: {error}"),
            ))
        })?;
        if inventory.is_truncated || !inventory.uploads.is_empty() {
            return Err(ChunkPublicationError::Refused(GraphStoreError::new(
                "history_multipart_pending_upload",
                "the destination key has a pending multipart upload",
            )));
        }
        Ok(())
    }

    async fn list_uploads(&self, path: &Path) -> GraphStoreResult<MultipartInventory> {
        let key = path.as_ref();
        let mut url = self.scope.bucket_url.clone();
        url.query_pairs_mut()
            .append_key_only("uploads")
            .append_pair("max-uploads", "1")
            .append_pair("prefix", key);
        let mut request = HttpRequest::new(HttpRequestBody::empty());
        *request.uri_mut() = url.as_str().parse().map_err(object_store_error)?;
        let credentials = self
            .parts
            .credentials()
            .get_credential()
            .await
            .map_err(object_store_error)?;
        AwsAuthorizer::new(&credentials, "s3", &self.region).authorize(&mut request, None);
        let response = self
            .inventory
            .execute(request)
            .await
            .map_err(object_store_error)?;
        if !response.status().is_success() {
            return Err(object_store_error(response.status()));
        }
        let bytes = control_bytes(response.into_body())
            .await
            .map_err(object_store_error)?;
        let inventory: MultipartInventory =
            quick_xml::de::from_reader(bytes.as_slice()).map_err(object_store_error)?;
        if inventory.prefix != key
            || inventory.bucket != self.scope.bucket_url.path().trim_start_matches('/')
            || inventory.uploads.len() > 1
            || inventory
                .uploads
                .iter()
                .any(|upload| upload.key != key || upload.upload_id.is_empty())
        {
            return Err(object_store_error(
                "provider returned a different multipart inventory scope",
            ));
        }
        Ok(inventory)
    }

    async fn upload_verified_parts(
        &self,
        source: &S3CompatibleChunkPublisher,
        source_path: &Path,
        pin: &MultipartSourcePin,
        destination: &Path,
        upload_id: &MultipartId,
    ) -> Result<Vec<PartId>, ChunkPublicationError> {
        let mut digest = Sha256::new();
        let mut parts = Vec::new();
        let mut offset = 0;
        loop {
            let end = (offset + PART_BYTES).min(pin.size);
            let bytes = read_source_part(source, source_path, pin, offset..end).await?;
            digest.update(&bytes);
            let part = self
                .parts
                .put_part(destination, upload_id, parts.len(), bytes.into())
                .await
                .map_err(|error| unknown(pin.address, error))?;
            parts.push(part);
            if end == pin.size {
                break;
            }
            offset = end;
        }
        check_digest(digest, pin.address).map_err(ChunkPublicationError::Integrity)?;
        Ok(parts)
    }

    async fn verify_destination(
        &self,
        path: &Path,
        pin: &MultipartSourcePin,
        written: Option<&PutResult>,
    ) -> Result<Option<ChunkPublishReceipt>, ChunkPublicationError> {
        let version = written.and_then(generation);
        let expected_etag = written.and_then(|result| result.e_tag.as_ref());
        let options = GetOptions {
            version: version.map(str::to_owned),
            if_match: expected_etag.cloned(),
            ..Default::default()
        };
        let response = match self.destination.store.get_opts(path, options).await {
            Ok(response) => response,
            Err(ObjectStoreError::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(unknown(pin.address, error)),
        };
        if response.meta.size != pin.size || response.range != (0..pin.size) {
            return Err(ChunkPublicationError::Integrity(invalid_range()));
        }
        let e_tag = response.meta.e_tag.clone();
        if version.is_some_and(|version| response.meta.version.as_deref() != Some(version))
            || expected_etag.is_some_and(|expected| e_tag.as_ref() != Some(expected))
        {
            return Err(ChunkPublicationError::Integrity(GraphStoreError::new(
                "history_multipart_destination_changed",
                "completion and verified destination generation differ",
            )));
        }
        let mut remaining = pin.size;
        let mut digest = Sha256::new();
        let mut stream = response.into_stream();
        while let Some(bytes) = stream
            .try_next()
            .await
            .map_err(|error| unknown(pin.address, error))?
        {
            remaining = remaining
                .checked_sub(bytes.len() as u64)
                .ok_or_else(|| ChunkPublicationError::Integrity(invalid_range()))?;
            digest.update(bytes);
        }
        if remaining != 0 {
            return Err(ChunkPublicationError::Integrity(invalid_range()));
        }
        check_digest(digest, pin.address).map_err(ChunkPublicationError::Integrity)?;
        Ok(Some(ChunkPublishReceipt {
            address: pin.address,
            key: path.to_string(),
            disposition: ChunkPublishDisposition::AlreadyPresent,
            e_tag,
        }))
    }

    async fn cleanup(
        &self,
        admission: &mut MultipartAdmission,
        handle: MultipartUploadHandle,
        operation: ChunkPublicationError,
        destination: Option<ChunkPublishReceipt>,
    ) -> Result<MultipartCopyReceipt, MultipartCopyError> {
        match self.abort_exact(&handle).await {
            Ok(()) => {
                *admission = MultipartAdmission::Ready;
                destination
                    .map(content_receipt)
                    .ok_or_else(|| operation.into())
            }
            Err(cleanup) => Err(MultipartCopyError::CleanupUnresolved {
                handle,
                destination,
                operation: Box::new(operation),
                cleanup,
            }),
        }
    }
}

fn multipart_bucket_url(endpoint: &str, bucket: &str) -> GraphStoreResult<Url> {
    let mut url = Url::parse(endpoint).map_err(object_store_error)?;
    if !matches!(url.scheme(), "http" | "https")
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || bucket.is_empty()
        || !bucket.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'-')
        })
    {
        return Err(GraphStoreError::new(
            "history_multipart_endpoint",
            "guarded multipart requires an HTTP(S) origin and a path-style S3 bucket name",
        ));
    }
    url.set_path(bucket);
    Ok(url)
}

fn single_attempt_initiation(builder: AmazonS3Builder) -> AmazonS3Builder {
    // The SDK treats this request as idempotent. A retry can orphan a second
    // upload when the server accepted the first request.
    builder.with_retry(RetryConfig {
        max_retries: 0,
        ..Default::default()
    })
}

async fn control_bytes(body: HttpResponseBody) -> Result<Vec<u8>, HttpError> {
    let mut bytes = Vec::new();
    let mut stream = body.bytes_stream();
    while let Some(chunk) = stream.try_next().await? {
        if chunk.len() > CONTROL_RESPONSE_BYTES - bytes.len() {
            return Err(HttpError::new(
                HttpErrorKind::Decode,
                std::io::Error::other("multipart control response exceeded its 16 KiB bound"),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn bounded_control_response(response: HttpResponse) -> Result<HttpResponse, HttpError> {
    let (parts, body) = response.into_parts();
    Ok(HttpResponse::from_parts(
        parts,
        control_bytes(body).await?.into(),
    ))
}

#[derive(Debug)]
struct BoundedControlConnector;

impl HttpConnector for BoundedControlConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(BoundedControlTransport(
            ReqwestConnector::default().connect(options)?,
        )))
    }
}

#[derive(Debug)]
struct BoundedControlTransport(HttpClient);

#[async_trait]
impl HttpService for BoundedControlTransport {
    async fn call(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        bounded_control_response(self.0.execute(request).await?).await
    }
}

fn generation(written: &PutResult) -> Option<&str> {
    written
        .version
        .as_deref()
        .filter(|id| !id.is_empty() && *id != "null")
}

fn content_receipt(publication: ChunkPublishReceipt) -> MultipartCopyReceipt {
    MultipartCopyReceipt {
        publication,
        committed_version: None,
    }
}

async fn read_source_part(
    source: &S3CompatibleChunkPublisher,
    path: &Path,
    pin: &MultipartSourcePin,
    range: Range<u64>,
) -> Result<Vec<u8>, ChunkPublicationError> {
    let options = GetOptions {
        if_match: Some(pin.e_tag.clone()),
        version: pin.version.clone(),
        range: (!range.is_empty()).then(|| GetRange::Bounded(range.clone())),
        ..Default::default()
    };
    let response = source
        .store
        .get_opts(path, options)
        .await
        .map_err(|error| ChunkPublicationError::Refused(object_store_error(error)))?;
    if response.meta.e_tag.as_deref() != Some(pin.e_tag.as_str())
        || response.meta.version != pin.version
    {
        return Err(ChunkPublicationError::Refused(source_pin_invalid()));
    }
    if response.meta.size != pin.size || response.range != range {
        return Err(ChunkPublicationError::Integrity(invalid_range()));
    }
    let size = (range.end - range.start) as usize;
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| ChunkPublicationError::Refused(size_limit()))?;
    let mut stream = response.into_stream();
    while let Some(bytes) = stream
        .try_next()
        .await
        .map_err(|error| ChunkPublicationError::Refused(object_store_error(error)))?
    {
        if bytes.len() > size - data.len() {
            return Err(ChunkPublicationError::Integrity(invalid_range()));
        }
        data.extend_from_slice(&bytes);
    }
    if data.len() != size {
        return Err(ChunkPublicationError::Integrity(invalid_range()));
    }
    Ok(data)
}

fn validate_pin(pin: &MultipartSourcePin, byte_limit: u64) -> GraphStoreResult<()> {
    if pin.size > byte_limit.min(DEFAULT_HISTORY_READ_BYTES as u64) {
        return Err(size_limit());
    }
    let strong = pin
        .e_tag
        .strip_prefix('"')
        .and_then(|tag| tag.strip_suffix('"'))
        .is_some_and(|tag| {
            !tag.is_empty() && tag.bytes().all(|b| b.is_ascii_graphic() && b != b'"')
        });
    if !strong || pin.version.as_deref() == Some("") {
        return Err(source_pin_invalid());
    }
    Ok(())
}

fn size_limit() -> GraphStoreError {
    GraphStoreError::new(
        "history_chunk_read_limit",
        "multipart copy exceeds its byte budget",
    )
}

fn source_pin_invalid() -> GraphStoreError {
    GraphStoreError::new(
        "history_multipart_source_pin",
        "source lacks or differs from the requested ETag or version",
    )
}

fn check_digest(digest: Sha256, expected: Hash) -> GraphStoreResult<()> {
    if Hash::from_bytes(digest.finalize().into()) != expected {
        return Err(GraphStoreError::new(
            "history_chunk_hash_mismatch",
            "multipart bytes differ from their content address",
        ));
    }
    Ok(())
}

fn unknown(address: Hash, error: impl ToString) -> ChunkPublicationError {
    ChunkPublicationError::Unknown {
        address,
        cause: object_store_error(error),
    }
}

#[derive(Clone, Debug)]
struct CompletionConnector {
    credentials: AwsCredentialProvider,
    region: String,
}

impl HttpConnector for CompletionConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(CreateOnlyCompletion {
            inner: ReqwestConnector::default().connect(options)?,
            connector: self.clone(),
        }))
    }
}

#[derive(Debug)]
struct CreateOnlyCompletion {
    inner: HttpClient,
    connector: CompletionConnector,
}

#[async_trait]
impl HttpService for CreateOnlyCompletion {
    async fn call(&self, mut request: HttpRequest) -> Result<HttpResponse, HttpError> {
        // A future transport change must fail closed, since the underlying
        // MultipartStore default is an unconditional overwrite.
        let completion = request
            .uri()
            .query()
            .and_then(|q| q.strip_prefix("uploadId="))
            .is_some_and(|id| !id.is_empty() && !id.contains('&'));
        if request.method() != "POST" || !completion {
            return Err(HttpError::new(
                HttpErrorKind::Unknown,
                std::io::Error::other("the guarded S3 client accepts only a multipart completion"),
            ));
        }
        request
            .headers_mut()
            .insert("if-none-match", "*".parse().expect("static header value"));
        let credential = self
            .connector
            .credentials
            .get_credential()
            .await
            .map_err(|error| HttpError::new(HttpErrorKind::Unknown, error))?;
        AwsAuthorizer::new(&credential, "s3", &self.connector.region).authorize(&mut request, None);
        bounded_control_response(self.inner.execute(request).await?).await
    }
}

#[cfg(test)]
mod tests;
