use super::*;
use crate::history_object_store::PublishByChunkHash;
use std::env;
use std::error::Error;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;

#[derive(Clone, Copy, Debug)]
enum Finish {
    Occupied,
    Lost,
    Unobserved,
    AdvanceIdentical,
}

#[derive(Debug, Clone)]
struct FixtureConnector {
    policy: CompletionConnector,
    destination: AmazonS3,
    finish: Finish,
    path: Path,
}

impl HttpConnector for FixtureConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        let transport = ReqwestConnector::default().connect(options)?;
        Ok(HttpClient::new(CreateOnlyCompletion {
            inner: HttpClient::new(FixtureCompletion {
                transport,
                fixture: self.clone(),
            }),
            connector: self.policy.clone(),
        }))
    }
}

#[derive(Debug)]
struct FixtureCompletion {
    transport: HttpClient,
    fixture: FixtureConnector,
}

#[async_trait]
impl HttpService for FixtureCompletion {
    async fn call(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        assert_eq!(request.headers()["if-none-match"], "*");
        assert!(request.headers()["authorization"]
            .to_str()
            .unwrap()
            .contains("if-none-match"));
        match self.fixture.finish {
            Finish::Occupied => {
                // A different worker creates the same fixture key after the preflight read.
                self.fixture
                    .destination
                    .put(&self.fixture.path, "fixture sentinel".into())
                    .await
                    .unwrap();
                let response = self.transport.execute(request).await?;
                assert_eq!(response.status().as_u16(), 412);
                Ok(response)
            }
            Finish::Lost => {
                let response = self.transport.execute(request).await?;
                assert_eq!(response.status().as_u16(), 200);
                Err(fixture_transport_error())
            }
            Finish::Unobserved => Err(fixture_transport_error()),
            Finish::AdvanceIdentical => {
                let response = self.transport.execute(request).await?;
                assert_eq!(response.status().as_u16(), 200);
                let completed_version = response.headers()["x-amz-version-id"].clone();
                let store = &self.fixture.destination;
                let path = &self.fixture.path;
                let bytes = store.get(path).await.unwrap().bytes().await.unwrap();
                let upload = store.create_multipart(path).await.unwrap();
                let mut parts = Vec::new();
                for (index, offset) in (0..bytes.len()).step_by(PART_BYTES as usize).enumerate() {
                    let part = bytes.slice(offset..(offset + PART_BYTES as usize).min(bytes.len()));
                    parts.push(
                        store
                            .put_part(path, &upload, index, part.into())
                            .await
                            .unwrap(),
                    );
                }
                let later = store
                    .complete_multipart(path, &upload, parts)
                    .await
                    .unwrap();
                assert_ne!(later.version.as_deref(), completed_version.to_str().ok());
                assert_eq!(store.head(path).await.unwrap().version, later.version);
                Ok(response)
            }
        }
    }
}

fn fixture_transport_error() -> HttpError {
    HttpError::new(
        HttpErrorKind::Unknown,
        std::io::Error::other("fixture withheld the completion outcome"),
    )
}

#[derive(Clone, Debug)]
enum Interruption {
    LostInitiation(Arc<Mutex<Vec<MultipartId>>>),
    PendingPart(Arc<Notify>),
}

impl HttpConnector for Interruption {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(InterruptedFixture {
            transport: ReqwestConnector::default().connect(options)?,
            fault: self.clone(),
        }))
    }
}

#[derive(Debug)]
struct InterruptedFixture {
    transport: HttpClient,
    fault: Interruption,
}

#[async_trait]
impl HttpService for InterruptedFixture {
    async fn call(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        match &self.fault {
            Interruption::LostInitiation(uploads)
                if request.method() == "POST"
                    && request.uri().query().is_some_and(|query| {
                        url::form_urlencoded::parse(query.as_bytes())
                            .any(|(key, value)| key == "uploads" && value.is_empty())
                    }) =>
            {
                #[derive(Deserialize)]
                struct Initiated {
                    #[serde(rename = "UploadId")]
                    upload_id: MultipartId,
                }
                let response = self.transport.execute(request).await?;
                assert_eq!(response.status().as_u16(), 200);
                let bytes = response.into_body().bytes().await?;
                let initiated: Initiated = quick_xml::de::from_reader(bytes.as_ref()).unwrap();
                uploads.lock().await.push(initiated.upload_id);
                Err(HttpError::new(
                    HttpErrorKind::Interrupted,
                    std::io::Error::other("fixture lost an accepted initiation reply"),
                ))
            }
            Interruption::PendingPart(notify)
                if request.method() == "PUT"
                    && request
                        .uri()
                        .query()
                        .is_some_and(|query| query.contains("uploadId=")) =>
            {
                let response = self.transport.execute(request).await?;
                assert_eq!(response.status().as_u16(), 200);
                notify.notify_one();
                std::future::pending().await
            }
            _ => self.transport.execute(request).await,
        }
    }
}

struct Fixture {
    builder: AmazonS3Builder,
    prefix: String,
    endpoint: String,
    region: String,
    bucket: String,
    key: String,
    secret: String,
}

impl Fixture {
    fn open() -> Result<Self, Box<dyn Error>> {
        let endpoint = env::var("AWS_ENDPOINT_URL_S3")?;
        assert!(
            endpoint.starts_with("http://127.0.0.1:"),
            "use a disposable loopback endpoint"
        );
        let region = env::var("AWS_REGION")?;
        let bucket = env::var("AWS_BUCKET_NAME")?;
        let key = env::var("AWS_ACCESS_KEY_ID")?;
        let secret = env::var("AWS_SECRET_ACCESS_KEY")?;
        let (builder, _) = path_style_builder(
            endpoint.clone(),
            region.clone(),
            bucket.clone(),
            key.clone(),
            secret.clone(),
        )?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let prefix = format!(
            "{}/guarded-multipart/{nonce}",
            env::var("RUSTYRED_S3_TEST_PREFIX")?
        );
        Ok(Self {
            builder,
            prefix,
            endpoint,
            region,
            bucket,
            key,
            secret,
        })
    }

    fn versioned_source(&self) -> Result<S3CompatibleChunkPublisher, Box<dyn Error>> {
        Ok(S3CompatibleChunkPublisher::new(
            &self.endpoint,
            &self.region,
            env::var("RUSTYRED_S3_MULTIPART_SOURCE_BUCKET")?,
            &self.key,
            &self.secret,
            format!("{}/source", self.prefix),
        )?)
    }

    fn target(&self, name: &str) -> GraphStoreResult<S3GuardedMultipartPublisher> {
        self.target_in_bucket(name, &self.bucket)
    }

    fn target_in_bucket(
        &self,
        name: &str,
        bucket: &str,
    ) -> GraphStoreResult<S3GuardedMultipartPublisher> {
        S3GuardedMultipartPublisher::new(
            &self.endpoint,
            &self.region,
            bucket,
            &self.key,
            &self.secret,
            format!("{}/{name}", self.prefix),
        )
    }

    fn faulted_target(
        &self,
        name: &str,
        address: Hash,
        finish: Finish,
    ) -> Result<S3GuardedMultipartPublisher, Box<dyn Error>> {
        let bucket = if matches!(finish, Finish::AdvanceIdentical) {
            env::var("RUSTYRED_S3_MULTIPART_SOURCE_BUCKET")?
        } else {
            self.bucket.clone()
        };
        let mut target = self.target_in_bucket(name, &bucket)?;
        target.completion = self
            .builder
            .clone()
            .with_bucket_name(bucket)
            .with_http_connector(FixtureConnector {
                policy: CompletionConnector {
                    credentials: target.parts.credentials().clone(),
                    region: self.region.clone(),
                },
                destination: target.parts.clone(),
                finish,
                path: target.destination.path_for(address)?,
            })
            .build()?;
        Ok(target)
    }

    async fn cancel_after_staging(
        &self,
        name: &str,
        source: &S3CompatibleChunkPublisher,
        pin: &MultipartSourcePin,
    ) -> Result<S3GuardedMultipartPublisher, Box<dyn Error>> {
        let owner = self.target(name)?;
        let mut task_owner = owner.clone();
        let notified = Arc::new(Notify::new());
        task_owner.parts = self
            .builder
            .clone()
            .with_http_connector(Interruption::PendingPart(notified.clone()))
            .build()?;
        let task_source = source.clone();
        let task_pin = pin.clone();
        let task = tokio::spawn(async move {
            task_owner
                .copy_from(&task_source, &task_pin, task_pin.size)
                .await
        });
        tokio::time::timeout(Duration::from_secs(10), notified.notified()).await?;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        Ok(owner)
    }
}

#[test]
fn guards_s3_control_body_limit() -> Result<(), Box<dyn Error>> {
    tokio::runtime::Runtime::new()?.block_on(async {
        let at_limit = control_bytes(vec![0; CONTROL_RESPONSE_BYTES].into()).await?;
        assert_eq!(at_limit.len(), CONTROL_RESPONSE_BYTES);
        let beyond = control_bytes(vec![0; CONTROL_RESPONSE_BYTES + 1].into())
            .await
            .unwrap_err();
        assert_eq!(beyond.kind(), HttpErrorKind::Decode);
        Ok(())
    })
}

#[test]
#[ignore = "requires two disposable loopback buckets, one versioned"]
fn guarded_multipart_qualifies_pinned_copy_and_recovery() -> Result<(), Box<dyn Error>> {
    tokio::runtime::Runtime::new()?.block_on(async {
        let fixture = Fixture::open()?;
        let source = fixture.versioned_source()?;
        let mut bytes = vec![0x71; PART_BYTES as usize];
        bytes.extend_from_slice(b"last-part");
        let size = bytes.len() as u64;
        let address = Hash::of(&bytes);
        let path = source.path_for(address)?;
        source.create_or_verify(address, &bytes).await?;
        let pin = source.pin_multipart_source(address, size).await?.unwrap();
        assert!(pin.version.is_some(), "the fixture source bucket must have versioning enabled");
        assert_eq!(pin.size, size);
        source.store.put(&path, vec![0x72; bytes.len()].into()).await?;
        let latest = source.pin_multipart_source(address, size).await?.unwrap();
        assert_ne!(latest.version, pin.version);
        assert_ne!(latest.e_tag, pin.e_tag);

        let target = fixture.target("pinned")?;
        assert_refusal(target.copy_from(&source, &pin, size - 1).await, "history_chunk_read_limit");
        assert_refusal(target.copy_from(&source, &MultipartSourcePin {
            size: DEFAULT_HISTORY_READ_BYTES as u64 + 1, ..pin.clone()
        }, u64::MAX).await, "history_chunk_read_limit");
        let published = target.copy_from(&source, &pin, size).await?;
        assert_eq!(published.publication.disposition, ChunkPublishDisposition::Published);
        assert_eq!(published.committed_version, None);
        assert_eq!(target.destination().get_verified_bounded(address, bytes.len()).await?, Some(bytes.clone()));
        assert_eq!(target.copy_from(&source, &pin, size).await?.publication.disposition, ChunkPublishDisposition::AlreadyPresent);
        println!("version-pinned multipart preserved both parts and replay verified the destination");

        let wrong = fixture.target("wrong-digest")?;
        let error = wrong.copy_from(&source, &latest, size).await.unwrap_err();
        assert!(matches!(error, MultipartCopyError::Publication(ChunkPublicationError::Integrity(error)) if error.code == "history_chunk_hash_mismatch"));
        assert!(wrong.destination().get_verified_bounded(address, bytes.len()).await?.is_none());
        let stale = fixture.target("stale-etag")?;
        let error = stale.copy_from(&source, &MultipartSourcePin { version: None, ..pin.clone() }, size).await.unwrap_err();
        assert!(matches!(error, MultipartCopyError::Publication(ChunkPublicationError::Refused(_))));
        assert!(stale.destination().get_verified_bounded(address, bytes.len()).await?.is_none());
        println!("wrong digest and stale source pin aborted with no visible destination");

        let occupied = fixture.faulted_target("occupied", address, Finish::Occupied)?;
        let error = occupied.copy_from(&source, &pin, size).await.unwrap_err();
        assert!(matches!(error, MultipartCopyError::Publication(ChunkPublicationError::Integrity(_))));
        let occupied_path = occupied.destination.path_for(address)?;
        assert_eq!(occupied.parts.get(&occupied_path).await?.bytes().await?.as_ref(), b"fixture sentinel");
        println!("signed conditional completion returned 412 and preserved the competing object");

        let lost = fixture.faulted_target("lost-ack", address, Finish::Lost)?;
        let recovered = lost.copy_from(&source, &pin, size).await?;
        assert_eq!(recovered.publication.disposition, ChunkPublishDisposition::AlreadyPresent);
        assert_eq!(recovered.committed_version, None);
        assert_eq!(lost.destination().get_verified_bounded(address, bytes.len()).await?, Some(bytes.clone()));
        let unobserved = fixture.faulted_target("unobserved", address, Finish::Unobserved)?;
        let error = unobserved.copy_from(&source, &pin, size).await.unwrap_err();
        assert!(matches!(error, MultipartCopyError::Publication(ChunkPublicationError::Unknown { address: hash, .. }) if hash == address));
        assert!(unobserved.destination().get_verified_bounded(address, bytes.len()).await?.is_none());
        println!("lost accepted reply recovered exact bytes, and absence stayed unresolved");

        let versioned = fixture.faulted_target("version-receipt", address, Finish::AdvanceIdentical)?;
        let versioned_path = versioned.destination.path_for(address)?;
        let version_receipt = versioned.copy_from(&source, &pin, size).await?;
        let original_version = version_receipt.committed_version.expect("completed version");
        let later = versioned.parts.head(&versioned_path).await?;
        assert_ne!(later.version.as_deref(), Some(original_version.as_str()));
        assert_eq!(later.e_tag, version_receipt.publication.e_tag);
        assert_eq!(versioned.copy_from(&source, &pin, size).await?.committed_version, None);
        println!("completion receipt verified its exact generation after an identical later version");

        let mut lost_create = fixture.target("lost-initiation")?;
        let uploads = Arc::new(Mutex::new(Vec::new()));
        lost_create.initiation = single_attempt_initiation(fixture.builder.clone())
            .with_http_connector(Interruption::LostInitiation(uploads.clone())).build()?;
        let error = lost_create.copy_from(&source, &pin, size).await.unwrap_err();
        assert!(matches!(error, MultipartCopyError::InitiationUnresolved { address: hash, .. } if hash == address));
        assert!(lost_create.destination().get_verified_bounded(address, bytes.len()).await?.is_none());
        assert_eq!(uploads.lock().await.len(), 1, "one uncertain attempt must never retry initiation");
        assert_refusal(lost_create.copy_from(&source, &pin, size).await, "history_multipart_initiation_unresolved");
        let another = MultipartSourcePin { address: Hash::of(b"another fixture address"), ..pin.clone() };
        assert_refusal(lost_create.clone().copy_from(&source, &another, size).await,
            "history_multipart_initiation_unresolved");
        let reopened = fixture.target("lost-initiation")?;
        assert_refusal(reopened.copy_from(&source, &pin, size).await, "history_multipart_pending_upload");
        let lost_path = reopened.destination.path_for(address)?;
        let pending = reopened.list_uploads(&lost_path).await?.uploads;
        assert_eq!(pending.len(), 1);
        assert_eq!(uploads.lock().await.as_slice(), [pending[0].upload_id.clone()]);
        reopened.parts.abort_multipart(&lost_path, &pending[0].upload_id).await?;
        assert!(reopened.list_uploads(&lost_path).await?.uploads.is_empty());
        println!("a lost initiation reply created one upload and reopened admission refused the pending key");

        let live_owner = fixture.cancel_after_staging("canceled-recovery", &source, &pin).await?;
        let blocked: MultipartCopyError = live_owner.copy_from(&source, &another, size).await.unwrap_err();
        let MultipartCopyError::CleanupUnresolved { handle, .. } = blocked else {
            panic!("new key must wait for the canceled upload: {blocked}");
        };
        let canceled_path = live_owner.destination.path_for(address)?;
        let pending = live_owner.list_uploads(&canceled_path).await?.uploads;
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].upload_id, handle.upload_id());
        live_owner.abort_upload(&handle).await?;
        assert_eq!(live_owner.copy_from(&source, &pin, size).await?.publication.disposition,
            ChunkPublishDisposition::Published);
        assert!(live_owner.destination().delete_owned(address).await?);
        println!("live admission retained the canceled upload ID and reopened after exact abort");

        drop(fixture.cancel_after_staging("canceled", &source, &pin).await?);
        let reopened = fixture.target("canceled")?;
        assert_refusal(reopened.copy_from(&source, &pin, size).await, "history_multipart_pending_upload");
        let canceled_path = reopened.destination.path_for(address)?;
        let pending = reopened.list_uploads(&canceled_path).await?.uploads;
        assert_eq!(pending.len(), 1);
        println!("canceled owner left one scoped upload with a staged part and reopened admission refused it");
        if env::var("RUSTYRED_S3_MULTIPART_LEAVE_FOR_EXPIRY").as_deref() == Ok("1") {
            println!("fixture_pending_multipart_key={canceled_path}");
        } else {
            reopened.parts.abort_multipart(&canceled_path, &pending[0].upload_id).await?;
        }

        let empty_source = fixture.target("empty-source")?;
        let empty = fixture.target("empty")?;
        let empty_address = Hash::of(b"");
        empty_source.destination().create_or_verify(empty_address, b"").await?;
        let empty_pin = empty_source.destination().pin_multipart_source(empty_address, 0).await?.unwrap();
        assert!(empty_pin.version.is_none());
        assert_eq!(empty.copy_from(empty_source.destination(), &empty_pin, 0).await?.publication.disposition,
            ChunkPublishDisposition::Published);
        assert_eq!(empty.destination().get_verified_bounded(empty_address, 0).await?, Some(Vec::new()));
        assert!(empty_source.destination().delete_owned(empty_address).await?);
        assert!(empty.destination().delete_owned(empty_address).await?);
        assert!(empty.list_uploads(&empty.destination.path_for(empty_address)?).await?.uploads.is_empty());
        println!("unversioned ETag-only source and zero-length destination stayed readable");

        for target in [&target, &wrong, &stale, &occupied, &lost, &unobserved, &versioned] {
            let path = target.destination.path_for(address)?;
            assert!(target.list_uploads(&path).await?.uploads.is_empty());
        }
        for target in [target, occupied, lost] {
            assert!(target.destination().delete_owned(address).await?);
        }
        Ok(())
    })
}

fn assert_refusal(result: Result<MultipartCopyReceipt, MultipartCopyError>, code: &str) {
    let error = result.unwrap_err();
    assert!(
        matches!(&error, MultipartCopyError::Publication(ChunkPublicationError::Refused(error)) if error.code == code),
        "expected {code}, got {error}"
    );
}
