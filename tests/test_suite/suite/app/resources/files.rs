//! Files over the real resource stack, PostgreSQL and the multipart parser (plan P4 Task 13;
//! design §8.18.3 C, §8.18.6.4, §8.18.7).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed `FilesProvider` stub
//! `UploadFiles`. It keeps the bytes each deployment received and the ids it handed out and
//! imitates no provider's wire format. The upload, the validation, the tee, the ownership, the
//! storage meter and the activation transaction run for real.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::{BoxFuture, join_all};
use futures_util::stream::BoxStream;
use futures_util::{StreamExt, stream};
use http::{HeaderMap, HeaderValue, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::jobs::batches::{BatchesConfig, BatchesEndpoint, BatchesService};
use litellm_app::resources::files::{
    ByteUpload, FileUpload, FilesConfig, FilesEndpoint, FilesService,
};
use litellm_app::resources::{
    BindingTarget, Deleters, ManagedResourceService, ResourceEndpoint, ResourcesConfig,
};
use litellm_app::uploads::BodyStream;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_domain::jobs::bounds::{BatchEndpoint, GroupBound};
use litellm_domain::managed::ManagedId;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_domain::usage::Usage;
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_ports::provider::{
    BatchesProvider, Call, CancelAck, Capabilities, Created, DeleteOutcome, DeploymentView,
    FamilyPorts, FilesProvider, JobPoll, ParamMatrix, ProtocolSet, Provider, ProviderFuture,
    ProviderId, ProviderJobRef, ProviderPorts, ProviderRegistry, ProviderResourceRef,
    ResolvedCredentials, Upload, UpstreamError,
};
use litellm_ports::resources::{Finish, ResourceRepo};
use litellm_protocol::{Nullable, batches, files};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_test_suite::stubs::StubBound;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;
use ulid::Ulid;

use super::{Kind, MODEL, World, world};
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Rig, STUB, STUB_EMBED, STUB_RESPONSES, closed_base};
use crate::support::bounded;

const OTHER_PROVIDER: &str = STUB;
const PRICED: &str = "gpt-4o";

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

type Check = fn(&AppError) -> bool;

fn is_invalid(error: &AppError) -> bool {
    matches!(error, AppError::InvalidRequest { .. })
}

fn is_forbidden(error: &AppError) -> bool {
    matches!(
        error,
        AppError::Auth(litellm_app::auth::AuthError::Forbidden)
    )
}

fn is_unsupported(error: &AppError) -> bool {
    matches!(error, AppError::UnsupportedMediaType)
}

fn is_unknown_model(error: &AppError) -> bool {
    matches!(error, AppError::ModelNotFound)
}

fn connection_lost() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Connection,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

pub(super) struct Stored {
    pub(super) deployment: DeploymentId,
    pub(super) bytes: Vec<u8>,
    pub(super) purpose: String,
    pub(super) filename: Option<String>,
    pub(super) content_type: Option<String>,
}

/// The files port of one provider: it reads every upload to its end, keeps what it received and
/// answers reads from it.
pub(super) struct UploadFiles {
    id: &'static str,
    pub(super) stored: Mutex<Vec<Stored>>,
    pub(super) refuse_create: Mutex<BTreeSet<DeploymentId>>,
    pub(super) refuse_content: Mutex<BTreeSet<DeploymentId>>,
    pub(super) refuse_delete: Mutex<BTreeSet<DeploymentId>>,
    pub(super) deleted: Mutex<Vec<(DeploymentId, String)>>,
    pub(super) contents: Mutex<BTreeMap<String, Vec<u8>>>,
    pub(super) reads: Mutex<Vec<(DeploymentId, String)>>,
    inline: bool,
    submitted: Mutex<Vec<(String, Vec<u8>)>>,
    plain_submits: AtomicUsize,
}

impl UploadFiles {
    pub(super) fn new(id: &'static str) -> Arc<UploadFiles> {
        UploadFiles::with_inline(id, false)
    }

    /// A provider whose batches take their requests inline.
    fn inline(id: &'static str) -> Arc<UploadFiles> {
        UploadFiles::with_inline(id, true)
    }

    fn with_inline(id: &'static str, inline: bool) -> Arc<UploadFiles> {
        Arc::new(UploadFiles {
            id,
            stored: Mutex::new(Vec::new()),
            refuse_create: Mutex::new(BTreeSet::new()),
            refuse_content: Mutex::new(BTreeSet::new()),
            refuse_delete: Mutex::new(BTreeSet::new()),
            deleted: Mutex::new(Vec::new()),
            contents: Mutex::new(BTreeMap::new()),
            reads: Mutex::new(Vec::new()),
            inline,
            submitted: Mutex::new(Vec::new()),
            plain_submits: AtomicUsize::new(0),
        })
    }

    fn ports(self: &Arc<UploadFiles>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                files: Some(Arc::clone(self) as Arc<dyn FilesProvider>),
                batches: self
                    .inline
                    .then(|| Arc::clone(self) as Arc<dyn BatchesProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::new(StubBound { id: self.id }),
        }
    }

    pub(super) fn received(&self) -> Vec<(DeploymentId, Vec<u8>)> {
        locked(&self.stored)
            .iter()
            .map(|s| (s.deployment, s.bytes.clone()))
            .collect()
    }
}

impl Provider for UploadFiles {
    fn id(&self) -> ProviderId {
        ProviderId(self.id.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: Default::default(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl FilesProvider for UploadFiles {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<files::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<files::File>> {
        Box::pin(async move {
            let deployment = call.deployment.row.id;
            if locked(&self.refuse_create).contains(&deployment) {
                return Err(connection_lost());
            }
            let Upload { fields, mut files } = call.request;
            let part = files.pop().ok_or_else(connection_lost)?;
            let mut body = part.body;
            let mut bytes = Vec::new();
            while let Some(chunk) = body.next().await {
                bytes.extend_from_slice(&chunk.map_err(|_| connection_lost())?);
            }
            let reference = format!("prov-{}-{}", self.id, Ulid::new());
            locked(&self.contents).insert(reference.clone(), bytes.clone());
            locked(&self.stored).push(Stored {
                deployment,
                bytes: bytes.clone(),
                purpose: fields.purpose.clone(),
                filename: part.filename.clone(),
                content_type: part.content_type.clone(),
            });
            Ok(Created {
                reference: ProviderResourceRef::new(reference.clone()),
                view: files::File {
                    id: reference,
                    object: Some("file".to_owned()),
                    bytes: Some(bytes.len() as u64),
                    filename: part.filename,
                    purpose: Some(fields.purpose),
                    status: None,
                    expires_at: Nullable::Absent,
                    extra: Default::default(),
                },
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, files::File> {
        Box::pin(async move {
            Ok(files::File {
                id: file.expose().to_owned(),
                object: None,
                bytes: None,
                filename: None,
                purpose: None,
                status: None,
                expires_at: Nullable::Absent,
                extra: Default::default(),
            })
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            locked(&self.deleted).push((d.row.id, file.expose().to_owned()));
            if locked(&self.refuse_delete).contains(&d.row.id) {
                return Err(connection_lost());
            }
            Ok(DeleteOutcome::Deleted)
        })
    }

    fn content_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, BoxStream<'static, Result<Bytes, UpstreamError>>> {
        Box::pin(async move {
            locked(&self.reads).push((d.row.id, file.expose().to_owned()));
            if locked(&self.refuse_content).contains(&d.row.id) {
                return Err(connection_lost());
            }
            let bytes = locked(&self.contents)
                .get(file.expose())
                .cloned()
                .ok_or_else(connection_lost)?;
            let pieces: Vec<Result<Bytes, UpstreamError>> = bytes
                .chunks(64)
                .map(|piece| Ok(Bytes::copy_from_slice(piece)))
                .collect();
            Ok(stream::iter(pieces).boxed())
        })
    }
}

impl BatchesProvider for UploadFiles {
    fn takes_stored_lines(&self) -> bool {
        self.inline
    }

    fn submit<'a>(
        &'a self,
        _: Call<'a, batches::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        self.plain_submits.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Err(connection_lost())))
    }

    fn submit_stored<'a>(
        &'a self,
        call: Call<'a, batches::CreateRequest>,
        lines: &'a [u8],
    ) -> ProviderFuture<'a, ProviderJobRef> {
        locked(&self.submitted).push((call.request.input_file_id.clone(), lines.to_vec()));
        Box::pin(std::future::ready(Ok(ProviderJobRef::new("prov-job"))))
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<batches::Batch>> {
        Box::pin(std::future::ready(Err(connection_lost())))
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(std::future::ready(Ok(CancelAck::Accepted)))
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a batches::Batch,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(std::future::ready(Err(connection_lost())))
    }
}

enum Part<'a> {
    Text(&'a str, &'a str),
    File(&'a str, &'a str, &'a [u8]),
}

fn multipart(parts: &[Part<'_>]) -> Vec<u8> {
    let boundary = "X-FILES-BOUNDARY";
    let mut out = Vec::new();
    for part in parts {
        out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match part {
            Part::Text(name, value) => out.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}")
                    .as_bytes(),
            ),
            Part::File(filename, content_type, body) => {
                out.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
                    )
                    .as_bytes(),
                );
                out.extend_from_slice(body);
            }
        }
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

fn upload_body(purpose: &str, filename: &str, content_type: &str, content: &[u8]) -> Vec<u8> {
    multipart(&[
        Part::Text("purpose", purpose),
        Part::Text("target_model_names", MODEL),
        Part::File(filename, content_type, content),
    ])
}

fn text_file(content: &[u8]) -> Vec<u8> {
    upload_body("assistants", "notes.txt", "text/plain", content)
}

fn batch_file(lines: &[String]) -> Vec<u8> {
    upload_body(
        "batch",
        "input.jsonl",
        "application/jsonl",
        lines.join("\n").as_bytes(),
    )
}

fn batch_line(id: &str, model: &str) -> String {
    json!({
        "custom_id": id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
    })
    .to_string()
}

fn pieces(raw: Vec<u8>) -> BodyStream {
    let items: Vec<Result<Bytes, litellm_app::uploads::BodyError>> = raw
        .chunks(16 * 1024)
        .map(|piece| Ok(Bytes::copy_from_slice(piece)))
        .collect();
    stream::iter(items).boxed()
}

struct F {
    w: World,
    files: Arc<FilesService>,
    stubs: Vec<Arc<UploadFiles>>,
    registry: Arc<ProviderRegistry>,
    resources: Arc<ManagedResourceService>,
}

impl F {
    async fn open(case: &str, deployments: usize, cfg: FilesConfig) -> F {
        let w = world(case, deployments).await;
        let main = UploadFiles::new(STUB_RESPONSES);
        let other = UploadFiles::new(OTHER_PROVIDER);
        F::assemble(w, vec![main, other], cfg)
    }

    fn assemble(w: World, stubs: Vec<Arc<UploadFiles>>, cfg: FilesConfig) -> F {
        let registry = Arc::new(
            ProviderRegistry::new(stubs.iter().map(UploadFiles::ports).collect::<Vec<_>>())
                .unwrap(),
        );
        let endpoint = Arc::new(FilesEndpoint::new(
            Arc::clone(&registry),
            Arc::clone(&w.rig.svc.credentials),
            Timeouts::default(),
            Duration::from_secs(60),
        ));
        let resources: Arc<ManagedResourceService> = Arc::new(super::service_of(
            &w.rig,
            Deleters::default().with(Arc::clone(&endpoint)),
            ResourcesConfig::default(),
        ));
        let files = Arc::new(FilesService::new(
            Arc::clone(&resources),
            endpoint,
            Arc::new(MultipartUploadParser),
            w.rig.svc.snapshot.clone(),
            Arc::clone(&w.rig.svc.clock),
            cfg,
        ));
        F {
            w,
            files,
            stubs,
            registry,
            resources,
        }
    }

    fn batches(&self) -> BatchesService {
        BatchesService::new(
            Arc::clone(&self.w.rig.svc.jobs),
            Arc::new(BatchesEndpoint::new(
                Arc::clone(&self.registry),
                Timeouts::default(),
                Duration::from_secs(60),
            )),
            Arc::clone(&self.resources),
            Arc::clone(&self.w.rig.resources_repo) as Arc<dyn ResourceRepo>,
            self.w.rig.svc.snapshot.clone(),
            Arc::clone(&self.w.rig.svc.clock),
            BatchesConfig::default(),
        )
    }

    async fn kept_lines(&self, id: &str) -> Option<Vec<u8>> {
        let id = ManagedId::parse(id).unwrap();
        let sealed = self
            .w
            .rig
            .resources_repo
            .batch_input_of(&id)
            .await
            .unwrap()?;
        Some(sealed.into_vec())
    }

    fn main(&self) -> &Arc<UploadFiles> {
        &self.stubs[0]
    }

    async fn put(&self, who: &Arc<Principal>, raw: Vec<u8>) -> Result<files::File, AppError> {
        self.put_with(who, raw, None, None).await
    }

    async fn put_with(
        &self,
        who: &Arc<Principal>,
        raw: Vec<u8>,
        declared: Option<u64>,
        provider: Option<&str>,
    ) -> Result<files::File, AppError> {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=X-FILES-BOUNDARY"),
        );
        let length = declared.unwrap_or(raw.len() as u64);
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from(length));
        self.files
            .upload(FileUpload {
                principal: Arc::clone(who),
                headers: &headers,
                body: pieces(raw),
                provider,
                team_cap: None,
            })
            .await
    }

    async fn row(&self, id: &str) -> litellm_ports::resources::ResourceRow {
        self.w.row(&ManagedId::parse(id).unwrap()).await
    }

    async fn held(&self, who: &Principal) -> u64 {
        let owner = litellm_domain::responses::Owner {
            org: who.org,
            team: who.team,
            user: who.user,
            service_account: who.service_account,
        };
        self.w
            .rig
            .resources_repo
            .stored_bytes(&owner, "file")
            .await
            .unwrap()
    }

    async fn close(self) {
        self.w.close().await;
    }
}

fn small(quota: u64) -> FilesConfig {
    FilesConfig {
        owner_quota_bytes: quota,
        ..FilesConfig::default()
    }
}

#[tokio::test]
async fn upload_stores_the_file_on_every_target_and_answers_with_the_gateway_id() {
    bounded(async {
        let f = F::open("files_happy", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let content = b"hello files\n".repeat(500);
        let stored = f.put(&owner, text_file(&content)).await.unwrap();
        assert!(stored.id.starts_with("file-lgw_"), "{}", stored.id);
        assert_eq!(stored.bytes, Some(content.len() as u64));
        assert_eq!(stored.filename.as_deref(), Some("notes.txt"));
        assert_eq!(stored.purpose.as_deref(), Some("assistants"));
        let received = f.main().received();
        assert_eq!(received.len(), 2);
        assert!(received.iter().all(|(_, bytes)| *bytes == content));
        let seen: BTreeSet<DeploymentId> = received.iter().map(|(d, _)| *d).collect();
        assert_eq!(seen, f.w.deployments.iter().copied().collect());
        let wire = serde_json::to_string(&stored).unwrap();
        assert!(
            !wire.contains("prov-"),
            "a provider id reached the client: {wire}"
        );
        let row = f.row(&stored.id).await;
        assert_eq!(row.state, ResourceState::Active);
        assert_eq!(
            row.bytes,
            Some(content.len() as u64),
            "the real bytes, not the reservation"
        );
        let bindings = f.w.bindings(&row.id).await;
        assert_eq!(bindings.len(), 2);
        assert!(bindings.iter().all(|b| b.state == BindingState::Active));
        let got = f.files.get(&stored.id, &owner).await.unwrap();
        assert_eq!(got.id, stored.id);
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn non_batch_upload_writes_no_bounds() {
    bounded(async {
        let f = F::open("files_no_bounds", 1, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let stored = f.put(&owner, text_file(b"plain")).await.unwrap();
        let id = ManagedId::parse(&stored.id).unwrap();
        assert!(
            f.w.rig
                .resources_repo
                .bounds_of(&id)
                .await
                .unwrap()
                .is_empty()
        );
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_batch_file_commits_its_bounds_with_the_activation() {
    bounded(async {
        let f = F::open("files_batch_bounds", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let lines: Vec<String> = (0..5)
            .map(|n| batch_line(&format!("c{n}"), MODEL))
            .collect();
        let stored = f.put(&owner, batch_file(&lines)).await.unwrap();
        let id = ManagedId::parse(&stored.id).unwrap();
        assert_eq!(f.row(&stored.id).await.state, ResourceState::Active);
        let bounds = f.w.rig.resources_repo.bounds_of(&id).await.unwrap();
        assert_eq!(bounds.len(), 1);
        let bound = &bounds[0];
        assert_eq!(bound.endpoint, BatchEndpoint::ChatCompletions);
        assert_eq!(bound.model_group, f.w.group);
        assert_eq!(bound.line_count, 5);
        assert_eq!(bound.output_tokens, 5 * 16);
        let per_line: u64 = lines
            .iter()
            .map(|l| {
                let value: serde_json::Value = serde_json::from_str(l).unwrap();
                value["body"].to_string().len() as u64
            })
            .sum();
        assert_eq!(
            bound.input_tokens, per_line,
            "one token per byte when no tokenizer is trusted"
        );
        assert_eq!(bound.computed_with, "min_bytes_per_token:1");
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn bounds_and_file_commit_in_one_transaction() {
    bounded(async {
        let f = F::open("files_one_txn", 1, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let stored = f.put(&owner, text_file(b"abc")).await.unwrap();
        let id = ManagedId::parse(&stored.id).unwrap();
        let before = f.row(&stored.id).await;
        let bad = Finish {
            bytes: 999,
            bounds: vec![GroupBound {
                endpoint: BatchEndpoint::Embeddings,
                model_group: litellm_domain::ids::ModelGroupId::new(Ulid::new()),
                line_count: 1,
                input_tokens: 1,
                output_tokens: 0,
                image_units: 0,
                computed_with: "x".to_owned(),
            }],
        };
        let repo = &f.w.rig.resources_repo;
        let failed = repo
            .transition_finished(
                &id,
                ResourceState::Active,
                ResourceState::Active,
                before.version,
                &bad,
            )
            .await;
        assert!(
            failed.is_err(),
            "a bound of a group that does not exist is refused"
        );
        let after = f.row(&stored.id).await;
        assert_eq!(
            (after.version, after.bytes),
            (before.version, before.bytes),
            "the file row did not change with the failed bounds"
        );
        assert!(repo.bounds_of(&id).await.unwrap().is_empty());
        f.close().await;
    })
    .await;
}

macro_rules! kind_named {
    ($name:ident, $kind:literal, $prefix:literal) => {
        struct $name(Arc<Kind>);

        impl ResourceEndpoint for $name {
            type Create = String;
            type Update = String;
            type View = String;
            const KIND: &'static str = $kind;
            const PREFIX: &'static str = $prefix;

            fn create_on<'a>(
                &'a self,
                t: &'a BindingTarget<'a>,
                r: &'a String,
            ) -> BoxFuture<'a, Result<Created<String>, UpstreamError>> {
                self.0.create_on(t, r)
            }

            fn get_on<'a>(
                &'a self,
                t: &'a BindingTarget<'a>,
                p: &'a ProviderResourceRef,
            ) -> BoxFuture<'a, Result<String, UpstreamError>> {
                self.0.get_on(t, p)
            }

            fn update_on<'a>(
                &'a self,
                t: &'a BindingTarget<'a>,
                p: &'a ProviderResourceRef,
                r: &'a String,
            ) -> BoxFuture<'a, Result<String, UpstreamError>> {
                self.0.update_on(t, p, r)
            }

            fn delete_on<'a>(
                &'a self,
                t: &'a BindingTarget<'a>,
                p: &'a ProviderResourceRef,
            ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
                self.0.delete_on(t, p)
            }
        }
    };
}

kind_named!(VectorStoreKind, "vector_store", "vs");
kind_named!(VectorStoreFileKind, "vector_store_file", "vsf");
kind_named!(ContainerKind, "container", "cntr");
kind_named!(ContainerFileKind, "container_file", "cf");

/// A kind whose creation fails when it activates, as a write of the upload's facts would.
struct FailingFinish(Arc<Kind>);

impl ResourceEndpoint for FailingFinish {
    type Create = String;
    type Update = String;
    type View = String;
    const KIND: &'static str = "file";
    const PREFIX: &'static str = "file";

    fn finish(&self, _: &String) -> Result<Option<Finish>, AppError> {
        Ok(Some(Finish {
            bytes: 1,
            bounds: vec![GroupBound {
                endpoint: BatchEndpoint::Embeddings,
                model_group: litellm_domain::ids::ModelGroupId::new(Ulid::new()),
                line_count: 1,
                input_tokens: 1,
                output_tokens: 0,
                image_units: 0,
                computed_with: "x".to_owned(),
            }],
        }))
    }

    fn create_on<'a>(
        &'a self,
        t: &'a BindingTarget<'a>,
        r: &'a String,
    ) -> BoxFuture<'a, Result<Created<String>, UpstreamError>> {
        self.0.create_on(t, r)
    }

    fn get_on<'a>(
        &'a self,
        t: &'a BindingTarget<'a>,
        p: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        self.0.get_on(t, p)
    }

    fn update_on<'a>(
        &'a self,
        t: &'a BindingTarget<'a>,
        p: &'a ProviderResourceRef,
        r: &'a String,
    ) -> BoxFuture<'a, Result<String, UpstreamError>> {
        self.0.update_on(t, p, r)
    }

    fn delete_on<'a>(
        &'a self,
        t: &'a BindingTarget<'a>,
        p: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        self.0.delete_on(t, p)
    }
}

#[tokio::test]
async fn a_failed_activation_write_deletes_the_provider_copies() {
    bounded(async {
        let w = world("files_activation_fails", 2).await;
        let owner = w.owner().await;
        let failing = FailingFinish(Arc::clone(&w.kind));
        let svc = super::service_of(
            &w.rig,
            Deleters::default().with(Arc::new(FailingFinish(Arc::clone(&w.kind)))),
            ResourcesConfig::default(),
        );
        let result = svc
            .create(&failing, &owner, w.spec(MinBindings::All), &"x".to_owned())
            .await;
        assert!(result.is_err());
        assert_eq!(locked(&w.kind.creates).len(), 2);
        assert_eq!(
            w.kind.deleted().len(),
            2,
            "the copies that exist are deleted, the resource is not left half made"
        );
        let rows = w
            .rig
            .resources_repo
            .list(owner.team, "file", None, 10)
            .await
            .unwrap();
        assert!(rows.is_empty(), "{rows:?}");
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn batch_rules_refuse_the_file_and_leave_nothing_behind() {
    bounded(async {
        let mut f = F::open("files_batch_rules", 2, FilesConfig::default()).await;
        f.w
            .rig
            .group_granted(
                "hidden-model",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
                false,
            )
            .await;
        f.w.rig.publish().await;
        let owner = f.w.owner().await;
        let good = |n: usize| batch_line(&format!("c{n}"), MODEL);
        let many: Vec<String> = (0..50_001).map(good).collect();
        let cases: Vec<(&str, Vec<String>, Check)> = vec![
            (
                "duplicate custom_id",
                vec![good(1), good(1)],
                is_invalid,
            ),
            (
                "model of a group the caller may not use",
                vec![good(1), batch_line("c2", "hidden-model")],
                is_forbidden,
            ),
            (
                "model that does not exist",
                vec![batch_line("c1", "no-such-model")],
                is_forbidden,
            ),
            (
                "over 50,000 lines",
                many,
                is_invalid,
            ),
            (
                "a line that is not JSON",
                vec![good(1), "{broken".to_owned()],
                is_invalid,
            ),
            (
                "an endpoint a batch does not serve",
                vec![json!({"custom_id": "a", "method": "POST", "url": "/v1/files", "body": {"model": MODEL}}).to_string()],
                is_invalid,
            ),
            (
                "no requests",
                vec![String::new()],
                is_invalid,
            ),
        ];
        for (name, lines, expected) in cases {
            let error = f.put(&owner, batch_file(&lines)).await.unwrap_err();
            assert!(expected(&error), "{name}: {error:?}");
            assert_eq!(f.held(&owner).await, 0, "{name}: the reservation was not given back");
        }
        let listed = f.files.list(&owner, None, Some(100), None).await.unwrap();
        assert!(listed.data.is_empty(), "{:?}", listed.data.len());
        assert!(
            f.main().received().is_empty(),
            "a refused batch file never completed an upload on a provider"
        );
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn names_types_and_purposes_are_refused_before_anything_is_stored() {
    bounded(async {
        let f = F::open("files_refusals", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let content = b"data".as_slice();
        let cases: Vec<(&str, Vec<u8>, Check)> = vec![
            (
                "traversal in the name",
                upload_body("assistants", "../../etc/passwd.txt", "text/plain", content),
                is_unsupported,
            ),
            (
                "executable",
                upload_body("assistants", "run.exe", "application/octet-stream", content),
                is_unsupported,
            ),
            (
                "type that disagrees with the extension",
                upload_body("assistants", "a.txt", "image/png", content),
                is_unsupported,
            ),
            (
                "bytes that are not the extension",
                upload_body("assistants", "a.png", "image/png", b"<html></html>"),
                is_unsupported,
            ),
            (
                "batch purpose without a jsonl file",
                upload_body("batch", "a.txt", "text/plain", content),
                is_unsupported,
            ),
            (
                "fine-tune purpose without a jsonl file",
                upload_body("fine-tune", "a.pdf", "application/pdf", b"%PDF-1.4"),
                is_unsupported,
            ),
            (
                "unknown purpose",
                upload_body("root", "a.txt", "text/plain", content),
                is_invalid,
            ),
            (
                "unknown text part",
                multipart(&[
                    Part::Text("purpose", "assistants"),
                    Part::Text("target_model_names", MODEL),
                    Part::Text("admin", "1"),
                    Part::File("a.txt", "text/plain", content),
                ]),
                is_invalid,
            ),
            (
                "no target model names",
                multipart(&[
                    Part::Text("purpose", "assistants"),
                    Part::File("a.txt", "text/plain", content),
                ]),
                is_invalid,
            ),
            (
                "target model that does not exist",
                multipart(&[
                    Part::Text("purpose", "assistants"),
                    Part::Text("target_model_names", "no-such-model"),
                    Part::File("a.txt", "text/plain", content),
                ]),
                is_unknown_model,
            ),
            (
                "expiry out of range",
                multipart(&[
                    Part::Text("purpose", "assistants"),
                    Part::Text("target_model_names", MODEL),
                    Part::Text("expires_after[anchor]", "created_at"),
                    Part::Text("expires_after[seconds]", "10"),
                    Part::File("a.txt", "text/plain", content),
                ]),
                is_invalid,
            ),
            (
                "a second file",
                multipart(&[
                    Part::Text("purpose", "assistants"),
                    Part::Text("target_model_names", MODEL),
                    Part::File("a.txt", "text/plain", content),
                    Part::File("b.txt", "text/plain", content),
                ]),
                is_invalid,
            ),
            (
                "no file",
                multipart(&[
                    Part::Text("purpose", "assistants"),
                    Part::Text("target_model_names", MODEL),
                ]),
                is_invalid,
            ),
        ];
        for (name, body, expected) in cases {
            let error = f.put(&owner, body).await.unwrap_err();
            assert!(expected(&error), "{name}: {error:?}");
        }
        let listed = f.files.list(&owner, None, Some(100), None).await.unwrap();
        assert!(
            listed.data.is_empty(),
            "a refused upload left a file behind"
        );
        assert_eq!(f.held(&owner).await, 0);
        let deleted = locked(&f.main().deleted).len();
        assert_eq!(
            f.main().received().len() - deleted,
            0,
            "every copy a provider kept was deleted again"
        );
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn content_length_is_not_trusted_for_the_file_bytes() {
    bounded(async {
        let f = F::open("files_declared_length", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let content = vec![b'a'; 20_000];
        let raw = text_file(&content);
        let understated = f
            .put_with(&owner, raw.clone(), Some(500), None)
            .await
            .unwrap_err();
        assert!(
            matches!(understated, AppError::PayloadTooLarge { .. }),
            "{understated:?}"
        );
        assert_eq!(f.held(&owner).await, 0);
        let over = f
            .put_with(&owner, raw.clone(), Some(600 * 1024 * 1024), None)
            .await
            .unwrap_err();
        assert!(matches!(over, AppError::PayloadTooLarge { .. }), "{over:?}");
        assert!(f.main().received().is_empty());
        let honest = f.put(&owner, raw).await.unwrap();
        assert_eq!(honest.bytes, Some(20_000));
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn upload_expiry_is_applied_from_the_gateway_clock() {
    bounded(async {
        let f = F::open("files_expiry", 1, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let body = multipart(&[
            Part::Text("purpose", "assistants"),
            Part::Text("target_model_names", MODEL),
            Part::Text("expires_after[anchor]", "created_at"),
            Part::Text("expires_after[seconds]", "7200"),
            Part::File("a.txt", "text/plain", b"x"),
        ]);
        let stored = f.put(&owner, body).await.unwrap();
        let row = f.row(&stored.id).await;
        let now = f.w.rig.svc.clock.now().as_second();
        let delta = row.expires_at.unwrap().as_second() - now;
        assert!((7195..=7205).contains(&delta), "{delta}");
        assert_eq!(
            stored.expires_at.value().copied(),
            Some(u64::try_from(row.expires_at.unwrap().as_second()).unwrap())
        );
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_trailing_part_after_the_file_removes_the_file_again() {
    bounded(async {
        let f = F::open("files_trailing", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let mut raw = text_file(b"abc");
        let end = "--X-FILES-BOUNDARY--\r\n".len();
        raw.truncate(raw.len() - end);
        raw.extend_from_slice(
            b"--X-FILES-BOUNDARY\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.txt\"\r\nContent-Type: text/plain\r\n\r\nzzz\r\n--X-FILES-BOUNDARY--\r\n",
        );
        let error = f.put(&owner, raw).await.unwrap_err();
        assert!(matches!(error, AppError::InvalidRequest { .. }), "{error:?}");
        let listed = f.files.list(&owner, None, Some(10), None).await.unwrap();
        assert!(listed.data.is_empty());
        assert_eq!(locked(&f.main().deleted).len(), 2, "both copies were deleted");
        assert_eq!(f.held(&owner).await, 0);
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn one_target_failing_fails_the_upload_and_removes_the_other_copy() {
    bounded(async {
        let f = F::open("files_one_target_fails", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        locked(&f.main().refuse_create).insert(f.w.deployments[1]);
        let error = f
            .put(&owner, text_file(&b"x".repeat(50_000)))
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        let listed = f.files.list(&owner, None, Some(10), None).await.unwrap();
        assert!(listed.data.is_empty());
        assert_eq!(
            locked(&f.main().deleted).len(),
            1,
            "the copy that was made is deleted"
        );
        assert_eq!(f.held(&owner).await, 0);
        locked(&f.main().refuse_create).clear();
        let again = f.put(&owner, text_file(b"fine")).await.unwrap();
        assert_eq!(f.row(&again.id).await.state, ResourceState::Active);
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn provider_alias_places_on_that_providers_deployments() {
    bounded(async {
        let mut w = world("files_alias", 2).await;
        let extra = w
            .rig
            .deployment(w.group, OTHER_PROVIDER, closed_base(), PRICED)
            .await;
        let unsupported = w
            .rig
            .deployment(w.group, STUB_EMBED, closed_base(), PRICED)
            .await;
        w.rig.publish().await;
        let main = UploadFiles::new(STUB_RESPONSES);
        let other = UploadFiles::new(OTHER_PROVIDER);
        let f = F::assemble(w, vec![main, other], FilesConfig::default());
        let owner = f.w.owner().await;
        let alias = f
            .put_with(&owner, text_file(b"alias"), None, Some(OTHER_PROVIDER))
            .await
            .unwrap();
        let on_other: Vec<DeploymentId> =
            f.stubs[1].received().into_iter().map(|(d, _)| d).collect();
        assert_eq!(on_other, vec![extra]);
        assert!(f.stubs[0].received().is_empty());
        let bindings = f.w.bindings(&ManagedId::parse(&alias.id).unwrap()).await;
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].deployment, extra);

        let bare = f.put(&owner, text_file(b"everywhere")).await.unwrap();
        let bindings = f.w.bindings(&ManagedId::parse(&bare.id).unwrap()).await;
        let placed: BTreeSet<DeploymentId> = bindings.iter().map(|b| b.deployment).collect();
        assert_eq!(placed.len(), 3, "every deployment that can hold a file");
        assert!(
            !placed.contains(&unsupported),
            "a deployment whose provider has no files port is not a target"
        );
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn files_content_streams_from_any_active_binding() {
    bounded(async {
        let f = F::open("files_content", 2, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let content = b"the bytes of the file".repeat(40);
        let stored = f.put(&owner, text_file(&content)).await.unwrap();
        let read = |who: Arc<Principal>| {
            let files = Arc::clone(&f.files);
            let id = stored.id.clone();
            async move {
                let mut body = files.content(&id, &who).await?;
                let mut all = Vec::new();
                while let Some(chunk) = body.next().await {
                    all.extend_from_slice(&chunk?);
                }
                Ok::<Vec<u8>, AppError>(all)
            }
        };
        assert_eq!(read(Arc::clone(&owner)).await.unwrap(), content);
        locked(&f.main().refuse_content).insert(f.w.deployments[0]);
        assert_eq!(
            read(Arc::clone(&owner)).await.unwrap(),
            content,
            "the other binding answers"
        );
        locked(&f.main().refuse_content).insert(f.w.deployments[1]);
        assert!(matches!(
            read(Arc::clone(&owner)).await.unwrap_err(),
            AppError::Upstream(_)
        ));
        f.close().await;
    })
    .await;
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Get,
    Content,
    Delete,
}

async fn through(f: &F, entry: Entry, id: &str, who: &Arc<Principal>) -> Result<(), AppError> {
    match entry {
        Entry::Get => f.files.get(id, who).await.map(drop),
        Entry::Content => f.files.content(id, who).await.map(drop),
        Entry::Delete => f.files.delete(id, who).await.map(drop),
    }
}

#[tokio::test]
async fn every_file_entry_point_judges_ownership_on_the_row() {
    bounded(async {
        let mut f = F::open("files_ownership", 1, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let peer = f.w.peer().await;
        let other = f.w.other_team().await;
        let stored = f.put(&owner, text_file(b"private")).await.unwrap();
        let ghost = ManagedId::generate("file", Ulid::new())
            .unwrap()
            .to_string();
        let store =
            f.w.svc
                .create(
                    &VectorStoreKind(Arc::clone(&f.w.kind)),
                    &owner,
                    f.w.spec(MinBindings::All),
                    &"vs".to_owned(),
                )
                .await
                .unwrap();
        let other_kind = store.record.id.to_string();
        for entry in [Entry::Get, Entry::Content, Entry::Delete] {
            let mut answers = Vec::new();
            for (who, p, id) in [
                ("same team, other member", &peer, &stored.id),
                ("other team", &other, &stored.id),
                ("an id nobody owns", &owner, &ghost),
                ("another kind of resource", &owner, &other_kind),
                ("a forged id", &owner, &"file-abc".to_owned()),
            ] {
                let error = through(&f, entry, id, p).await.unwrap_err();
                assert!(
                    matches!(error, AppError::NotFound),
                    "{entry:?} as {who}: {error:?}"
                );
                answers.push(format!("{error:?}"));
            }
            assert!(
                answers.windows(2).all(|pair| pair[0] == pair[1]),
                "{answers:?}"
            );
        }
        for who in [&peer, &other] {
            let listed = f.files.list(who, None, Some(100), None).await.unwrap();
            assert!(
                listed.data.is_empty(),
                "a caller listed a file it does not own"
            );
        }
        assert_eq!(
            f.files
                .list(&owner, None, Some(100), None)
                .await
                .unwrap()
                .data
                .len(),
            1
        );
        assert_eq!(
            f.row(&stored.id).await.state,
            ResourceState::Active,
            "no refusal deleted it"
        );
        assert!(f.files.delete(&stored.id, &owner).await.unwrap().deleted);
        let again = f.files.get(&stored.id, &owner).await.unwrap_err();
        assert!(matches!(again, AppError::NotFound), "{again:?}");
        f.close().await;
    })
    .await;
}

async fn make_child(
    w: &World,
    kind: u8,
    who: &Principal,
    spec: litellm_app::resources::CreateSpec,
) -> Result<(), AppError> {
    let payload = "f".to_owned();
    match kind {
        0 => w
            .svc
            .create(
                &VectorStoreFileKind(Arc::clone(&w.kind)),
                who,
                spec,
                &payload,
            )
            .await
            .map(drop),
        _ => w
            .svc
            .create(&ContainerFileKind(Arc::clone(&w.kind)), who, spec, &payload)
            .await
            .map(drop),
    }
}

#[tokio::test]
async fn every_entry_that_accepts_file_bytes_enforces_the_ownership_gate() {
    bounded(async {
        let mut w = world("files_entry_gates", 1).await;
        let owner = w.owner().await;
        let other = w.other_team().await;
        let store = w
            .svc
            .create(
                &VectorStoreKind(Arc::clone(&w.kind)),
                &owner,
                w.spec(MinBindings::All),
                &"s".to_owned(),
            )
            .await
            .unwrap();
        let container = w
            .svc
            .create(
                &ContainerKind(Arc::clone(&w.kind)),
                &owner,
                w.spec(MinBindings::All),
                &"c".to_owned(),
            )
            .await
            .unwrap();
        let mut keyless = (*owner).clone();
        keyless.key = None;
        for (name, parent, kind) in [
            ("vector store files", store.record.id.to_string(), 0),
            ("container files", container.record.id.to_string(), 1),
        ] {
            let mut spec = w.spec(MinBindings::All);
            spec.parent = Some(parent.clone());
            let foreign = make_child(&w, kind, &other, spec.clone())
                .await
                .unwrap_err();
            assert!(matches!(foreign, AppError::NotFound), "{name}: {foreign:?}");
            let anonymous = make_child(&w, kind, &keyless, spec.clone())
                .await
                .unwrap_err();
            assert!(
                matches!(anonymous, AppError::InvalidRequest { .. }),
                "{name}: a caller without an owning key stores nothing: {anonymous:?}"
            );
            make_child(&w, kind, &owner, spec).await.unwrap();
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_storage_meter_counts_by_owner_and_gives_deletions_back() {
    bounded(async {
        let f = F::open("files_meter", 1, small(3_000)).await;
        let owner = f.w.owner().await;
        let peer = f.w.peer().await;
        let content = vec![b'a'; 1_000];
        let first = f.put(&owner, text_file(&content)).await.unwrap();
        assert_eq!(
            f.held(&owner).await,
            1_000,
            "the real bytes are what is held"
        );
        let second = f.put(&owner, text_file(&content)).await.unwrap();
        assert_eq!(f.held(&owner).await, 2_000);
        let over = f.put(&owner, text_file(&content)).await.unwrap_err();
        assert!(matches!(over, AppError::PayloadTooLarge { .. }), "{over:?}");
        assert_eq!(
            f.held(&owner).await,
            2_000,
            "a refused upload holds nothing"
        );

        assert_eq!(
            f.held(&peer).await,
            0,
            "the meter is the owner's, not the team's"
        );
        f.put(&peer, text_file(&content)).await.unwrap();
        assert_eq!(f.held(&peer).await, 1_000);

        f.files.delete(&first.id, &owner).await.unwrap();
        assert_eq!(
            f.held(&owner).await,
            1_000,
            "a deletion gives its bytes back at once"
        );

        let rejected = f
            .put(
                &owner,
                upload_body("assistants", "a.png", "image/png", b"<html>"),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(rejected, AppError::UnsupportedMediaType),
            "{rejected:?}"
        );
        assert_eq!(
            f.held(&owner).await,
            1_000,
            "a rejected upload frees its reservation"
        );

        let third = f.put(&owner, text_file(&content)).await.unwrap();
        assert_eq!(f.held(&owner).await, 2_000);
        assert_ne!(third.id, second.id);
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_uploads_cannot_overshoot_the_owner_quota() {
    bounded(async {
        let f = F::open("files_meter_race", 1, small(3_000)).await;
        let owner = f.w.owner().await;
        let content = vec![b'a'; 1_000];
        let attempts = (0..8).map(|_| f.put(&owner, text_file(&content)));
        let results = join_all(attempts).await;
        let stored = results.iter().filter(|r| r.is_ok()).count();
        assert_eq!(
            stored,
            2,
            "{:?}",
            results.iter().map(|r| r.is_ok()).collect::<Vec<_>>()
        );
        for failed in results.iter().filter_map(|r| r.as_ref().err()) {
            assert!(
                matches!(failed, AppError::PayloadTooLarge { .. }),
                "{failed:?}"
            );
        }
        assert_eq!(f.held(&owner).await, 2_000);
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_upload_and_delete_neither_leak_nor_double_count() {
    bounded(async {
        let f = F::open("files_meter_delete_race", 1, small(2_200)).await;
        let owner = f.w.owner().await;
        let content = vec![b'a'; 1_000];
        for round in 0..6 {
            let resident = f.put(&owner, text_file(&content)).await.unwrap();
            assert_eq!(f.held(&owner).await, 1_000, "round {round}");
            let (deleted, uploaded) = tokio::join!(
                f.files.delete(&resident.id, &owner),
                f.put(&owner, text_file(&content))
            );
            deleted.unwrap();
            let expected = match &uploaded {
                Ok(_) => 1_000,
                Err(error) => {
                    assert!(
                        matches!(error, AppError::PayloadTooLarge { .. }),
                        "{error:?}"
                    );
                    0
                }
            };
            assert_eq!(f.held(&owner).await, expected, "round {round}");
            if let Ok(file) = uploaded {
                f.files.delete(&file.id, &owner).await.unwrap();
            }
            assert_eq!(
                f.held(&owner).await,
                0,
                "round {round}: everything was given back"
            );
        }
        f.close().await;
    })
    .await;
}

fn batch_request(file: &str) -> batches::CreateRequest {
    serde_json::from_value(json!({
        "input_file_id": file,
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h"
    }))
    .unwrap()
}

impl F {
    async fn open_inline(case: &str, deployments: usize) -> F {
        let w = world(case, deployments).await;
        F::assemble(
            w,
            vec![
                UploadFiles::inline(STUB_RESPONSES),
                UploadFiles::new(OTHER_PROVIDER),
            ],
            FilesConfig::default(),
        )
    }
}

#[tokio::test]
async fn an_inline_upstream_gets_the_validated_lines_that_were_kept_sealed_and_go_with_the_file() {
    bounded(async {
        let f = F::open_inline("files_inline_lines", 1).await;
        let owner = f.w.owner().await;
        let lines: Vec<String> = (0..3)
            .map(|n| batch_line(&format!("c{n}"), MODEL))
            .collect();
        let raw = format!("{}\n", lines.join("\n\n"));
        let stored = f
            .put(
                &owner,
                upload_body("batch", "input.jsonl", "application/jsonl", raw.as_bytes()),
            )
            .await
            .unwrap();
        let sealed = f.kept_lines(&stored.id).await.expect("the lines were kept");
        assert!(
            !String::from_utf8_lossy(&sealed).contains("custom_id"),
            "the kept lines are not readable without the team key"
        );
        f.batches()
            .create(
                &owner,
                RequestId::from_ulid(Ulid::new()),
                batch_request(&stored.id),
            )
            .await
            .unwrap();
        let submitted = locked(&f.main().submitted).clone();
        assert_eq!(submitted.len(), 1);
        let expected: String = lines.iter().map(|line| format!("{line}\n")).collect();
        assert_eq!(String::from_utf8(submitted[0].1.clone()).unwrap(), expected);
        assert!(
            submitted[0].0.starts_with("prov-"),
            "the binding's own reference, not the client's file id"
        );
        assert_ne!(submitted[0].0, stored.id);
        assert_eq!(f.main().plain_submits.load(Ordering::SeqCst), 0);
        f.files.delete(&stored.id, &owner).await.unwrap();
        assert!(f.kept_lines(&stored.id).await.is_none());
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn lines_are_kept_only_for_a_batch_file_with_a_target_that_takes_them_inline() {
    bounded(async {
        let plain = F::open("files_no_inline", 1, FilesConfig::default()).await;
        let owner = plain.w.owner().await;
        let stored = plain
            .put(&owner, batch_file(&[batch_line("c1", MODEL)]))
            .await
            .unwrap();
        assert!(plain.kept_lines(&stored.id).await.is_none());
        plain.close().await;

        let inline = F::open_inline("files_inline_purpose", 1).await;
        let owner = inline.w.owner().await;
        let stored = inline.put(&owner, text_file(b"plain notes")).await.unwrap();
        assert!(inline.kept_lines(&stored.id).await.is_none());
        inline.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_inline_batch_serves_the_one_model_group_its_deployment_belongs_to() {
    bounded(async {
        let mut f = F::open_inline("files_inline_groups", 1).await;
        let second =
            f.w.rig
                .group("res-model-2", ModelGroupKind::Exact, GroupPolicy::default())
                .await;
        f.w.rig
            .deployment(second, STUB_RESPONSES, closed_base(), PRICED)
            .await;
        f.w.rig.publish().await;
        let owner = f.w.owner().await;
        let lines = [batch_line("c1", MODEL), batch_line("c2", "res-model-2")];
        let body = multipart(&[
            Part::Text("purpose", "batch"),
            Part::Text("target_model_names", "res-model,res-model-2"),
            Part::File(
                "input.jsonl",
                "application/jsonl",
                lines.join("\n").as_bytes(),
            ),
        ]);
        let stored = f.put(&owner, body).await.unwrap();
        let error = f
            .batches()
            .create(
                &owner,
                RequestId::from_ulid(Ulid::new()),
                batch_request(&stored.id),
            )
            .await
            .unwrap_err();
        assert!(is_invalid(&error), "{error:?}");
        assert!(locked(&f.main().submitted).is_empty());
        f.close().await;
    })
    .await;
}

fn invalid_reason(error: AppError) -> String {
    match error {
        AppError::InvalidRequest { reason } => reason,
        other => panic!("expected a 400, got {other:?}"),
    }
}

#[tokio::test]
async fn an_inline_upstream_refuses_the_whole_file_naming_the_line_with_a_custom_id_it_cannot_take()
{
    bounded(async {
        let f = F::open_inline("files_inline_custom_id", 1).await;
        let owner = f.w.owner().await;
        let longest = "a".repeat(64);
        let ok = vec![
            batch_line("c1", MODEL),
            batch_line(&longest, MODEL),
            batch_line("Mixed_case-9", MODEL),
        ];
        let stored = f.put(&owner, batch_file(&ok)).await.unwrap();
        assert!(f.kept_lines(&stored.id).await.is_some());
        let held = f.held(&owner).await;
        let too_long = "a".repeat(65);
        let cases = [
            ("space", "bad id", 3),
            ("dot", "a.b", 3),
            ("slash", "a/b", 3),
            ("non-ascii", "caf\u{e9}", 3),
            ("empty", "", 3),
            ("65 characters", too_long.as_str(), 3),
        ];
        for (name, id, number) in cases {
            let lines = vec![
                batch_line("c1", MODEL),
                String::new(),
                batch_line(id, MODEL),
                batch_line("c4", MODEL),
            ];
            let error = f.put(&owner, batch_file(&lines)).await.unwrap_err();
            let reason = invalid_reason(error);
            assert!(
                reason.starts_with(&format!("line {number}:")),
                "{name}: {reason}"
            );
            assert_eq!(f.held(&owner).await, held, "{name}: nothing more is held");
        }
        let listed = f
            .files
            .list(&owner, None, Some(100), Some("batch"))
            .await
            .unwrap();
        assert_eq!(listed.data.len(), 1, "only the valid file was stored");
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_upstream_that_takes_files_as_they_are_keeps_every_custom_id() {
    bounded(async {
        let f = F::open("files_plain_custom_id", 1, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        let lines = vec![
            batch_line("bad id", MODEL),
            batch_line(&"a".repeat(200), MODEL),
            batch_line("", MODEL),
        ];
        let stored = f.put(&owner, batch_file(&lines)).await.unwrap();
        assert_eq!(f.row(&stored.id).await.state, ResourceState::Active);
        f.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_file_list_limit_of_zero_or_above_ten_thousand_is_a_bad_request_not_clamped() {
    bounded(async {
        let f = F::open("files_list_limit", 1, FilesConfig::default()).await;
        let owner = f.w.owner().await;
        for limit in [0, 10_001] {
            let refused = f
                .files
                .list(&owner, None, Some(limit), None)
                .await
                .unwrap_err();
            assert!(
                matches!(refused, AppError::InvalidRequest { .. }),
                "limit {limit}: {refused:?}"
            );
        }
        assert!(
            f.files.list(&owner, None, None, None).await.is_ok(),
            "no limit is the cap"
        );
        f.close().await;
    })
    .await;
}

/// Ruling 48: the files of an xAI deployment are listed from the gateway's own rows. The upstream
/// `GET /v1/files` lists every tenant's files of the shared xAI account, so the gateway never calls
/// it: the fake upstream answers only the upload, and any other request would show in its log.
#[tokio::test]
async fn xai_files_are_listed_from_gateway_rows_and_the_upstream_list_is_never_called() {
    bounded(async {
        let upstream = RecordingServer::start().await.unwrap();
        upstream.queue(Reply::json(
            200,
            &json!({
                "id": "file_xai_1", "object": "file", "bytes": 3, "created_at": 1_700_000_000,
                "filename": "notes.txt", "purpose": "assistants"
            }),
        ));
        let mut rig = Rig::open_full("files_xai_list", Setup::default(), false, Vec::new()).await;
        let group = rig
            .group("xai-files", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let base = url::Url::parse(&format!("{}/v1", upstream.base_url())).unwrap();
        rig.deployment(group, "xai", base, "grok-4").await;
        rig.publish().await;
        let endpoint = Arc::new(FilesEndpoint::new(
            Arc::clone(&rig.svc.providers),
            Arc::clone(&rig.svc.credentials),
            Timeouts::default(),
            Duration::from_secs(60),
        ));
        let resources: Arc<ManagedResourceService> = Arc::new(super::service_of(
            &rig,
            Deleters::default().with(Arc::clone(&endpoint)),
            ResourcesConfig::default(),
        ));
        let files = FilesService::new(
            resources,
            endpoint,
            Arc::new(MultipartUploadParser),
            rig.svc.snapshot.clone(),
            Arc::clone(&rig.svc.clock),
            FilesConfig::default(),
        );
        let owner = crate::app::responses::principal(&rig, &rig.stack.key.secret).await;
        let stored = files
            .upload_bytes(ByteUpload {
                principal: Arc::clone(&owner),
                filename: "notes.txt".to_owned(),
                content_type: Some("text/plain".to_owned()),
                body: pieces(b"hi\n".to_vec()),
                purpose: "assistants".to_owned(),
                groups: vec![group],
                declared_length: Some(3),
                team_cap: None,
            })
            .await
            .unwrap();
        for purpose in [None, Some("assistants")] {
            let listed = files.list(&owner, None, Some(100), purpose).await.unwrap();
            let ids: Vec<&str> = listed.data.iter().map(|file| file.id.as_str()).collect();
            assert_eq!(ids, [stored.id.as_str()], "purpose {purpose:?}");
        }
        let seen: Vec<(String, String)> = upstream
            .requests()
            .into_iter()
            .map(|sent| (sent.method, sent.path))
            .collect();
        assert_eq!(
            seen,
            [("POST".to_owned(), "/v1/files".to_owned())],
            "only the upload reaches xAI"
        );
        rig.close().await;
    })
    .await;
}
