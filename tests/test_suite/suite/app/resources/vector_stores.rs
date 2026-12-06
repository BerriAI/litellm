//! Vector stores and their files over the real managed-resource stack (plan P4 Task 14, design
//! §8.18.3 C table, §8.18.7).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed stub `StubStores`. It
//! answers what the test scripts and imitates no provider's bytes. Ownership, id translation,
//! sealing, the cascade and the compensation run for real against PostgreSQL.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::resources::files::FilesEndpoint;
use litellm_app::resources::storage_meter::{
    StorageMeter, StoragePrices, StoragePricing, StorageSizes,
};
use litellm_app::resources::vector_store_admin::VectorStoreAdmin;
use litellm_app::resources::vector_stores::{
    CopyFailed, FileCopier, FileCopy, VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores,
    VectorStoresEndpoint,
};
use litellm_app::resources::{BindingTarget, Deleters, ManagedResourceService, ResourcesConfig};
use litellm_domain::ids::DeploymentId;
use litellm_domain::managed::ManagedId;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_domain::usage::Usage;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, Capabilities, Created, DeleteOutcome, DeploymentView, FamilyPorts, FilesProvider,
    ParamMatrix, ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderPorts,
    ProviderRegistry, ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError,
    VectorQuery, VectorStoresProvider,
};
use litellm_ports::resources::ResourceRepo;
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, SearchResponse, SearchResult,
    UpdateFileRequest, UpdateRequest, VectorStore, VectorStoreFile, VectorStoreFileContent,
};
use litellm_protocol::{Extra, Nullable};
use litellm_test_suite::stubs::StubBound;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::files::UploadFiles;
use super::{World, leaky, provider_id, world};
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{STUB_RESPONSES, offset_from_now, price_content};
use crate::support::{bounded, capture_logs};

const PROVIDER: &str = "stubresponses";

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct StubStores {
    seq: AtomicU64,
    calls: AtomicU64,
    created: Mutex<Vec<(DeploymentId, CreateRequest)>>,
    attached: Mutex<Vec<(String, CreateFileRequest)>>,
    searches: Mutex<Vec<(String, SearchRequest)>>,
    updated: Mutex<Vec<(String, UpdateRequest)>>,
    names: Mutex<BTreeMap<String, Option<String>>>,
    deleted_stores: Mutex<Vec<String>>,
    deleted_files: Mutex<Vec<(String, String)>>,
    /// Attribute updates of attached files: store and file provider ids, and the request.
    updated_files: Mutex<Vec<(String, String, UpdateFileRequest)>>,
    fail_attach: AtomicBool,
    file_status: Mutex<Option<String>>,
    answer: Mutex<Option<SearchResponse>>,
    /// The stub searches by the query vector the gateway computes.
    by_vector: AtomicBool,
    vector_searches: Mutex<Vec<(String, VectorQuery)>>,
}

impl StubStores {
    fn touch(&self) {
        self.calls.fetch_add(1, Ordering::SeqCst);
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::SeqCst)
    }

    fn store_view(id: &str, name: Option<String>) -> VectorStore {
        VectorStore {
            id: id.to_owned(),
            object: Some("vector_store".to_owned()),
            status: Some("completed".to_owned()),
            name,
            usage_bytes: Some(7),
            file_counts: None,
            extra: Extra::new(),
        }
    }

    fn file_view(store: &str, file: &str, status: &str) -> VectorStoreFile {
        VectorStoreFile {
            id: file.to_owned(),
            object: Some("vector_store.file".to_owned()),
            vector_store_id: Some(store.to_owned()),
            status: Some(status.to_owned()),
            usage_bytes: None,
            last_error: Nullable::Null,
            extra: Extra::new(),
        }
    }

    fn ports(self: &Arc<StubStores>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                vector_stores: Some(Arc::clone(self) as Arc<dyn VectorStoresProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::new(StubBound { id: PROVIDER }),
        }
    }
}

impl Provider for StubStores {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl VectorStoresProvider for StubStores {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, CreateRequest>,
    ) -> ProviderFuture<'a, Created<VectorStore>> {
        Box::pin(async move {
            self.touch();
            locked(&self.created).push((call.deployment.row.id, call.request.clone()));
            let id = format!("pvs-{}", self.seq.fetch_add(1, Ordering::SeqCst));
            locked(&self.names).insert(id.clone(), call.request.name.clone());
            Ok(Created {
                view: StubStores::store_view(&id, call.request.name.clone()),
                reference: ProviderResourceRef::new(id),
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStore> {
        Box::pin(async move {
            self.touch();
            let name = locked(&self.names).get(store.expose()).cloned().flatten();
            Ok(StubStores::store_view(store.expose(), name))
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        request: &'a UpdateRequest,
    ) -> ProviderFuture<'a, VectorStore> {
        Box::pin(async move {
            self.touch();
            locked(&self.updated).push((store.expose().to_owned(), request.clone()));
            locked(&self.names).insert(store.expose().to_owned(), request.name.clone());
            Ok(StubStores::store_view(store.expose(), request.name.clone()))
        })
    }

    fn delete_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.touch();
            locked(&self.deleted_stores).push(store.expose().to_owned());
            Ok(DeleteOutcome::Deleted)
        })
    }

    fn create_file_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<VectorStoreFile>> {
        Box::pin(async move {
            self.touch();
            locked(&self.attached).push((store.expose().to_owned(), call.request.clone()));
            if self.fail_attach.load(Ordering::SeqCst) {
                return Err(UpstreamError {
                    class: UpstreamErrorClass::Server,
                    status: Some(503),
                    provider_code: Some("internal-db-host-10.0.0.7".to_owned()),
                    retry_after: None,
                    sent: true,
                });
            }
            Ok(Created {
                view: StubStores::file_view(store.expose(), &call.request.file_id, "in_progress"),
                reference: ProviderResourceRef::new(format!(
                    "pvf-{}",
                    self.seq.fetch_add(1, Ordering::SeqCst)
                )),
            })
        })
    }

    fn get_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStoreFile> {
        Box::pin(async move {
            self.touch();
            let status = locked(&self.file_status)
                .clone()
                .unwrap_or_else(|| "in_progress".to_owned());
            Ok(StubStores::file_view(
                store.expose(),
                file.expose(),
                &status,
            ))
        })
    }

    fn delete_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            self.touch();
            locked(&self.deleted_files).push((store.expose().to_owned(), file.expose().to_owned()));
            Ok(DeleteOutcome::Deleted)
        })
    }

    fn update_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
        request: &'a UpdateFileRequest,
    ) -> ProviderFuture<'a, VectorStoreFile> {
        Box::pin(async move {
            self.touch();
            locked(&self.updated_files).push((
                store.expose().to_owned(),
                file.expose().to_owned(),
                request.clone(),
            ));
            Ok(StubStores::file_view(
                store.expose(),
                file.expose(),
                "completed",
            ))
        })
    }

    fn file_content_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStoreFileContent> {
        Box::pin(async move {
            self.touch();
            Ok(VectorStoreFileContent {
                object: Some("vector_store.file_content.page".to_owned()),
                file_id: Some(file.expose().to_owned()),
                filename: Some("doc.txt".to_owned()),
                attributes: Some(json!({"store": store.expose()})),
                data: Some(json!([{"type": "text", "text": "chunk one"}])),
                content: None,
                has_more: Some(false),
                next_page: Nullable::Null,
                extra: Extra::new(),
            })
        })
    }

    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(async move {
            self.touch();
            locked(&self.searches).push((store.expose().to_owned(), call.request.clone()));
            let answer = locked(&self.answer).clone().unwrap_or(SearchResponse {
                object: Some("vector_store.search_results.page".to_owned()),
                search_query: None,
                data: Vec::new(),
                has_more: Some(false),
                next_page: Nullable::Null,
                extra: Extra::new(),
            });
            Ok((answer, Usage::default()))
        })
    }

    fn searches_by_vector(&self) -> bool {
        self.by_vector.load(Ordering::SeqCst)
    }

    fn search_vector_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, VectorQuery>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(async move {
            self.touch();
            locked(&self.vector_searches).push((store.expose().to_owned(), call.request.clone()));
            Ok((
                SearchResponse {
                    object: Some("vector_store.search_results.page".to_owned()),
                    search_query: None,
                    data: Vec::new(),
                    has_more: Some(false),
                    next_page: Nullable::Null,
                    extra: Extra::new(),
                },
                Usage::default(),
            ))
        })
    }
}

struct NoCredentials;

impl CredentialResolver for NoCredentials {
    fn resolve<'a>(
        &'a self,
        _: &'a DeploymentRow,
        _: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(std::future::ready(Ok(ResolvedCredentials::None)))
    }
}

#[derive(Default)]
struct StubCopier {
    copies: Mutex<Vec<(DeploymentId, String, DeploymentId)>>,
    fail: AtomicBool,
}

impl FileCopier for StubCopier {
    fn discard<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(std::future::ready(Ok(DeleteOutcome::Deleted)))
    }

    fn copy<'a>(
        &'a self,
        job: FileCopy<'a>,
    ) -> BoxFuture<'a, Result<ProviderResourceRef, CopyFailed>> {
        Box::pin(async move {
            locked(&self.copies).push((
                job.source.deployment.id,
                job.file.expose().to_owned(),
                job.onto.deployment.id,
            ));
            if self.fail.load(Ordering::SeqCst) {
                return Err(UpstreamError {
                    class: UpstreamErrorClass::Connection,
                    status: None,
                    provider_code: None,
                    retry_after: None,
                    sent: false,
                }
                .into());
            }
            Ok(ProviderResourceRef::new(format!(
                "copy-{}",
                job.onto.deployment.id.ulid()
            )))
        })
    }
}

struct Vs {
    w: World,
    svc: Arc<ManagedResourceService>,
    upstream: Arc<VectorStoreUpstream>,
    vs: VectorStores,
    stub: Arc<StubStores>,
    copier: Arc<StubCopier>,
}

async fn vs_world(case: &str, deployments: usize, with_copier: bool) -> Vs {
    vs_world_with_plugins(case, deployments, with_copier, Vec::new()).await
}

async fn vs_world_with_plugins(
    case: &str,
    deployments: usize,
    with_copier: bool,
    plugins: Vec<litellm_app::plugins::PluginBinding>,
) -> Vs {
    vs_world_on(case, deployments, with_copier, plugins, Setup::default()).await
}

/// [`vs_world_with_plugins`] for a tenant set up by `setup` (its budgets and limits).
async fn vs_world_on(
    case: &str,
    deployments: usize,
    with_copier: bool,
    plugins: Vec<litellm_app::plugins::PluginBinding>,
    setup: Setup,
) -> Vs {
    let w = super::world_on(
        case,
        deployments,
        ResourcesConfig::default(),
        plugins,
        setup,
    )
    .await;
    let stub = Arc::new(StubStores::default());
    let registry = Arc::new(ProviderRegistry::new([stub.ports()]).unwrap());
    let upstream = Arc::new(VectorStoreUpstream::new(
        registry,
        Arc::new(NoCredentials),
        Timeouts::default(),
    ));
    let stores = Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream)));
    let files = Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream)));
    let deleters = Deleters::default()
        .with(Arc::clone(&w.kind))
        .with(Arc::clone(&stores))
        .with(Arc::clone(&files));
    let svc = Arc::new(super::service_of(
        &w.rig,
        deleters,
        ResourcesConfig::default(),
    ));
    let admin_svc = Arc::clone(&svc);
    let copier = Arc::new(StubCopier::default());
    let vs = VectorStores::new(
        svc,
        stores,
        files,
        Arc::clone(&upstream),
        with_copier.then(|| Arc::clone(&copier) as Arc<dyn FileCopier>),
    );
    Vs {
        w,
        svc: admin_svc,
        upstream,
        vs,
        stub,
        copier,
    }
}

impl Vs {
    async fn close(self) {
        self.w.close().await;
    }

    fn lowest(&self) -> DeploymentId {
        *self.w.deployments.iter().min().unwrap()
    }

    async fn file(&self, p: &litellm_app::auth::Principal, payload: &str) -> String {
        self.w
            .create(p, MinBindings::All, payload)
            .await
            .unwrap()
            .record
            .id
            .to_string()
    }

    async fn store(&self, p: &litellm_app::auth::Principal, files: &[&str]) -> VectorStore {
        self.vs
            .create(p, vec![self.w.group], create_req("docs", files))
            .await
            .unwrap()
    }

    async fn state_of(&self, id: &str) -> ResourceState {
        self.w.row(&ManagedId::parse(id).unwrap()).await.state
    }
}

fn create_req(name: &str, files: &[&str]) -> CreateRequest {
    CreateRequest {
        name: Some(name.to_owned()),
        description: None,
        file_ids: (!files.is_empty()).then(|| files.iter().map(|f| (*f).to_owned()).collect()),
        chunking_strategy: None,
        expires_after: None,
        metadata: Some(json!({"k": "v"})),
        extra: Extra::new(),
    }
}

fn attach_req(file: &str) -> CreateFileRequest {
    CreateFileRequest {
        file_id: file.to_owned(),
        attributes: None,
        chunking_strategy: None,
        extra: Extra::new(),
    }
}

fn search_req(query: Value) -> SearchRequest {
    SearchRequest {
        query,
        filters: None,
        max_num_results: None,
        ranking_options: None,
        rewrite_query: None,
        extra: Extra::new(),
    }
}

fn hit(file: Nullable<String>) -> SearchResult {
    SearchResult {
        file_id: file,
        filename: Some("doc.pdf".to_owned()),
        score: Some(0.9),
        attributes: None,
        content: None,
        extra: Extra::new(),
    }
}

fn assert_no_provider_ids(text: &str) {
    for marker in ["pvs-", "pvf-", "prov-", "copy-"] {
        assert!(!text.contains(marker), "{marker} leaked: {text}");
    }
}

fn dump<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap()
}

#[tokio::test]
async fn every_vector_store_entry_point_enforces_ownership() {
    bounded(async {
        let mut v = vs_world("vs_ownership", 2, true).await;
        let owner = v.w.owner().await;
        let peer = v.w.peer().await;
        let other = v.w.other_team().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await.id;
        let missing_store = ManagedId::generate("vs", ulid::Ulid::new())
            .unwrap()
            .to_string();
        let foreign_files = [v.file(&peer, "peer").await, v.file(&other, "other").await];
        let (owner_p, peer_p, other_p): (
            &litellm_app::auth::Principal,
            &litellm_app::auth::Principal,
            &litellm_app::auth::Principal,
        ) = (&owner, &peer, &other);
        let calls_before = v.stub.calls();
        let created_before = locked(&v.stub.created).len();

        let strangers: [(&str, &litellm_app::auth::Principal, &str, &str); 4] = [
            ("same team, other member", peer_p, &store, &file),
            ("other team", other_p, &store, &file),
            ("missing store", owner_p, &missing_store, &file),
            ("own file used as a store", owner_p, &file, &file),
        ];
        let mut answers = Vec::new();
        for (who, p, store_id, file_id) in strangers {
            let results: [(&str, Result<(), AppError>); 10] = [
                ("get", v.vs.get(p, store_id).await.map(drop)),
                (
                    "update",
                    v.vs.update(p, store_id, update_req("x")).await.map(drop),
                ),
                ("delete", v.vs.delete(p, store_id).await.map(drop)),
                (
                    "list_files",
                    v.vs.list_files(p, store_id, None, 10).await.map(drop),
                ),
                (
                    "attach",
                    v.vs.attach(p, store_id, attach_req(file_id))
                        .await
                        .map(drop),
                ),
                (
                    "get_file",
                    v.vs.get_file(p, store_id, file_id).await.map(drop),
                ),
                (
                    "delete_file",
                    v.vs.delete_file(p, store_id, file_id).await.map(drop),
                ),
                (
                    "update_file",
                    v.vs.update_file(p, store_id, file_id, update_file_req())
                        .await
                        .map(drop),
                ),
                (
                    "file_content",
                    v.vs.file_content(p, store_id, file_id).await.map(drop),
                ),
                (
                    "search",
                    v.vs.search(p, store_id, search_req(json!("q")))
                        .await
                        .map(drop),
                ),
            ];
            for (entry, result) in results {
                let error = result.expect_err(&format!("{who}: {entry}"));
                assert!(
                    matches!(error, AppError::NotFound),
                    "{who}: {entry}: {error:?}"
                );
                answers.push(format!("{error:?}"));
            }
        }
        assert!(
            answers.windows(2).all(|pair| pair[0] == pair[1]),
            "{answers:?}"
        );

        let store_as_file: [(&str, Result<(), AppError>); 5] = [
            (
                "attach",
                v.vs.attach(owner_p, &store, attach_req(&store))
                    .await
                    .map(drop),
            ),
            (
                "get_file",
                v.vs.get_file(owner_p, &store, &store).await.map(drop),
            ),
            (
                "delete_file",
                v.vs.delete_file(owner_p, &store, &store).await.map(drop),
            ),
            (
                "update_file",
                v.vs.update_file(owner_p, &store, &store, update_file_req())
                    .await
                    .map(drop),
            ),
            (
                "file_content",
                v.vs.file_content(owner_p, &store, &store).await.map(drop),
            ),
        ];
        for (entry, result) in store_as_file {
            let error = result.expect_err(entry);
            assert!(
                matches!(error, AppError::NotFound),
                "a store id as a file id: {entry}: {error:?}"
            );
        }

        for foreign in foreign_files.iter().chain([&store, &missing_store]) {
            let created =
                v.vs.create(&owner, vec![v.w.group], create_req("x", &[foreign]))
                    .await;
            assert!(
                matches!(created, Err(AppError::NotFound)),
                "{foreign}: {created:?}"
            );
            let attached = v.vs.attach(&owner, &store, attach_req(foreign)).await;
            assert!(
                matches!(attached, Err(AppError::NotFound)),
                "{foreign}: {attached:?}"
            );
        }
        assert_eq!(
            v.stub.calls(),
            calls_before,
            "no refused request reached the provider"
        );
        assert_eq!(
            locked(&v.stub.created).len(),
            created_before,
            "no store was created"
        );

        let theirs = v.vs.list(&other, None, 10).await.unwrap();
        assert!(
            theirs.data.is_empty(),
            "a list shows only what the caller may see"
        );
        assert_eq!(v.vs.list(&owner, None, 10).await.unwrap().data.len(), 1);
        v.close().await;
    })
    .await;
}

fn update_file_req() -> UpdateFileRequest {
    serde_json::from_value(json!({"attributes": {"team": "red"}})).unwrap()
}

fn update_req(name: &str) -> UpdateRequest {
    UpdateRequest {
        name: Some(name.to_owned()),
        expires_after: None,
        metadata: None,
        extra: Extra::new(),
    }
}

#[tokio::test]
async fn vector_store_lives_on_single_deployment_and_is_not_replicated() {
    bounded(async {
        let v = vs_world("vs_single", 3, true).await;
        let owner = v.w.owner().await;
        let first = v.store(&owner, &[]).await;
        let second = v.store(&owner, &[]).await;
        let created = locked(&v.stub.created).clone();
        assert_eq!(created.len(), 2, "one provider call per store");
        let lowest = v.lowest();
        assert!(created.iter().all(|(d, _)| *d == lowest), "{created:?}");
        for id in [&first.id, &second.id] {
            let bindings = v.w.bindings(&ManagedId::parse(id).unwrap()).await;
            assert_eq!(bindings.len(), 1, "{bindings:?}");
            assert_eq!(bindings[0].state, BindingState::Active);
            assert_eq!(bindings[0].deployment, lowest);
        }
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn vector_store_file_without_binding_on_same_deployment_streams_a_copy_from_active_source() {
    bounded(async {
        let v = vs_world("vs_copy", 2, true).await;
        let owner = v.w.owner().await;
        let store = v.store(&owner, &[]).await;
        let home = v.lowest();
        let away = *v.w.deployments.iter().max().unwrap();
        v.w.kind.fail_create_on(home);
        let made = v.w.create(&owner, MinBindings::Any, "cp").await.unwrap();
        let file = made.record.id.to_string();
        let file_id = made.record.id.clone();
        assert_eq!(v.w.bindings(&file_id).await.len(), 2);

        let view =
            v.vs.attach(&owner, &store.id, attach_req(&file))
                .await
                .unwrap();
        assert_eq!(view.id, file);
        assert_eq!(view.vector_store_id.as_deref(), Some(store.id.as_str()));
        assert_no_provider_ids(&dump(&view));
        assert_eq!(
            *locked(&v.copier.copies),
            vec![(away, provider_id(away, "cp"), home)],
            "the copy is read from the active binding and written to the store's deployment"
        );
        let attached = locked(&v.stub.attached).clone();
        assert_eq!(attached.len(), 1);
        assert_eq!(
            attached[0].1.file_id,
            format!("copy-{}", home.ulid()),
            "the provider is asked with the id of the copy"
        );
        let on_home =
            v.w.bindings(&file_id)
                .await
                .into_iter()
                .find(|b| b.deployment == home)
                .unwrap();
        assert_eq!(
            on_home.state,
            BindingState::Active,
            "the copy is recorded as a binding"
        );

        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_copy_or_a_missing_copier_never_forwards_the_file() {
    bounded(async {
        let v = vs_world("vs_copy_fail", 2, true).await;
        let owner = v.w.owner().await;
        let store = v.store(&owner, &[]).await;
        v.w.kind.fail_create_on(v.lowest());
        let file =
            v.w.create(&owner, MinBindings::Any, "cf")
                .await
                .unwrap()
                .record
                .id
                .to_string();
        v.copier.fail.store(true, Ordering::SeqCst);
        let failed = v.vs.attach(&owner, &store.id, attach_req(&file)).await;
        assert!(matches!(failed, Err(AppError::Upstream(_))), "{failed:?}");
        assert!(locked(&v.stub.attached).is_empty());
        v.close().await;

        let bare = vs_world("vs_no_copier", 2, false).await;
        let owner = bare.w.owner().await;
        let store = bare.store(&owner, &[]).await;
        bare.w.kind.fail_create_on(bare.lowest());
        let file = bare
            .w
            .create(&owner, MinBindings::Any, "nc")
            .await
            .unwrap()
            .record
            .id
            .to_string();
        let refused = bare.vs.attach(&owner, &store.id, attach_req(&file)).await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{refused:?}"
        );
        assert!(locked(&bare.stub.attached).is_empty());
        bare.close().await;
    })
    .await;
}

#[tokio::test]
async fn client_file_ids_never_reach_the_provider_unrewritten() {
    bounded(async {
        let mut v = vs_world("vs_rewrite", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let file = v.file(&owner, "a").await;
        let theirs = v.file(&other, "t").await;
        let store = v.store(&owner, &[]).await;
        let home = v.lowest();
        let legit_provider_id = provider_id(home, "a");
        let lowered = file.to_lowercase();
        let forged = [
            legit_provider_id.as_str(),
            lowered.as_str(),
            theirs.as_str(),
            store.id.as_str(),
            "file-abc",
            "bGl0ZWxsbV9wcm94eTtmaWxlX2lkOmZpbGUtYWJj",
            "",
        ];
        for id in forged {
            let refused = v.vs.attach(&owner, &store.id, attach_req(id)).await;
            assert!(
                matches!(refused, Err(AppError::NotFound)),
                "{id}: {refused:?}"
            );
        }
        assert!(locked(&v.stub.attached).is_empty(), "nothing was forwarded");

        let view =
            v.vs.attach(&owner, &store.id, attach_req(&file))
                .await
                .unwrap();
        assert_eq!(view.id, file);
        let attached = locked(&v.stub.attached).clone();
        assert_eq!(attached.len(), 1);
        assert_eq!(attached[0].1.file_id, legit_provider_id);
        assert!(
            !attached[0].0.contains("-lgw_"),
            "the store id is the provider's: {:?}",
            attached[0].0
        );
        assert!(attached[0].0.starts_with("pvs-"));
        assert_no_provider_ids(&dump(&view));

        let with_files =
            v.vs.create(&owner, vec![v.w.group], create_req("n", &[&file]))
                .await
                .unwrap();
        assert_no_provider_ids(&dump(&with_files));
        let created = locked(&v.stub.created).clone();
        assert!(
            created
                .iter()
                .all(|(_, request)| request.file_ids.is_none()),
            "the client's file ids are not sent with the store creation"
        );
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn search_query_and_filters_travel_in_the_body_not_the_path() {
    bounded(async {
        let v = vs_world("vs_search_body", 2, true).await;
        let owner = v.w.owner().await;
        let store = v.store(&owner, &[]).await;
        let query = "../../v1/files/x?y=1&z=%2e%2e#frag";
        let mut request = search_req(json!(query));
        request.filters = Some(json!({"type": "eq", "key": "author", "value": "../a"}));
        let outcome = v.vs.search(&owner, &store.id, request).await.unwrap();
        assert!(outcome.response.data.is_empty());
        let seen = locked(&v.stub.searches).clone();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].0.starts_with("pvs-") && !seen[0].0.contains(['/', '?', '#', '%']));
        assert_eq!(seen[0].1.query, json!(query));
        assert_eq!(seen[0].1.filters.as_ref().unwrap()["value"], "../a");
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn search_results_file_ids_become_gateway_ids_and_foreign_ids_are_withheld() {
    bounded(async {
        let mut v = vs_world("vs_search_rewrite", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let (a, b) = (v.file(&owner, "a").await, v.file(&owner, "b").await);
        let theirs = v.file(&other, "t").await;
        let store = v.store(&owner, &[&a, &b]).await;
        v.store(&other, &[&theirs]).await;
        let home = v.lowest();
        let (pa, pb) = (provider_id(home, "a"), provider_id(home, "b"));
        let their_pf = provider_id(home, "t");
        *locked(&v.stub.answer) = Some(SearchResponse {
            object: Some("vector_store.search_results.page".to_owned()),
            search_query: Some(json!(["q"])),
            data: vec![
                hit(Nullable::Value(pa)),
                hit(Nullable::Value(pb)),
                hit(Nullable::Value(their_pf.clone())),
                hit(Nullable::Value("file-never-seen".to_owned())),
                hit(Nullable::Null),
            ],
            has_more: Some(false),
            next_page: Nullable::Null,
            extra: Extra::new(),
        });
        let (logs, _guard) = capture_logs();
        let outcome =
            v.vs.search(&owner, &store.id, search_req(json!("q")))
                .await
                .unwrap();
        let ids: Vec<Option<String>> = outcome
            .response
            .data
            .iter()
            .map(|r| r.file_id.value().cloned())
            .collect();
        assert_eq!(
            ids,
            vec![Some(a.clone()), Some(b.clone()), None, None, None],
            "own files map back, another tenant's file and an unknown id are withheld"
        );
        let text = dump(&outcome.response);
        assert_no_provider_ids(&text);
        assert!(!text.contains("file-never-seen") && !text.contains(&their_pf));
        let logged = logs.text();
        assert!(
            logged.contains("unknown_provider_resource_id_withheld"),
            "{logged}"
        );
        assert!(
            !logged.contains("file-never-seen") && !logged.contains(&their_pf),
            "{logged}"
        );
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleting_a_store_cascades_its_files_and_leaves_other_tenants_alone() {
    bounded(async {
        let mut v = vs_world("vs_cascade", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let (a1, a2) = (v.file(&owner, "a1").await, v.file(&owner, "a2").await);
        let b1 = v.file(&other, "b1").await;
        let mine = v.store(&owner, &[&a1, &a2]).await;
        let sibling = v.store(&owner, &[&a1]).await;
        let theirs = v.store(&other, &[&b1]).await;
        let mine_id = ManagedId::parse(&mine.id).unwrap();
        let children =
            v.w.rig
                .resources_repo
                .children(&mine_id, None, 10)
                .await
                .unwrap();
        assert_eq!(children.len(), 2);

        let answer = v.vs.delete(&owner, &mine.id).await.unwrap();
        assert!(answer.deleted);
        assert_eq!(v.state_of(&mine.id).await, ResourceState::Deleted);
        for child in &children {
            assert_eq!(
                v.w.row(&child.id).await.state,
                ResourceState::Deleted,
                "the file bindings of the store are cleaned"
            );
            assert!(
                v.w.bindings(&child.id)
                    .await
                    .iter()
                    .all(|b| b.state == BindingState::Deleted)
            );
        }
        assert!(
            v.w.rig
                .resources_repo
                .children(&mine_id, None, 10)
                .await
                .unwrap()
                .is_empty()
        );
        let removed = locked(&v.stub.deleted_files).clone();
        assert_eq!(removed.len(), 2, "{removed:?}");
        assert_eq!(locked(&v.stub.deleted_stores).len(), 1);
        assert!(matches!(
            v.vs.get(&owner, &mine.id).await,
            Err(AppError::NotFound)
        ));
        assert!(matches!(
            v.vs.get_file(&owner, &mine.id, &a1).await,
            Err(AppError::NotFound)
        ));

        assert!(
            v.vs.get(&owner, &sibling.id).await.is_ok(),
            "the same owner's other store stays"
        );
        assert_eq!(
            v.vs.list_files(&owner, &sibling.id, None, 10)
                .await
                .unwrap()
                .data
                .len(),
            1
        );
        assert!(
            v.vs.get(&other, &theirs.id).await.is_ok(),
            "another tenant's store stays"
        );
        let their_files = v.vs.list_files(&other, &theirs.id, None, 10).await.unwrap();
        assert_eq!(their_files.data.len(), 1);
        assert_eq!(their_files.data[0].id, b1);
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn vector_store_file_state_refreshes_from_the_provider_on_get() {
    bounded(async {
        let v = vs_world("vs_file_state", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
        let view = v.vs.get_file(&owner, &store.id, &file).await.unwrap();
        assert_eq!(view.status.as_deref(), Some("in_progress"));
        *locked(&v.stub.file_status) = Some("completed".to_owned());
        let view = v.vs.get_file(&owner, &store.id, &file).await.unwrap();
        assert_eq!(view.status.as_deref(), Some("completed"));
        assert_eq!(view.id, file);
        assert_eq!(view.vector_store_id.as_deref(), Some(store.id.as_str()));
        assert_no_provider_ids(&dump(&view));
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn listings_and_updates_speak_gateway_ids_only() {
    bounded(async {
        let v = vs_world("vs_lists", 2, true).await;
        let owner = v.w.owner().await;
        let (a, b) = (v.file(&owner, "a").await, v.file(&owner, "b").await);
        let store = v.store(&owner, &[&a, &b]).await;
        let second = v.store(&owner, &[]).await;

        let page = v.vs.list(&owner, None, 1).await.unwrap();
        assert_eq!((page.data.len(), page.has_more), (1, Some(true)));
        let rest =
            v.vs.list(&owner, page.last_id.value().map(String::as_str), 5)
                .await
                .unwrap();
        assert_eq!(rest.data.len(), 1);
        let ids: Vec<&str> = [&page.data[0].id, &rest.data[0].id]
            .into_iter()
            .map(String::as_str)
            .collect();
        assert!(ids.contains(&store.id.as_str()) && ids.contains(&second.id.as_str()));
        assert_no_provider_ids(&dump(&page));

        let files = v.vs.list_files(&owner, &store.id, None, 10).await.unwrap();
        let mut listed: Vec<&str> = files.data.iter().map(|f| f.id.as_str()).collect();
        listed.sort_unstable();
        let mut want = vec![a.as_str(), b.as_str()];
        want.sort_unstable();
        assert_eq!(listed, want);
        assert_no_provider_ids(&dump(&files));

        let renamed =
            v.vs.update(&owner, &store.id, update_req("renamed"))
                .await
                .unwrap();
        assert_eq!(renamed.id, store.id);
        assert_eq!(renamed.name.as_deref(), Some("renamed"));
        assert_eq!(locked(&v.stub.updated).len(), 1);
        let listed = v.vs.list(&owner, None, 10).await.unwrap();
        let names: Vec<_> = listed
            .data
            .iter()
            .filter(|s| s.id == store.id)
            .map(|s| s.name.clone())
            .collect();
        assert_eq!(
            names,
            vec![Some("renamed".to_owned())],
            "the gateway row keeps the new name"
        );
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleting_a_file_detaches_it_with_both_provider_ids_and_keeps_the_file() {
    bounded(async {
        let v = vs_world("vs_detach", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
        let answer = v.vs.delete_file(&owner, &store.id, &file).await.unwrap();
        assert!(answer.deleted);
        assert_eq!(answer.id, file);
        let removed = locked(&v.stub.deleted_files).clone();
        assert_eq!(removed.len(), 1);
        assert!(removed[0].0.starts_with("pvs-") && removed[0].1 == provider_id(v.lowest(), "a"));
        assert!(matches!(
            v.vs.get_file(&owner, &store.id, &file).await,
            Err(AppError::NotFound)
        ));
        assert!(
            v.vs.list_files(&owner, &store.id, None, 10)
                .await
                .unwrap()
                .data
                .is_empty()
        );
        assert_eq!(
            v.state_of(&file).await,
            ResourceState::Active,
            "the managed file itself stays"
        );
        v.close().await;
    })
    .await;
}

/// [用户裁定 2026-12-06：ruling 91] A file's attributes are replaced on the provider with both
/// provider ids of its binding, and the answer, like the file's content, speaks gateway ids only.
#[tokio::test]
async fn updating_a_file_and_reading_its_content_use_both_provider_ids_and_answer_gateway_ids() {
    bounded(async {
        let v = vs_world("vs_file_update", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;

        let updated =
            v.vs.update_file(&owner, &store.id, &file, update_file_req())
                .await
                .unwrap();
        assert_eq!(updated.id, file);
        assert_eq!(updated.vector_store_id.as_deref(), Some(store.id.as_str()));
        assert_no_provider_ids(&dump(&updated));
        let sent = locked(&v.stub.updated_files).clone();
        assert_eq!(sent.len(), 1, "one provider update");
        assert!(sent[0].0.starts_with("pvs-"), "the store's provider id");
        assert_eq!(
            sent[0].1,
            provider_id(v.lowest(), "a"),
            "the file's provider id"
        );
        assert_eq!(
            serde_json::to_value(&sent[0].2).unwrap(),
            json!({"attributes": {"team": "red"}})
        );

        let content = v.vs.file_content(&owner, &store.id, &file).await.unwrap();
        assert_eq!(content.file_id.as_deref(), Some(file.as_str()));
        assert_eq!(
            content.attributes,
            Some(json!({"store": store.id})),
            "a provider id anywhere in the answer becomes the gateway id"
        );
        assert_eq!(
            content.data,
            Some(json!([{"type": "text", "text": "chunk one"}]))
        );
        assert_no_provider_ids(&dump(&content));
        assert_eq!(
            v.state_of(&file).await,
            ResourceState::Active,
            "the managed file is untouched"
        );
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_attachment_during_creation_removes_the_store_and_hides_the_provider_error() {
    bounded(async {
        let v = vs_world("vs_create_rollback", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        v.stub.fail_attach.store(true, Ordering::SeqCst);
        let error =
            v.vs.create(&owner, vec![v.w.group], create_req("x", &[&file]))
                .await
                .unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        assert!(!error.client_message().contains("10.0.0.7"));
        assert_eq!(
            locked(&v.stub.deleted_stores).len(),
            1,
            "the store is deleted again"
        );
        assert!(v.vs.list(&owner, None, 10).await.unwrap().data.is_empty());
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_file_cannot_be_attached_twice() {
    bounded(async {
        let v = vs_world("vs_duplicate", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
        let again = v.vs.attach(&owner, &store.id, attach_req(&file)).await;
        assert!(
            matches!(again, Err(AppError::InvalidRequest { .. })),
            "{again:?}"
        );
        assert_eq!(locked(&v.stub.attached).len(), 1);
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_refused_store_delete_leaves_its_files_untouched() {
    bounded(async {
        let mut v = vs_world("vs_delete_checks_first", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
        let store_id = ManagedId::parse(&store.id).unwrap();
        let children =
            v.w.rig
                .resources_repo
                .children(&store_id, None, 10)
                .await
                .unwrap();
        assert_eq!(children.len(), 1);

        let foreign = v.vs.delete(&other, &store.id).await;
        assert!(matches!(foreign, Err(AppError::NotFound)), "{foreign:?}");
        assert_eq!(v.w.row(&children[0].id).await.state, ResourceState::Active);

        let row = v.w.row(&store_id).await;
        assert!(
            v.w.rig
                .resources_repo
                .transition(
                    &store_id,
                    ResourceState::Active,
                    ResourceState::Creating,
                    row.version
                )
                .await
                .unwrap()
        );
        let creating = v.vs.delete(&owner, &store.id).await;
        assert!(
            matches!(creating, Err(AppError::ResourceNotReady)),
            "{creating:?}"
        );
        assert_eq!(
            v.w.row(&children[0].id).await.state,
            ResourceState::Active,
            "a refused delete removed no child"
        );
        assert!(locked(&v.stub.deleted_files).is_empty());

        let row = v.w.row(&store_id).await;
        assert!(
            v.w.rig
                .resources_repo
                .transition(
                    &store_id,
                    ResourceState::Creating,
                    ResourceState::Active,
                    row.version
                )
                .await
                .unwrap()
        );
        v.vs.delete(&owner, &store.id).await.unwrap();
        let again = v.vs.delete(&owner, &store.id).await;
        assert!(matches!(again, Err(AppError::NotFound)), "{again:?}");
        assert_eq!(
            locked(&v.stub.deleted_stores).len(),
            1,
            "the repeat deleted nothing more"
        );
        v.close().await;
    })
    .await;
}

struct FixedSizes(Mutex<BTreeMap<String, Option<u64>>>);

impl StorageSizes for FixedSizes {
    fn reported<'a>(
        &'a self,
        row: &'a litellm_ports::resources::ResourceRow,
    ) -> BoxFuture<'a, Option<u64>> {
        let size = locked(&self.0).get(row.id.as_str()).copied().flatten();
        Box::pin(std::future::ready(size))
    }
}

struct GbDayRate {
    version: litellm_domain::cost::version::PriceVersion,
}

impl StoragePrices for GbDayRate {
    fn of(&self, kind: litellm_domain::usage::StorageKind) -> Option<StoragePricing> {
        use litellm_domain::cost::meter::Meter;
        use litellm_domain::cost::price::{Adjustments, Price, Prices, When};
        use litellm_domain::money::UnitPrice;
        let rate = UnitPrice::new(rust_decimal::Decimal::new(10, 2)).ok()?;
        Some(StoragePricing {
            prices: Prices::new(
                BTreeMap::from([(Price::online(Meter::Storage(kind), When::default()), rate)]),
                None,
                Default::default(),
                None,
            ),
            adjustments: Adjustments::default(),
            version: self.version,
        })
    }
}

const GIB: u64 = 1 << 30;

struct Metered {
    job: StorageMeter<litellm_infra_postgres::billing::PgBillingRepo, litellm_app::SystemClock>,
    sizes: Arc<FixedSizes>,
}

impl Vs {
    fn meter(&self) -> Metered {
        let snapshot = self.w.rig.svc.snapshot.load();
        let catalog = snapshot.global.active_catalog.as_ref().unwrap().id;
        let version = litellm_domain::cost::version::PriceVersion {
            catalog,
            overrides: litellm_domain::cost::version::OverridesRevision(
                snapshot.global.overrides_revision,
            ),
        };
        let ledger = litellm_infra_postgres::billing::PgBillingRepo::new(
            &self.w.rig.stack.fx.h.pools,
            litellm_infra_postgres::billing::BillingConfig {
                lease_ttl: std::time::Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(litellm_app::UlidGen),
        );
        let sizes = Arc::new(FixedSizes(Mutex::new(BTreeMap::new())));
        Metered {
            job: StorageMeter::new(
                ledger,
                Arc::clone(&self.w.rig.resources_repo) as Arc<dyn ResourceRepo>,
                Arc::clone(&sizes) as Arc<dyn StorageSizes>,
                Arc::new(GbDayRate { version }),
                self.w.rig.svc.snapshot.clone(),
                litellm_app::SystemClock,
            ),
            sizes,
        }
    }

    async fn age(&self, id: &str) {
        sqlx::query!(
            "UPDATE managed_resources SET created_at = now() - interval '3 days' WHERE id = $1",
            id
        )
        .execute(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
    }

    async fn accruals(&self, team: litellm_domain::ids::TeamId) -> Vec<rust_decimal::Decimal> {
        sqlx::query_scalar!(
            r#"SELECT settled_amount AS "amount!" FROM billing_operations
                WHERE role = 'storage_accrual' AND team_id = $1 ORDER BY settled_amount"#,
            litellm_infra_postgres::ids::to_uuid(team.ulid())
        )
        .fetch_all(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }
}

fn lease() -> litellm_ports::jobs::LeaderLease {
    litellm_ports::jobs::LeaderLease {
        job: litellm_ports::jobs::JobName("storage_meter"),
        epoch: litellm_ports::jobs::LeaderEpoch(1),
        instance: litellm_domain::ids::InstanceId::new(ulid::Ulid::new()),
        last_started: None,
    }
}

#[tokio::test]
async fn storage_meter_accrues_once_per_resource_per_utc_day() {
    use litellm_app::jobs::Job;
    bounded(async {
        let v = vs_world("vs_meter_once", 2, true).await;
        let owner = v.w.owner().await;
        let one = v.store(&owner, &[]).await;
        let two = v.store(&owner, &[]).await;
        v.age(&one.id).await;
        v.age(&two.id).await;
        let meter = v.meter();
        locked(&meter.sizes.0).insert(one.id.clone(), Some(2 * GIB));
        locked(&meter.sizes.0).insert(two.id.clone(), Some(GIB));
        meter.job.run_once(&lease()).await.unwrap();
        let first = v.accruals(owner.team).await;
        let dec = |s: &str| s.parse::<rust_decimal::Decimal>().unwrap();
        assert_eq!(first, vec![dec("0.10"), dec("0.20")]);

        meter.job.run_once(&lease()).await.unwrap();
        assert_eq!(
            v.accruals(owner.team).await,
            first,
            "a second run of the same day reads the accruals back"
        );
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn storage_meter_falls_back_to_the_recorded_size_and_fails_when_it_has_none() {
    use litellm_app::jobs::Job;
    use litellm_ports::resources::NewResource;
    bounded(async {
        let v = vs_world("vs_meter_fallback", 1, true).await;
        let owner = v.w.owner().await;
        let kept = v.store(&owner, &[]).await;
        v.age(&kept.id).await;
        let repo = &v.w.rig.resources_repo;
        let id = ManagedId::generate("vs", ulid::Ulid::new()).unwrap();
        repo.insert(NewResource {
            id: id.clone(),
            internal_id: ulid::Ulid::new(),
            kind: "vector_store".to_owned(),
            parent: None,
            owner: litellm_domain::responses::Owner {
                org: owner.org,
                team: owner.team,
                user: owner.user,
                service_account: owner.service_account,
            },
            key: owner.key.unwrap(),
            placement: vec![v.w.group],
            min: MinBindings::Any,
            required: 1,
            purpose: None,
            metadata: json!({}),
            bytes: Some(3 * GIB),
            expires_at: None,
        })
        .await
        .unwrap();
        let row = v.w.row(&id).await;
        assert!(
            repo.transition(
                &id,
                ResourceState::Creating,
                ResourceState::Active,
                row.version
            )
            .await
            .unwrap()
        );
        v.age(id.as_str()).await;

        let meter = v.meter();
        locked(&meter.sizes.0).insert(id.to_string(), None);
        let failed = meter.job.run_once(&lease()).await;
        assert!(failed.is_err(), "the store nobody can size is reported");
        assert_eq!(
            v.accruals(owner.team).await,
            vec!["0.30".parse::<rust_decimal::Decimal>().unwrap()],
            "the recorded size is charged and the unmeasurable store is not"
        );
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_provider_reported_size_is_what_the_meter_reads() {
    use litellm_app::resources::vector_stores::VectorStoreSizes;
    bounded(async {
        let v = vs_world("vs_sizes", 2, true).await;
        let owner = v.w.owner().await;
        let store = v.store(&owner, &[]).await;
        let row = v.w.row(&ManagedId::parse(&store.id).unwrap()).await;
        let sizes = VectorStoreSizes::new(
            Arc::new(super::service_of(
                &v.w.rig,
                Deleters::default(),
                ResourcesConfig::default(),
            )),
            Arc::clone(&v.upstream),
        );
        assert_eq!(
            sizes.reported(&row).await,
            Some(7),
            "usage_bytes of the provider's view"
        );
        v.close().await;
    })
    .await;
}

async fn search_operations(v: &Vs, team: litellm_domain::ids::TeamId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "count!" FROM billing_operations
            WHERE role = 'primary' AND team_id = $1"#,
        litellm_infra_postgres::ids::to_uuid(team.ulid())
    )
    .fetch_one(&v.w.rig.stack.fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn a_search_is_a_billable_operation_of_the_owner_and_a_foreign_search_creates_none() {
    bounded(async {
        let mut v = vs_world("vs_search_billed", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
        price_searches(&v).await;
        let resources = litellm_app::resources::vector_store_api::VectorStoreResources::with_stores(
            Arc::clone(&v.w.rig.svc),
            VectorStores::new(
                Arc::clone(&v.w.rig.svc.resources),
                Arc::new(VectorStoresEndpoint::new(Arc::clone(&v.upstream))),
                Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&v.upstream))),
                Arc::clone(&v.upstream),
                None,
            ),
        );
        assert_eq!(search_operations(&v, owner.team).await, 0);

        let foreign = resources
            .search(&other, &store.id, search_req(json!("q")))
            .await;
        assert!(matches!(foreign, Err(AppError::NotFound)), "{foreign:?}");
        assert_eq!(search_operations(&v, owner.team).await, 0);
        assert_eq!(locked(&v.stub.searches).len(), 0);

        resources
            .search(&owner, &store.id, search_req(json!(["q1", "q2"])))
            .await
            .unwrap();
        assert_eq!(locked(&v.stub.searches).len(), 1);
        assert_eq!(search_operations(&v, owner.team).await, 1);
        v.close().await;
    })
    .await;
}

#[derive(Default)]
struct Gate {
    denied: Mutex<std::collections::BTreeSet<DeploymentId>>,
}

impl CredentialResolver for Gate {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        _: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        let denied = locked(&self.denied).contains(&deployment.id);
        Box::pin(std::future::ready(if denied {
            Err(AppError::Internal("the credential is not available"))
        } else {
            Ok(ResolvedCredentials::None)
        }))
    }
}

struct FlakySealer {
    inner: Arc<dyn litellm_app::resources::BindingSealer>,
    refuse: AtomicBool,
}

impl litellm_app::resources::BindingSealer for FlakySealer {
    fn seal<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, litellm_app::secrets::SealError>> {
        if self.refuse.load(Ordering::SeqCst) {
            return Box::pin(std::future::ready(Err(
                litellm_app::secrets::SealError::NoActiveKek,
            )));
        }
        self.inner.seal(team, aad, plain)
    }

    fn open<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<zeroize::Zeroizing<Vec<u8>>, litellm_app::secrets::SealError>> {
        self.inner.open(team, aad, sealed)
    }
}

struct Racing {
    inner: Arc<FilesEndpoint>,
    repo: Arc<dyn ResourceRepo>,
    sealer: Arc<dyn litellm_app::resources::BindingSealer>,
}

impl FileCopier for Racing {
    fn copy<'a>(
        &'a self,
        job: FileCopy<'a>,
    ) -> BoxFuture<'a, Result<ProviderResourceRef, CopyFailed>> {
        Box::pin(async move {
            let copy = self.inner.copy(FileCopy { ..job }).await?;
            let aad = format!("{}:{}", job.row.id, job.onto.deployment.id);
            let sealed = self
                .sealer
                .seal(job.row.owner.team, aad.as_bytes(), b"winner")
                .await
                .map_err(|_| leaky())?;
            self.repo
                .adopt_binding(litellm_ports::resources::NewBinding {
                    resource: job.row.id.clone(),
                    deployment: job.onto.deployment.id,
                    provider_ref: litellm_ports::responses::SealedBytes::new(sealed),
                    state: BindingState::Active,
                    last_error: None,
                })
                .await
                .map_err(|_| leaky())?;
            Ok(copy)
        })
    }

    fn discard<'a>(
        &'a self,
        onto: &'a BindingTarget<'a>,
        copy: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        self.inner.discard(onto, copy)
    }
}

struct Cp {
    w: World,
    vs: VectorStores,
    stub: Arc<StubStores>,
    files: Arc<UploadFiles>,
    gate: Arc<Gate>,
    sealer: Arc<FlakySealer>,
    endpoint: Arc<FilesEndpoint>,
    home: DeploymentId,
    away: DeploymentId,
    made: std::sync::atomic::AtomicU64,
}

struct CpFile {
    id: String,
    source: String,
}

fn body() -> Vec<u8> {
    b"copy me\n".repeat(60)
}

async fn cp_world(case: &str, racing: bool) -> Cp {
    let w = world(case, 2).await;
    let stub = Arc::new(StubStores::default());
    let files = UploadFiles::new(PROVIDER);
    let ports = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            files: Some(Arc::clone(&files) as Arc<dyn FilesProvider>),
            vector_stores: Some(Arc::clone(&stub) as Arc<dyn VectorStoresProvider>),
            ..FamilyPorts::default()
        },
        bound: Arc::new(StubBound { id: PROVIDER }),
    };
    let registry = Arc::new(ProviderRegistry::new([ports]).unwrap());
    let gate = Arc::new(Gate::default());
    let endpoint = Arc::new(FilesEndpoint::new(
        Arc::clone(&registry),
        Arc::clone(&gate) as Arc<dyn CredentialResolver>,
        Timeouts::default(),
        std::time::Duration::from_secs(60),
    ));
    let upstream = Arc::new(VectorStoreUpstream::new(
        registry,
        Arc::clone(&gate) as Arc<dyn CredentialResolver>,
        Timeouts::default(),
    ));
    let stores = Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream)));
    let vsf = Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream)));
    let sealer = Arc::new(FlakySealer {
        inner: Arc::clone(&w.rig.bindings_sealer),
        refuse: AtomicBool::new(false),
    });
    let resources = Arc::new(litellm_app::resources::ManagedResourceService::new(
        Arc::clone(&w.rig.resources_repo) as Arc<dyn ResourceRepo>,
        Arc::clone(&sealer) as Arc<dyn litellm_app::resources::BindingSealer>,
        w.rig.svc.snapshot.clone(),
        Arc::clone(&w.rig.svc.clock),
        Arc::new(litellm_app::UlidGen),
        Deleters::default()
            .with(Arc::clone(&w.kind))
            .with(Arc::clone(&stores))
            .with(Arc::clone(&vsf)),
        ResourcesConfig::default(),
    ));
    let copier: Arc<dyn FileCopier> = if racing {
        Arc::new(Racing {
            inner: Arc::clone(&endpoint),
            repo: Arc::clone(&w.rig.resources_repo) as Arc<dyn ResourceRepo>,
            sealer: Arc::clone(&w.rig.bindings_sealer),
        })
    } else {
        Arc::clone(&endpoint) as Arc<dyn FileCopier>
    };
    let vs = VectorStores::new(resources, stores, vsf, upstream, Some(copier));
    let home = *w.deployments.iter().min().unwrap();
    let away = *w.deployments.iter().max().unwrap();
    w.kind.fail_create_on(home);
    Cp {
        w,
        vs,
        stub,
        files,
        gate,
        sealer,
        endpoint,
        home,
        away,
        made: AtomicU64::new(0),
    }
}

impl Cp {
    async fn file(&self, p: &litellm_app::auth::Principal, content: &[u8]) -> CpFile {
        let payload = format!("cp{}", self.made.fetch_add(1, Ordering::SeqCst));
        let spec = litellm_app::resources::CreateSpec {
            purpose: Some("assistants".to_owned()),
            metadata: json!({"filename": "notes.txt", "content_type": "text/plain"}),
            bytes: Some(content.len() as u64),
            ..self.w.spec(MinBindings::Any)
        };
        let made = self
            .w
            .svc
            .create(&*self.w.kind, p, spec, &payload)
            .await
            .unwrap();
        let source = provider_id(self.away, &payload);
        locked(&self.files.contents).insert(source.clone(), content.to_vec());
        CpFile {
            id: made.record.id.to_string(),
            source,
        }
    }

    async fn store(&self, p: &litellm_app::auth::Principal) -> String {
        self.vs
            .create(p, vec![self.w.group], create_req("docs", &[]))
            .await
            .unwrap()
            .id
    }

    async fn home_copy(&self, p: &litellm_app::auth::Principal, file: &str) -> Option<String> {
        self.w
            .svc
            .evict(p.team, &ManagedId::parse(file).unwrap())
            .await;
        let refs = self
            .w
            .svc
            .resolve_refs(&[file.to_owned()], p)
            .await
            .unwrap();
        refs.refs()[0]
            .bindings
            .iter()
            .find(|b| b.deployment == self.home && b.state == BindingState::Active)
            .and_then(|b| b.provider.as_ref().map(|p| p.expose().to_owned()))
    }

    fn uploads(&self) -> usize {
        locked(&self.files.stored).len()
    }

    fn deleted(&self) -> Vec<String> {
        locked(&self.files.deleted)
            .iter()
            .map(|(_, id)| id.clone())
            .collect()
    }

    fn assert_untouched(&self) {
        assert_eq!(self.uploads(), 0, "nothing was uploaded");
        assert!(self.deleted().is_empty(), "nothing was deleted");
        assert!(
            locked(&self.stub.attached).is_empty(),
            "nothing was attached"
        );
    }
}

#[tokio::test]
async fn a_copy_streams_the_recorded_bytes_to_the_stores_deployment_and_binds_the_copy() {
    bounded(async {
        let c = cp_world("vs_cp_happy", false).await;
        let owner = c.w.owner().await;
        let content = body();
        let file = c.file(&owner, &content).await;
        let store = c.store(&owner).await;
        let view =
            c.vs.attach(&owner, &store, attach_req(&file.id))
                .await
                .unwrap();
        assert_eq!(view.id, file.id);
        assert_no_provider_ids(&dump(&view));
        {
            let stored = locked(&c.files.stored);
            assert_eq!(stored.len(), 1, "one upload");
            assert_eq!(stored[0].deployment, c.home);
            assert_eq!(stored[0].bytes, content);
            assert_eq!(stored[0].purpose, "assistants");
            assert_eq!(stored[0].filename.as_deref(), Some("notes.txt"));
            assert_eq!(stored[0].content_type.as_deref(), Some("text/plain"));
        }
        assert_eq!(
            *locked(&c.files.reads),
            vec![(c.away, file.source.clone())],
            "the bytes are read from the active binding"
        );
        let copy = c
            .home_copy(&owner, &file.id)
            .await
            .expect("a binding on the store's deployment");
        assert!(locked(&c.files.contents).contains_key(&copy));
        assert_ne!(copy, file.source);
        assert_eq!(locked(&c.stub.attached)[0].1.file_id, copy);
        assert!(c.deleted().is_empty());
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn repeated_attach_is_refused_once_and_never_copies_the_file_twice() {
    bounded(async {
        let c = cp_world("vs_cp_repeat", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let first = c.store(&owner).await;
        let second = c.store(&owner).await;
        c.vs.attach(&owner, &first, attach_req(&file.id))
            .await
            .unwrap();
        let again = c.vs.attach(&owner, &first, attach_req(&file.id)).await;
        assert!(
            matches!(again, Err(AppError::InvalidRequest { .. })),
            "{again:?}"
        );
        c.vs.attach(&owner, &second, attach_req(&file.id))
            .await
            .unwrap();
        assert_eq!(c.uploads(), 1, "the copy on the deployment is reused");
        assert!(c.deleted().is_empty());
        let bindings = c.w.bindings(&ManagedId::parse(&file.id).unwrap()).await;
        assert_eq!(bindings.len(), 2, "{bindings:?}");
        assert!(bindings.iter().all(|b| b.state == BindingState::Active));
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_attaches_of_one_file_leave_exactly_one_live_copy() {
    bounded(async {
        let c = cp_world("vs_cp_race", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;
        let (a, b) = tokio::join!(
            c.vs.attach(&owner, &store, attach_req(&file.id)),
            c.vs.attach(&owner, &store, attach_req(&file.id)),
        );
        let outcomes = [a, b];
        let wins = outcomes.iter().filter(|r| r.is_ok()).count();
        assert_eq!(wins, 1, "{outcomes:?}");
        assert!(
            outcomes
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| matches!(e, AppError::InvalidRequest { .. })),
            "{outcomes:?}"
        );
        let copy = c.home_copy(&owner, &file.id).await.expect("one bound copy");
        let deleted = c.deleted();
        let live: Vec<String> = locked(&c.files.contents)
            .keys()
            .filter(|id| **id != file.source && !deleted.contains(id))
            .cloned()
            .collect();
        assert_eq!(live, vec![copy], "every other copy was deleted");
        assert_eq!(c.uploads(), 1 + deleted.len());
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_download_or_upload_leaves_no_copy_and_no_binding_and_a_retry_succeeds() {
    bounded(async {
        let c = cp_world("vs_cp_steps", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;

        locked(&c.files.refuse_content).insert(c.away);
        let download = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(
            matches!(download, Err(AppError::Upstream(_))),
            "{download:?}"
        );
        c.assert_untouched();
        assert_eq!(c.home_copy(&owner, &file.id).await, None);
        locked(&c.files.refuse_content).clear();

        locked(&c.files.refuse_create).insert(c.home);
        let upload = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(matches!(upload, Err(AppError::Upstream(_))), "{upload:?}");
        c.assert_untouched();
        assert_eq!(c.home_copy(&owner, &file.id).await, None);
        locked(&c.files.refuse_create).clear();

        c.vs.attach(&owner, &store, attach_req(&file.id))
            .await
            .unwrap();
        assert_eq!(c.uploads(), 1);
        assert!(c.home_copy(&owner, &file.id).await.is_some());
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_source_that_disagrees_with_the_recorded_size_is_never_kept() {
    bounded(async {
        let c = cp_world("vs_cp_size", false).await;
        let owner = c.w.owner().await;
        let content = body();
        let file = c.file(&owner, &content).await;
        let store = c.store(&owner).await;

        locked(&c.files.contents)
            .insert(file.source.clone(), content[..content.len() - 9].to_vec());
        let short = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(matches!(short, Err(AppError::Upstream(_))), "{short:?}");
        assert_eq!(c.uploads(), 1, "the short copy was uploaded");
        assert_eq!(c.deleted().len(), 1, "and removed again");
        assert!(locked(&c.stub.attached).is_empty());
        assert_eq!(c.home_copy(&owner, &file.id).await, None);

        let mut longer = content.clone();
        longer.extend_from_slice(b"extra\n");
        locked(&c.files.contents).insert(file.source.clone(), longer);
        let long = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(matches!(long, Err(AppError::Upstream(_))), "{long:?}");
        assert_eq!(
            c.uploads(),
            1,
            "an oversized stream is cut before the provider keeps it"
        );
        assert_eq!(c.home_copy(&owner, &file.id).await, None);
        assert!(locked(&c.stub.attached).is_empty());
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_binding_that_cannot_be_written_deletes_the_copy() {
    bounded(async {
        let c = cp_world("vs_cp_bind", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;

        c.sealer.refuse.store(true, Ordering::SeqCst);
        let refused = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(matches!(refused, Err(AppError::Internal(_))), "{refused:?}");
        assert_eq!(c.uploads(), 1);
        assert_eq!(
            c.deleted().len(),
            1,
            "the copy is deleted with no binding naming it"
        );
        assert_eq!(c.home_copy(&owner, &file.id).await, None);
        assert!(locked(&c.stub.attached).is_empty());
        c.sealer.refuse.store(false, Ordering::SeqCst);

        c.vs.attach(&owner, &store, attach_req(&file.id))
            .await
            .unwrap();
        assert_eq!(c.uploads(), 2);
        assert_eq!(c.deleted().len(), 1);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_copy_that_lost_the_binding_race_is_deleted_and_the_winners_copy_is_used() {
    bounded(async {
        let c = cp_world("vs_cp_lost", true).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;
        c.vs.attach(&owner, &store, attach_req(&file.id))
            .await
            .unwrap();
        assert_eq!(c.uploads(), 1);
        let ours: Vec<String> = locked(&c.files.contents)
            .keys()
            .filter(|id| **id != file.source)
            .cloned()
            .collect();
        assert_eq!(c.deleted(), ours, "our copy is the one that was deleted");
        assert_eq!(
            c.home_copy(&owner, &file.id).await.as_deref(),
            Some("winner")
        );
        assert_eq!(locked(&c.stub.attached)[0].1.file_id, "winner");
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_the_owners_file_is_copied_and_every_other_id_is_not_found() {
    bounded(async {
        let mut c = cp_world("vs_cp_tenancy", false).await;
        let owner = c.w.owner().await;
        let peer = c.w.peer().await;
        let other = c.w.other_team().await;
        let store = c.store(&owner).await;
        let theirs = c.file(&other, &body()).await;
        let peers = c.file(&peer, &body()).await;
        let missing = ManagedId::generate("file", ulid::Ulid::new())
            .unwrap()
            .to_string();
        let mut answers = Vec::new();
        for id in [&theirs.id, &peers.id, &missing] {
            let refused = c.vs.attach(&owner, &store, attach_req(id)).await;
            assert!(
                matches!(refused, Err(AppError::NotFound)),
                "{id}: {refused:?}"
            );
            answers.push(format!("{refused:?}"));
        }
        assert!(
            answers.windows(2).all(|pair| pair[0] == pair[1]),
            "{answers:?}"
        );
        c.assert_untouched();
        assert!(
            locked(&c.files.reads).is_empty(),
            "no byte was read for a stranger"
        );
        let created =
            c.vs.create(
                &owner,
                vec![c.w.group],
                create_req("x", &[theirs.id.as_str()]),
            )
            .await;
        assert!(matches!(created, Err(AppError::NotFound)), "{created:?}");
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_deployment_without_a_credential_is_never_read_from_or_written_to() {
    bounded(async {
        let c = cp_world("vs_cp_credentials", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;

        locked(&c.gate.denied).insert(c.home);
        let no_target = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(
            matches!(no_target, Err(AppError::Upstream(_))),
            "{no_target:?}"
        );
        c.assert_untouched();
        assert!(
            locked(&c.files.reads).is_empty(),
            "nothing is read for a target that cannot be used"
        );
        locked(&c.gate.denied).clear();

        locked(&c.gate.denied).insert(c.away);
        let no_source = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(
            matches!(no_source, Err(AppError::Upstream(_))),
            "{no_source:?}"
        );
        c.assert_untouched();
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_copier_refuses_a_deployment_of_another_organization() {
    bounded(async {
        let c = cp_world("vs_cp_scope", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let row = c.w.row(&ManagedId::parse(&file.id).unwrap()).await;
        let (source, onto) = {
            let snapshot = c.w.rig.svc.snapshot.load();
            (
                litellm_app::router::deployment_row(&snapshot, row.owner.org, c.away)
                    .unwrap()
                    .clone(),
                litellm_app::router::deployment_row(&snapshot, row.owner.org, c.home)
                    .unwrap()
                    .clone(),
            )
        };
        let foreign = litellm_domain::ids::OrgId::new(ulid::Ulid::new());
        let provider = ProviderResourceRef::new(file.source.clone());
        let mut private_elsewhere = onto.clone();
        private_elsewhere.owner_org = Some(foreign);
        let cases = [
            (
                "a private deployment of another org",
                private_elsewhere,
                row.owner.org,
            ),
            ("a target resolved for another org", onto, foreign),
        ];
        for (what, deployment, org) in cases {
            let from = BindingTarget {
                deployment: &source,
                org: row.owner.org,
            };
            let to = BindingTarget {
                deployment: &deployment,
                org,
            };
            let refused = c
                .endpoint
                .copy(FileCopy {
                    row: &row,
                    source: &from,
                    file: &provider,
                    onto: &to,
                })
                .await;
            assert!(
                matches!(&refused, Err(e) if e.error.class == UpstreamErrorClass::BadRequest),
                "{what}: {refused:?}"
            );
        }
        c.assert_untouched();
        assert!(locked(&c.files.reads).is_empty());
        c.w.close().await;
    })
    .await;
}

/// Publishes a price for the queries of the stores' deployment model: a search with no price is
/// refused at admission under every scope (user ruling 71, 2026-12-06).
async fn price_searches(v: &Vs) {
    let mut content = price_content(None, None);
    content["model_price_overrides"] = json!({ "gpt-4o": {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "input_cost_per_query": 0.01,
    }});
    v.w.rig.publish_price_content(content).await;
}

#[tokio::test]
async fn a_provider_margin_prices_the_vector_store_search_bound_and_settlement() {
    use litellm_domain::money::Money;
    bounded(async {
        let v = vs_world("vs_search_margin", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
        let mut content = price_content(
            Some((STUB_RESPONSES, "1", (offset_from_now(3600), None))),
            None,
        );
        content["model_price_overrides"] = json!({ "gpt-4o": {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "input_cost_per_query": 0.01,
        }});
        v.w.rig.publish_price_content(content).await;
        let resources = litellm_app::resources::vector_store_api::VectorStoreResources::with_stores(
            Arc::clone(&v.w.rig.svc),
            VectorStores::new(
                Arc::clone(&v.w.rig.svc.resources),
                Arc::new(VectorStoresEndpoint::new(Arc::clone(&v.upstream))),
                Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&v.upstream))),
                Arc::clone(&v.upstream),
                None,
            ),
        );
        let before = locked(&v.w.rig.settled).len();
        resources
            .search(&owner, &store.id, search_req(json!(["q1", "q2"])))
            .await
            .unwrap();
        let settled = locked(&v.w.rig.settled).clone();
        assert_eq!(settled.len(), before + 1);
        let item = settled.last().expect("the search settled");
        let expected = "0.04".parse::<rust_decimal::Decimal>().unwrap();
        assert_eq!(
            item.cost.total,
            Money::new(expected),
            "two queries at 0.01, doubled by the margin"
        );
        let bound = sqlx::query_scalar!(
            r#"SELECT upper_bound FROM billing_operations
                WHERE role = 'primary' AND team_id = $1 ORDER BY event_at DESC LIMIT 1"#,
            litellm_infra_postgres::ids::to_uuid(owner.team.ulid())
        )
        .fetch_one(&v.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(bound, expected, "the bound carries the margin");
        v.close().await;
    })
    .await;
}

/// User ruling 2026-12-06: a search of a store whose deployment has no price for its queries is
/// refused at admission under every scope (no budget, a soft budget only, a hard budget). Nothing
/// is searched and nothing is reserved, so it is never settled at 0.
#[tokio::test]
async fn an_unpriced_vector_store_search_is_refused_under_no_soft_or_hard_budget() {
    use crate::app::admission::e2e::policy;
    use crate::infra_postgres::billing::{money, monthly};
    use litellm_app::admission::AdmissionFailure;
    use litellm_domain::cost::bound::PRICE_MISSING;
    use litellm_domain::limits::{Budget, BudgetPeriod};
    let soft = Budget {
        hard_limit: None,
        soft_limit: Some(money("10.00")),
        period: BudgetPeriod::Month,
    };
    for (name, team_policy) in [
        ("vs_search_unpriced_none", None),
        ("vs_search_unpriced_soft", Some(policy(Some(soft), None))),
        (
            "vs_search_unpriced_hard",
            Some(policy(Some(monthly("10.00")), None)),
        ),
    ] {
        bounded(async move {
            let setup = Setup {
                team_policy,
                ..Setup::default()
            };
            let v = vs_world_on(name, 1, true, Vec::new(), setup).await;
            let owner = v.w.owner().await;
            let file = v.file(&owner, "a").await;
            let store = v.store(&owner, &[&file]).await;
            let resources =
                litellm_app::resources::vector_store_api::VectorStoreResources::with_stores(
                    Arc::clone(&v.w.rig.svc),
                    VectorStores::new(
                        Arc::clone(&v.w.rig.svc.resources),
                        Arc::new(VectorStoresEndpoint::new(Arc::clone(&v.upstream))),
                        Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&v.upstream))),
                        Arc::clone(&v.upstream),
                        None,
                    ),
                );
            let operations = v.w.rig.stack.operations().await;
            let refused = resources
                .search(&owner, &store.id, search_req(json!("q")))
                .await;
            assert!(
                matches!(
                    &refused,
                    Err(AppError::Admission(AdmissionFailure::Unboundable(refusal)))
                        if refusal.reason == PRICE_MISSING
                ),
                "{name}: {:?}",
                refused.as_ref().err()
            );
            assert!(
                locked(&v.stub.searches).is_empty(),
                "{name}: nothing is searched"
            );
            assert_eq!(
                v.w.rig.stack.operations().await,
                operations,
                "{name}: nothing is reserved"
            );
            v.close().await;
        })
        .await;
    }
}

/// What the management API deletes leaves its audit row here.
#[derive(Default)]
struct RecordedAudit(Mutex<Vec<litellm_ports::audit::AuditEntry>>);

impl litellm_ports::audit::AuditSink for RecordedAudit {
    fn record(
        &self,
        entry: litellm_ports::audit::AuditEntry,
    ) -> BoxFuture<'_, Result<(), litellm_ports::audit::AuditError>> {
        locked(&self.0).push(entry);
        Box::pin(std::future::ready(Ok(())))
    }
}

fn actor_with(
    role: litellm_domain::authz::Role,
    scope: litellm_domain::authz::RoleScope,
) -> litellm_ports::tenancy::Actor {
    use litellm_domain::authz::{Caller, RoleGrant, Subject};
    litellm_ports::tenancy::Actor {
        subject: Subject {
            caller: Caller::Session {
                user: litellm_domain::ids::UserId::new(ulid::Ulid::new()),
            },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: "vector-store-admin-test".to_owned(),
    }
}

fn admin_over(v: &Vs, audit: &Arc<RecordedAudit>) -> VectorStoreAdmin {
    let stores = Arc::new(VectorStoresEndpoint::new(Arc::clone(&v.upstream)));
    let files = Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&v.upstream)));
    let use_cases = VectorStores::new(
        Arc::clone(&v.svc),
        stores,
        files,
        Arc::clone(&v.upstream),
        None,
    );
    VectorStoreAdmin::new(
        Arc::clone(&v.svc),
        Arc::new(use_cases),
        Arc::clone(audit) as Arc<dyn litellm_ports::audit::AuditSink>,
        Arc::clone(&v.w.rig.svc.clock),
        Arc::new(litellm_app::UlidGen),
    )
}

#[tokio::test]
async fn an_org_admin_lists_reads_and_deletes_the_stores_of_its_own_organization() {
    use litellm_domain::authz::{Role, RoleScope};
    bounded(async {
        let v = vs_world("vs_admin_org", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let first = v.store(&owner, &[&file]).await;
        let second = v.store(&owner, &[]).await;
        let third = v.store(&owner, &[]).await;
        let audit = Arc::new(RecordedAudit::default());
        let admin = admin_over(&v, &audit);
        let actor = actor_with(Role::OrgAdmin, RoleScope::Org(owner.org));

        let page = admin.list(&actor, None, 2).await.unwrap();
        assert_eq!(page.items.len(), 2);
        let next = page.next.clone().expect("a third store remains");
        let rest = admin.list(&actor, Some(&next), 2).await.unwrap();
        assert_eq!(rest.items.len(), 1);
        assert!(rest.next.is_none());
        let mut seen: Vec<String> = page
            .items
            .iter()
            .chain(&rest.items)
            .map(|store| store.id.clone())
            .collect();
        seen.sort();
        let mut made = vec![first.id.clone(), second.id.clone(), third.id.clone()];
        made.sort();
        assert_eq!(seen, made);

        let view = admin.get(&actor, &first.id).await.unwrap();
        assert_eq!((view.org, view.team), (owner.org, owner.team));
        assert_no_provider_ids(&format!("{view:?}{page:?}"));

        admin.delete(&actor, &first.id).await.unwrap();
        assert!(matches!(
            v.vs.get(&owner, &first.id).await,
            Err(AppError::NotFound)
        ));
        assert_eq!(
            locked(&v.stub.deleted_stores).len(),
            1,
            "the data plane's deletion ran"
        );
        assert_eq!(locked(&v.stub.deleted_files).len(), 1, "with its cascade");
        assert!(v.vs.get(&owner, &second.id).await.is_ok());
        let rows = locked(&audit.0).clone();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].action, "vector_store.deleted");
        assert_eq!(rows[0].target_kind, "vector_store");
        assert_eq!(rows[0].target_id, first.id);
        assert_eq!(rows[0].org, Some(owner.org));
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_administrator_outside_the_owners_scope_sees_and_deletes_nothing() {
    use litellm_domain::authz::{Role, RoleScope};
    bounded(async {
        let mut v = vs_world("vs_admin_foreign", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let store = v.store(&owner, &[]).await;
        let audit = Arc::new(RecordedAudit::default());
        let admin = admin_over(&v, &audit);
        let foreign_org = actor_with(
            Role::OrgAdmin,
            RoleScope::Org(litellm_domain::ids::OrgId::new(ulid::Ulid::new())),
        );
        let foreign_team = actor_with(Role::TeamAdmin, RoleScope::Team(other.team));
        let project = actor_with(
            Role::ProjectAdmin,
            RoleScope::Project(litellm_domain::ids::ProjectId::new(ulid::Ulid::new())),
        );
        let member = actor_with(Role::Member, RoleScope::Team(owner.team));
        let viewer = actor_with(Role::Viewer, RoleScope::Team(owner.team));
        let billing = actor_with(Role::BillingAdmin, RoleScope::Platform);
        let bare = litellm_ports::tenancy::Actor {
            subject: litellm_domain::authz::Subject {
                caller: litellm_domain::authz::Caller::Session {
                    user: litellm_domain::ids::UserId::new(ulid::Ulid::new()),
                },
                grants: Vec::new(),
            },
            audit_id: "bare".to_owned(),
        };
        for (who, actor) in [
            ("an org admin of another organization", &foreign_org),
            ("a team admin of another team", &foreign_team),
            ("a project admin", &project),
            ("a member", &member),
            ("a viewer", &viewer),
            ("a billing admin", &billing),
            ("a caller with no grant", &bare),
        ] {
            assert!(
                admin.list(actor, None, 10).await.unwrap().items.is_empty(),
                "{who} lists nothing"
            );
            assert_eq!(
                admin.get(actor, &store.id).await,
                Err(litellm_app::admin::failure::AdminFailure::NotFound),
                "{who} reads nothing"
            );
            assert_eq!(
                admin.delete(actor, &store.id).await,
                Err(litellm_app::admin::failure::AdminFailure::Forbidden),
                "{who} deletes nothing"
            );
        }
        assert!(v.vs.get(&owner, &store.id).await.is_ok());
        assert!(locked(&v.stub.deleted_stores).is_empty());
        assert!(locked(&audit.0).is_empty());
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_platform_viewer_reads_every_store_and_a_team_admin_deletes_its_own_teams_store() {
    use litellm_domain::authz::{Role, RoleScope};
    bounded(async {
        let v = vs_world("vs_admin_roles", 2, true).await;
        let owner = v.w.owner().await;
        let store = v.store(&owner, &[]).await;
        let audit = Arc::new(RecordedAudit::default());
        let admin = admin_over(&v, &audit);
        let viewer = actor_with(Role::PlatformViewer, RoleScope::Platform);
        assert_eq!(admin.list(&viewer, None, 10).await.unwrap().items.len(), 1);
        assert!(admin.get(&viewer, &store.id).await.is_ok());
        assert_eq!(
            admin.delete(&viewer, &store.id).await,
            Err(litellm_app::admin::failure::AdminFailure::Forbidden)
        );
        let team_admin = actor_with(Role::TeamAdmin, RoleScope::Team(owner.team));
        admin.delete(&team_admin, &store.id).await.unwrap();
        assert_eq!(
            admin.get(&team_admin, &store.id).await,
            Err(litellm_app::admin::failure::AdminFailure::NotFound)
        );
        assert_eq!(
            admin.delete(&team_admin, &store.id).await,
            Err(litellm_app::admin::failure::AdminFailure::Forbidden),
            "a store that is gone is refused like one that is not the caller's"
        );
        assert_eq!(locked(&audit.0).len(), 1);
        v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_file_id_or_another_kind_of_resource_is_not_a_vector_store_to_the_management_api() {
    use litellm_domain::authz::{Role, RoleScope};
    bounded(async {
        let v = vs_world("vs_admin_kind", 2, true).await;
        let owner = v.w.owner().await;
        let file = v.file(&owner, "a").await;
        let audit = Arc::new(RecordedAudit::default());
        let admin = admin_over(&v, &audit);
        let actor = actor_with(Role::OrgAdmin, RoleScope::Org(owner.org));
        assert_eq!(
            admin.get(&actor, &file).await,
            Err(litellm_app::admin::failure::AdminFailure::NotFound)
        );
        assert_eq!(
            admin.delete(&actor, &file).await,
            Err(litellm_app::admin::failure::AdminFailure::Forbidden)
        );
        assert_eq!(
            admin.delete(&actor, "not-an-id").await,
            Err(litellm_app::admin::failure::AdminFailure::Forbidden)
        );
        assert!(
            v.w.rig
                .resources_repo
                .get(&ManagedId::parse(&file).unwrap())
                .await
                .unwrap()
                .is_some_and(|row| row.state == ResourceState::Active)
        );
        v.close().await;
    })
    .await;
}

mod precall;
mod query_embedding;
mod rag_ingest;
mod rag_retrieval;

#[tokio::test]
async fn a_vector_store_list_limit_of_zero_or_above_one_hundred_is_a_bad_request_not_clamped() {
    bounded(async {
        let v = vs_world("vs_list_limit", 1, true).await;
        let owner = v.w.owner().await;
        let resources = litellm_app::resources::vector_store_api::VectorStoreResources::with_stores(
            Arc::clone(&v.w.rig.svc),
            VectorStores::new(
                Arc::clone(&v.w.rig.svc.resources),
                Arc::new(VectorStoresEndpoint::new(Arc::clone(&v.upstream))),
                Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&v.upstream))),
                Arc::clone(&v.upstream),
                None,
            ),
        );
        let query = |limit| litellm_app::resources::misc::ListQuery {
            after: None,
            limit: Some(limit),
        };
        for limit in [0, 101] {
            let refused = resources.list(&owner, &query(limit)).await;
            assert!(
                matches!(refused, Err(AppError::InvalidRequest { .. })),
                "limit {limit}: {:?}",
                refused.map(drop)
            );
        }
        assert!(
            resources.list(&owner, &query(100)).await.is_ok(),
            "the cap is served"
        );
        v.close().await;
    })
    .await;
}

/// One recorded lost copy (user ruling 80) as stored: its sealed provider id and where it lives.
struct Tombstone {
    resource: String,
    kind: String,
    deployment: DeploymentId,
    owner_org: Option<sqlx::types::Uuid>,
    provider: String,
    state: String,
    sealed: Vec<u8>,
}

impl Cp {
    async fn tombstones(&self) -> Vec<Tombstone> {
        sqlx::query!(
            "SELECT resource_id, kind, deployment_id, owner_org, provider, state, provider_object_enc
               FROM lost_provider_copies ORDER BY created_at"
        )
        .fetch_all(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| Tombstone {
            resource: r.resource_id,
            kind: r.kind,
            deployment: DeploymentId::new(litellm_infra_postgres::ids::from_uuid(r.deployment_id)),
            owner_org: r.owner_org,
            provider: r.provider,
            state: r.state,
            sealed: r.provider_object_enc,
        })
        .collect()
    }

    /// The provider id a tombstone seals, opened with the team data key under the lost copy AAD.
    async fn opened(&self, owner: &litellm_app::auth::Principal, t: &Tombstone) -> String {
        let aad = format!("{}:{}:lost-copy", t.resource, t.deployment);
        let plain = self
            .w
            .rig
            .bindings_sealer
            .open(owner.team, aad.as_bytes(), &t.sealed)
            .await
            .unwrap();
        String::from_utf8(plain.to_vec()).unwrap()
    }

    /// The copies uploaded besides the source.
    fn copies(&self, file: &CpFile) -> Vec<String> {
        locked(&self.files.contents)
            .keys()
            .filter(|id| **id != file.source)
            .cloned()
            .collect()
    }

    fn assert_lost_copy(&self, t: &Tombstone, file: &CpFile) {
        assert_eq!(t.resource, file.id);
        assert_eq!(t.kind, "file");
        assert_eq!(t.deployment, self.home);
        assert_eq!(
            t.owner_org, None,
            "a global deployment's copy uses platform credentials"
        );
        assert_eq!(t.provider, STUB_RESPONSES);
        assert_eq!(t.state, "pending");
    }
}

#[tokio::test]
async fn a_failed_discard_of_a_copy_that_lost_the_race_records_one_sealed_tombstone() {
    bounded(async {
        let c = cp_world("vs_cp_lost_tombstone", true).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;
        locked(&c.files.refuse_delete).insert(c.home);

        c.vs.attach(&owner, &store, attach_req(&file.id))
            .await
            .unwrap();
        let ours = c.copies(&file);
        assert_eq!(c.deleted(), ours, "the discard was tried");
        let tombstones = c.tombstones().await;
        assert_eq!(tombstones.len(), 1, "exactly one tombstone");
        c.assert_lost_copy(&tombstones[0], &file);
        assert_eq!(vec![c.opened(&owner, &tombstones[0]).await], ours);
        assert!(
            !String::from_utf8_lossy(&tombstones[0].sealed).contains(&ours[0]),
            "the provider id is stored sealed"
        );
        assert_eq!(
            c.home_copy(&owner, &file.id).await.as_deref(),
            Some("winner")
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_copy_that_failed_its_byte_check_and_could_not_be_deleted_records_one_tombstone() {
    bounded(async {
        let c = cp_world("vs_cp_size_tombstone", false).await;
        let owner = c.w.owner().await;
        let content = body();
        let file = c.file(&owner, &content).await;
        let store = c.store(&owner).await;
        locked(&c.files.contents)
            .insert(file.source.clone(), content[..content.len() - 9].to_vec());
        locked(&c.files.refuse_delete).insert(c.home);

        let short = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(matches!(short, Err(AppError::Upstream(_))), "{short:?}");
        let left = c.copies(&file);
        assert_eq!(left.len(), 1, "the short copy was uploaded");
        assert_eq!(c.deleted(), left, "its deletion was tried once");
        let tombstones = c.tombstones().await;
        assert_eq!(tombstones.len(), 1, "exactly one tombstone");
        c.assert_lost_copy(&tombstones[0], &file);
        assert_eq!(vec![c.opened(&owner, &tombstones[0]).await], left);
        assert_eq!(c.home_copy(&owner, &file.id).await, None);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_tombstone_that_cannot_be_written_logs_the_orphaned_copy() {
    bounded(async {
        let c = cp_world("vs_cp_tombstone_fails", false).await;
        let owner = c.w.owner().await;
        let file = c.file(&owner, &body()).await;
        let store = c.store(&owner).await;
        locked(&c.files.refuse_delete).insert(c.home);
        c.sealer.refuse.store(true, Ordering::SeqCst);

        let (logs, _guard) = capture_logs();
        let refused = c.vs.attach(&owner, &store, attach_req(&file.id)).await;
        assert!(matches!(refused, Err(AppError::Internal(_))), "{refused:?}");
        assert_eq!(c.deleted().len(), 1, "the discard was tried");
        assert!(
            c.tombstones().await.is_empty(),
            "no tombstone could be sealed"
        );
        assert!(
            logs.text().contains("vector_store_file_copy_orphaned"),
            "the orphaned copy is logged"
        );
        c.w.close().await;
    })
    .await;
}
