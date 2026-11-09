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
use litellm_app::resources::storage_meter::{
    StorageMeter, StoragePrices, StoragePricing, StorageSizes,
};
use litellm_app::resources::vector_stores::{
    FileCopier, VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores, VectorStoresEndpoint,
};
use litellm_app::resources::{BindingTarget, Deleters, ResourcesConfig};
use litellm_domain::ids::DeploymentId;
use litellm_domain::managed::ManagedId;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_domain::usage::Usage;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, Capabilities, Created, DeleteOutcome, DeploymentView, FamilyPorts, ParamMatrix,
    ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderPorts, ProviderRegistry,
    ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorStoresProvider,
};
use litellm_ports::resources::ResourceRepo;
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, SearchResponse, SearchResult, UpdateRequest,
    VectorStore, VectorStoreFile,
};
use litellm_protocol::{Extra, Nullable};
use litellm_test_suite::stubs::StubBound;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::{World, provider_id, world};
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
    fail_attach: AtomicBool,
    file_status: Mutex<Option<String>>,
    answer: Mutex<Option<SearchResponse>>,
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
    fn copy<'a>(
        &'a self,
        source: &'a BindingTarget<'a>,
        file: &'a ProviderResourceRef,
        onto: &'a BindingTarget<'a>,
    ) -> BoxFuture<'a, Result<ProviderResourceRef, UpstreamError>> {
        Box::pin(async move {
            locked(&self.copies).push((
                source.deployment.id,
                file.expose().to_owned(),
                onto.deployment.id,
            ));
            if self.fail.load(Ordering::SeqCst) {
                return Err(UpstreamError {
                    class: UpstreamErrorClass::Connection,
                    status: None,
                    provider_code: None,
                    retry_after: None,
                    sent: false,
                });
            }
            Ok(ProviderResourceRef::new(format!(
                "copy-{}",
                onto.deployment.id.ulid()
            )))
        })
    }
}

struct Vs {
    w: World,
    upstream: Arc<VectorStoreUpstream>,
    vs: VectorStores,
    stub: Arc<StubStores>,
    copier: Arc<StubCopier>,
}

async fn vs_world(case: &str, deployments: usize, with_copier: bool) -> Vs {
    let w = world(case, deployments).await;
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
#[serial_test::serial(pg_heavy)]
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
            let results: [(&str, Result<(), AppError>); 8] = [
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

        let store_as_file: [(&str, Result<(), AppError>); 3] = [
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

fn update_req(name: &str) -> UpdateRequest {
    UpdateRequest {
        name: Some(name.to_owned()),
        expires_after: None,
        metadata: None,
        extra: Extra::new(),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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

#[tokio::test]
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
async fn a_search_is_a_billable_operation_of_the_owner_and_a_foreign_search_creates_none() {
    bounded(async {
        let mut v = vs_world("vs_search_billed", 2, true).await;
        let owner = v.w.owner().await;
        let other = v.w.other_team().await;
        let file = v.file(&owner, "a").await;
        let store = v.store(&owner, &[&file]).await;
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
