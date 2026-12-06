//! Vector stores and their files as managed resources (design §8.18.3 C table, §8.18.7).
//!
//! A vector store lives on one deployment and is never replicated. A vector store file is a child
//! resource that keeps the file it attaches by its gateway id; the file it references must be a
//! managed file of the caller, and it must have a copy on the store's deployment before the
//! provider is asked to attach it. Every id a client sends is translated to the provider id of
//! that deployment through [`IdRewriter`], and every provider id of an answer is translated back.
//! A query and its filters travel in the request body.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, VectorStoreId};
use litellm_domain::managed::ManagedId;
use litellm_domain::managed::ownership::{client_visible, visible};
use litellm_domain::responses::{Access, Viewer};
use litellm_domain::router::policy::Endpoint;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::managed_resource::{
    BindingState, MinBindings, ResourceEvent, ResourceState,
};
use litellm_domain::usage::Usage;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, ProviderId, ProviderRegistry,
    ProviderResourceRef, ResolvedCredentials, UpstreamError, VectorQuery, VectorStoresProvider,
};
use litellm_ports::resources::{MetadataPatch, ResourceRow};
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, SearchResponse, UpdateFileRequest,
    UpdateRequest, VectorStore, VectorStoreFile, VectorStoreFileContent, VectorStoreFilePage,
    VectorStorePage,
};
use litellm_protocol::{Extra, Nullable, Page, files};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::storage_meter::StorageSizes;
use super::{
    Activation, BindingTarget, CreateSpec, IdRewriter, ManagedResourceService, ResolvedRef,
    ResourceEndpoint, ResourceRefSet, store_error,
};
use crate::auth::Principal;
use crate::config::Snapshot;
use crate::error::AppError;
use crate::inference::CredentialResolver;
use crate::responses::expand::viewer_of;
use crate::router::deployment_row;

const FILE_RESOURCE_KIND: &str = "file";
const CHILD_PAGE: u32 = 500;
const STORE_ID_FIELDS: [&str; 3] = ["file_id", "file_ids", "vector_store_id"];
const SEARCH_ID_FIELDS: [&str; 1] = ["file_id"];

fn unavailable() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn refused() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::BadRequest,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn endpoint_url(row: &DeploymentRow) -> Option<url::Url> {
    match &row.endpoint {
        Endpoint::Url { base_url } => Some(base_url.clone()),
        Endpoint::K8sService(service) => service.service_url().ok(),
    }
}

/// The calls to the vector store port of a deployment's adapter, with the credentials of the
/// deployment resolved for the resource's organization.
pub struct VectorStoreUpstream {
    providers: Arc<ProviderRegistry>,
    credentials: Arc<dyn CredentialResolver>,
    timeouts: Timeouts,
}

struct Session {
    port: Arc<dyn VectorStoresProvider>,
    row: DeploymentRow,
    base: url::Url,
    credentials: ResolvedCredentials,
    span: tracing::Span,
    timeouts: Timeouts,
}

impl Session {
    fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: None,
        }
    }

    fn call<'a, R>(&'a self, view: &'a DeploymentView<'a>, request: R) -> Call<'a, R> {
        let now = Instant::now();
        Call {
            request,
            deployment: view,
            credentials: &self.credentials,
            timeouts: self.timeouts,
            request_budget: now
                .checked_add(self.timeouts.total_non_stream)
                .unwrap_or(now),
            cancel: CancellationToken::new(),
            span: &self.span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        }
    }
}

impl VectorStoreUpstream {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        credentials: Arc<dyn CredentialResolver>,
        timeouts: Timeouts,
    ) -> VectorStoreUpstream {
        VectorStoreUpstream {
            providers,
            credentials,
            timeouts,
        }
    }

    async fn session(&self, target: &BindingTarget<'_>) -> Result<Session, UpstreamError> {
        let row = target.deployment;
        let port = self
            .providers
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.vector_stores.clone())
            .ok_or_else(unavailable)?;
        let base = endpoint_url(row).ok_or_else(unavailable)?;
        let credentials = self.credentials.resolve(row, None).await.map_err(|error| {
            tracing::error!(event = "vector_store_credentials_unavailable",
                    deployment = %row.id, %error);
            unavailable()
        })?;
        Ok(Session {
            port,
            row: row.clone(),
            base,
            credentials,
            span: tracing::info_span!("vector_stores.call", deployment = %row.id),
            timeouts: self.timeouts,
        })
    }

    async fn create_store(
        &self,
        target: &BindingTarget<'_>,
        request: CreateRequest,
    ) -> Result<Created<VectorStore>, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session.port.create_on(session.call(&view, request)).await
    }

    async fn get_store(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
    ) -> Result<VectorStore, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .get_on(&view, &session.credentials, store)
            .await
    }

    async fn update_store(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        request: &UpdateRequest,
    ) -> Result<VectorStore, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .update_on(&view, &session.credentials, store, request)
            .await
    }

    async fn delete_store(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .delete_on(&view, &session.credentials, store)
            .await
    }

    async fn create_file(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        request: CreateFileRequest,
    ) -> Result<Created<VectorStoreFile>, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .create_file_on(store, session.call(&view, request))
            .await
    }

    async fn get_file(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        file: &ProviderResourceRef,
    ) -> Result<VectorStoreFile, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .get_file_on(&view, &session.credentials, store, file)
            .await
    }

    async fn delete_file(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        file: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .delete_file_on(&view, &session.credentials, store, file)
            .await
    }

    async fn update_file(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        file: &ProviderResourceRef,
        request: &UpdateFileRequest,
    ) -> Result<VectorStoreFile, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .update_file_on(&view, &session.credentials, store, file, request)
            .await
    }

    async fn file_content(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        file: &ProviderResourceRef,
    ) -> Result<VectorStoreFileContent, UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .file_content_on(&view, &session.credentials, store, file)
            .await
    }

    async fn search(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        request: SearchRequest,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .search_on(store, session.call(&view, request))
            .await
    }

    async fn search_by_vector(
        &self,
        target: &BindingTarget<'_>,
        store: &ProviderResourceRef,
        query: VectorQuery,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let session = self.session(target).await?;
        let view = session.view();
        session
            .port
            .search_vector_on(store, session.call(&view, query))
            .await
    }

    /// Whether the adapter of `deployment` searches by a query vector the gateway computes.
    fn searches_by_vector(&self, deployment: &DeploymentRow) -> bool {
        self.providers
            .get(&ProviderId(deployment.provider.clone()))
            .and_then(|ports| ports.families.vector_stores.clone())
            .is_some_and(|port| port.searches_by_vector())
    }
}

/// The vector store kind: one provider copy on one deployment.
pub struct VectorStoresEndpoint {
    upstream: Arc<VectorStoreUpstream>,
}

impl VectorStoresEndpoint {
    pub fn new(upstream: Arc<VectorStoreUpstream>) -> VectorStoresEndpoint {
        VectorStoresEndpoint { upstream }
    }
}

impl ResourceEndpoint for VectorStoresEndpoint {
    type Create = CreateRequest;
    type Update = UpdateRequest;
    type View = VectorStore;
    const KIND: &'static str = "vector_store";
    const PREFIX: &'static str = "vs";

    fn select_targets(&self, targets: Vec<DeploymentRow>, _: &CreateRequest) -> Vec<DeploymentRow> {
        targets
            .into_iter()
            .min_by_key(|deployment| deployment.id)
            .into_iter()
            .collect()
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a CreateRequest,
    ) -> BoxFuture<'a, Result<Created<VectorStore>, UpstreamError>> {
        Box::pin(async move {
            if req.file_ids.is_some() {
                tracing::error!(event = "vector_store_create_carries_client_file_ids");
                return Err(refused());
            }
            self.upstream.create_store(target, req.clone()).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<VectorStore, UpstreamError>> {
        Box::pin(self.upstream.get_store(target, provider))
    }

    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a UpdateRequest,
    ) -> BoxFuture<'a, Result<VectorStore, UpstreamError>> {
        Box::pin(self.upstream.update_store(target, provider, req))
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(self.upstream.delete_store(target, provider))
    }
}

/// What attaching a file asks of the provider: the request as the client wrote it (gateway file
/// id) and the two resources it names, both authorized for the caller.
#[derive(Debug, Clone)]
pub struct Attach {
    pub request: CreateFileRequest,
    pub store: ResolvedRef,
    pub file: ResolvedRef,
}

#[derive(Serialize, Deserialize)]
struct FileBinding {
    store: String,
    file: String,
}

fn encode_binding(
    store: &ProviderResourceRef,
    file: &ProviderResourceRef,
) -> Option<ProviderResourceRef> {
    serde_json::to_string(&FileBinding {
        store: store.expose().to_owned(),
        file: file.expose().to_owned(),
    })
    .ok()
    .map(ProviderResourceRef::new)
}

fn decode_binding(
    reference: &ProviderResourceRef,
) -> Result<(ProviderResourceRef, ProviderResourceRef), UpstreamError> {
    let parsed: FileBinding = serde_json::from_str(reference.expose()).map_err(|_| {
        tracing::error!(event = "vector_store_file_binding_unreadable");
        unavailable()
    })?;
    Ok((
        ProviderResourceRef::new(parsed.store),
        ProviderResourceRef::new(parsed.file),
    ))
}

/// The vector store file kind. The provider reference of a binding holds both provider ids, the
/// store's and the file's, so that a deletion needs nothing but the binding.
pub struct VectorStoreFilesEndpoint {
    upstream: Arc<VectorStoreUpstream>,
}

impl VectorStoreFilesEndpoint {
    pub fn new(upstream: Arc<VectorStoreUpstream>) -> VectorStoreFilesEndpoint {
        VectorStoreFilesEndpoint { upstream }
    }
}

impl ResourceEndpoint for VectorStoreFilesEndpoint {
    type Create = Attach;
    type Update = UpdateFileRequest;
    type View = VectorStoreFile;
    const KIND: &'static str = "vector_store_file";
    const PREFIX: &'static str = "vsf";

    fn select_targets(&self, targets: Vec<DeploymentRow>, req: &Attach) -> Vec<DeploymentRow> {
        let both = ResourceRefSet::new(vec![req.store.clone(), req.file.clone()]);
        targets
            .into_iter()
            .filter(|deployment| both.allows(deployment.id))
            .collect()
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a Attach,
    ) -> BoxFuture<'a, Result<Created<VectorStoreFile>, UpstreamError>> {
        Box::pin(async move {
            let rewriter = ResourceRefSet::new(vec![req.store.clone(), req.file.clone()])
                .rewriter_for(target.deployment.id);
            let (Ok(store), Ok(file)) = (
                rewriter.to_provider(req.store.id.as_str()),
                rewriter.to_provider(&req.request.file_id),
            ) else {
                tracing::error!(event = "vector_store_file_id_not_of_the_request",
                    deployment = %target.deployment.id);
                return Err(refused());
            };
            let request = CreateFileRequest {
                file_id: file.expose().to_owned(),
                ..req.request.clone()
            };
            let created = self.upstream.create_file(target, store, request).await?;
            let reference = encode_binding(store, file).ok_or_else(unavailable)?;
            Ok(Created {
                reference,
                view: created.view,
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<VectorStoreFile, UpstreamError>> {
        Box::pin(async move {
            let (store, file) = decode_binding(provider)?;
            self.upstream.get_file(target, &store, &file).await
        })
    }

    /// The attributes of the attachment, replaced on the provider with both provider ids of the
    /// binding.
    fn update_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
        req: &'a UpdateFileRequest,
    ) -> BoxFuture<'a, Result<VectorStoreFile, UpstreamError>> {
        Box::pin(async move {
            let (store, file) = decode_binding(provider)?;
            self.upstream.update_file(target, &store, &file, req).await
        })
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let (store, file) = decode_binding(provider)?;
            self.upstream.delete_file(target, &store, &file).await
        })
    }
}

/// One copy of a managed file: the file's row, the provider id of the copy it is read from and the
/// two deployments, both resolved for the organization that owns the file.
pub struct FileCopy<'a> {
    pub row: &'a ResourceRow,
    pub source: &'a BindingTarget<'a>,
    pub file: &'a ProviderResourceRef,
    pub onto: &'a BindingTarget<'a>,
}

/// Why a copy failed. `left` is a copy the provider did make that must not be kept (its content
/// did not check out); the caller deletes it like any other unbound copy, so a failed deletion is
/// recorded as a lost copy (user ruling 80).
#[derive(Debug, Clone)]
pub struct CopyFailed {
    pub error: UpstreamError,
    pub left: Option<ProviderResourceRef>,
}

impl From<UpstreamError> for CopyFailed {
    fn from(error: UpstreamError) -> CopyFailed {
        CopyFailed { error, left: None }
    }
}

/// Puts a copy of a managed file on another deployment: reads it from the source binding and
/// uploads it to the target, streaming. The result is the provider id of the copy; a copy the
/// provider made that failed its checks comes back in [`CopyFailed::left`].
pub trait FileCopier: Send + Sync {
    fn copy<'a>(
        &'a self,
        job: FileCopy<'a>,
    ) -> BoxFuture<'a, Result<ProviderResourceRef, CopyFailed>>;

    /// Deletes a copy no binding names.
    fn discard<'a>(
        &'a self,
        onto: &'a BindingTarget<'a>,
        copy: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>>;
}

/// What a search hands the provider: the client's request, or the request with the query vector
/// the gateway computed.
enum StoreQuery {
    Request(SearchRequest),
    Vector(VectorQuery),
}

/// What a search answered and the usage the provider reported for it.
#[derive(Debug)]
pub struct SearchOutcome {
    pub response: SearchResponse,
    pub usage: Usage,
}

/// The gateway-side fields of a vector store, kept in the resource row.
#[derive(Serialize, Deserialize)]
struct Stored {
    name: Option<String>,
    metadata: Value,
}

fn stored_json(name: Option<&str>, metadata: Option<&Value>) -> Value {
    json!({
        "name": name,
        "metadata": metadata.cloned().unwrap_or_else(|| json!({})),
    })
}

fn stored_of(row: &ResourceRow) -> Stored {
    serde_json::from_value(row.metadata.clone()).unwrap_or(Stored {
        name: None,
        metadata: json!({}),
    })
}

/// The name a client gave the store, as the gateway row keeps it.
pub(super) fn store_name(row: &ResourceRow) -> Option<String> {
    stored_of(row).name
}

fn internal(_: serde_json::Error) -> AppError {
    AppError::Internal("a vector store answer could not be encoded")
}

fn status_of(state: ResourceState) -> &'static str {
    match state {
        ResourceState::Active => "completed",
        _ => "in_progress",
    }
}

/// The vector store use cases over the managed-resource service.
pub struct VectorStores {
    resources: Arc<ManagedResourceService>,
    stores: Arc<VectorStoresEndpoint>,
    files: Arc<VectorStoreFilesEndpoint>,
    upstream: Arc<VectorStoreUpstream>,
    copier: Option<Arc<dyn FileCopier>>,
}

impl VectorStores {
    /// The endpoints are the ones registered as deleters of `resources`, so that the compensation
    /// removes what a cascade left behind.
    pub fn new(
        resources: Arc<ManagedResourceService>,
        stores: Arc<VectorStoresEndpoint>,
        files: Arc<VectorStoreFilesEndpoint>,
        upstream: Arc<VectorStoreUpstream>,
        copier: Option<Arc<dyn FileCopier>>,
    ) -> VectorStores {
        VectorStores {
            resources,
            stores,
            files,
            upstream,
            copier,
        }
    }

    /// Creates a vector store on one deployment of `groups`, then attaches the files the request
    /// names. Every file is checked before anything is created, and a failed attachment removes
    /// the store again.
    pub async fn create(
        &self,
        principal: &Principal,
        groups: Vec<ModelGroupId>,
        mut request: CreateRequest,
    ) -> Result<VectorStore, AppError> {
        let file_ids = request.file_ids.take().unwrap_or_default();
        let chunking = request.chunking_strategy.clone();
        for file_id in &file_ids {
            self.file_ref(principal, file_id).await?;
        }
        let spec = CreateSpec {
            groups,
            min: MinBindings::Any,
            purpose: None,
            metadata: stored_json(request.name.as_deref(), request.metadata.as_ref()),
            bytes: None,
            expires_at: None,
            parent: None,
            activation: Activation::Now,
        };
        let made = self
            .resources
            .create(&*self.stores, principal, spec, &request)
            .await?;
        let store_id = made.record.id.to_string();
        for file_id in file_ids {
            let attach = CreateFileRequest {
                file_id,
                attributes: None,
                chunking_strategy: chunking.clone(),
                extra: Extra::new(),
            };
            if let Err(error) = self.attach(principal, &store_id, attach).await {
                if let Err(cleanup) = self.delete(principal, &store_id).await {
                    tracing::error!(event = "vector_store_cleanup_failed", store = %store_id,
                        error = %cleanup);
                }
                return Err(error);
            }
        }
        let refs = self
            .resources
            .resolve_refs(std::slice::from_ref(&store_id), principal)
            .await?;
        let deployment = active_deployment(refs.refs().first())?;
        render_store(&made.record, made.view, &refs.rewriter_for(deployment))
    }

    pub async fn get(&self, principal: &Principal, raw: &str) -> Result<VectorStore, AppError> {
        let row = self.store_row(principal, raw).await?;
        if row.state == ResourceState::Creating {
            return Ok(gateway_store(&row));
        }
        let (refs, deployment, provider) = self.store_ref(principal, &row).await?;
        let snapshot = self.resources.snapshot.load();
        let target = target_of(&snapshot, row.owner.org, deployment)?;
        let view = self.upstream.get_store(&target, &provider).await?;
        render_store(&row, view, &refs.rewriter_for(deployment))
    }

    /// The stores the caller may see, rendered from the gateway rows; a store's `GET` asks the
    /// provider for its current state.
    pub async fn list(
        &self,
        principal: &Principal,
        after: Option<&str>,
        limit: u32,
    ) -> Result<VectorStorePage, AppError> {
        let mut rows = self
            .resources
            .list(
                principal,
                VectorStoresEndpoint::KIND,
                after,
                limit.saturating_add(1),
            )
            .await?;
        let more = rows.len() > usize::try_from(limit).unwrap_or(usize::MAX);
        rows.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        let ids = rows.iter().map(|row| row.id.to_string()).collect();
        Ok(page(rows.iter().map(gateway_store).collect(), ids, more))
    }

    pub async fn update(
        &self,
        principal: &Principal,
        raw: &str,
        request: UpdateRequest,
    ) -> Result<VectorStore, AppError> {
        let row = self.store_row(principal, raw).await?;
        let current = stored_of(&row);
        let name = request.name.clone().or(current.name);
        let metadata = request.metadata.clone().unwrap_or(current.metadata);
        let patch = MetadataPatch {
            metadata: Some(stored_json(name.as_deref(), Some(&metadata))),
            expires_at: None,
        };
        self.resources
            .update(
                &*self.stores,
                row.id.as_str(),
                principal,
                patch,
                Some(&request),
            )
            .await?;
        self.get(principal, raw).await
    }

    /// Deletes the files attached to the store and then the store. A store is hidden at once; the
    /// files of other stores and of other tenants are not touched.
    pub async fn delete(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<files::DeleteResponse, AppError> {
        self.delete_as(&viewer_of(principal), raw).await
    }

    /// [`delete`](Self::delete) for a caller already reduced to a viewer: the management API acts
    /// as the store's owner after it has authorized the administrator against that owner.
    pub async fn delete_as(
        &self,
        viewer: &Viewer,
        raw: &str,
    ) -> Result<files::DeleteResponse, AppError> {
        let row = self.resources.get_as(raw, viewer).await?;
        if row.kind != VectorStoresEndpoint::KIND {
            return Err(AppError::NotFound);
        }
        self.resources
            .authorize_delete_as(row.id.as_str(), viewer)
            .await?;
        self.cascade(&row.id).await?;
        self.resources.delete_as(row.id.as_str(), viewer).await?;
        Ok(files::DeleteResponse {
            id: row.id.to_string(),
            deleted: true,
            object: Some("vector_store.deleted".to_owned()),
            extra: Extra::new(),
        })
    }

    /// Attaches the managed file `request.file_id` to the store. The provider is asked with the
    /// provider id of that file on the store's deployment, copied there first when it has none.
    pub async fn attach(
        &self,
        principal: &Principal,
        raw_store: &str,
        request: CreateFileRequest,
    ) -> Result<VectorStoreFile, AppError> {
        let store_row = self.store_row(principal, raw_store).await?;
        let (store_refs, deployment, _) = self.store_ref(principal, &store_row).await?;
        let store = store_refs
            .refs()
            .first()
            .cloned()
            .ok_or(AppError::NotFound)?;
        let file = self.file_ref(principal, &request.file_id).await?;
        let file = self.ensure_on(principal, file, deployment).await?;
        if self
            .resources
            .repo
            .child_by_file(&store_row.id, file.id.as_str())
            .await
            .map_err(store_error)?
            .is_some()
        {
            return Err(AppError::InvalidRequest {
                reason: "the file is already attached to the vector store".to_owned(),
            });
        }
        let spec = CreateSpec {
            groups: store_row.placement.clone(),
            min: MinBindings::Any,
            purpose: None,
            metadata: json!({ "file_id": file.id.as_str() }),
            bytes: None,
            expires_at: None,
            parent: Some(store_row.id.to_string()),
            activation: Activation::Now,
        };
        let request = CreateFileRequest {
            file_id: file.id.to_string(),
            ..request
        };
        let attach = Attach {
            request,
            store: store.clone(),
            file: file.clone(),
        };
        let made = self
            .resources
            .create(&*self.files, principal, spec, &attach)
            .await?;
        let both = ResourceRefSet::new(vec![store, file.clone()]);
        render_file(
            made.view,
            &store_row.id,
            &file.id,
            &both.rewriter_for(deployment),
        )
    }

    pub async fn list_files(
        &self,
        principal: &Principal,
        raw_store: &str,
        after: Option<&str>,
        limit: u32,
    ) -> Result<VectorStoreFilePage, AppError> {
        let store = self.store_row(principal, raw_store).await?;
        let viewer = viewer_of(principal);
        let now = self.resources.clock.now();
        let wanted = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut cursor = match after {
            Some(file) => self
                .resources
                .repo
                .child_by_file(&store.id, file)
                .await
                .map_err(store_error)?
                .map(|child| child.id),
            None => None,
        };
        let mut found: Vec<ResourceRow> = Vec::new();
        loop {
            let children = self
                .resources
                .repo
                .children(&store.id, cursor.as_ref(), CHILD_PAGE)
                .await
                .map_err(store_error)?;
            let exhausted = children.len() < usize::try_from(CHILD_PAGE).unwrap_or(usize::MAX);
            cursor = children.last().map(|child| child.id.clone());
            for child in children {
                let expired = child.expires_at.is_some_and(|at| at <= now);
                if client_visible(child.state)
                    && visible(&viewer, &child.owner, child.state, expired) == Access::Granted
                {
                    found.push(child);
                }
            }
            if exhausted || found.len() > wanted {
                break;
            }
        }
        let more = found.len() > wanted;
        found.truncate(wanted);
        let views = found
            .iter()
            .map(|child| gateway_file(child, &store.id))
            .collect::<Result<Vec<_>, _>>()?;
        let ids = views.iter().map(|view| view.id.clone()).collect();
        Ok(page(views, ids, more))
    }

    pub async fn get_file(
        &self,
        principal: &Principal,
        raw_store: &str,
        raw_file: &str,
    ) -> Result<VectorStoreFile, AppError> {
        let store = self.store_row(principal, raw_store).await?;
        let child = self.child(principal, &store, raw_file).await?;
        if child.state == ResourceState::Creating {
            return gateway_file(&child, &store.id);
        }
        let (deployment, composite) = self.child_binding(&child).await?;
        let (store_ref, file_ref) = decode_binding(&composite)?;
        let snapshot = self.resources.snapshot.load();
        let target = target_of(&snapshot, child.owner.org, deployment)?;
        let view = self
            .upstream
            .get_file(&target, &store_ref, &file_ref)
            .await?;
        let file = ManagedId::parse(raw_file).map_err(|_| AppError::NotFound)?;
        let rewriter = IdRewriter::new([(store.id.clone(), store_ref), (file.clone(), file_ref)]);
        render_file(view, &store.id, &file, &rewriter)
    }

    /// Replaces the attributes of the attachment `raw_file` of the store on the provider
    /// ([用户裁定 2026-12-06：ruling 91]); the answer is the attachment as `get_file` reads it.
    pub async fn update_file(
        &self,
        principal: &Principal,
        raw_store: &str,
        raw_file: &str,
        request: UpdateFileRequest,
    ) -> Result<VectorStoreFile, AppError> {
        let store = self.store_row(principal, raw_store).await?;
        let child = self.child(principal, &store, raw_file).await?;
        // An attachment still being created has no binding the attributes could be written to.
        if child.state == ResourceState::Creating {
            return Err(AppError::ResourceNotReady);
        }
        let unchanged = MetadataPatch {
            metadata: None,
            expires_at: None,
        };
        self.resources
            .update(
                &*self.files,
                child.id.as_str(),
                principal,
                unchanged,
                Some(&request),
            )
            .await?;
        self.get_file(principal, raw_store, raw_file).await
    }

    /// The parsed text of the attachment `raw_file` as the provider pages it, with the provider's
    /// ids turned into the gateway's ([用户裁定 2026-12-06：ruling 91]).
    pub async fn file_content(
        &self,
        principal: &Principal,
        raw_store: &str,
        raw_file: &str,
    ) -> Result<VectorStoreFileContent, AppError> {
        let store = self.store_row(principal, raw_store).await?;
        let child = self.child(principal, &store, raw_file).await?;
        let (deployment, composite) = self.child_binding(&child).await?;
        let (store_ref, file_ref) = decode_binding(&composite)?;
        let content = {
            let snapshot = self.resources.snapshot.load();
            let target = target_of(&snapshot, child.owner.org, deployment)?;
            self.upstream
                .file_content(&target, &store_ref, &file_ref)
                .await?
        };
        let file = ManagedId::parse(raw_file).map_err(|_| AppError::NotFound)?;
        let rewriter = IdRewriter::new([(store.id.clone(), store_ref), (file.clone(), file_ref)]);
        let mut value = serde_json::to_value(content).map_err(internal)?;
        rewriter.rewrite_response(&mut value, &STORE_ID_FIELDS);
        serde_json::from_value(value).map_err(internal)
    }

    pub async fn delete_file(
        &self,
        principal: &Principal,
        raw_store: &str,
        raw_file: &str,
    ) -> Result<files::DeleteResponse, AppError> {
        let store = self.store_row(principal, raw_store).await?;
        let child = self.child(principal, &store, raw_file).await?;
        self.resources.delete(child.id.as_str(), principal).await?;
        Ok(files::DeleteResponse {
            id: raw_file.to_owned(),
            deleted: true,
            object: Some("vector_store.file.deleted".to_owned()),
            extra: Extra::new(),
        })
    }

    /// The store a search of `raw` is billed on and the deployment that serves it.
    pub async fn search_target(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<(VectorStoreId, DeploymentRow), AppError> {
        let row = self.store_row(principal, raw).await?;
        let (_, deployment, _) = self.store_ref(principal, &row).await?;
        let snapshot = self.resources.snapshot.load();
        let served = deployment_row(&snapshot, row.owner.org, deployment)
            .ok_or(AppError::Internal("a bound deployment is not configured"))?;
        Ok((VectorStoreId::new(row.internal_id), served.clone()))
    }

    /// Whether the store served by `deployment` is searched by a query vector the gateway
    /// computes with the deployment's embedding model.
    pub fn searches_by_vector(&self, deployment: &DeploymentRow) -> bool {
        self.upstream.searches_by_vector(deployment)
    }

    /// Searches the store. The query and filters go to the provider in the request body, and the
    /// provider file ids of the hits become gateway ids; one that is not a file of this store is
    /// withheld.
    pub async fn search(
        &self,
        principal: &Principal,
        raw: &str,
        request: SearchRequest,
    ) -> Result<SearchOutcome, AppError> {
        self.search_with(principal, raw, StoreQuery::Request(request))
            .await
    }

    /// Searches the store by the query vector the gateway computed, under the same rules as
    /// [`VectorStores::search`].
    pub async fn search_by_vector(
        &self,
        principal: &Principal,
        raw: &str,
        query: VectorQuery,
    ) -> Result<SearchOutcome, AppError> {
        self.search_with(principal, raw, StoreQuery::Vector(query))
            .await
    }

    async fn search_with(
        &self,
        principal: &Principal,
        raw: &str,
        query: StoreQuery,
    ) -> Result<SearchOutcome, AppError> {
        let row = self.store_row(principal, raw).await?;
        let (_, deployment, provider) = self.store_ref(principal, &row).await?;
        let snapshot = self.resources.snapshot.load();
        let target = target_of(&snapshot, row.owner.org, deployment)?;
        let (response, usage) = match query {
            StoreQuery::Request(request) => {
                self.upstream.search(&target, &provider, request).await?
            }
            StoreQuery::Vector(query) => {
                self.upstream
                    .search_by_vector(&target, &provider, query)
                    .await?
            }
        };
        let rewriter = self.store_files_rewriter(&row, provider).await?;
        let mut value = serde_json::to_value(&response).map_err(internal)?;
        rewriter.rewrite_response(&mut value, &SEARCH_ID_FIELDS);
        let response = serde_json::from_value(value).map_err(internal)?;
        Ok(SearchOutcome { response, usage })
    }

    async fn store_files_rewriter(
        &self,
        store: &ResourceRow,
        provider: ProviderResourceRef,
    ) -> Result<IdRewriter, AppError> {
        let mut entries = vec![(store.id.clone(), provider)];
        let mut cursor: Option<ManagedId> = None;
        loop {
            let children = self
                .resources
                .repo
                .children(&store.id, cursor.as_ref(), CHILD_PAGE)
                .await
                .map_err(store_error)?;
            let exhausted = children.len() < usize::try_from(CHILD_PAGE).unwrap_or(usize::MAX);
            cursor = children.last().map(|child| child.id.clone());
            let ids: Vec<ManagedId> = children.iter().map(|child| child.id.clone()).collect();
            let bindings = self
                .resources
                .repo
                .bindings_of(&ids)
                .await
                .map_err(store_error)?;
            for child in &children {
                let Some(binding) = bindings
                    .iter()
                    .find(|b| b.resource == child.id && b.state == BindingState::Active)
                else {
                    continue;
                };
                let Some(file) = child
                    .metadata
                    .get("file_id")
                    .and_then(Value::as_str)
                    .and_then(|raw| ManagedId::parse(raw).ok())
                else {
                    tracing::error!(event = "vector_store_file_row_without_file", resource = %child.id);
                    continue;
                };
                let composite = self.resources.open_ref(child, binding).await?;
                let (_, provider_file) = decode_binding(&composite)?;
                entries.push((file, provider_file));
            }
            if exhausted {
                break;
            }
        }
        Ok(IdRewriter::new(entries))
    }

    async fn store_row(&self, principal: &Principal, raw: &str) -> Result<ResourceRow, AppError> {
        let row = self.resources.get(raw, principal).await?;
        if row.kind != VectorStoresEndpoint::KIND {
            return Err(AppError::NotFound);
        }
        Ok(row)
    }

    /// The store as a request resource: its authorized references, the one deployment it lives on
    /// and the provider id there.
    async fn store_ref(
        &self,
        principal: &Principal,
        row: &ResourceRow,
    ) -> Result<(ResourceRefSet, DeploymentId, ProviderResourceRef), AppError> {
        let refs = self
            .resources
            .resolve_refs(&[row.id.to_string()], principal)
            .await?;
        let resolved = refs.refs().first().ok_or(AppError::NotFound)?;
        let (deployment, provider) = resolved
            .bindings
            .iter()
            .find_map(|binding| {
                let provider = binding.provider.clone()?;
                (binding.state == BindingState::Active).then_some((binding.deployment, provider))
            })
            .ok_or(AppError::ResourceNotReady)?;
        Ok((refs, deployment, provider))
    }

    /// The managed file `raw` names, for a caller who owns or administers it.
    async fn file_ref(&self, principal: &Principal, raw: &str) -> Result<ResolvedRef, AppError> {
        let refs = self
            .resources
            .resolve_refs(&[raw.to_owned()], principal)
            .await?;
        match refs.refs().first() {
            Some(found) if found.kind == FILE_RESOURCE_KIND => Ok(found.clone()),
            _ => Err(AppError::NotFound),
        }
    }

    /// `file` with an active binding on `deployment`: as it is when it has one, otherwise after
    /// a copy made from one of its active bindings.
    async fn ensure_on(
        &self,
        principal: &Principal,
        file: ResolvedRef,
        deployment: DeploymentId,
    ) -> Result<ResolvedRef, AppError> {
        if ResourceRefSet::new(vec![file.clone()]).allows(deployment) {
            return Ok(file);
        }
        let copier = self
            .copier
            .as_ref()
            .ok_or_else(|| AppError::InvalidRequest {
                reason: "the file is not available where the vector store lives".to_owned(),
            })?;
        let (from, source) = file
            .bindings
            .iter()
            .find_map(|binding| {
                let provider = binding.provider.clone()?;
                (binding.state == BindingState::Active).then_some((binding.deployment, provider))
            })
            .ok_or(AppError::ResourceNotReady)?;
        let row = self.resources.row(&file.id).await?;
        let (copied, onto_row) = {
            let snapshot = self.resources.snapshot.load();
            let source_target = target_of(&snapshot, row.owner.org, from)?;
            let onto = target_of(&snapshot, row.owner.org, deployment)?;
            let copied = copier
                .copy(FileCopy {
                    row: &row,
                    source: &source_target,
                    file: &source,
                    onto: &onto,
                })
                .await;
            (copied, onto.deployment.clone())
        };
        let copy = match copied {
            Ok(copy) => copy,
            Err(failed) => {
                if let Some(left) = &failed.left {
                    self.discard_copy(copier.as_ref(), &row, &onto_row, left)
                        .await;
                }
                return Err(AppError::Upstream(failed.error));
            }
        };
        let adopted = self.resources.adopt_copy(&row, deployment, &copy).await;
        if !matches!(adopted, Ok(true)) {
            self.discard_copy(copier.as_ref(), &row, &onto_row, &copy)
                .await;
        }
        adopted?;
        let file = self.file_ref(principal, file.id.as_str()).await?;
        if ResourceRefSet::new(vec![file.clone()]).allows(deployment) {
            Ok(file)
        } else {
            Err(AppError::ResourceNotReady)
        }
    }

    /// Deletes a copy of `row` on `onto` that no binding names; when the deletion fails the copy
    /// is recorded as lost and the compensation retries it (user ruling 80).
    async fn discard_copy(
        &self,
        copier: &dyn FileCopier,
        row: &ResourceRow,
        onto: &DeploymentRow,
        copy: &ProviderResourceRef,
    ) {
        let removed = {
            let snapshot = self.resources.snapshot.load();
            match target_of(&snapshot, row.owner.org, onto.id) {
                Ok(target) => copier
                    .discard(&target, copy)
                    .await
                    .map_err(AppError::Upstream),
                Err(error) => Err(error),
            }
        };
        let Err(error) = removed else {
            return;
        };
        let deployment = onto.id;
        tracing::warn!(event = "vector_store_file_copy_discard_failed", %deployment, %error);
        let text = error.client_message();
        if let Err(error) = self
            .resources
            .record_lost_copy(row, onto, copy, &text)
            .await
        {
            tracing::error!(event = "vector_store_file_copy_orphaned", %deployment, %error);
        }
    }

    /// The attachment of `raw_file` in `store`, for a caller who may see it.
    async fn child(
        &self,
        principal: &Principal,
        store: &ResourceRow,
        raw_file: &str,
    ) -> Result<ResourceRow, AppError> {
        let found = self
            .resources
            .repo
            .child_by_file(&store.id, raw_file)
            .await
            .map_err(store_error)?
            .ok_or(AppError::NotFound)?;
        let row = self.resources.get(found.id.as_str(), principal).await?;
        if row.kind != VectorStoreFilesEndpoint::KIND {
            return Err(AppError::NotFound);
        }
        Ok(row)
    }

    async fn child_binding(
        &self,
        child: &ResourceRow,
    ) -> Result<(DeploymentId, ProviderResourceRef), AppError> {
        let bindings = self
            .resources
            .repo
            .bindings(&child.id)
            .await
            .map_err(store_error)?;
        let active = bindings
            .iter()
            .find(|binding| binding.state == BindingState::Active)
            .ok_or(AppError::ResourceNotReady)?;
        let composite = self.resources.open_ref(child, active).await?;
        Ok((active.deployment, composite))
    }

    /// Takes every attachment of the store out of service: hidden at once, then removed on the
    /// provider, with a failed removal left to the compensation.
    async fn cascade(&self, store: &ManagedId) -> Result<(), AppError> {
        let mut cursor: Option<ManagedId> = None;
        loop {
            let children = self
                .resources
                .repo
                .children(store, cursor.as_ref(), CHILD_PAGE)
                .await
                .map_err(store_error)?;
            let exhausted = children.len() < usize::try_from(CHILD_PAGE).unwrap_or(usize::MAX);
            cursor = children.last().map(|child| child.id.clone());
            for child in &children {
                self.remove_child(child).await?;
            }
            if exhausted {
                return Ok(());
            }
        }
    }

    async fn remove_child(&self, child: &ResourceRow) -> Result<(), AppError> {
        if child.state == ResourceState::Creating {
            tracing::warn!(event = "vector_store_file_still_creating_at_cascade", resource = %child.id);
            return Ok(());
        }
        if !self.resources.move_to(child, ResourceEvent::Delete).await? {
            return Ok(());
        }
        let deleting = self.resources.row(&child.id).await?;
        let Some(deleter) = self.resources.deleter_of(VectorStoreFilesEndpoint::KIND) else {
            tracing::warn!(
                event = "no_deleter_for_kind",
                kind = VectorStoreFilesEndpoint::KIND
            );
            return Ok(());
        };
        self.resources
            .drive_deletion(deleter, &deleting, false)
            .await?;
        Ok(())
    }
}

fn target_of(
    snapshot: &Snapshot,
    org: OrgId,
    deployment: DeploymentId,
) -> Result<BindingTarget<'_>, AppError> {
    let row = deployment_row(snapshot, org, deployment)
        .ok_or(AppError::Internal("a bound deployment is not configured"))?;
    Ok(BindingTarget {
        deployment: row,
        org,
    })
}

fn active_deployment(resolved: Option<&ResolvedRef>) -> Result<DeploymentId, AppError> {
    resolved
        .and_then(|found| {
            found
                .bindings
                .iter()
                .find(|binding| binding.state == BindingState::Active)
        })
        .map(|binding| binding.deployment)
        .ok_or(AppError::ResourceNotReady)
}

fn page<T>(data: Vec<T>, ids: Vec<String>, more: bool) -> Page<T> {
    Page {
        object: Some("list".to_owned()),
        data,
        first_id: ids.first().cloned().map_or(Nullable::Null, Nullable::Value),
        last_id: ids.last().cloned().map_or(Nullable::Null, Nullable::Value),
        has_more: Some(more),
        extra: Extra::new(),
    }
}

fn created_at(row: &ResourceRow) -> Value {
    json!(row.created_at.as_second())
}

fn gateway_store(row: &ResourceRow) -> VectorStore {
    let stored = stored_of(row);
    let mut extra: Extra = BTreeMap::new();
    extra.insert("created_at".to_owned(), created_at(row));
    extra.insert("metadata".to_owned(), stored.metadata);
    VectorStore {
        id: row.id.to_string(),
        object: Some("vector_store".to_owned()),
        status: Some(status_of(row.state).to_owned()),
        name: stored.name,
        usage_bytes: row.bytes,
        file_counts: None,
        extra,
    }
}

fn gateway_file(child: &ResourceRow, store: &ManagedId) -> Result<VectorStoreFile, AppError> {
    let file = child
        .metadata
        .get("file_id")
        .and_then(Value::as_str)
        .ok_or(AppError::Internal("a vector store file row has no file id"))?;
    let mut extra: Extra = BTreeMap::new();
    extra.insert("created_at".to_owned(), created_at(child));
    Ok(VectorStoreFile {
        id: file.to_owned(),
        object: Some("vector_store.file".to_owned()),
        vector_store_id: Some(store.to_string()),
        status: Some(status_of(child.state).to_owned()),
        usage_bytes: child.bytes,
        last_error: Nullable::Null,
        extra,
    })
}

fn render_store(
    row: &ResourceRow,
    view: VectorStore,
    rewriter: &IdRewriter,
) -> Result<VectorStore, AppError> {
    let mut value = serde_json::to_value(view).map_err(internal)?;
    rewriter.rewrite_response(&mut value, &STORE_ID_FIELDS);
    if let Value::Object(map) = &mut value {
        map.insert("id".to_owned(), Value::String(row.id.to_string()));
    }
    serde_json::from_value(value).map_err(internal)
}

fn render_file(
    view: VectorStoreFile,
    store: &ManagedId,
    file: &ManagedId,
    rewriter: &IdRewriter,
) -> Result<VectorStoreFile, AppError> {
    let mut value = serde_json::to_value(view).map_err(internal)?;
    rewriter.rewrite_response(&mut value, &STORE_ID_FIELDS);
    if let Value::Object(map) = &mut value {
        map.insert("id".to_owned(), Value::String(file.to_string()));
        map.insert(
            "vector_store_id".to_owned(),
            Value::String(store.to_string()),
        );
    }
    serde_json::from_value(value).map_err(internal)
}

/// What the provider reports a vector store holds, for the storage meter: `None` when it cannot
/// be read, so that the size the gateway recorded is used.
pub struct VectorStoreSizes {
    resources: Arc<ManagedResourceService>,
    upstream: Arc<VectorStoreUpstream>,
}

impl VectorStoreSizes {
    pub fn new(
        resources: Arc<ManagedResourceService>,
        upstream: Arc<VectorStoreUpstream>,
    ) -> VectorStoreSizes {
        VectorStoreSizes {
            resources,
            upstream,
        }
    }

    async fn read(&self, row: &ResourceRow) -> Result<Option<u64>, AppError> {
        let bindings = self
            .resources
            .repo
            .bindings(&row.id)
            .await
            .map_err(store_error)?;
        let Some(active) = bindings
            .iter()
            .find(|binding| binding.state == BindingState::Active)
        else {
            return Ok(None);
        };
        let provider = self.resources.open_ref(row, active).await?;
        let snapshot = self.resources.snapshot.load();
        let target = target_of(&snapshot, row.owner.org, active.deployment)?;
        let view = self.upstream.get_store(&target, &provider).await?;
        Ok(view.usage_bytes)
    }
}

impl StorageSizes for VectorStoreSizes {
    fn reported<'a>(&'a self, row: &'a ResourceRow) -> BoxFuture<'a, Option<u64>> {
        Box::pin(async move {
            self.read(row).await.unwrap_or_else(|error| {
                tracing::warn!(event = "vector_store_size_unreadable", resource = %row.id,
                    %error);
                None
            })
        })
    }
}
