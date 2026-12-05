//! RAGFlow datasets as the vector stores of `ragflow` (plan P5 Task 43), per the Python reference
//! `litellm/llms/ragflow/vector_stores/transformation.py` and the generic vector store handlers of
//! `litellm/llms/custom_httpx/llm_http_handler.py` (baseline `a713ed6bab`, read 2026-12-05, not
//! recorded against the vendor).
//!
//! The reference makes RAGFlow vector stores management-only: a store is a dataset created with
//! `POST {base}/api/v1/datasets` under the deployment's bearer key, and search is not supported
//! (refused here before anything is sent; nothing is embedded or billed). The create body is the
//! store's `name` (required) and the RAGFlow fields the reference reads from `metadata` (`avatar`,
//! `description`, `embedding_model`, `permission`, `chunk_method`, `parser_config`, `parse_type`,
//! `pipeline_id`); `chunk_method` and `pipeline_id` are exclusive and `chunk_method` is `naive`
//! when neither is given. The other metadata stays the gateway's. Files, a chunking strategy, an
//! expiry, a top-level description or any other field would ask RAGFlow for something the
//! reference never sends, and are refused. A RAGFlow answer carries its own `code`: anything but 0
//! is a failure, whatever the HTTP status said.
//!
//! Retrieve and delete follow the reference's generic handlers: `GET` and `DELETE
//! {base}/api/v1/datasets/{id}`, the retrieve answer read like the create answer; a `404` on
//! delete means the dataset is already gone. The reference's update posts an OpenAI body to the
//! dataset URL, which is not a RAGFlow request shape, so an update is refused. Attaching a file is
//! refused (the reference has no RAGFlow vector store files). The port is joined to the compat
//! `ragflow` adapter ([`joined`]), which keeps the chat endpoint, the credential form and the
//! cost bound, so a store is only ever reached with the deployment's own RAGFlow key.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::vector_search::{reference_name, valid_name};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, Created, DeleteOutcome, DeploymentView, FamilyPorts,
    FrozenRequest, Provider, ProviderFuture, ProviderId, ProviderPorts, ProviderResourceRef,
    ResolvedCredentials, TokenSourceError, UnaryResult, UpstreamError, VectorStoresProvider,
};
use litellm_protocol::Extra;
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, SearchResponse, UpdateRequest, VectorStore,
    VectorStoreFile,
};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::rest::{
    Attempt, MAX_RESPONSE_BYTES, Request, Rest, RestDeps, endpoint, malformed, model_url, refused,
};

/// The provider id the vector store port joins.
pub const PROVIDER_ID: &str = "ragflow";
/// The datasets path below the deployment's base URL.
pub const DATASETS_PATH: &str = "/api/v1/datasets";
/// The RAGFlow fields the reference reads from a store's metadata.
pub const METADATA_FIELDS: [&str; 8] = [
    "avatar",
    "description",
    "embedding_model",
    "permission",
    "chunk_method",
    "parser_config",
    "parse_type",
    "pipeline_id",
];
const CHUNK_METHOD: &str = "chunk_method";
const PIPELINE_ID: &str = "pipeline_id";
const DEFAULT_CHUNK_METHOD: &str = "naive";
const JSON: &str = "application/json";

/// The RAGFlow vector store port; every other part of the provider is the compat adapter's.
pub struct RagflowVectorStores {
    rest: Rest,
    compat: Arc<dyn CostBoundProvider>,
}

/// The compat `ragflow` adapter's ports with the vector store port joined to them; the other
/// ports of `ports` are returned as they are.
pub fn joined(ports: Vec<ProviderPorts>, deps: &RestDeps) -> Vec<ProviderPorts> {
    ports
        .into_iter()
        .map(|port| {
            if port.provider().id().0 == PROVIDER_ID {
                join(port, deps.clone())
            } else {
                port
            }
        })
        .collect()
}

/// `compat` joined with the vector store port: the compat adapter stays the base, the vector
/// store port is the one family it adds.
pub fn join(compat: ProviderPorts, deps: RestDeps) -> ProviderPorts {
    let stores = Arc::new(RagflowVectorStores {
        rest: Rest::new(deps),
        compat: Arc::clone(&compat.bound),
    });
    let families = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            vector_stores: Some(Arc::clone(&stores) as Arc<dyn VectorStoresProvider>),
            ..FamilyPorts::default()
        },
        bound: stores,
    };
    compat.join(families)
}

/// `{base}/api/v1/datasets`.
pub fn datasets_url(base: &Url) -> Url {
    endpoint(base, DATASETS_PATH)
}

/// The create body of `request`: refused when it carries a field the reference never sends,
/// names no store or names both a chunk method and a pipeline.
pub fn create_body(request: &CreateRequest) -> Result<Value, UpstreamError> {
    let bad = |what: &'static str| {
        tracing::debug!(what, "ragflow_vector_store_create_refused");
        refused(UpstreamErrorClass::BadRequest)
    };
    if request.file_ids.is_some()
        || request.chunking_strategy.is_some()
        || request.expires_after.is_some()
        || request.description.is_some()
        || !request.extra.is_empty()
    {
        return Err(bad("unmapped field"));
    }
    let name = request
        .name
        .as_deref()
        .filter(|name| !name.is_empty())
        .ok_or_else(|| bad("name"))?;
    let mut body = Map::new();
    body.insert("name".to_owned(), json!(name));
    match &request.metadata {
        None | Some(Value::Null) => {}
        Some(Value::Object(metadata)) => {
            for field in METADATA_FIELDS {
                if let Some(value) = metadata.get(field) {
                    body.insert(field.to_owned(), value.clone());
                }
            }
        }
        Some(_) => return Err(bad("metadata")),
    }
    match (
        body.contains_key(CHUNK_METHOD),
        body.contains_key(PIPELINE_ID),
    ) {
        (true, true) => return Err(bad("chunk_method and pipeline_id")),
        (false, false) => {
            body.insert(CHUNK_METHOD.to_owned(), json!(DEFAULT_CHUNK_METHOD));
        }
        _ => {}
    }
    Ok(Value::Object(body))
}

#[derive(Deserialize)]
struct Answer {
    #[serde(default)]
    code: Option<i64>,
    #[serde(default)]
    data: Option<Dataset>,
}

#[derive(Deserialize)]
struct Dataset {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    create_time: Option<f64>,
}

/// The failure of a RAGFlow answer whose `code` is not 0 (a missing code included, as in the
/// reference).
fn failed(code: Option<i64>) -> UpstreamError {
    tracing::warn!(provider = PROVIDER_ID, ?code, "ragflow_request_failed");
    UpstreamError {
        provider_code: code.map(|code| code.to_string()),
        ..malformed()
    }
}

fn answer_of(bytes: &[u8]) -> Result<Answer, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    })?;
    match answer.code {
        Some(0) => Ok(answer),
        code => Err(failed(code)),
    }
}

/// The dataset of a create or retrieve answer as a store: its id (a plain name, or the answer is
/// unreadable), its name and its creation time in seconds.
pub fn dataset_of(bytes: &[u8]) -> Result<(String, VectorStore), UpstreamError> {
    let data = answer_of(bytes)?.data.ok_or_else(malformed)?;
    let id = data.id.filter(|id| valid_name(id)).ok_or_else(malformed)?;
    let mut extra = Extra::new();
    if let Some(ms) = data.create_time.filter(|ms| ms.is_finite() && *ms > 0.0) {
        extra.insert("created_at".to_owned(), json!((ms / 1000.0).trunc() as i64));
    }
    let view = VectorStore {
        id: id.clone(),
        object: Some("vector_store".to_owned()),
        status: Some("completed".to_owned()),
        name: data.name,
        usage_bytes: None,
        file_counts: None,
        extra,
    };
    Ok((id, view))
}

/// The deployment's RAGFlow key must be a header credential; anything else (no key included) is
/// refused before anything is sent.
fn keyed(credentials: &ResolvedCredentials) -> Result<(), UpstreamError> {
    if matches!(credentials, ResolvedCredentials::Header { .. }) {
        Ok(())
    } else {
        tracing::error!(
            provider = PROVIDER_ID,
            "vector_store_credential_kind_refused"
        );
        Err(refused(UpstreamErrorClass::Auth))
    }
}

fn dataset_url(d: &DeploymentView<'_>, store: &ProviderResourceRef) -> Result<Url, UpstreamError> {
    let id = reference_name(store)?;
    model_url(&datasets_url(d.base_url), &[id])
}

fn unsupported<'a, T: Send + 'a>(what: &'static str) -> BoxFuture<'a, Result<T, UpstreamError>> {
    tracing::debug!(what, "ragflow_vector_store_operation_refused");
    Box::pin(std::future::ready(Err(refused(
        UpstreamErrorClass::BadRequest,
    ))))
}

impl RagflowVectorStores {
    async fn create(
        &self,
        call: Call<'_, CreateRequest>,
    ) -> Result<Created<VectorStore>, UpstreamError> {
        let body = create_body(&call.request)?;
        keyed(call.credentials)?;
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let request = Request {
            method: Method::POST,
            url: datasets_url(call.deployment.base_url),
            content_type: Some(JSON),
            headers: Vec::new(),
            body: Bytes::from(body),
        };
        let bytes = self
            .rest
            .exchange(&Attempt::of(&call), request, MAX_RESPONSE_BYTES)
            .await?;
        let (id, view) = dataset_of(&bytes)?;
        Ok(Created {
            reference: ProviderResourceRef::new(id),
            view,
        })
    }

    async fn get(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        store: &ProviderResourceRef,
    ) -> Result<VectorStore, UpstreamError> {
        let url = dataset_url(d, store)?;
        keyed(c)?;
        let request = Request {
            method: Method::GET,
            url,
            content_type: None,
            headers: Vec::new(),
            body: Bytes::new(),
        };
        let bytes = self
            .rest
            .exchange(&Attempt::bare(d, c), request, MAX_RESPONSE_BYTES)
            .await?;
        let (id, view) = dataset_of(&bytes)?;
        if id != store.expose() {
            tracing::warn!(
                provider = PROVIDER_ID,
                "ragflow_dataset_answer_names_another_id"
            );
            return Err(malformed());
        }
        Ok(view)
    }

    async fn delete(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        store: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let url = dataset_url(d, store)?;
        keyed(c)?;
        let request = Request {
            method: Method::DELETE,
            url,
            content_type: None,
            headers: Vec::new(),
            body: Bytes::new(),
        };
        match self
            .rest
            .exchange(&Attempt::bare(d, c), request, MAX_RESPONSE_BYTES)
            .await
        {
            Ok(bytes) => answer_of(&bytes).map(|_| DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }
}

impl Provider for RagflowVectorStores {
    fn id(&self) -> ProviderId {
        self.compat.id()
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        self.compat.capabilities(d)
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.compat.credentials_for(key)
    }

    fn takes_stored_api_key(&self) -> bool {
        self.compat.takes_stored_api_key()
    }

    fn host_credentials<'a>(
        &'a self,
        d: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        self.compat.host_credentials(d)
    }

    fn proven_zero_statuses(&self, d: &DeploymentView<'_>) -> BTreeSet<u16> {
        self.compat.proven_zero_statuses(d)
    }
}

impl CostBoundProvider for RagflowVectorStores {
    /// Managing a dataset is not a model call; every request that reaches a cost bound is the
    /// compat adapter's.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        self.compat.bound(d, req, price)
    }
}

impl VectorStoresProvider for RagflowVectorStores {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, CreateRequest>,
    ) -> ProviderFuture<'a, Created<VectorStore>> {
        Box::pin(self.create(call))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStore> {
        Box::pin(self.get(d, c, store))
    }

    fn update_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a UpdateRequest,
    ) -> ProviderFuture<'a, VectorStore> {
        unsupported("update")
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.delete(d, c, store))
    }

    fn create_file_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<VectorStoreFile>> {
        unsupported("create_file")
    }

    fn get_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStoreFile> {
        unsupported("get_file")
    }

    fn delete_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        unsupported("delete_file")
    }

    /// The reference supports dataset management only: a search is refused before anything is
    /// sent.
    fn search_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        unsupported("search")
    }
}
