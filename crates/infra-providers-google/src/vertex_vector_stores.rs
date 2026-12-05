//! Vertex AI vector stores (ruling 44), per the references
//! `litellm/llms/vertex_ai/vector_stores/{rag_api,search_api}/transformation.py` and
//! `litellm/llms/vertex_ai/rag_engine/{transformation,ingestion}.py`. The deployment's model picks
//! the service, so the catalog entry that prices a search is always the one of the service that
//! answers it:
//! - model `search_api`: Vertex AI Search (Discovery Engine). The store is the data store the
//!   deployment names (`vector_store_id`), registered without an upstream write; a search is
//!   `POST .../collections/{collection}/dataStores/{store}/servingConfigs/default_config:search`,
//!   or the app's `engines/{vertex_engine_id}/servingConfigs/default_serving_config:search` when
//!   the deployment names an engine. The call goes to `discoveryengine.googleapis.com` (the
//!   `us`/`eu` multi-regions to their own host) for a Google Vertex AI endpoint and to the
//!   deployment's own base URL for an endpoint the platform overrode; files are never attached.
//! - any other model: the RAG Engine. A create is `POST .../ragCorpora` and the corpus id is the
//!   provider reference; a search is `POST .../locations/{location}:retrieveContexts` on that
//!   corpus; deleting a store deletes the corpus with its files (`force=true`). Files are never
//!   attached: `ragFiles:import` makes Vertex AI embed the file at its own cost and the gateway has
//!   no metered unit for that ingest, so an attach is refused before anything is sent rather than
//!   left unbilled ([设计方决定 2026-12-05：裁定 44 跟进]).
//!
//! A view is the gateway's own; `filters`, `ranking_options`, `rewrite_query` and any further
//! field are refused before anything is sent (the reference forwards an OpenAI filter object
//! that is neither service's filter, and Discovery Engine's native fields as `extra_body`). A
//! search is priced by the gateway from the deployment's catalog entry (`vertex_ai/search_api`
//! has `input_cost_per_query`); a model without one is refused at admission.

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::vector_search::{
    current, hit, ingest_refused, max_results, only, page, query_text, register, renamed,
    search_usage, unregistered, view_of,
};
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, ProviderFuture, ProviderResourceRef,
    ResolvedCredentials, UnaryResult, UpstreamError, VectorStoresProvider, upstream_model_of,
};
use litellm_protocol::vector_stores::{
    CreateFileRequest, CreateRequest, SearchRequest, SearchResponse, SearchResult, UpdateRequest,
    VectorStore, VectorStoreFile,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::vertex::{VertexAdapter, is_google_endpoint, project_location};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, malformed, misconfigured, refused};

/// The model of a Vertex AI Search deployment (the catalog's `vertex_ai/search_api`).
const SEARCH_API: &str = "search_api";
/// Deployment parameter: the Vertex AI Search app a search goes through instead of the data store.
pub const PARAM_ENGINE: &str = "vertex_engine_id";
/// Deployment parameter: the Discovery Engine collection, `default_collection` when unnamed.
pub const PARAM_COLLECTION: &str = "vertex_collection_id";
const DEFAULT_COLLECTION: &str = "default_collection";
const DISCOVERY_HOST: &str = "discoveryengine.googleapis.com";
const CORPUS_NAME: &str = "litellm-vector-store";
const CORPUS_DESCRIPTION: &str = "Vector store created via LiteLLM";
const UNKNOWN_DOCUMENT: &str = "Unknown Document";
const MAX_ID_BYTES: usize = 128;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// Whether `model` is served by Vertex AI Search rather than the RAG Engine.
pub fn serves_search(model: &str) -> bool {
    model == SEARCH_API
}

fn search_deployment(d: &DeploymentView<'_>) -> bool {
    serves_search(&upstream_model_of(d.row, d.captured_model))
}

/// An id that may be one URL path segment: 1 to 128 bytes of ASCII letters, digits, `-` and `_`.
pub fn is_plain_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ID_BYTES
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn plain_param<'a>(
    d: &'a DeploymentView<'_>,
    name: &'static str,
) -> Result<Option<&'a str>, UpstreamError> {
    match d.provider_params.get(name).map(String::as_str) {
        None => Ok(None),
        Some(value) if is_plain_id(value) => Ok(Some(value)),
        Some(_) => Err(misconfigured(name)),
    }
}

/// The id a stored reference holds, checked again before it reaches a URL.
fn reference_id(store: &ProviderResourceRef) -> Result<&str, UpstreamError> {
    let id = store.expose();
    if is_plain_id(id) {
        Ok(id)
    } else {
        Err(misconfigured("vertex_vector_store_reference"))
    }
}

fn locations_path(d: &DeploymentView<'_>) -> Result<String, UpstreamError> {
    let (project, location) = project_location(d)?;
    Ok(format!("/v1/projects/{project}/locations/{location}"))
}

fn corpus_path(d: &DeploymentView<'_>, corpus: &str) -> Result<String, UpstreamError> {
    Ok(format!("{}/ragCorpora/{corpus}", locations_path(d)?))
}

/// The host of a Vertex AI Search call: Discovery Engine for a Google Vertex AI endpoint (its
/// `us` and `eu` multi-regions on their own host), else the deployment's own base URL.
fn discovery_base(d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
    if !is_google_endpoint(d.base_url) {
        return Ok(d.base_url.clone());
    }
    let (_, location) = project_location(d)?;
    let host = match location {
        "us" | "eu" => format!("https://{location}-{DISCOVERY_HOST}"),
        _ => format!("https://{DISCOVERY_HOST}"),
    };
    Url::parse(&host).map_err(|_| misconfigured("vertex_discovery_host"))
}

/// The `:search` URL of the deployment's data store `store`, or of its app when it names one.
pub fn search_url(d: &DeploymentView<'_>, store: &str) -> Result<Url, UpstreamError> {
    let collection = plain_param(d, PARAM_COLLECTION)?.unwrap_or(DEFAULT_COLLECTION);
    let target = match plain_param(d, PARAM_ENGINE)? {
        Some(engine) => format!("engines/{engine}/servingConfigs/default_serving_config"),
        None => format!("dataStores/{store}/servingConfigs/default_config"),
    };
    let path = format!(
        "{}/collections/{collection}/{target}:search",
        locations_path(d)?
    );
    Ok(endpoint(&discovery_base(d)?, &path, None))
}

/// The `ragCorpora` create body: the name as `display_name` and the reference's description.
/// Files, a chunking strategy, an expiry or any other field would ask for an ingest at create
/// time, and are refused; the metadata stays on the gateway row.
pub fn corpus_body(request: &CreateRequest) -> Result<Value, UpstreamError> {
    if request.file_ids.is_some()
        || request.chunking_strategy.is_some()
        || request.expires_after.is_some()
        || !request.extra.is_empty()
    {
        return Err(bad_request());
    }
    let name = request
        .name
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or(CORPUS_NAME);
    Ok(json!({"display_name": name, "description": CORPUS_DESCRIPTION}))
}

#[derive(Deserialize)]
struct Named {
    name: String,
}

/// The corpus id of a create answer: the corpus itself or the long-running operation that
/// creates it (`projects/{p}/locations/{l}/ragCorpora/{id}[/operations/{op}]`). The project is
/// not compared (Vertex AI may answer with the project number); every later URL is built from
/// the deployment's own project and location.
pub fn corpus_of(bytes: &[u8]) -> Result<String, UpstreamError> {
    let answer: Named = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let parts: Vec<&str> = answer.name.split('/').collect();
    match parts.as_slice() {
        ["projects", _, "locations", _, "ragCorpora", id]
        | ["projects", _, "locations", _, "ragCorpora", id, "operations", _]
            if is_plain_id(id) =>
        {
            Ok((*id).to_owned())
        }
        _ => Err(malformed()),
    }
}

/// The `:retrieveContexts` body of a search of `corpus`; `top_k` only when the request names a
/// number of results (the reference's mapping).
pub fn retrieve_body(corpus: &str, query: &str, top_k: Option<u32>) -> Value {
    let mut text = Map::new();
    text.insert("text".to_owned(), json!(query));
    if let Some(top_k) = top_k {
        text.insert("rag_retrieval_config".to_owned(), json!({"top_k": top_k}));
    }
    json!({
        "vertex_rag_store": {"rag_resources": [{"rag_corpus": corpus}]},
        "query": text
    })
}

#[derive(Deserialize)]
struct Retrieved {
    #[serde(default)]
    contexts: ContextGroup,
}

#[derive(Deserialize, Default)]
struct ContextGroup {
    #[serde(default)]
    contexts: Vec<RagContext>,
}

#[derive(Deserialize)]
struct RagContext {
    #[serde(default)]
    text: String,
    #[serde(rename = "sourceUri", default)]
    source_uri: String,
    #[serde(rename = "sourceDisplayName", default)]
    display_name: String,
    score: Option<f64>,
    #[serde(rename = "pageSpan")]
    page_span: Option<Value>,
}

fn non_empty(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(text) => !text.is_empty(),
        Value::Object(map) => !map.is_empty(),
        Value::Array(items) => !items.is_empty(),
        _ => true,
    }
}

fn attributes(pairs: impl IntoIterator<Item = (&'static str, Value)>) -> Map<String, Value> {
    pairs
        .into_iter()
        .filter(|(_, value)| non_empty(value))
        .map(|(key, value)| (key.to_owned(), value))
        .collect()
}

fn titled(title: &str) -> String {
    if title.is_empty() { UNKNOWN_DOCUMENT } else { title }.to_owned()
}

/// The results of a `:retrieveContexts` answer, at most `limit` of them. No file is ever attached
/// through the gateway, so a hit has no file id and its source URI stays in the attributes.
pub fn retrieved_results(bytes: &[u8], limit: u32) -> Result<Vec<SearchResult>, UpstreamError> {
    let answer: Retrieved = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let mut results: Vec<SearchResult> = answer
        .contexts
        .contexts
        .into_iter()
        .map(|context| {
            let attributes = attributes([
                ("sourceUri", json!(context.source_uri)),
                ("sourceDisplayName", json!(context.display_name)),
                ("pageSpan", context.page_span.unwrap_or(Value::Null)),
            ]);
            hit(
                None,
                Some(titled(&context.display_name)),
                context.score,
                [context.text],
                Some(Value::Object(attributes)),
            )
        })
        .collect();
    results.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
    Ok(results)
}

#[derive(Deserialize)]
struct SearchAnswer {
    #[serde(default)]
    results: Vec<SearchHit>,
}

#[derive(Deserialize)]
struct SearchHit {
    #[serde(default)]
    id: String,
    #[serde(default)]
    document: Document,
    chunk: Option<SearchChunk>,
}

#[derive(Deserialize, Default)]
struct Document {
    #[serde(rename = "derivedStructData", default)]
    derived: Derived,
    #[serde(rename = "structData")]
    struct_data: Option<Value>,
}

#[derive(Deserialize, Default)]
struct Derived {
    #[serde(default)]
    extractive_segments: Vec<Extract>,
    #[serde(default)]
    extractive_answers: Vec<Extract>,
    #[serde(default)]
    snippets: Vec<Snippet>,
    #[serde(default)]
    title: String,
    #[serde(default)]
    link: String,
    #[serde(rename = "displayLink", default)]
    display_link: String,
    #[serde(rename = "formattedUrl", default)]
    formatted_url: String,
}

#[derive(Deserialize)]
struct Extract {
    content: Option<String>,
}

#[derive(Deserialize)]
struct Snippet {
    snippet: Option<String>,
    #[serde(rename = "htmlSnippet")]
    html: Option<String>,
}

#[derive(Deserialize)]
struct SearchChunk {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    content: String,
    #[serde(rename = "documentMetadata", default)]
    metadata: ChunkMetadata,
    #[serde(rename = "pageSpan")]
    page_span: Option<Value>,
    #[serde(rename = "relevanceScore")]
    score: Option<f64>,
}

#[derive(Deserialize, Default)]
struct ChunkMetadata {
    #[serde(default)]
    uri: String,
    #[serde(default)]
    title: String,
    #[serde(rename = "structData")]
    struct_data: Option<Value>,
}

fn joined(entries: &[Extract]) -> String {
    entries
        .iter()
        .filter_map(|entry| entry.content.as_deref().filter(|text| !text.is_empty()))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// A document's text: its extractive segments, else its extractive answers, else its snippets,
/// else its title (the reference's order).
fn document_text(derived: &Derived) -> String {
    let snippets = derived
        .snippets
        .iter()
        .map(|s| s.snippet.as_deref().or(s.html.as_deref()).unwrap_or_default())
        .collect::<Vec<_>>()
        .join(" ");
    [
        joined(&derived.extractive_segments),
        joined(&derived.extractive_answers),
        snippets,
        derived.title.clone(),
    ]
    .into_iter()
    .find(|text| !text.is_empty())
    .unwrap_or_default()
}

fn or_id(first: &str, id: &str) -> Option<String> {
    let chosen = if first.is_empty() { id } else { first };
    (!chosen.is_empty()).then(|| chosen.to_owned())
}

fn chunk_result(chunk: SearchChunk, positional: f64) -> SearchResult {
    let document_id = chunk
        .name
        .split_once("/documents/")
        .map(|(_, rest)| rest.split('/').next().unwrap_or_default().to_owned())
        .unwrap_or_default();
    let meta = chunk.metadata;
    let mut attrs = Map::from_iter([("document_id".to_owned(), json!(document_id))]);
    attrs.extend(attributes([
        ("chunk_id", json!(chunk.id)),
        ("link", json!(meta.uri)),
        ("title", json!(meta.title)),
        ("structData", meta.struct_data.unwrap_or(Value::Null)),
        ("pageSpan", chunk.page_span.unwrap_or(Value::Null)),
    ]));
    hit(
        or_id(&meta.uri, &document_id),
        Some(titled(&meta.title)),
        Some(chunk.score.unwrap_or(positional)),
        [chunk.content],
        Some(Value::Object(attrs)),
    )
}

fn document_result(id: String, document: Document, score: f64) -> SearchResult {
    let derived = &document.derived;
    let mut attrs = Map::from_iter([("document_id".to_owned(), json!(id))]);
    attrs.extend(attributes([
        ("link", json!(derived.link)),
        ("title", json!(derived.title)),
        ("displayLink", json!(derived.display_link)),
        ("formattedUrl", json!(derived.formatted_url)),
        ("structData", document.struct_data.clone().unwrap_or(Value::Null)),
    ]));
    hit(
        or_id(&derived.link, &id),
        Some(titled(&derived.title)),
        Some(score),
        [document_text(derived)],
        Some(Value::Object(attrs)),
    )
}

/// The results of a Discovery Engine `:search` answer, at most `limit` of them: a chunk hit
/// scored by its relevance, a document hit by its rank (`1 / (position + 1)`, the reference's
/// score).
pub fn search_api_results(bytes: &[u8], limit: u32) -> Result<Vec<SearchResult>, UpstreamError> {
    let answer: SearchAnswer = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let limit = usize::try_from(limit).unwrap_or(usize::MAX);
    Ok(answer
        .results
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(position, hit)| {
            let rank = 1.0 / f64::from(u32::try_from(position + 1).unwrap_or(u32::MAX));
            match hit.chunk {
                Some(chunk) => chunk_result(chunk, rank),
                None => document_result(hit.id, hit.document, rank),
            }
        })
        .collect())
}

impl VertexAdapter {
    async fn corpus_create(
        &self,
        call: Call<'_, CreateRequest>,
    ) -> Result<Created<VectorStore>, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        if search_deployment(d) {
            return register(&call, false, &[]);
        }
        let body = corpus_body(&call.request)?;
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = endpoint(d.base_url, &format!("{}/ragCorpora", locations_path(d)?), None);
        let attempt = Attempt::of(&call);
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let corpus = corpus_of(&bytes)?;
        Ok(Created {
            view: view_of(&corpus, call.request.name.clone()),
            reference: ProviderResourceRef::new(corpus),
        })
    }

    async fn corpus_delete(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        store: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        self.pinned(d.base_url)?;
        if search_deployment(d) {
            return unregistered().await;
        }
        let corpus = reference_id(store)?;
        let url = endpoint(d.base_url, &corpus_path(d, corpus)?, Some("force=true"));
        let attempt = Attempt::bare(d, credentials);
        let out = self
            .sender
            .request(&attempt, Method::DELETE, &url, Bytes::new(), None, JSON)?;
        match self.sender.exchange(out, &attempt, MAX_RESPONSE_BYTES).await {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }

    async fn store_search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, SearchRequest>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let request = &call.request;
        only(request, &[], &[])?;
        let limit = max_results(request)?;
        let query = query_text(request)?;
        let id = reference_id(store)?;
        let attempt = Attempt::of(&call);
        let searches = search_deployment(d);
        let (url, body) = if searches {
            let body = json!({"query": query, "pageSize": limit});
            (search_url(d, id)?, body)
        } else {
            let corpus = corpus_path(d, id)?;
            let corpus = corpus.trim_start_matches("/v1/");
            let body = retrieve_body(corpus, &query, request.max_num_results);
            let path = format!("{}:retrieveContexts", locations_path(d)?);
            (endpoint(d.base_url, &path, None), body)
        };
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let results = if searches {
            search_api_results(&bytes, limit)?
        } else {
            retrieved_results(&bytes, limit)?
        };
        Ok((page(&query, results), search_usage()))
    }
}

impl VectorStoresProvider for VertexAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, CreateRequest>,
    ) -> ProviderFuture<'a, Created<VectorStore>> {
        Box::pin(self.corpus_create(call))
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStore> {
        current(store)
    }

    fn update_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        request: &'a UpdateRequest,
    ) -> ProviderFuture<'a, VectorStore> {
        renamed(store, request)
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.corpus_delete(d, c, store))
    }

    fn create_file_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<VectorStoreFile>> {
        ingest_refused()
    }

    fn get_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStoreFile> {
        ingest_refused()
    }

    fn delete_file_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderResourceRef,
        _: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        ingest_refused()
    }

    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.store_search(store, call))
    }
}
