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
//!   corpus; deleting a store deletes the corpus with its files (`force=true`). A file is attached
//!   with `ragFiles:import` from the Cloud Storage object the gateway keeps it in: the bucket is
//!   the deployment's `gcs_bucket` and the object a gateway-generated `litellm/files/{id}`, so a
//!   `gs://` address a client wrote never reaches the upstream. An attach is not billed to the
//!   tenant (user ruling 68: as in the reference, the embedding cost Vertex AI charges is the
//!   operator's, through the upstream bill).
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
use litellm_protocol::{Extra, Nullable};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::gcs::{PARAM_BUCKET, bucket_of, uri};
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
/// The reference ingestion's chunking when the attach names none (`DEFAULT_CHUNK_SIZE`,
/// `DEFAULT_CHUNK_OVERLAP`).
pub const DEFAULT_CHUNK_SIZE: u64 = 1000;
pub const DEFAULT_CHUNK_OVERLAP: u64 = 200;
/// OpenAI's bounds of a static chunking strategy: 100 to 4096 tokens a chunk, an overlap of at
/// most half of it.
const MIN_CHUNK_TOKENS: u64 = 100;
const MAX_CHUNK_TOKENS: u64 = 4096;
const MAX_ID_BYTES: usize = 128;
const RAG_FILES_PAGE: &str = "100";
const MAX_RAG_FILE_PAGES: usize = 10;
const MAX_TOKEN_BYTES: usize = 1024;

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
        | [
            "projects",
            _,
            "locations",
            _,
            "ragCorpora",
            id,
            "operations",
            _,
        ] if is_plain_id(id) => Ok((*id).to_owned()),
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

/// The gateway file object `uri` names when it is an object of `bucket` the gateway keeps files
/// in, so the gateway can answer with its own file id.
fn gateway_object<'a>(uri: &'a str, bucket: &str) -> Option<&'a str> {
    let object = uri
        .strip_prefix("gs://")?
        .strip_prefix(bucket)?
        .strip_prefix('/')?;
    crate::files::object_of(object).ok()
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
    if title.is_empty() {
        UNKNOWN_DOCUMENT
    } else {
        title
    }
    .to_owned()
}

/// The results of a `:retrieveContexts` answer, at most `limit` of them. A source in the
/// deployment's bucket that is a gateway file answers as that file; any other source has no
/// file id and stays in the attributes.
pub fn retrieved_results(
    bytes: &[u8],
    bucket: Option<&str>,
    limit: u32,
) -> Result<Vec<SearchResult>, UpstreamError> {
    let answer: Retrieved = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let mut results: Vec<SearchResult> = answer
        .contexts
        .contexts
        .into_iter()
        .map(|context| {
            let file = bucket
                .and_then(|bucket| gateway_object(&context.source_uri, bucket))
                .map(str::to_owned);
            let attributes = attributes([
                ("sourceUri", json!(context.source_uri)),
                ("sourceDisplayName", json!(context.display_name)),
                ("pageSpan", context.page_span.unwrap_or(Value::Null)),
            ]);
            hit(
                file,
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
        .map(|s| {
            s.snippet
                .as_deref()
                .or(s.html.as_deref())
                .unwrap_or_default()
        })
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
        (
            "structData",
            document.struct_data.clone().unwrap_or(Value::Null),
        ),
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

fn token_count(value: &Value, field: &str) -> Option<u64> {
    value.get(field)?.as_u64()
}

/// The chunk size and overlap of an attach: the reference's defaults for no strategy or
/// `{"type": "auto"}`, the tokens of `{"type": "static", "static": {...}}` within OpenAI's
/// bounds; anything else is refused.
pub fn chunking(strategy: Option<&Value>) -> Result<(u64, u64), UpstreamError> {
    let Some(strategy) = strategy else {
        return Ok((DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP));
    };
    let fields = strategy.as_object().ok_or_else(bad_request)?;
    match fields.get("type").and_then(Value::as_str) {
        Some("auto") if fields.len() == 1 => Ok((DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)),
        Some("static") if fields.len() == 2 => {
            let tokens = fields.get("static").ok_or_else(bad_request)?;
            let size = token_count(tokens, "max_chunk_size_tokens").ok_or_else(bad_request)?;
            let overlap = token_count(tokens, "chunk_overlap_tokens").ok_or_else(bad_request)?;
            let named = tokens.as_object().is_some_and(|t| t.len() == 2);
            if named && (MIN_CHUNK_TOKENS..=MAX_CHUNK_TOKENS).contains(&size) && overlap <= size / 2
            {
                Ok((size, overlap))
            } else {
                Err(bad_request())
            }
        }
        _ => Err(bad_request()),
    }
}

/// The `ragFiles:import` body of the object `gcs_uri` with fixed-length chunking.
pub fn import_body(gcs_uri: &str, size: u64, overlap: u64) -> Value {
    json!({
        "import_rag_files_config": {
            "gcs_source": {"uris": [gcs_uri]},
            "rag_file_transformation_config": {
                "rag_file_chunking_config": {
                    "fixed_length_chunking": {"chunk_size": size, "chunk_overlap": overlap}
                }
            }
        }
    })
}

#[derive(Deserialize)]
struct RagFiles {
    #[serde(rename = "ragFiles", default)]
    files: Vec<RagFile>,
    #[serde(rename = "nextPageToken")]
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
struct RagFile {
    name: String,
    #[serde(rename = "gcsSource")]
    gcs_source: Option<GcsSource>,
    #[serde(rename = "fileStatus")]
    status: Option<FileStatus>,
}

#[derive(Deserialize)]
struct GcsSource {
    #[serde(default)]
    uris: Vec<String>,
}

#[derive(Deserialize)]
struct FileStatus {
    state: Option<String>,
    #[serde(rename = "errorStatus")]
    error: Option<String>,
}

fn file_view(object: &str, status: &str, last_error: Nullable<Value>) -> VectorStoreFile {
    VectorStoreFile {
        id: object.to_owned(),
        object: Some("vector_store.file".to_owned()),
        vector_store_id: None,
        status: Some(status.to_owned()),
        usage_bytes: None,
        last_error,
        extra: Extra::new(),
    }
}

/// The view of an imported file by its RAG file status: `ACTIVE` is completed, `ERROR` failed
/// with its error status, any other state still in progress.
fn rag_file_view(object: &str, file: &RagFile) -> VectorStoreFile {
    let status = file.status.as_ref();
    match status.and_then(|s| s.state.as_deref()) {
        Some("ACTIVE") => file_view(object, "completed", Nullable::Absent),
        Some("ERROR") => {
            let message = status.and_then(|s| s.error.clone()).unwrap_or_default();
            let error = json!({"code": "server_error", "message": message});
            file_view(object, "failed", Nullable::Value(error))
        }
        _ => file_view(object, "in_progress", Nullable::Absent),
    }
}

fn not_found() -> UpstreamError {
    UpstreamError {
        status: Some(404),
        ..refused(UpstreamErrorClass::NotFound)
    }
}

/// The id of a RAG file the upstream listed, which must be a file of `corpus`.
fn rag_file_id<'a>(name: &'a str, corpus: &str) -> Result<&'a str, UpstreamError> {
    match name.split('/').collect::<Vec<_>>().as_slice() {
        [
            "projects",
            _,
            "locations",
            _,
            "ragCorpora",
            found,
            "ragFiles",
            id,
        ] if *found == corpus && is_plain_id(id) => Ok(*id),
        _ => Err(malformed()),
    }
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
        let url = endpoint(
            d.base_url,
            &format!("{}/ragCorpora", locations_path(d)?),
            None,
        );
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
        self.delete_at(&attempt, &url).await
    }

    async fn delete_at(
        &self,
        attempt: &Attempt<'_>,
        url: &Url,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let out = self
            .sender
            .request(attempt, Method::DELETE, url, Bytes::new(), None, JSON)?;
        match self.sender.exchange(out, attempt, MAX_RESPONSE_BYTES).await {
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
            let bucket = d.provider_params.get(PARAM_BUCKET).map(String::as_str);
            retrieved_results(&bytes, bucket, limit)?
        };
        Ok((page(&query, results), search_usage()))
    }

    async fn file_import(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, CreateFileRequest>,
    ) -> Result<Created<VectorStoreFile>, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let request = &call.request;
        if request.attributes.is_some() || !request.extra.is_empty() {
            return Err(bad_request());
        }
        let (size, overlap) = chunking(request.chunking_strategy.as_ref())?;
        let object = crate::files::object_of(&request.file_id)?;
        let corpus = reference_id(store)?;
        let body = import_body(&uri(bucket_of(d)?, object), size, overlap);
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = endpoint(
            d.base_url,
            &format!("{}/ragFiles:import", corpus_path(d, corpus)?),
            None,
        );
        let attempt = Attempt::of(&call);
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        serde_json::from_slice::<Named>(&bytes).map_err(|_| malformed())?;
        Ok(Created {
            reference: ProviderResourceRef::new(object),
            view: file_view(object, "in_progress", Nullable::Absent),
        })
    }

    /// The RAG file of `corpus` imported from `gcs_uri`, looked up over at most
    /// [`MAX_RAG_FILE_PAGES`] pages of the corpus's files.
    async fn rag_file(
        &self,
        attempt: &Attempt<'_>,
        d: &DeploymentView<'_>,
        corpus: &str,
        gcs_uri: &str,
    ) -> Result<Option<RagFile>, UpstreamError> {
        let base = endpoint(
            d.base_url,
            &format!("{}/ragFiles", corpus_path(d, corpus)?),
            None,
        );
        let mut token: Option<String> = None;
        for _ in 0..MAX_RAG_FILE_PAGES {
            let mut url = base.clone();
            {
                let mut query = url.query_pairs_mut();
                query.append_pair("pageSize", RAG_FILES_PAGE);
                if let Some(token) = token.as_deref() {
                    query.append_pair("pageToken", token);
                }
            }
            let out = self
                .sender
                .request(attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
            let bytes = self
                .sender
                .exchange(out, attempt, MAX_RESPONSE_BYTES)
                .await?;
            let listed: RagFiles = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
            let found = listed.files.into_iter().find(|file| {
                file.gcs_source
                    .as_ref()
                    .is_some_and(|source| source.uris.iter().any(|u| u == gcs_uri))
            });
            if found.is_some() {
                return Ok(found);
            }
            match listed.next_page_token.filter(|t| !t.is_empty()) {
                Some(next) if next.len() <= MAX_TOKEN_BYTES => token = Some(next),
                Some(_) => return Err(malformed()),
                None => return Ok(None),
            }
        }
        tracing::warn!(corpus, "vertex_rag_file_listing_page_limit");
        Ok(None)
    }

    async fn file_get(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        store: &ProviderResourceRef,
        file: &ProviderResourceRef,
    ) -> Result<VectorStoreFile, UpstreamError> {
        self.pinned(d.base_url)?;
        if search_deployment(d) {
            return Err(bad_request());
        }
        let object = crate::files::object_of(file.expose())?;
        let corpus = reference_id(store)?;
        let gcs_uri = uri(bucket_of(d)?, object);
        let attempt = Attempt::bare(d, credentials);
        match self.rag_file(&attempt, d, corpus, &gcs_uri).await? {
            Some(found) => Ok(rag_file_view(object, &found)),
            None => Err(not_found()),
        }
    }

    async fn file_delete(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        store: &ProviderResourceRef,
        file: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        self.pinned(d.base_url)?;
        if search_deployment(d) {
            return Err(bad_request());
        }
        let object = crate::files::object_of(file.expose())?;
        let corpus = reference_id(store)?;
        let gcs_uri = uri(bucket_of(d)?, object);
        let attempt = Attempt::bare(d, credentials);
        let Some(found) = self.rag_file(&attempt, d, corpus, &gcs_uri).await? else {
            return Ok(DeleteOutcome::AlreadyGone);
        };
        let id = rag_file_id(&found.name, corpus)?;
        let path = format!("{}/ragFiles/{id}", corpus_path(d, corpus)?);
        self.delete_at(&attempt, &endpoint(d.base_url, &path, None))
            .await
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
        store: &'a ProviderResourceRef,
        call: Call<'a, CreateFileRequest>,
    ) -> ProviderFuture<'a, Created<VectorStoreFile>> {
        if search_deployment(call.deployment) {
            return ingest_refused();
        }
        Box::pin(self.file_import(store, call))
    }

    fn get_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStoreFile> {
        Box::pin(self.file_get(d, c, store, file))
    }

    fn delete_file_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        file: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.file_delete(d, c, store, file))
    }

    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.store_search(store, call))
    }
}
