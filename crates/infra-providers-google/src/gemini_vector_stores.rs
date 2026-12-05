//! Gemini File Search stores as vector stores (ruling 44), per the reference
//! `litellm/llms/gemini/vector_stores/transformation.py`:
//! - create: `POST {base}/v1beta/fileSearchStores` with the name as `displayName`; the store's
//!   resource name (`fileSearchStores/{id}`) is the provider reference;
//! - search: `POST {base}/v1beta/models/{model}:generateContent` with the query as the content
//!   and the `file_search` tool naming the store, where the model is the deployment's own; the
//!   results are the grounding chunks (`retrievedContext`) and then the grounding support
//!   segments not already listed.
//!
//! A view is the gateway's own (the reference reads none back); deleting a store deletes the
//! upstream store too (`DELETE {base}/v1beta/fileSearchStores/{id}`). Files are not attached
//! through the gateway and `filters` is refused: the reference's string rendering of a filter
//! object is not an OpenAI filter. A search is priced by the gateway from the deployment's
//! catalog entry (`input_cost_per_query`); a model without one is refused at admission.

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::vector_search::{
    hit, ingest_refused, max_results, only, page, query_text, search_usage, view_of,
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

use crate::gemini::GeminiAdapter;
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, malformed, misconfigured, refused};

const STORES_PATH: &str = "/v1beta/fileSearchStores";
const STORE_PREFIX: &str = "fileSearchStores/";
const MAX_STORE_ID_BYTES: usize = 64;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// The id of a store resource name `fileSearchStores/{id}`: 1 to 64 bytes of ASCII letters,
/// digits and `-`, never anything a path could be steered with.
pub fn store_id(name: &str) -> Option<&str> {
    let id = name.strip_prefix(STORE_PREFIX)?;
    let plain = !id.is_empty()
        && id.len() <= MAX_STORE_ID_BYTES
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
    plain.then_some(id)
}

/// The store a stored reference names, checked again before it is used.
fn reference_id(store: &ProviderResourceRef) -> Result<&str, UpstreamError> {
    store_id(store.expose()).ok_or_else(|| misconfigured("file_search_store_reference"))
}

fn store_url(base: &Url, store: &ProviderResourceRef) -> Result<Url, UpstreamError> {
    let id = reference_id(store)?;
    Ok(endpoint(base, &format!("{STORES_PATH}/{id}"), None))
}

/// The gateway's view of a store; an update changes the gateway row only, and a field that would
/// change the upstream store is refused.
fn updated(
    store: &ProviderResourceRef,
    request: &UpdateRequest,
) -> Result<VectorStore, UpstreamError> {
    if request.expires_after.is_some() || !request.extra.is_empty() {
        return Err(bad_request());
    }
    reference_id(store)?;
    Ok(view_of(store.expose(), request.name.clone()))
}

/// The create body: the name as `displayName`. Files, a chunking strategy, an expiry or any
/// other field would ask for an ingest the gateway does not perform, and are refused.
pub fn create_body(request: &CreateRequest) -> Result<Value, UpstreamError> {
    if request.file_ids.is_some()
        || request.chunking_strategy.is_some()
        || request.expires_after.is_some()
        || !request.extra.is_empty()
    {
        return Err(bad_request());
    }
    let mut body = Map::new();
    if let Some(name) = request.name.as_deref().filter(|name| !name.is_empty()) {
        body.insert("displayName".to_owned(), json!(name));
    }
    Ok(Value::Object(body))
}

#[derive(Deserialize)]
struct Store {
    name: String,
}

/// The store a create answered with; its resource name must be an addressable store.
pub fn created(bytes: &[u8], name: Option<String>) -> Result<Created<VectorStore>, UpstreamError> {
    let store: Store = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    store_id(&store.name).ok_or_else(malformed)?;
    Ok(Created {
        view: view_of(&store.name, name),
        reference: ProviderResourceRef::new(store.name),
    })
}

/// The `generateContent` body of a search: the query as the one content and the `file_search`
/// tool naming the store.
pub fn search_body(store: &str, query: &str) -> Value {
    json!({
        "contents": [{"parts": [{"text": query}]}],
        "tools": [{"file_search": {"file_search_store_names": [store]}}]
    })
}

#[derive(Deserialize)]
struct Answer {
    #[serde(default)]
    candidates: Vec<Candidate>,
}

#[derive(Deserialize)]
struct Candidate {
    #[serde(rename = "groundingMetadata", default)]
    grounding: Grounding,
}

#[derive(Deserialize, Default)]
struct Grounding {
    #[serde(rename = "groundingChunks", default)]
    chunks: Vec<Chunk>,
    #[serde(rename = "groundingSupports", default)]
    supports: Vec<Support>,
}

#[derive(Deserialize)]
struct Chunk {
    #[serde(rename = "retrievedContext")]
    retrieved: Option<Retrieved>,
}

#[derive(Deserialize)]
struct Retrieved {
    text: Option<String>,
    uri: Option<String>,
    title: Option<String>,
}

#[derive(Deserialize)]
struct Support {
    segment: Option<Segment>,
    #[serde(rename = "groundingChunkIndices", default)]
    indices: Vec<u64>,
    #[serde(rename = "confidenceScores", default)]
    scores: Vec<f64>,
}

#[derive(Deserialize)]
struct Segment {
    text: Option<String>,
}

fn first_text(result: &SearchResult) -> Option<&str> {
    result
        .content
        .as_ref()?
        .as_array()?
        .first()?
        .get("text")?
        .as_str()
}

/// The search results of a `generateContent` answer, at most `limit` of them: every retrieved
/// chunk, then every support segment whose text no earlier result holds (the reference's order).
pub fn search_results(bytes: &[u8], limit: u32) -> Result<Vec<SearchResult>, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let mut results: Vec<SearchResult> = Vec::new();
    for candidate in &answer.candidates {
        for retrieved in candidate
            .grounding
            .chunks
            .iter()
            .filter_map(|c| c.retrieved.as_ref())
        {
            let uri = retrieved.uri.clone().unwrap_or_default();
            let title = retrieved.title.clone().unwrap_or_default();
            results.push(hit(
                (!uri.is_empty()).then(|| uri.clone()),
                (!title.is_empty()).then(|| title.clone()),
                None,
                [retrieved.text.clone().unwrap_or_default()],
                Some(json!({"uri": uri, "title": title})),
            ));
        }
        for support in &candidate.grounding.supports {
            let Some(text) = support
                .segment
                .as_ref()
                .and_then(|segment| segment.text.clone())
                .filter(|text| !text.is_empty())
            else {
                continue;
            };
            if results
                .iter()
                .any(|result| first_text(result) == Some(&text))
            {
                continue;
            }
            results.push(hit(
                None,
                None,
                support.scores.first().copied(),
                [text],
                Some(json!({"grounding_chunk_indices": support.indices})),
            ));
        }
    }
    results.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
    Ok(results)
}

impl GeminiAdapter {
    async fn store_create(
        &self,
        call: Call<'_, CreateRequest>,
    ) -> Result<Created<VectorStore>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let body = create_body(&call.request)?;
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = endpoint(call.deployment.base_url, STORES_PATH, None);
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        created(&bytes, call.request.name.clone())
    }

    async fn store_delete(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        store: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = store_url(d.base_url, store)?;
        let out = self
            .sender
            .request(&attempt, Method::DELETE, &url, Bytes::new(), None, JSON)?;
        match self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await
        {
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
        let attempt = Attempt::of(&call);
        let request = &call.request;
        only(request, &[], &[])?;
        let limit = max_results(request)?;
        let query = query_text(request)?;
        reference_id(store)?;
        let model = upstream_model_of(d.row, d.captured_model);
        if !crate::is_path_token(&model) {
            return Err(misconfigured("gemini_model"));
        }
        let url = endpoint(
            d.base_url,
            &format!("/v1beta/models/{model}:generateContent"),
            None,
        );
        let body = serde_json::to_vec(&search_body(store.expose(), &query))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(&attempt, &url, Bytes::from(body), JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        Ok((page(&query, search_results(&bytes, limit)?), search_usage()))
    }
}

impl VectorStoresProvider for GeminiAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, CreateRequest>,
    ) -> ProviderFuture<'a, Created<VectorStore>> {
        Box::pin(self.store_create(call))
    }

    fn get_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, VectorStore> {
        let view = reference_id(store).map(|_| view_of(store.expose(), None));
        Box::pin(std::future::ready(view))
    }

    fn update_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
        request: &'a UpdateRequest,
    ) -> ProviderFuture<'a, VectorStore> {
        Box::pin(std::future::ready(updated(store, request)))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        store: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.store_delete(d, c, store))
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
