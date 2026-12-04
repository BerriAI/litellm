//! MongoDB Atlas Vector Search through the MongoDB search sidecar (the Python reference's BETA
//! sidecar): `POST {base}/v1/vector_stores/{index}/search` with a bearer key and the query vector
//! the gateway computed, answered with an OpenAI-shaped search page that is validated strictly.
//! The sidecar is reached over HTTPS, or plain HTTP to a loopback IP only, never with userinfo, a
//! query or a fragment in its address. Filters, ranking options, query rewriting and any extra
//! field are refused.

use http::HeaderMap;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::vector_search::{
    authorized, bearer, capabilities, checked_vector, exchange, hit, json_post, malformed,
    max_results, misconfigured, named_param, only, page, reference_name, search_usage,
    vector_required,
};
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider, ProviderId,
    ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::json;
use url::{Host, Url};

use crate::VectorDeps;

pub const PROVIDER_ID: &str = "mongodb";
/// Deployment parameter: the database of the collection.
pub const PARAM_DATABASE: &str = "mongodb_database";
/// Deployment parameter: the collection the index covers.
pub const PARAM_COLLECTION: &str = "mongodb_collection";
/// Deployment parameter: the document field holding the text (default `text`).
pub const PARAM_TEXT_FIELD: &str = "mongodb_text_field";
/// Deployment parameter: the document field holding the vectors (default `embedding`).
pub const PARAM_EMBEDDING_FIELD: &str = "mongodb_embedding_field";
/// Deployment parameter: the candidates the index considers, from the result count to 10000.
pub const PARAM_NUM_CANDIDATES: &str = "mongodb_num_candidates";
/// The parameters a store cannot be registered without.
pub const REQUIRED: [&str; 2] = [PARAM_DATABASE, PARAM_COLLECTION];
const DEFAULT_TEXT_FIELD: &str = "text";
const DEFAULT_EMBEDDING_FIELD: &str = "embedding";
const CANDIDATES_PER_RESULT: u32 = 10;
const MIN_CANDIDATES: u32 = 100;
const MAX_CANDIDATES: u32 = 10_000;

/// The MongoDB vector store adapter.
pub struct MongoDbAdapter {
    sender: Sender,
}

impl MongoDbAdapter {
    pub fn new(deps: &VectorDeps) -> MongoDbAdapter {
        MongoDbAdapter {
            sender: crate::sender(deps),
        }
    }
}

/// The candidates of a search of `limit` results: the configured count, which must lie between
/// `limit` and 10000, or ten per result within 100 to 10000.
fn num_candidates(limit: u32, configured: Option<&String>) -> Result<u32, UpstreamError> {
    match configured {
        None => Ok(limit
            .saturating_mul(CANDIDATES_PER_RESULT)
            .clamp(MIN_CANDIDATES, MAX_CANDIDATES)),
        Some(raw) => match raw.trim().parse::<u32>() {
            Ok(count) if (limit..=MAX_CANDIDATES).contains(&count) => Ok(count),
            _ => Err(misconfigured(PARAM_NUM_CANDIDATES)),
        },
    }
}

/// The sidecar's address: HTTPS, or HTTP to a loopback IP; no userinfo, query or fragment.
fn sidecar_base(base: &Url) -> Result<&Url, UpstreamError> {
    let loopback = match base.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        _ => false,
    };
    let scheme_ok = base.scheme() == "https" || (base.scheme() == "http" && loopback);
    if !scheme_ok
        || !base.username().is_empty()
        || base.password().is_some()
        || base.query().is_some()
        || base.fragment().is_some()
    {
        return Err(misconfigured("mongodb sidecar base url"));
    }
    Ok(base)
}

/// `{base}/v1/vector_stores/{index}/search`, the index one percent-encoded segment.
fn search_url(base: &Url, index: &str) -> Result<Url, UpstreamError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| misconfigured("mongodb sidecar base url"))?
        .pop_if_empty()
        .extend(["v1", "vector_stores", index, "search"]);
    Ok(url)
}

#[derive(Deserialize)]
enum PageObject {
    #[serde(rename = "vector_store.search_results.page")]
    Page,
}

#[derive(Deserialize)]
enum ContentKind {
    #[serde(rename = "text")]
    Text,
}

#[derive(Deserialize)]
struct SidecarContent {
    #[serde(rename = "type")]
    _kind: ContentKind,
    text: String,
}

#[derive(Deserialize)]
struct SidecarHit {
    score: Option<f64>,
    content: Vec<SidecarContent>,
    file_id: Option<String>,
    filename: Option<String>,
}

#[derive(Deserialize)]
struct SidecarPage {
    #[serde(rename = "object")]
    _object: PageObject,
    #[serde(rename = "search_query")]
    _search_query: String,
    data: Vec<SidecarHit>,
}

/// The sidecar's answer, strictly in the protocol's shape; anything else fails closed.
fn answer_of(bytes: &[u8], query: &str) -> Result<SearchResponse, UpstreamError> {
    let sidecar: SidecarPage = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    })?;
    let data = sidecar
        .data
        .into_iter()
        .map(|found| {
            hit(
                found.file_id,
                found.filename,
                found.score,
                found.content.into_iter().map(|content| content.text),
                None,
            )
        })
        .collect();
    Ok(page(query, data))
}

impl MongoDbAdapter {
    async fn search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let index = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &[])?;
        let limit = max_results(request)?;
        let vector = checked_vector(&call.request.vector)?;
        let database =
            named_param(d, PARAM_DATABASE)?.ok_or_else(|| misconfigured(PARAM_DATABASE))?;
        let collection =
            named_param(d, PARAM_COLLECTION)?.ok_or_else(|| misconfigured(PARAM_COLLECTION))?;
        let text_field = named_param(d, PARAM_TEXT_FIELD)?.unwrap_or(DEFAULT_TEXT_FIELD);
        let embedding_field =
            named_param(d, PARAM_EMBEDDING_FIELD)?.unwrap_or(DEFAULT_EMBEDDING_FIELD);
        let candidates = num_candidates(limit, d.provider_params.get(PARAM_NUM_CANDIDATES))?;
        let url = search_url(sidecar_base(d.base_url)?, index)?;
        let mut headers = HeaderMap::new();
        authorized(&mut headers, call.credentials)?;
        let timeout_ms = u64::try_from(call.timeouts.total_non_stream.as_millis())
            .unwrap_or(u64::MAX)
            .max(1);
        let body = json!({
            "query": call.request.text,
            "query_vector": vector,
            "mongodb_database": database,
            "mongodb_collection": collection,
            "mongodb_embedding_field": embedding_field,
            "mongodb_text_field": text_field,
            "mongodb_num_candidates": candidates,
            "max_num_results": limit,
            "timeout_ms": timeout_ms,
        });
        let bytes = exchange(&self.sender, &call, json_post(&url, headers, &body)?).await?;
        Ok((answer_of(&bytes, &call.request.text)?, search_usage()))
    }
}

impl Provider for MongoDbAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        capabilities()
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        bearer(key)
    }
}

impl CostBoundProvider for MongoDbAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        crate::bound(d, req, price)
    }
}

search_only_vector_store!(MongoDbAdapter, embeds: true, required: &REQUIRED, {
    fn searches_by_vector(&self) -> bool {
        true
    }

    fn search_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        vector_required()
    }

    fn search_vector_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, VectorQuery>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.search(store, call))
    }
});
