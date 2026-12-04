//! Amazon S3 Vectors search (user ruling 2026-12-04 #24): `POST {endpoint}/QueryVectors` signed
//! with SigV4 service `s3vectors`, over the vector the gateway computed with the deployment's
//! embedding model, as the Python reference sends it. The store is the vector index the
//! deployment names, `bucket:index` or an index of the deployment's `vector_bucket_name`. The
//! endpoint is `https://s3vectors.{region}.api.aws` of the deployment's `region`: an
//! organization's deployment must name exactly that host, so its credential never goes elsewhere,
//! and a platform deployment may point at a private endpoint. A hit without
//! `metadata.source_text` is left out; its score is `1 - distance` within 0 to 1. Every write is
//! refused and the index is never touched.

use std::sync::Arc;
use std::time::SystemTime;

use http::HeaderMap;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::vector_search::{
    aws_signed, capabilities, checked_vector, exchange, hit, json_post, malformed, max_results,
    misconfigured, named_param, not_a_model_call, only, page, reference_name, search_usage,
    valid_name, vector_required,
};
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider, ProviderId,
    ProviderResourceRef, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::BedrockDeps;
use crate::transport::PARAM_REGION;

pub const PROVIDER_ID: &str = "s3_vectors";
/// Deployment parameter: the vector bucket of an index named without one.
pub const PARAM_VECTOR_BUCKET: &str = "vector_bucket_name";
/// The SigV4 signing name of S3 Vectors.
const SERVICE: &str = "s3vectors";
/// The results of a search that names no `max_num_results` (the reference's default).
const DEFAULT_TOP_K: u32 = 5;
const ACTION: &str = "QueryVectors";
const MAX_REGION_BYTES: usize = 32;

/// The S3 Vectors adapter.
pub struct S3VectorsAdapter {
    sender: Sender,
    clock: Arc<dyn Clock>,
}

impl S3VectorsAdapter {
    pub fn new(deps: &BedrockDeps) -> S3VectorsAdapter {
        S3VectorsAdapter {
            sender: crate::transport::sender(deps),
            clock: Arc::clone(&deps.clock),
        }
    }
}

fn region_of<'a>(d: &'a DeploymentView<'_>) -> Result<&'a str, UpstreamError> {
    match d.provider_params.get(PARAM_REGION).map(String::as_str) {
        Some(region)
            if !region.is_empty()
                && region.len() <= MAX_REGION_BYTES
                && region.bytes().all(|byte| {
                    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                }) =>
        {
            Ok(region)
        }
        _ => Err(misconfigured(PARAM_REGION)),
    }
}

/// `{endpoint}/QueryVectors`. An organization's endpoint must be the official host of the
/// region over https with no port, path or userinfo.
fn query_url(d: &DeploymentView<'_>, region: &str) -> Result<Url, UpstreamError> {
    let base = d.base_url;
    if d.row.owner_org.is_some() {
        let official = format!("s3vectors.{region}.api.aws");
        let exact = base.scheme() == "https"
            && base.host_str() == Some(official.as_str())
            && base.port().is_none()
            && base.username().is_empty()
            && base.password().is_none()
            && matches!(base.path(), "" | "/")
            && base.query().is_none();
        if !exact {
            return Err(misconfigured("s3 vectors endpoint"));
        }
    }
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| misconfigured("s3 vectors endpoint"))?
        .pop_if_empty()
        .push(ACTION);
    Ok(url)
}

/// The bucket and index of a store: `bucket:index`, or the index of the deployment's bucket.
fn target<'a>(
    store: &'a str,
    d: &'a DeploymentView<'_>,
) -> Result<(&'a str, &'a str), UpstreamError> {
    let (bucket, index) = match store.split_once(':') {
        Some((bucket, index)) => (bucket, index),
        None => (
            named_param(d, PARAM_VECTOR_BUCKET)?
                .ok_or_else(|| misconfigured(PARAM_VECTOR_BUCKET))?,
            store,
        ),
    };
    if valid_name(bucket) && valid_name(index) && !index.contains(':') {
        Ok((bucket, index))
    } else {
        Err(misconfigured("s3 vectors index"))
    }
}

#[derive(Deserialize)]
struct Found {
    #[serde(default)]
    distance: Option<f64>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
struct Answer {
    #[serde(default)]
    vectors: Vec<Found>,
}

fn chunk_label(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => "0".to_owned(),
    }
}

/// The vectors found as a search page: the ones carrying `metadata.source_text`, with the
/// metadata as attributes.
fn answer_of(bytes: &[u8], query: &str) -> Result<SearchResponse, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    })?;
    let data = answer
        .vectors
        .into_iter()
        .filter_map(|found| {
            let metadata = found.metadata.unwrap_or_default();
            let text = metadata
                .get("source_text")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())?
                .to_owned();
            let chunk = chunk_label(metadata.get("chunk_index"));
            let filename = metadata
                .get("filename")
                .and_then(Value::as_str)
                .map_or_else(|| format!("document-{chunk}"), str::to_owned);
            let score = found
                .distance
                .map(|distance| (1.0 - distance).clamp(0.0, 1.0));
            Some(hit(
                Some(format!("s3-vectors-chunk-{chunk}")),
                Some(filename),
                score,
                Some(text),
                Some(Value::Object(metadata)),
            ))
        })
        .collect();
    Ok(page(query, data))
}

impl S3VectorsAdapter {
    async fn search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let name = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &[])?;
        let top_k = match request.max_num_results {
            None => DEFAULT_TOP_K,
            Some(_) => max_results(request)?,
        };
        let vector = checked_vector(&call.request.vector)?;
        let (bucket, index) = target(name, d)?;
        let region = region_of(d)?;
        let url = query_url(d, region)?;
        let body = json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": {"float32": vector},
            "topK": top_k,
            "returnDistance": true,
            "returnMetadata": true,
        });
        let mut request = json_post(&url, HeaderMap::new(), &body)?;
        let at = SystemTime::from(self.clock.now());
        aws_signed(&mut request, call.credentials, SERVICE, region, at).await?;
        let bytes = exchange(&self.sender, &call, request).await?;
        Ok((answer_of(&bytes, &call.request.text)?, search_usage()))
    }
}

impl Provider for S3VectorsAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        capabilities()
    }

    /// Every request is signed with an AWS identity; a stored api key is a configuration error.
    fn takes_stored_api_key(&self) -> bool {
        false
    }
}

impl CostBoundProvider for S3VectorsAdapter {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(not_a_model_call())
    }
}

search_only_vector_store!(S3VectorsAdapter, embeds: true, required: &[PARAM_REGION], {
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
