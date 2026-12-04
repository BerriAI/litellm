//! OpenSearch k-NN search, on Amazon OpenSearch Service (`es`), OpenSearch Serverless (`aoss`)
//! or a self-managed cluster: `POST {base}/{index}/_search` with a `knn` query over the vector the
//! gateway computed, signed with the deployment's AWS identity (SigV4 only, as the Python
//! reference; an api key is refused). The signing service and region come from the endpoint's
//! host when it is an AWS endpoint, otherwise from the deployment's `region` parameter, which
//! must then be set: no region is ever guessed. A Serverless per-account endpoint is refused, as
//! it needs a collection header the gateway does not send. Filters, ranking options, query
//! rewriting and any extra field are refused.

use std::sync::Arc;
use std::time::SystemTime;

use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::vector_search::{
    aws_signed, capabilities, checked_vector, exchange, hit, json_post, malformed, max_results,
    misconfigured, named_param, only, page, reference_name, search_usage, vector_required,
};
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider, ProviderId,
    ProviderResourceRef, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use crate::VectorDeps;

pub const PROVIDER_ID: &str = "opensearch";
/// Deployment parameter: the document field holding the text (default `text`).
pub const PARAM_TEXT_FIELD: &str = "opensearch_text_field";
/// Deployment parameter: the `knn_vector` field searched (default `embedding`).
pub const PARAM_EMBEDDING_FIELD: &str = "opensearch_embedding_field";
/// Deployment parameter: the signing region of an endpoint whose host names none.
pub const PARAM_REGION: &str = "region";
const DEFAULT_TEXT_FIELD: &str = "text";
const DEFAULT_EMBEDDING_FIELD: &str = "embedding";
const SERVICE_SERVERLESS: &str = "aoss";
const SERVICE_MANAGED: &str = "es";
const FILENAME: &str = "filename";
const MAX_REGION_BYTES: usize = 32;
const CONTENT_SHA256: HeaderName = HeaderName::from_static("x-amz-content-sha256");

/// The OpenSearch vector store adapter.
pub struct OpenSearchAdapter {
    sender: Sender,
    clock: Arc<dyn Clock>,
}

impl OpenSearchAdapter {
    pub fn new(deps: &VectorDeps) -> OpenSearchAdapter {
        OpenSearchAdapter {
            sender: crate::sender(deps),
            clock: Arc::clone(&deps.clock),
        }
    }
}

fn valid_region(region: &str) -> bool {
    !region.is_empty()
        && region.len() <= MAX_REGION_BYTES
        && region
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// The signing service and region an AWS endpoint host names:
/// `….{region}.{aoss|aoss-fips|es}.amazonaws.com[.cn]` or `….{aoss|aos}.{region}.on.aws`.
/// `None` for any other host.
pub fn aws_target(host: &str) -> Option<(&'static str, &str)> {
    let host = host.trim_end_matches('.');
    if let Some(rest) = host
        .strip_suffix(".amazonaws.com.cn")
        .or_else(|| host.strip_suffix(".amazonaws.com"))
    {
        let mut labels = rest.rsplit('.');
        let (service, region) = (labels.next()?, labels.next()?);
        labels.next()?;
        let service = match service {
            "aoss" | "aoss-fips" => SERVICE_SERVERLESS,
            "es" => SERVICE_MANAGED,
            _ => return None,
        };
        return valid_region(region).then_some((service, region));
    }
    let rest = host.strip_suffix(".on.aws")?;
    let mut labels = rest.rsplit('.');
    let (region, service) = (labels.next()?, labels.next()?);
    labels.next()?;
    let service = match service {
        "aoss" => SERVICE_SERVERLESS,
        "aos" => SERVICE_MANAGED,
        _ => return None,
    };
    valid_region(region).then_some((service, region))
}

/// The signing service and region of a deployment: the endpoint host's, else `es` in the
/// deployment's `region`. A Serverless per-account endpoint (a 12-digit first label) is refused.
fn signing_target<'a>(
    d: &'a DeploymentView<'_>,
) -> Result<(&'static str, &'a str), UpstreamError> {
    let host = d
        .base_url
        .host_str()
        .ok_or_else(|| misconfigured("opensearch endpoint"))?;
    match aws_target(host) {
        Some((service, region)) => {
            let first = host.split('.').next().unwrap_or_default();
            let per_account = first.len() == 12 && first.bytes().all(|byte| byte.is_ascii_digit());
            if service == SERVICE_SERVERLESS && per_account {
                return Err(misconfigured("opensearch serverless per-account endpoint"));
            }
            Ok((service, region))
        }
        None => match d.provider_params.get(PARAM_REGION).map(String::as_str) {
            Some(region) if valid_region(region) => Ok((SERVICE_MANAGED, region)),
            _ => Err(misconfigured(PARAM_REGION)),
        },
    }
}

/// `{base}/{index}/_search`, the index one percent-encoded segment.
fn search_url(base: &Url, index: &str) -> Result<Url, UpstreamError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| misconfigured("opensearch endpoint"))?
        .pop_if_empty()
        .extend([index, "_search"]);
    Ok(url)
}

#[derive(Deserialize)]
struct Hit {
    #[serde(rename = "_id")]
    id: String,
    #[serde(rename = "_score", default)]
    score: Option<f64>,
    #[serde(rename = "_source", default)]
    source: Map<String, Value>,
}

#[derive(Deserialize)]
struct Hits {
    hits: Vec<Hit>,
}

#[derive(Deserialize)]
struct Answer {
    hits: Hits,
}

/// The hits as a search page: the text field's string, `filename`, and the other scalar fields
/// as attributes (the text and vector fields left out).
fn answer_of(
    bytes: &[u8],
    query: &str,
    text_field: &str,
    embedding_field: &str,
) -> Result<SearchResponse, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    })?;
    let data = answer
        .hits
        .hits
        .into_iter()
        .map(|found| {
            let text = found
                .source
                .get(text_field)
                .and_then(Value::as_str)
                .map(str::to_owned);
            let filename = found
                .source
                .get(FILENAME)
                .and_then(Value::as_str)
                .map(str::to_owned);
            let attributes: Map<String, Value> = found
                .source
                .into_iter()
                .filter(|(key, value)| {
                    key != text_field
                        && key != embedding_field
                        && matches!(value, Value::String(_) | Value::Number(_) | Value::Bool(_))
                })
                .collect();
            hit(
                Some(found.id),
                filename,
                found.score,
                text,
                Some(Value::Object(attributes)),
            )
        })
        .collect();
    Ok(page(query, data))
}

impl OpenSearchAdapter {
    async fn search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let index = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &[])?;
        let k = max_results(request)?;
        let vector = checked_vector(&call.request.vector)?;
        let text_field = named_param(d, PARAM_TEXT_FIELD)?.unwrap_or(DEFAULT_TEXT_FIELD);
        let embedding_field =
            named_param(d, PARAM_EMBEDDING_FIELD)?.unwrap_or(DEFAULT_EMBEDDING_FIELD);
        let (service, region) = signing_target(d)?;
        let url = search_url(d.base_url, index)?;
        let body = json!({
            "size": k,
            "query": {"knn": {embedding_field: {"vector": vector, "k": k}}},
            "_source": {"excludes": [embedding_field]},
        });
        let mut request = json_post(&url, HeaderMap::new(), &body)?;
        let digest = hex::encode(Sha256::digest(request.body()));
        let digest = HeaderValue::from_str(&digest).map_err(|_| misconfigured("payload digest"))?;
        request.headers_mut().insert(CONTENT_SHA256, digest);
        let at = SystemTime::from(self.clock.now());
        aws_signed(&mut request, call.credentials, service, region, at).await?;
        let bytes = exchange(&self.sender, &call, request).await?;
        let answer = answer_of(&bytes, &call.request.text, text_field, embedding_field)?;
        Ok((answer, search_usage()))
    }
}

impl Provider for OpenSearchAdapter {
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

impl CostBoundProvider for OpenSearchAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        crate::bound(d, req, price)
    }
}

search_only_vector_store!(OpenSearchAdapter, embeds: true, required: &[], {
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
