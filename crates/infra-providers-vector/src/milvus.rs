//! Milvus (and Zilliz Cloud) vector search over the v2 REST API: `POST
//! {base}/v2/vectordb/entities/search` with a bearer key, the collection the deployment names and
//! the vector the gateway computed. The vector field and the text field are the deployment's
//! (`milvus_anns_field`, `milvus_text_field`): the Python reference sends a fixed demo field name,
//! which no real collection carries. A client may narrow the search with Milvus's own `filter`,
//! `outputFields`, `searchParams` and `consistencyLevel` (the reference's optional parameters
//! that keep the search on the same collection); the result count is `max_num_results`, and every
//! other field is refused. A Milvus answer carries its own `code`: one that is not 0 is a failure,
//! whatever the HTTP status said.

use http::HeaderMap;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::vector_search::{
    authorized, bearer, capabilities, checked_vector, exchange, hit, json_post, malformed,
    max_results, misconfigured, named_param, only, page, reference_name, refused, search_usage,
    valid_name, vector_required,
};
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider, ProviderId,
    ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::VectorDeps;

pub const PROVIDER_ID: &str = "milvus";
/// Deployment parameter: the vector field searched.
pub const PARAM_ANNS_FIELD: &str = "milvus_anns_field";
/// Deployment parameter: the field holding the text of a hit.
pub const PARAM_TEXT_FIELD: &str = "milvus_text_field";
/// Deployment parameter: the database of the collection (Milvus's default when unset).
pub const PARAM_DB_NAME: &str = "milvus_db_name";
/// Deployment parameter: the partitions searched, comma-separated (all when unset).
pub const PARAM_PARTITION_NAMES: &str = "milvus_partition_names";
/// The parameters a store cannot be registered without.
pub const REQUIRED: [&str; 2] = [PARAM_ANNS_FIELD, PARAM_TEXT_FIELD];
/// The Milvus fields a client may set on a search.
const CLIENT_FIELDS: [&str; 4] = ["filter", "outputFields", "searchParams", "consistencyLevel"];
const MAX_FILTER_CHARS: usize = 4096;
const MAX_OUTPUT_FIELDS: usize = 64;
const CONSISTENCY_LEVELS: [&str; 4] = ["Strong", "Bounded", "Session", "Eventually"];
const SEARCH_PATH: [&str; 4] = ["v2", "vectordb", "entities", "search"];
/// Fields of a hit that are neither its text nor an attribute.
const SYSTEM_FIELDS: [&str; 3] = ["id", "content", "distance"];

/// The Milvus vector store adapter.
pub struct MilvusAdapter {
    sender: Sender,
}

impl MilvusAdapter {
    pub fn new(deps: &VectorDeps) -> MilvusAdapter {
        MilvusAdapter {
            sender: crate::sender(deps),
        }
    }
}

fn search_url(base: &Url) -> Result<Url, UpstreamError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| misconfigured("milvus endpoint"))?
        .pop_if_empty()
        .extend(SEARCH_PATH);
    Ok(url)
}

/// The partitions the deployment names, each a valid name.
fn partitions(raw: &str) -> Result<Vec<&str>, UpstreamError> {
    let names: Vec<&str> = raw.split(',').map(str::trim).collect();
    if names.iter().all(|name| valid_name(name)) {
        Ok(names)
    } else {
        Err(misconfigured(PARAM_PARTITION_NAMES))
    }
}

/// The client's Milvus fields, each checked: a filter expression of at most 4096 characters, at
/// most 64 output field names, a search parameter object and a known consistency level.
fn client_fields(request: &SearchRequest) -> Result<Map<String, Value>, UpstreamError> {
    let mut fields = Map::new();
    for (name, value) in &request.extra {
        let accepted = match (name.as_str(), value) {
            ("filter", Value::String(filter)) => filter.chars().count() <= MAX_FILTER_CHARS,
            ("outputFields", Value::Array(names)) => {
                names.len() <= MAX_OUTPUT_FIELDS
                    && names
                        .iter()
                        .all(|name| name.as_str().is_some_and(valid_name))
            }
            ("searchParams", Value::Object(_)) => true,
            ("consistencyLevel", Value::String(level)) => {
                CONSISTENCY_LEVELS.contains(&level.as_str())
            }
            _ => false,
        };
        if !accepted {
            tracing::debug!(field = %name, "milvus_search_field_refused");
            return Err(refused());
        }
        fields.insert(name.clone(), value.clone());
    }
    Ok(fields)
}

#[derive(Deserialize)]
struct Answer {
    #[serde(default)]
    code: Option<i64>,
    #[serde(default)]
    data: Vec<Map<String, Value>>,
}

/// Milvus's answer as a search page: the text field's string, the distance as the score and the
/// other fields as attributes. A `code` other than 0 fails the search.
fn answer_of(bytes: &[u8], query: &str, text_field: &str) -> Result<SearchResponse, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    })?;
    if let Some(code) = answer.code.filter(|code| *code != 0) {
        tracing::warn!(provider = PROVIDER_ID, code, "milvus_search_failed");
        return Err(UpstreamError {
            class: UpstreamErrorClass::Server,
            provider_code: Some(code.to_string()),
            ..malformed()
        });
    }
    let data = answer
        .data
        .into_iter()
        .map(|found| {
            let text = found
                .get(text_field)
                .and_then(Value::as_str)
                .map(str::to_owned);
            let score = found.get("distance").and_then(Value::as_f64);
            let attributes: Map<String, Value> = found
                .into_iter()
                .filter(|(key, _)| !SYSTEM_FIELDS.contains(&key.as_str()) && key != text_field)
                .collect();
            hit(None, None, score, text, Some(Value::Object(attributes)))
        })
        .collect();
    Ok(page(query, data))
}

impl MilvusAdapter {
    async fn search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let collection = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &CLIENT_FIELDS)?;
        let limit = max_results(request)?;
        let vector = checked_vector(&call.request.vector)?;
        let anns_field =
            named_param(d, PARAM_ANNS_FIELD)?.ok_or_else(|| misconfigured(PARAM_ANNS_FIELD))?;
        let text_field =
            named_param(d, PARAM_TEXT_FIELD)?.ok_or_else(|| misconfigured(PARAM_TEXT_FIELD))?;
        let mut body = client_fields(request)?;
        let mut output: Vec<Value> = body
            .remove("outputFields")
            .and_then(|fields| match fields {
                Value::Array(fields) => Some(fields),
                _ => None,
            })
            .unwrap_or_default();
        if !output
            .iter()
            .any(|field| field.as_str() == Some(text_field))
        {
            output.push(Value::String(text_field.to_owned()));
        }
        body.insert("collectionName".to_owned(), json!(collection));
        body.insert("data".to_owned(), json!([vector]));
        body.insert("annsField".to_owned(), json!(anns_field));
        body.insert("limit".to_owned(), json!(limit));
        body.insert("outputFields".to_owned(), Value::Array(output));
        if let Some(db) = named_param(d, PARAM_DB_NAME)? {
            body.insert("dbName".to_owned(), json!(db));
        }
        if let Some(raw) = d.provider_params.get(PARAM_PARTITION_NAMES) {
            body.insert("partitionNames".to_owned(), json!(partitions(raw)?));
        }
        let url = search_url(d.base_url)?;
        let mut headers = HeaderMap::new();
        authorized(&mut headers, call.credentials)?;
        let request = json_post(&url, headers, &Value::Object(body))?;
        let bytes = exchange(&self.sender, &call, request).await?;
        Ok((
            answer_of(&bytes, &call.request.text, text_field)?,
            search_usage(),
        ))
    }
}

impl Provider for MilvusAdapter {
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

impl CostBoundProvider for MilvusAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        crate::bound(d, req, price)
    }
}

search_only_vector_store!(MilvusAdapter, embeds: true, required: &REQUIRED, {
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
