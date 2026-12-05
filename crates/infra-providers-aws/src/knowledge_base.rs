//! Bedrock Knowledge Bases as a search-only vector store (user ruling 2026-12-04 #25): the Agents
//! for Amazon Bedrock runtime `Retrieve` operation, `POST knowledgebases/{id}/retrieve`, signed
//! with SigV4 service `bedrock` or a Bedrock API key through the adapter's own endpoint and
//! credential rules (`transport`). The knowledge base embeds the query itself. The knowledge base
//! is the one the deployment names; nothing is ingested and the knowledge base is never changed.
//!
//! As in the Python reference, `max_num_results` is `numberOfResults` and `filters` is the
//! retrieval filter: a `{key, value, operator}` filter becomes `{<operator>: {key, value}}` with
//! the OpenAI operator names mapped to Bedrock's (`eq` is `equals`, `nin` is `notIn`, …), an
//! `and`/`or` list becomes `andAll`/`orAll` (one element is unwrapped, Bedrock wants two or
//! more), and a filter already in Bedrock's form is sent as it is once its shape is checked. An
//! operator Bedrock does not know is refused rather than passed on. `ranking_options`, query
//! rewriting and any other field (a client `retrievalConfiguration` or `userContext` among them)
//! are refused: a reranking model would be a charge the gateway never priced.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::vector_search::{
    hit, max_results, only, page, query_text, reference_name, search_usage,
};
use litellm_ports::provider::{
    Call, ProviderResourceRef, UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::rerank::AGENT_SERVICE;
use crate::transport::{ACCEPT_JSON, Attempt, agent_runtime_url, encode_segment};
use crate::{BedrockAdapter, MAX_RESPONSE_BYTES, malformed, refused};

const SOURCE_URI: &str = "x-amz-bedrock-kb-source-uri";
const CHUNK_ID: &str = "x-amz-bedrock-kb-chunk-id";
const DATA_SOURCE_ID: &str = "x-amz-bedrock-kb-data-source-id";
/// The OpenAI operator names and the Bedrock ones they stand for.
const OPENAI_OPERATORS: [(&str, &str); 8] = [
    ("eq", "equals"),
    ("ne", "notEquals"),
    ("gt", "greaterThan"),
    ("gte", "greaterThanOrEquals"),
    ("lt", "lessThan"),
    ("lte", "lessThanOrEquals"),
    ("in", "in"),
    ("nin", "notIn"),
];
/// Bedrock's own comparison operators.
const BEDROCK_OPERATORS: [&str; 11] = [
    "equals",
    "notEquals",
    "greaterThan",
    "greaterThanOrEquals",
    "lessThan",
    "lessThanOrEquals",
    "in",
    "notIn",
    "startsWith",
    "listContains",
    "stringContains",
];
const AND_ALL: &str = "andAll";
const OR_ALL: &str = "orAll";
/// How deep a Bedrock-form filter may nest `andAll`/`orAll`.
const MAX_FILTER_DEPTH: usize = 5;

fn filter_refused(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "bedrock_knowledge_base_filter_refused");
    refused(UpstreamErrorClass::BadRequest)
}

/// The Bedrock name of an operator: an OpenAI name mapped, a Bedrock name kept, anything else
/// refused.
fn bedrock_operator(operator: &str) -> Result<&'static str, UpstreamError> {
    OPENAI_OPERATORS
        .iter()
        .find(|(openai, _)| *openai == operator)
        .map(|(_, bedrock)| *bedrock)
        .or_else(|| {
            BEDROCK_OPERATORS
                .iter()
                .copied()
                .find(|name| *name == operator)
        })
        .ok_or_else(|| filter_refused("operator"))
}

/// `{key, value, operator}` as `{<bedrock operator>: {key, value}}`.
fn comparison(filter: &Value) -> Result<Value, UpstreamError> {
    let Some(fields) = filter.as_object() else {
        return Err(filter_refused("comparison"));
    };
    let operator = fields
        .get("operator")
        .and_then(Value::as_str)
        .ok_or_else(|| filter_refused("operator"))?;
    let key = fields
        .get("key")
        .and_then(Value::as_str)
        .ok_or_else(|| filter_refused("key"))?;
    let value = fields.get("value").ok_or_else(|| filter_refused("value"))?;
    let mut mapped = Map::new();
    mapped.insert(
        bedrock_operator(operator)?.to_owned(),
        json!({"key": key, "value": value}),
    );
    Ok(Value::Object(mapped))
}

/// An `and`/`or` list as `andAll`/`orAll`; a list of one is that one comparison.
fn combined(name: &'static str, filters: &Value) -> Result<Value, UpstreamError> {
    let Some(filters) = filters.as_array().filter(|filters| !filters.is_empty()) else {
        return Err(filter_refused("combination"));
    };
    if let [single] = filters.as_slice() {
        return comparison(single);
    }
    let mapped = filters
        .iter()
        .map(comparison)
        .collect::<Result<Vec<_>, _>>()?;
    let mut all = Map::new();
    all.insert(name.to_owned(), Value::Array(mapped));
    Ok(Value::Object(all))
}

/// A filter already in Bedrock's form: one operator or combination key, comparisons of a string
/// key, combinations of two or more filters, nested at most [`MAX_FILTER_DEPTH`] deep.
fn checked_bedrock_filter(filter: &Value, depth: usize) -> Result<(), UpstreamError> {
    let Some(fields) = filter.as_object() else {
        return Err(filter_refused("filter"));
    };
    let mut entries = fields.iter();
    let (Some((name, inner)), None) = (entries.next(), entries.next()) else {
        return Err(filter_refused("filter"));
    };
    if name == AND_ALL || name == OR_ALL {
        let Some(parts) = inner.as_array().filter(|parts| parts.len() >= 2) else {
            return Err(filter_refused("combination"));
        };
        if depth >= MAX_FILTER_DEPTH {
            return Err(filter_refused("depth"));
        }
        return parts
            .iter()
            .try_for_each(|part| checked_bedrock_filter(part, depth + 1));
    }
    let known = BEDROCK_OPERATORS.contains(&name.as_str());
    let shaped = inner.as_object().is_some_and(|comparison| {
        comparison.len() == 2
            && comparison.get("key").is_some_and(Value::is_string)
            && comparison.contains_key("value")
    });
    if known && shaped {
        Ok(())
    } else {
        Err(filter_refused("comparison"))
    }
}

/// The retrieval filter of the client's `filters`, mapped as the Python reference maps it.
fn retrieval_filter(filters: &Value) -> Result<Value, UpstreamError> {
    let Some(fields) = filters.as_object() else {
        return Err(filter_refused("filters"));
    };
    if fields.contains_key("operator") {
        return comparison(filters);
    }
    match (fields.get("and"), fields.get("or")) {
        (Some(and), None) => combined(AND_ALL, and),
        (None, Some(or)) => combined(OR_ALL, or),
        (Some(_), Some(_)) => Err(filter_refused("and and or")),
        (None, None) => {
            checked_bedrock_filter(filters, 0)?;
            Ok(filters.clone())
        }
    }
}

#[derive(Deserialize)]
struct Content {
    #[serde(default)]
    text: Option<String>,
}

#[derive(Deserialize)]
struct Retrieved {
    #[serde(default)]
    content: Option<Content>,
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
struct Answer {
    #[serde(rename = "retrievalResults", default)]
    retrieval_results: Vec<Retrieved>,
}

fn metadata_str<'a>(metadata: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    metadata
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
}

/// The file name of a source URI: its last path segment, else its host, else the URI.
fn filename_of(uri: &str) -> String {
    match url::Url::parse(uri) {
        Ok(parsed) => parsed
            .path_segments()
            .and_then(|mut segments| segments.next_back())
            .filter(|last| !last.is_empty())
            .or_else(|| parsed.host_str())
            .map_or_else(|| uri.to_owned(), str::to_owned),
        Err(_) => uri.to_owned(),
    }
}

/// The retrieval results as a search page; a result without text is left out.
fn answer_of(bytes: &[u8], query: &str) -> Result<SearchResponse, UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| {
        tracing::warn!(
            provider = crate::PROVIDER_ID,
            "vector_store_answer_unreadable"
        );
        malformed()
    })?;
    let data = answer
        .retrieval_results
        .into_iter()
        .filter_map(|found| {
            let text = found.content?.text?;
            let metadata = found.metadata.unwrap_or_default();
            let (file_id, filename) = match metadata_str(&metadata, SOURCE_URI) {
                Some(uri) => (uri.to_owned(), filename_of(uri)),
                None => (
                    format!(
                        "bedrock-kb-{}",
                        metadata_str(&metadata, CHUNK_ID).unwrap_or("unknown")
                    ),
                    format!(
                        "bedrock-kb-document-{}",
                        metadata_str(&metadata, DATA_SOURCE_ID).unwrap_or("unknown")
                    ),
                ),
            };
            Some(hit(
                Some(file_id),
                Some(filename),
                found.score,
                Some(text),
                Some(Value::Object(metadata)),
            ))
        })
        .collect();
    Ok(page(query, data))
}

impl BedrockAdapter {
    async fn retrieve(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, SearchRequest>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let attempt = Attempt::of(&call);
        let knowledge_base = reference_name(store)?;
        let request = &call.request;
        only(request, &["filters"], &[])?;
        let text = query_text(request)?;
        let mut search = Map::new();
        search.insert("numberOfResults".to_owned(), json!(max_results(request)?));
        if let Some(filters) = &request.filters {
            search.insert("filter".to_owned(), retrieval_filter(filters)?);
        }
        let body = json!({
            "retrievalQuery": {"text": text},
            "retrievalConfiguration": {"vectorSearchConfiguration": search},
        });
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let action = format!("knowledgebases/{}/retrieve", encode_segment(knowledge_base));
        let url = agent_runtime_url(call.deployment.base_url, &action)?;
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let out = self
            .outbound_to(
                &attempt,
                &url,
                AGENT_SERVICE,
                &model,
                Bytes::from(body),
                ACCEPT_JSON,
            )
            .await?;
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        Ok((answer_of(&bytes, &text)?, search_usage()))
    }
}

search_only_vector_store!(BedrockAdapter, embeds: false, required: &[], {
    fn search_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.retrieve(store, call))
    }
});
