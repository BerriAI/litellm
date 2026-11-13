//! Bedrock rerank (design §7.4.2 E-P5T21-1): the Agents for Amazon Bedrock runtime `Rerank`
//! operation (`POST /rerank`), signed with SigV4 service `bedrock` or a Bedrock API key. The
//! response carries no billed figure, so a call is billed in queries (up to 100 document chunks
//! of at most 500 tokens each) computed from the request, which is also the admission bound.

use bytes::Bytes;
use litellm_domain::cost::bound::Unboundable;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_core::bound::rerank_billed_documents;
use litellm_ports::provider::{
    Call, DeploymentView, RerankProvider, UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_protocol::rerank;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::transport::{ACCEPT_JSON, Attempt, agent_runtime_url, region_of, region_of_arn};
use crate::{MAX_RESPONSE_BYTES, check_params, malformed, refused, set_names};

const ACTION: &str = "rerank";
/// The SigV4 signing name of the Agents for Amazon Bedrock runtime.
pub(crate) const AGENT_SERVICE: &str = "bedrock";
const MAX_SOURCES: usize = 1000;
const QUERY_CHUNKS: u64 = 100;
/// Documents are cut into chunks of at most 500 tokens that include the query (Cohere models on
/// the Bedrock pricing page); bytes bound tokens from above.
const CHUNK_TOKENS: u64 = 500;
const MODEL_PREFIXES: [&str; 2] = ["amazon.rerank", "cohere.rerank"];
const SUPPORTED: [&str; 5] = ["model", "query", "documents", "top_n", "return_documents"];

pub(crate) fn serves(model: &str) -> bool {
    MODEL_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(prefix))
}

/// The queries a request is billed as: its document chunks, 100 to a query.
pub(crate) fn billed_queries(request: &rerank::Request) -> Result<u64, Unboundable> {
    let chunks = rerank_billed_documents(request, CHUNK_TOKENS)?;
    Ok(chunks.div_ceil(QUERY_CHUNKS).max(1))
}

pub(crate) fn partition_of(region: &str) -> &'static str {
    if region.starts_with("cn-") {
        "aws-cn"
    } else if region.starts_with("us-gov-") {
        "aws-us-gov"
    } else {
        "aws"
    }
}

fn model_arn(model: &str, region: &str) -> Result<String, UpstreamError> {
    if model.starts_with("arn:") {
        return (region_of_arn(model) == Some(region))
            .then(|| model.to_owned())
            .ok_or_else(|| refused(UpstreamErrorClass::BadRequest));
    }
    Ok(format!(
        "arn:{}:bedrock:{region}::foundation-model/{model}",
        partition_of(region)
    ))
}

fn source(document: &Value) -> Result<Value, UpstreamError> {
    let text = |text: &str| json!({"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": text}}});
    match document {
        Value::String(value) => Ok(text(value)),
        Value::Object(fields) => match (fields.len(), fields.get("text")) {
            (1, Some(Value::String(value))) => Ok(text(value)),
            _ => Ok(json!({
                "type": "INLINE",
                "inlineDocumentSource": {"type": "JSON", "jsonDocument": document}
            })),
        },
        _ => Err(refused(UpstreamErrorClass::BadRequest)),
    }
}

fn present(request: &rerank::Request) -> Vec<String> {
    set_names(
        &[
            ("top_n", request.top_n.is_some()),
            ("return_documents", request.return_documents.is_some()),
            ("rank_fields", request.rank_fields.is_some()),
            ("max_chunks_per_doc", request.max_chunks_per_doc.is_some()),
            ("max_tokens_per_doc", request.max_tokens_per_doc.is_some()),
        ],
        request.extra.keys(),
    )
}

fn wire_request(
    request: &rerank::Request,
    model: &str,
    region: &str,
) -> Result<Vec<u8>, UpstreamError> {
    let sources = request
        .documents
        .iter()
        .map(source)
        .collect::<Result<Vec<_>, _>>()?;
    if sources.is_empty() || sources.len() > MAX_SOURCES {
        return Err(refused(UpstreamErrorClass::BadRequest));
    }
    let wanted = match request.top_n {
        Some(0) => return Err(refused(UpstreamErrorClass::BadRequest)),
        Some(top) => usize::try_from(top).unwrap_or(usize::MAX),
        None => sources.len(),
    };
    let body = json!({
        "queries": [{"type": "TEXT", "textQuery": {"text": request.query}}],
        "sources": sources,
        "rerankingConfiguration": {
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {"modelArn": model_arn(model, region)?},
                "numberOfResults": wanted.min(sources.len())
            }
        }
    });
    serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))
}

#[derive(Deserialize)]
struct Wire {
    results: Vec<Item>,
    #[serde(rename = "nextToken")]
    next_token: Option<String>,
}

#[derive(Deserialize)]
struct Item {
    index: u32,
    #[serde(rename = "relevanceScore")]
    relevance_score: f64,
    document: Option<WireDocument>,
}

#[derive(Deserialize)]
struct WireDocument {
    #[serde(rename = "textDocument")]
    text: Option<WireText>,
    #[serde(rename = "jsonDocument")]
    json: Option<Value>,
}

#[derive(Deserialize)]
struct WireText {
    text: String,
}

fn echoed(document: Option<WireDocument>) -> Option<Value> {
    let document = document?;
    document
        .text
        .map(|text| json!({"text": text.text}))
        .or(document.json)
}

fn response(bytes: &[u8], request: &rerank::Request) -> Result<rerank::Response, UpstreamError> {
    let wire: Wire = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    if wire.next_token.is_some() {
        tracing::debug!("bedrock_rerank_has_more_results_than_one_page");
    }
    let documents = request.documents.len();
    let echo = request.return_documents == Some(true);
    let results = wire
        .results
        .into_iter()
        .map(|item| {
            if usize::try_from(item.index).map_or(true, |index| index >= documents) {
                return Err(malformed());
            }
            Ok(rerank::RerankResult {
                index: item.index,
                relevance_score: item.relevance_score,
                document: echo.then(|| echoed(item.document)).flatten(),
                extra: litellm_protocol::Extra::default(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rerank::Response {
        id: None,
        results,
        meta: None,
        extra: litellm_protocol::Extra::default(),
    })
}

pub(crate) fn usage(queries: u64) -> Usage {
    let mut usage = Usage {
        requests: 1,
        ..Usage::estimated()
    };
    usage
        .service
        .insert(ServiceUnit::RerankQueries, Quantity::from_u64(queries));
    usage
}

impl RerankProvider for crate::BedrockAdapter {
    fn rerank<'a>(&'a self, call: Call<'a, rerank::Request>) -> UnaryResult<'a, rerank::Response> {
        Box::pin(self.rerank_call(call))
    }
}

impl crate::BedrockAdapter {
    async fn rerank_call(
        &self,
        call: Call<'_, rerank::Request>,
    ) -> Result<(rerank::Response, Usage), UpstreamError> {
        let attempt = Attempt::of(&call);
        let d: &DeploymentView<'_> = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let request = call.request;
        if !serves(&model) {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let region = region_of(d, &model).ok_or_else(|| refused(UpstreamErrorClass::Server))?;
        let queries = billed_queries(&request).map_err(|unbounded| {
            tracing::debug!(reason = unbounded.reason, "bedrock_rerank_not_billable");
            refused(UpstreamErrorClass::BadRequest)
        })?;
        check_params(&SUPPORTED, &present(&request), d)?;
        let body = wire_request(&request, &model, &region)?;
        let url = agent_runtime_url(d.base_url, ACTION)?;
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
        Ok((response(&bytes, &request)?, usage(queries)))
    }
}
