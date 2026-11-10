//! Embeddings of the Gemini API (`models/{model}:batchEmbedContents`) and of Vertex AI
//! (`publishers/google/models/{model}:predict`), design §7.3.8. Both take text inputs only. A
//! model that cannot embed an input longer than its window fails the call instead of being
//! silently truncated (`autoTruncate: false`).

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::provider::{DeploymentView, ParamMatrix, UpstreamError};
use litellm_protocol::{Extra, embeddings};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, Sender, malformed, refused, unexpressible};

const OBJECT_LIST: &str = "list";
const OBJECT_EMBEDDING: &str = "embedding";
const MAX_TASK_TYPE_BYTES: usize = 64;
const FORWARDED: [&str; 3] = ["dimensions", "encoding_format", "task_type"];
const GATEWAY_LEVEL: [&str; 1] = ["user"];

/// Which of the two embeddings APIs a call goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    Gemini,
    Vertex,
}

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: FORWARDED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

/// Refuses an unsupported parameter under the `reject` policy; under `drop` it is not forwarded.
fn check_params(req: &embeddings::Request, d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let names: Vec<&str> = [
        ("dimensions", req.dimensions.is_some()),
        ("encoding_format", req.encoding_format.is_some()),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name)
    .chain(req.extra.keys().map(String::as_str))
    .filter(|name| !GATEWAY_LEVEL.contains(name))
    .collect();
    matrix()
        .check(&names, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "google_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

/// The text inputs of a request; token inputs cannot be expressed to either API.
fn texts(input: &embeddings::Input) -> Result<Vec<&str>, UpstreamError> {
    let texts = match input {
        embeddings::Input::Text(text) => vec![text.as_str()],
        embeddings::Input::Texts(texts) => texts.iter().map(String::as_str).collect(),
        embeddings::Input::Tokens(_) | embeddings::Input::TokenArrays(_) => {
            return Err(unexpressible("embeddings_token_input"));
        }
    };
    if texts.is_empty() {
        return Err(unexpressible("embeddings_empty_input"));
    }
    Ok(texts)
}

/// `task_type` (`RETRIEVAL_QUERY`, ...), the one embeddings parameter OpenAI has no name for.
fn task_type(extra: &Extra) -> Result<Option<&str>, UpstreamError> {
    extra
        .get("task_type")
        .map(|value| {
            value
                .as_str()
                .filter(|task| {
                    !task.is_empty()
                        && task.len() <= MAX_TASK_TYPE_BYTES
                        && task.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
                })
                .ok_or_else(|| unexpressible("task_type"))
        })
        .transpose()
}

#[derive(Serialize)]
struct TextPart<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct GeminiContent<'a> {
    parts: [TextPart<'a>; 1],
}

#[derive(Serialize)]
struct GeminiItem<'a> {
    model: String,
    content: GeminiContent<'a>,
    #[serde(rename = "taskType", skip_serializing_if = "Option::is_none")]
    task_type: Option<&'a str>,
    #[serde(
        rename = "outputDimensionality",
        skip_serializing_if = "Option::is_none"
    )]
    dimensions: Option<u32>,
}

#[derive(Serialize)]
struct GeminiBatch<'a> {
    requests: Vec<GeminiItem<'a>>,
}

#[derive(Serialize)]
struct VertexInstance<'a> {
    content: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    task_type: Option<&'a str>,
}

#[derive(Serialize)]
struct VertexParameters {
    #[serde(rename = "autoTruncate")]
    auto_truncate: bool,
    #[serde(
        rename = "outputDimensionality",
        skip_serializing_if = "Option::is_none"
    )]
    dimensions: Option<u32>,
}

#[derive(Serialize)]
struct VertexBody<'a> {
    instances: Vec<VertexInstance<'a>>,
    parameters: VertexParameters,
}

fn encode<B: Serialize>(body: &B) -> Result<Bytes, UpstreamError> {
    serde_json::to_vec(body)
        .map(Bytes::from)
        .map_err(|_| refused(UpstreamErrorClass::Server))
}

/// The `batchEmbedContents` body of `req` and the number of inputs it carries.
pub fn gemini_body(
    req: &embeddings::Request,
    model: &str,
) -> Result<(Bytes, usize), UpstreamError> {
    let texts = texts(&req.input)?;
    let task = task_type(&req.extra)?;
    let count = texts.len();
    let requests = texts
        .into_iter()
        .map(|text| GeminiItem {
            model: format!("models/{model}"),
            content: GeminiContent {
                parts: [TextPart { text }],
            },
            task_type: task,
            dimensions: req.dimensions,
        })
        .collect();
    Ok((encode(&GeminiBatch { requests })?, count))
}

/// The `predict` body of `req` and the number of inputs it carries.
pub fn vertex_body(req: &embeddings::Request) -> Result<(Bytes, usize), UpstreamError> {
    let texts = texts(&req.input)?;
    let task = task_type(&req.extra)?;
    let count = texts.len();
    let instances = texts
        .into_iter()
        .map(|content| VertexInstance {
            content,
            task_type: task,
        })
        .collect();
    let body = VertexBody {
        instances,
        parameters: VertexParameters {
            auto_truncate: false,
            dimensions: req.dimensions,
        },
    };
    Ok((encode(&body)?, count))
}

#[derive(Deserialize)]
struct GeminiVector {
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct GeminiUsage {
    #[serde(default, alias = "prompt_token_count", rename = "promptTokenCount")]
    prompt_token_count: Option<u64>,
}

#[derive(Deserialize)]
struct GeminiReply {
    embeddings: Vec<GeminiVector>,
    #[serde(default, alias = "usage_metadata", rename = "usageMetadata")]
    usage_metadata: Option<GeminiUsage>,
}

#[derive(Deserialize)]
struct Statistics {
    #[serde(default, alias = "tokenCount")]
    token_count: Option<u64>,
}

#[derive(Deserialize)]
struct VertexEmbedding {
    values: Vec<f64>,
    #[serde(default)]
    statistics: Option<Statistics>,
}

#[derive(Deserialize)]
struct Prediction {
    embeddings: VertexEmbedding,
}

#[derive(Deserialize)]
struct VertexReply {
    predictions: Vec<Prediction>,
}

/// The little-endian `f32`s of `vector`, base64 encoded (`encoding_format = base64`).
fn base64_vector(vector: &[f64]) -> String {
    let bytes: Vec<u8> = vector
        .iter()
        .flat_map(|value| (*value as f32).to_le_bytes())
        .collect();
    STANDARD.encode(bytes)
}

fn upstream_usage(prompt_tokens: Option<u64>) -> Usage {
    prompt_tokens.map_or_else(Usage::estimated, |input| Usage {
        input_uncached: input,
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    })
}

fn response_of(
    vectors: Vec<Vec<f64>>,
    model: &str,
    prompt_tokens: Option<u64>,
    base64: bool,
) -> (embeddings::Response, Usage) {
    let data = vectors
        .into_iter()
        .zip(0u32..)
        .map(|(vector, index)| embeddings::Embedding {
            object: OBJECT_EMBEDDING.to_owned(),
            index,
            embedding: if base64 {
                embeddings::Vector::Base64(base64_vector(&vector))
            } else {
                embeddings::Vector::Floats(vector)
            },
            extra: Extra::new(),
        })
        .collect();
    let response = embeddings::Response {
        object: OBJECT_LIST.to_owned(),
        data,
        model: model.to_owned(),
        usage: embeddings::Usage {
            prompt_tokens,
            total_tokens: prompt_tokens,
            extra: Extra::new(),
        },
        extra: Extra::new(),
    };
    (response, upstream_usage(prompt_tokens))
}

/// The vectors and usage of a `batchEmbedContents` answer to `count` inputs.
pub fn gemini_response(
    bytes: &[u8],
    model: &str,
    count: usize,
    base64: bool,
) -> Result<(embeddings::Response, Usage), UpstreamError> {
    let reply: GeminiReply = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    if reply.embeddings.len() != count {
        return Err(malformed());
    }
    let prompt = reply
        .usage_metadata
        .and_then(|usage| usage.prompt_token_count);
    let vectors = reply.embeddings.into_iter().map(|e| e.values).collect();
    Ok(response_of(vectors, model, prompt, base64))
}

/// The vectors and usage of a `predict` answer to `count` inputs; the usage is the sum of the
/// predictions' token counts, an estimate when any prediction has none.
pub fn vertex_response(
    bytes: &[u8],
    model: &str,
    count: usize,
    base64: bool,
) -> Result<(embeddings::Response, Usage), UpstreamError> {
    let reply: VertexReply = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    if reply.predictions.len() != count {
        return Err(malformed());
    }
    let prompt = reply
        .predictions
        .iter()
        .map(|p| p.embeddings.statistics.as_ref().and_then(|s| s.token_count))
        .try_fold(0u64, |sum, tokens| tokens.and_then(|t| sum.checked_add(t)));
    let vectors = reply
        .predictions
        .into_iter()
        .map(|p| p.embeddings.values)
        .collect();
    Ok(response_of(vectors, model, prompt, base64))
}

/// One embeddings call on `url`.
pub(crate) async fn run(
    sender: &Sender,
    attempt: &Attempt<'_>,
    flavor: Flavor,
    url: &Url,
    request: &embeddings::Request,
    model: &str,
) -> Result<(embeddings::Response, Usage), UpstreamError> {
    check_params(request, attempt.deployment)?;
    let (body, count) = match flavor {
        Flavor::Gemini => gemini_body(request, model)?,
        Flavor::Vertex => vertex_body(request)?,
    };
    let out = sender.post(attempt, url, body, JSON)?;
    let bytes = sender.exchange(out, attempt, MAX_RESPONSE_BYTES).await?;
    let base64 = request.encoding_format == Some(embeddings::EncodingFormat::Base64);
    match flavor {
        Flavor::Gemini => gemini_response(&bytes, model, count, base64),
        Flavor::Vertex => vertex_response(&bytes, model, count, base64),
    }
}
