//! Amazon Bedrock AgentCore runtimes as a chat provider (design §7.3.8, user ruling 28 of
//! 2026-12-04). The reference is the gateway's `litellm/llms/bedrock/chat/agentcore`: a chat
//! becomes `POST {endpoint}/runtimes/{runtime ARN}/invocations` with `{"prompt": <the last
//! message's text>}`, signed with SigV4 service `bedrock-agentcore` under the deployment's AWS
//! identity or carrying the deployment's key as a bearer.
//!
//! The runtime ARN is the deployment's upstream model (`agentcore/<arn>`), checked as the
//! `strands_decider` runtime is: a fixed ARN shape whose region agrees with the deployment's
//! `region` and with an official endpoint host. The session header is the gateway's (a fresh id
//! per request unless the operator pins `agentcore_runtime_session_id`); the client's
//! `runtimeUserId`, `qualifier`, session and multimodal options have no place in the request.
//!
//! The runtime answers JSON or an SSE body. JSON is read as the reference reads it: an A2A
//! JSON-RPC answer, `result.content[].text`, `response[].text`, or a `result`/`response` string;
//! anything else is malformed (the reference hands the raw JSON over, the gateway does not). An
//! SSE body is the text of its `contentBlockDelta` events, else of its final `message`, and the
//! tokens its `metadata.usage` reports. Billing follows
//! [`litellm_infra_providers_core::agent_chat`]: the reported tokens, else one request.
//!
//! The same provider serves search through an AgentCore Gateway web-search target, as the
//! reference `litellm/llms/bedrock/search/transformation.py` does: one MCP `tools/call` of the
//! connector tool [`SEARCH_TOOL`] posted to the tool's gateway URL (the tool's `api_base`, e.g.
//! `https://<gateway id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp`) with
//! `MCP-Protocol-Version: 2025-03-26`, signed with SigV4 service `bedrock-agentcore` for the
//! region of the gateway host, or carrying the tool's key as a bearer (a `CUSTOM_JWT` gateway). An
//! organization's tool reaches only an official gateway host over https. The request carries one
//! query of at most [`MAX_SEARCH_QUERY_CHARS`] characters and at most [`MAX_SEARCH_RESULTS`]
//! results ([`DEFAULT_SEARCH_RESULTS`] when it names none); several queries, a longer query, a
//! larger count and any other field are refused before anything is sent (the reference joins
//! several queries, truncates a long one and lets the caller name another tool of the gateway).
//! The answer is JSON or an SSE body; its JSON-RPC `error` and an `isError` result are failures,
//! and the results are the JSON lists of its text blocks, else of `structuredContent`. The
//! search caller bills one query at the search price of the catalog (design §8.23.9).

use std::sync::Arc;

use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::{HeaderName, HeaderValue, Method};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::adapter::BuildError;
use litellm_infra_providers_core::agent_chat::{
    Meta, ReportedTokens, TokenReports, bound, chat_response, check_params, last_text, one_chunk,
    usage_of,
};
use litellm_infra_providers_core::exchange::{malformed, sent_failure};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_ports::search::SearchProvider;
use litellm_protocol::a2a::result_text;
use litellm_protocol::{Extra, chat, search};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};

use crate::decider::{SERVICE, SESSION_HEADER, runtime_checked, session_id};
use crate::transport::{Attempt, Host, Wire, encode_segment};
use crate::{BedrockAdapter, BedrockDeps, MAX_RESPONSE_BYTES, PROVEN_ZERO, refused};

pub const PROVIDER_ID: &str = "agentcore";
const SESSION_PREFIX: &str = "litellm-session-";
const JSON: &str = "application/json";
const ACCEPT: &str = "application/json, text/event-stream";
const EVENT_STREAM: &str = "text/event-stream";
/// The MCP tool of a gateway web-search connector target (`<target>___<tool>`), the reference's
/// default.
pub const SEARCH_TOOL: &str = "web-search-tool___WebSearch";
/// The longest query the web-search connector takes, in characters.
pub const MAX_SEARCH_QUERY_CHARS: usize = 200;
/// The most results one search may ask for.
pub const MAX_SEARCH_RESULTS: u32 = 25;
/// The results a search asks for when the request names no count.
pub const DEFAULT_SEARCH_RESULTS: u32 = 10;
/// The MCP revision every call declares: the gateway is called without an `initialize`
/// handshake, and a gateway that pins no version takes only this one.
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
const MCP_PROTOCOL_HEADER: &str = "mcp-protocol-version";
const SSE_PREFIXES: [&str; 5] = ["event:", "data:", ":", "id:", "retry:"];

/// A runtime's answer: its text and the tokens it reports.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    text: String,
    tokens: Option<ReportedTokens>,
}

/// The text of the content blocks of a message (`content[].text`).
fn blocks_text(blocks: Option<&Value>) -> String {
    blocks
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect()
}

/// A JSON answer, read in the reference's order; `None` for one none of its shapes matches.
fn json_answer(answer: &Map<String, Value>) -> Option<String> {
    if answer.contains_key("jsonrpc")
        && let Some(result) = answer.get("result").and_then(Value::as_object)
    {
        let text = result_text(result);
        if !text.is_empty() {
            return Some(text);
        }
    }
    if let Some(result) = answer.get("result").and_then(Value::as_object) {
        return Some(blocks_text(result.get("content")));
    }
    if let Some(blocks) = answer.get("response").filter(|value| value.is_array()) {
        return Some(blocks_text(Some(blocks)));
    }
    ["result", "response"]
        .into_iter()
        .find_map(|key| answer.get(key).and_then(Value::as_str).map(str::to_owned))
}

/// An SSE body: the text of its deltas, else of its final message, and the tokens its metadata
/// reports. A `data:` line that is not a JSON object is skipped, as the reference skips it.
fn sse_answer(body: &str) -> Answer {
    let mut deltas = String::new();
    let mut last_message = None;
    let mut tokens = None;
    let events = body
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str::<Map<String, Value>>(data.trim()).ok());
    for event in events {
        if let Some(payload) = event.get("event") {
            if let Some(text) = payload
                .pointer("/contentBlockDelta/delta/text")
                .and_then(Value::as_str)
            {
                deltas.push_str(text);
            }
            if let Some(usage) = payload.pointer("/metadata/usage") {
                let count = |key| usage.get(key).and_then(Value::as_u64);
                tokens = count("inputTokens")
                    .zip(count("outputTokens"))
                    .map(|(input, output)| ReportedTokens { input, output })
                    .or(tokens);
            }
        }
        if let Some(message) = event.get("message").filter(|value| value.is_object()) {
            last_message = Some(blocks_text(message.get("content")));
        }
    }
    let text = if deltas.is_empty() {
        last_message.unwrap_or_default()
    } else {
        deltas
    };
    Answer { text, tokens }
}

fn answer_of(content_type: Option<&HeaderValue>, body: &[u8]) -> Result<Answer, UpstreamError> {
    let is_stream = content_type
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with(EVENT_STREAM));
    if is_stream {
        let body = std::str::from_utf8(body).map_err(|_| malformed())?;
        return Ok(sse_answer(body));
    }
    let answer: Map<String, Value> = serde_json::from_slice(body).map_err(|_| malformed())?;
    let text = json_answer(&answer).ok_or_else(|| {
        tracing::debug!("agentcore_answer_not_read");
        malformed()
    })?;
    Ok(Answer { text, tokens: None })
}

/// The MCP `tools/call` body of `request`: one query within [`MAX_SEARCH_QUERY_CHARS`], a count
/// within [`MAX_SEARCH_RESULTS`], and nothing else; anything more is the tenant's `BadRequest`,
/// nothing sent.
fn search_body(request: &search::Request) -> Result<Value, UpstreamError> {
    let other_field = request.max_tokens.is_some()
        || request.max_tokens_per_page.is_some()
        || request.country.is_some()
        || request.search_domain_filter.is_some()
        || request.search_recency_filter.is_some()
        || !request.extra.is_empty();
    if other_field {
        return Err(search_refused("agentcore_search_field_not_taken"));
    }
    let search::Query::One(query) = &request.query else {
        return Err(search_refused("agentcore_search_takes_one_query"));
    };
    if query.trim().is_empty() || query.chars().count() > MAX_SEARCH_QUERY_CHARS {
        return Err(search_refused("agentcore_search_query_length"));
    }
    let count = request.max_results.unwrap_or(DEFAULT_SEARCH_RESULTS);
    if count == 0 || count > MAX_SEARCH_RESULTS {
        return Err(search_refused("agentcore_search_result_count"));
    }
    Ok(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": SEARCH_TOOL,
            "arguments": {"query": query, "maxResults": count},
        },
    }))
}

fn search_refused(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "agentcore_search_refused");
    refused(UpstreamErrorClass::BadRequest)
}

/// The JSON objects of the `data:` fields of an SSE body, one per event; an event whose data is
/// not a JSON object is skipped, as the reference skips it.
fn mcp_events(body: &str) -> Vec<Map<String, Value>> {
    let mut events = Vec::new();
    let mut data: Vec<&str> = Vec::new();
    let mut flush = |data: &mut Vec<&str>| {
        if !data.is_empty() {
            if let Ok(event) = serde_json::from_str::<Map<String, Value>>(&data.join("\n")) {
                events.push(event);
            }
            data.clear();
        }
    };
    for line in body.lines() {
        if line.trim().is_empty() {
            flush(&mut data);
        } else if let Some(field) = line.strip_prefix("data:") {
            data.push(field.trim_start());
        }
    }
    flush(&mut data);
    events
}

/// The JSON-RPC message of a gateway answer: a JSON body, or the SSE event that carries `result`
/// or `error` (else the last one).
fn mcp_message(body: &[u8]) -> Result<Map<String, Value>, UpstreamError> {
    let body = std::str::from_utf8(body).map_err(|_| malformed())?;
    let start = body.trim_start();
    if !SSE_PREFIXES.iter().any(|prefix| start.starts_with(prefix)) {
        return serde_json::from_str(body).map_err(|_| malformed());
    }
    let mut events = mcp_events(body);
    let position = events
        .iter()
        .position(|event| event.contains_key("result") || event.contains_key("error"));
    match position {
        Some(index) => Ok(events.swap_remove(index)),
        None => events.pop().ok_or_else(|| {
            tracing::debug!("agentcore_search_sse_without_a_json_event");
            malformed()
        }),
    }
}

/// The result objects of a parsed list, or of the `results` list of a parsed object.
fn result_items(parsed: &Value) -> Vec<&Map<String, Value>> {
    let items = match parsed {
        Value::Object(object) => object.get("results"),
        list => Some(list),
    };
    items
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .collect()
}

fn string_field<'a>(item: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|key| {
        item.get(*key)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
    })
}

/// One result in the gateway's search shape.
fn search_result(item: &Map<String, Value>) -> Value {
    json!({
        "title": string_field(item, &["title"]).unwrap_or_default(),
        "url": string_field(item, &["url"]).unwrap_or_default(),
        "snippet": string_field(item, &["text", "snippet"]).unwrap_or_default(),
        "date": string_field(item, &["publishedDate", "date"]),
        "last_updated": Value::Null,
    })
}

/// The results of a `tools/call` answer: the JSON lists its text blocks carry, else the list of
/// `structuredContent`. A JSON-RPC `error` and an `isError` result are failures; a block whose
/// text is not JSON carries no results, as the reference reads it.
fn search_results(message: &Map<String, Value>) -> Result<Vec<Value>, UpstreamError> {
    if message.get("error").is_some_and(|error| !error.is_null()) {
        tracing::debug!("agentcore_search_gateway_error");
        return Err(sent_failure(UpstreamErrorClass::Server));
    }
    let result = message
        .get("result")
        .and_then(Value::as_object)
        .ok_or_else(malformed)?;
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        tracing::debug!("agentcore_search_tool_error");
        return Err(sent_failure(UpstreamErrorClass::Server));
    }
    let texts: Vec<Value> = result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .filter_map(|text| serde_json::from_str::<Value>(text).ok())
        .collect();
    let mut items: Vec<&Map<String, Value>> = texts.iter().flat_map(result_items).collect();
    if items.is_empty()
        && let Some(structured) = result.get("structuredContent")
    {
        items = result_items(structured);
    }
    Ok(items.into_iter().map(search_result).collect())
}

/// The chat adapter of a Bedrock AgentCore runtime.
#[derive(Clone)]
pub struct AgentCoreAdapter {
    aws: BedrockAdapter,
}

impl AgentCoreAdapter {
    pub fn new(deps: BedrockDeps) -> Result<AgentCoreAdapter, BuildError> {
        Ok(AgentCoreAdapter {
            aws: BedrockAdapter::new(deps)?,
        })
    }

    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                search: Some(Arc::clone(&adapter) as Arc<dyn SearchProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    /// One search through the tool's gateway: the `tools/call` of [`SEARCH_TOOL`] and its results.
    async fn search_call(
        &self,
        call: Call<'_, search::Request>,
    ) -> Result<(search::Response, Usage), UpstreamError> {
        let attempt = Attempt::of(&call).on(Host::AgentCoreGateway);
        let body = serde_json::to_vec(&search_body(&call.request)?)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let wire = Wire {
            method: Method::POST,
            content_type: Some(JSON),
            accept: ACCEPT,
            target: None,
            extra_headers: vec![(
                HeaderName::from_static(MCP_PROTOCOL_HEADER),
                HeaderValue::from_static(MCP_PROTOCOL_VERSION),
            )],
        };
        let url = call.deployment.base_url.as_str();
        let out = self
            .aws
            .outbound_wire(&attempt, url, SERVICE, "", Bytes::from(body), wire)
            .await?;
        let reply = self.aws.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        let results = search_results(&mcp_message(&reply)?)?;
        let response = search::Response {
            id: None,
            results: serde_json::value::to_raw_value(&results).map_err(|_| malformed())?,
            extra: Extra::new(),
        };
        Ok((response, Usage::default()))
    }

    fn meta(&self, model: &str) -> Meta {
        Meta {
            id: format!(
                "chatcmpl-{}",
                self.aws.deps.ids.ulid().to_string().to_lowercase()
            ),
            created: u64::try_from(self.aws.deps.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let attempt = Attempt::of(&call).on(Host::AgentCore);
        let d: &DeploymentView<'_> = call.deployment;
        check_params(&call.request, d, &[])?;
        let prompt = last_text(&call.request.messages)?;
        let model = upstream_model_of(d.row, d.captured_model);
        let arn = runtime_checked(d, &model)?;
        let session = session_id(d, SESSION_PREFIX, self.aws.deps.ids.ulid())?;
        let session = HeaderValue::from_str(&session)
            .map_err(|_| crate::decider::misconfigured(d, "session_id_invalid"))?;
        let body = serde_json::to_vec(&json!({"prompt": prompt}))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = format!(
            "{}/runtimes/{}/invocations",
            d.base_url.as_str().trim_end_matches('/'),
            encode_segment(arn.arn)
        );
        let wire = Wire {
            method: Method::POST,
            content_type: Some(JSON),
            accept: ACCEPT,
            target: None,
            extra_headers: vec![(HeaderName::from_static(SESSION_HEADER), session)],
        };
        let out = self
            .aws
            .outbound_wire(&attempt, &url, SERVICE, arn.arn, Bytes::from(body), wire)
            .await?;
        let (headers, reply) = self
            .aws
            .exchange_with_headers(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let answer = answer_of(headers.get(CONTENT_TYPE), &reply)?;
        let meta = self.meta(&model);
        let usage = usage_of(answer.tokens);
        if call.request.stream == Some(true) {
            return Ok(Outcome::Stream(one_chunk(&answer.text, &meta, usage)));
        }
        Ok(Outcome::Complete(chat_response(answer.text, &meta), usage))
    }
}

impl Provider for AgentCoreAdapter {
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.aws.credentials_for(key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Chat);
        Capabilities {
            native,
            params: ParamMatrix::default(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> std::collections::BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl ChatProvider for AgentCoreAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for AgentCoreAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        bound(
            self.aws.deps.prices.as_ref(),
            &self.id(),
            d,
            req,
            price,
            TokenReports::Sometimes,
        )
    }
}

impl SearchProvider for AgentCoreAdapter {
    fn search<'a>(&'a self, call: Call<'a, search::Request>) -> UnaryResult<'a, search::Response> {
        Box::pin(self.search_call(call))
    }
}
