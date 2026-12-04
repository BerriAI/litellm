//! Vertex AI Agent Engine (reasoning engines) as a chat provider (design §7.3.8, user ruling 28
//! of 2026-12-04). The reference is the gateway's `litellm/llms/vertex_ai/agent_engine`
//! (transformation and SSE iterator): a chat becomes
//! `POST {regional host}/v1beta1/projects/{project}/locations/{location}/reasoningEngines/{engine}:streamQuery`
//! with `{"class_method": "stream_query", "input": {"message": <the last message's text>,
//! "user_id": <id>}}`, and the agent answers newline-delimited JSON events.
//!
//! The engine is the deployment's upstream model (the reasoning engine id), the project and
//! location its `project` and `location` parameters, as every Vertex AI deployment names them; a
//! full resource path in the model, which the reference also takes, is not read. The `user_id` is
//! the gateway's, fresh for every call (`litellm-user-<ulid>`), and no `session_id` is sent: the
//! reference takes both from the client, which would let one caller name another's sessions and
//! memories on the engine. The client's `user` stays a gateway field and goes nowhere.
//!
//! An event is read as the reference reads it: the first `content.parts[].text`, else the first
//! non-empty string of `actions.state_delta`; the answer is the text of the last event that has
//! one. An event with an `error` object is the failure it names. A line that is not a JSON object
//! is malformed (the reference skips it), and so is an answer with no text at all. Each event's
//! `usage_metadata` is one model turn's: the call settles their sum, `prompt_token_count` as
//! input and `candidates_token_count` plus `thoughts_token_count` as output (the reference counts
//! no thoughts and estimates the rest with a tokenizer; the gateway never estimates). An answer
//! without usage is one request ([`litellm_infra_providers_core::agent_chat`]).
//!
//! Credentials are those of Vertex AI: a GCP service account's access token or, for a
//! gateway-wide deployment only, the host's identity, sent only to a Google endpoint
//! (`VertexAdapter::pinned`). An organization's deployment never borrows the host's identity.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::UsageSource;
use litellm_infra_providers_core::agent_chat::{
    Meta, ReportedTokens, TokenReports, bound, chat_response, check_params, last_text, one_chunk,
    usage_of,
};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, TokenSourceError, UpstreamError, upstream_model_of,
};
use litellm_protocol::chat;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};

use crate::vertex::{VertexAdapter, project_location};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, error_in_body, malformed, refused};

pub const PROVIDER_ID: &str = "vertex_ai_agent_engine";
/// The name the reference and the provider ledger give the provider.
pub const ALIAS: &str = "vertex_ai/agent_engine";
const CLASS_METHOD: &str = "stream_query";
const USER_PREFIX: &str = "litellm-user-";

/// The text and the reported tokens of one answer.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    text: String,
    tokens: Option<ReportedTokens>,
}

/// The chat adapter of a Vertex AI reasoning engine.
#[derive(Clone)]
pub struct AgentEngineAdapter {
    vertex: VertexAdapter,
}

/// The engine id as one URL path segment: letters, digits, `-` and `_` only, so it can neither
/// leave its segment nor change the `:streamQuery` method.
fn engine_of(model: &str) -> Result<&str, UpstreamError> {
    let engine = model.trim();
    let valid = !engine.is_empty()
        && engine
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !valid {
        tracing::error!("vertex_agent_engine_id_invalid");
        return Err(refused(UpstreamErrorClass::Server));
    }
    Ok(engine)
}

/// The text of one event: the first text part of its content, else the first non-empty string of
/// its state delta.
fn event_text(event: &Map<String, Value>) -> Option<&str> {
    let part = event
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find_map(|part| part.get("text").and_then(Value::as_str));
    part.or_else(|| {
        event
            .get("actions")
            .and_then(|actions| actions.get("state_delta"))
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(Map::values)
            .find_map(|value| value.as_str().filter(|text| !text.is_empty()))
    })
}

/// The tokens one event reports, when it carries `usage_metadata`.
fn event_tokens(event: &Map<String, Value>) -> Option<ReportedTokens> {
    let usage = event.get("usage_metadata")?.as_object()?;
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    Some(ReportedTokens {
        input: count("prompt_token_count"),
        output: count("candidates_token_count").saturating_add(count("thoughts_token_count")),
    })
}

/// The answer of a newline-delimited JSON body.
fn answer_of(body: &[u8]) -> Result<Answer, UpstreamError> {
    let body = std::str::from_utf8(body).map_err(|_| malformed())?;
    let mut text = None;
    let mut tokens: Option<ReportedTokens> = None;
    for line in body.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let event: Map<String, Value> = serde_json::from_str(line).map_err(|_| {
            tracing::debug!("vertex_agent_engine_line_not_a_json_object");
            malformed()
        })?;
        if let Some(error) = event.get("error").filter(|error| error.is_object()) {
            return Err(error_in_body(error));
        }
        if let Some(found) = event_text(&event).filter(|found| !found.is_empty()) {
            text = Some(found.to_owned());
        }
        if let Some(turn) = event_tokens(&event) {
            tokens = Some(match tokens {
                Some(sum) => ReportedTokens {
                    input: sum.input.saturating_add(turn.input),
                    output: sum.output.saturating_add(turn.output),
                },
                None => turn,
            });
        }
    }
    let text = text.ok_or_else(|| {
        tracing::debug!("vertex_agent_engine_answer_without_text");
        malformed()
    })?;
    Ok(Answer { text, tokens })
}

impl AgentEngineAdapter {
    pub fn new(vertex: VertexAdapter) -> AgentEngineAdapter {
        AgentEngineAdapter { vertex }
    }

    /// The chat port and the cost bound over this adapter.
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
            families: FamilyPorts::default(),
            bound: adapter,
        }
    }

    fn meta(&self, model: &str) -> Meta {
        let deps = &self.vertex.sender.deps;
        Meta {
            id: format!("chatcmpl-{}", deps.ids.ulid().to_string().to_lowercase()),
            created: u64::try_from(deps.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        self.vertex.pinned(d.base_url)?;
        check_params(&call.request, d, &[])?;
        let prompt = last_text(&call.request.messages)?;
        let model = upstream_model_of(d.row, d.captured_model);
        let engine = engine_of(&model)?;
        let (project, location) = project_location(d)?;
        let url = endpoint(
            d.base_url,
            &format!(
                "/v1beta1/projects/{project}/locations/{location}/reasoningEngines/{engine}:streamQuery"
            ),
            None,
        );
        let user = format!("{USER_PREFIX}{}", self.vertex.sender.deps.ids.ulid());
        let body = serde_json::to_vec(&json!({
            "class_method": CLASS_METHOD,
            "input": {"message": prompt, "user_id": user},
        }))
        .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let attempt = Attempt::of(&call);
        let out = self
            .vertex
            .sender
            .post(&attempt, &url, Bytes::from(body), JSON)?;
        let reply = self
            .vertex
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let answer = answer_of(&reply)?;
        let meta = self.meta(&model);
        let usage = usage_of(answer.tokens);
        if call.request.stream == Some(true) {
            return Ok(Outcome::Stream(one_chunk(&answer.text, &meta, usage)));
        }
        Ok(Outcome::Complete(chat_response(answer.text, &meta), usage))
    }
}

impl Provider for AgentEngineAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    /// A client key is a ready access token, as on Vertex AI.
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::GcpToken(key.clone()))
    }

    /// A stored credential is a GCP service account or the host's identity, as on Vertex AI.
    fn takes_stored_api_key(&self) -> bool {
        false
    }

    fn host_credentials<'a>(
        &'a self,
        d: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        Some(Box::pin(async move {
            self.vertex
                .host_credentials(d.owner_org.is_some())
                .await
                .map_err(|error| {
                    tracing::error!(%error, "a google access token cannot be obtained");
                    TokenSourceError("a google access token cannot be obtained")
                })
        }))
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
}

impl ChatProvider for AgentEngineAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for AgentEngineAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        bound(
            self.vertex.sender.deps.prices.as_ref(),
            &self.id(),
            d,
            req,
            price,
            TokenReports::Sometimes,
        )
    }
}
