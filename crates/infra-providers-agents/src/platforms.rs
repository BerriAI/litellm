//! LangGraph, Langflow and Databricks ResponsesAgent endpoints as chat providers (design §7.3.8,
//! user ruling 28 of 2026-12-04). The references are the gateway's `litellm/llms/langgraph`,
//! `litellm/llms/langflow` and `litellm/llms/databricks/agent`:
//!
//! - langgraph: `POST {base}/runs/wait` with `assistant_id` (the deployment's upstream model) and
//!   the conversation as `input.messages` (`user` becomes `human`); bearer key.
//! - langflow: `POST {base}/api/v1/run/{flow_id}` (the upstream model, one path segment) with the
//!   last user message as `input_value`; the key in `x-api-key`.
//! - databricks_agent: the address [`databricks_target`] selects for the endpoint the upstream
//!   model names, with the conversation as `input`; bearer key or the `databricks_oauth` token.
//!
//! The assistant, flow and endpoint are the deployment's, never the client's: the client's
//! `thread_id`, `config`, `metadata`, `session_id`, `tweaks` and extra body fields have no place in
//! the request, so a run never reaches state outside the operator's choice. Each platform is asked
//! for its whole answer, and a stream request is relayed as one chunk. Billing follows
//! [`litellm_infra_providers_core::agent_chat`]: a Databricks answer may report tokens, LangGraph
//! and Langflow never do.

use std::sync::Arc;

use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::UsageSource;
use litellm_infra_providers_core::agent_chat::{
    Meta, ReportedTokens, TextMessage, TokenReports, bound, chat_response, check_params, one_chunk,
    text_messages, unexpressible, usage_of,
};
use litellm_infra_providers_core::error::ErrorRule;
use litellm_infra_providers_core::exchange::{malformed, refused};
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenRequest, Outcome, ParamMatrix, PriceLookup, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::agent_platforms::{
    databricks_reply, databricks_target, langflow_answer_text, langgraph_answer_text,
};
use litellm_protocol::chat;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

use crate::AgentDeps;

pub const LANGGRAPH_ID: &str = "langgraph";
pub const LANGFLOW_ID: &str = "langflow";
pub const DATABRICKS_AGENT_ID: &str = "databricks_agent";
/// The header that carries a Langflow key.
pub const LANGFLOW_KEY_HEADER: &str = "x-api-key";
/// Largest platform answer read.
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// The OpenAI parameters a Databricks ResponsesAgent takes; `max_tokens` and
/// `max_completion_tokens` travel as `max_output_tokens`.
const DATABRICKS_PARAMS: [&str; 4] = [
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
];
/// The message roles a Databricks ResponsesAgent takes.
const DATABRICKS_ROLES: [&str; 4] = ["system", "developer", "user", "assistant"];

/// One of the platforms this module serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Langgraph,
    Langflow,
    DatabricksAgent,
}

impl Platform {
    pub const ALL: [Platform; 3] = [
        Platform::Langgraph,
        Platform::Langflow,
        Platform::DatabricksAgent,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Platform::Langgraph => LANGGRAPH_ID,
            Platform::Langflow => LANGFLOW_ID,
            Platform::DatabricksAgent => DATABRICKS_AGENT_ID,
        }
    }

    fn supported(self) -> &'static [&'static str] {
        match self {
            Platform::Langgraph | Platform::Langflow => &[],
            Platform::DatabricksAgent => &DATABRICKS_PARAMS,
        }
    }

    fn reports(self) -> TokenReports {
        match self {
            Platform::Langgraph | Platform::Langflow => TokenReports::Never,
            Platform::DatabricksAgent => TokenReports::Sometimes,
        }
    }
}

pub struct PlatformAdapter {
    platform: Platform,
    sender: Sender,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    prices: Arc<dyn PriceLookup>,
}

fn code_of(_status: u16, _headers: &HeaderMap, _body: &[u8]) -> Option<String> {
    None
}

/// The request one call becomes: where it goes and its JSON body.
struct Outgoing {
    url: Url,
    body: Value,
}

impl PlatformAdapter {
    pub fn new(platform: Platform, deps: AgentDeps) -> PlatformAdapter {
        PlatformAdapter {
            platform,
            sender: Sender::new(
                deps.http,
                deps.global_policy,
                Arc::clone(&deps.clock),
                Vec::<ErrorRule>::new(),
                code_of,
            ),
            clock: deps.clock,
            ids: deps.ids,
            prices: deps.prices,
        }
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
        Meta {
            id: format!("chatcmpl-{}", self.ids.ulid().to_string().to_lowercase()),
            created: u64::try_from(self.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        let dropped = check_params(&call.request, d, self.platform.supported())?;
        let messages = text_messages(&call.request.messages)?;
        let model = upstream_model_of(d.row, d.captured_model);
        let outgoing = match self.platform {
            Platform::Langgraph => langgraph_request(d.base_url, &model, &messages)?,
            Platform::Langflow => langflow_request(d.base_url, &model, &messages)?,
            Platform::DatabricksAgent => {
                databricks_request(d.base_url, &model, &messages, &call.request, &dropped)?
            }
        };
        let body =
            serde_json::to_vec(&outgoing.body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let mut headers = HeaderMap::new();
        authorize(&mut headers, call.credentials)?;
        let out = self.sender.post(
            d,
            PodRoute::of(&call),
            &outgoing.url,
            headers,
            body.into(),
            false,
        )?;
        let bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        let answer: Map<String, Value> = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        let (text, tokens) = match self.platform {
            Platform::Langgraph => (langgraph_answer_text(&answer).ok_or_else(malformed)?, None),
            Platform::Langflow => (langflow_answer_text(&answer).ok_or_else(malformed)?, None),
            Platform::DatabricksAgent => {
                let reply = databricks_reply(&answer).ok_or_else(malformed)?;
                let tokens = reply.tokens.map(|tokens| ReportedTokens {
                    input: tokens.input,
                    output: tokens.output,
                });
                (reply.text, tokens)
            }
        };
        let meta = self.meta(&model);
        let usage = usage_of(tokens);
        if call.request.stream == Some(true) {
            return Ok(Outcome::Stream(one_chunk(&text, &meta, usage)));
        }
        Ok(Outcome::Complete(chat_response(text, &meta), usage))
    }
}

/// `base` with `segments` appended, each one percent-encoded as one path segment.
fn with_segments(base: &Url, segments: &[&str]) -> Result<Url, UpstreamError> {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    url.path_segments_mut()
        .map_err(|()| refused(UpstreamErrorClass::BadRequest))?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

/// The upstream model as the platform's id of the assistant, flow or endpoint; an empty one is a
/// deployment that names none.
fn named(model: &str) -> Result<&str, UpstreamError> {
    let name = model.trim();
    if name.is_empty() {
        tracing::debug!("agent_deployment_names_no_agent");
        return Err(refused(UpstreamErrorClass::BadRequest));
    }
    Ok(name)
}

fn langgraph_request(
    base: &Url,
    model: &str,
    messages: &[TextMessage],
) -> Result<Outgoing, UpstreamError> {
    let input: Vec<Value> = messages
        .iter()
        .map(|message| {
            let role = match message.role.as_str() {
                "assistant" => "assistant",
                "system" => "system",
                _ => "human",
            };
            json!({"role": role, "content": message.text})
        })
        .collect();
    Ok(Outgoing {
        url: with_segments(base, &["runs", "wait"])?,
        body: json!({"assistant_id": named(model)?, "input": {"messages": input}}),
    })
}

fn langflow_request(
    base: &Url,
    model: &str,
    messages: &[TextMessage],
) -> Result<Outgoing, UpstreamError> {
    let input = messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .or_else(|| messages.last())
        .ok_or_else(|| unexpressible("no_text"))?;
    Ok(Outgoing {
        url: with_segments(base, &["api", "v1", "run", named(model)?])?,
        body: json!({
            "input_value": input.text,
            "input_type": "chat",
            "output_type": "chat",
        }),
    })
}

fn databricks_request(
    base: &Url,
    model: &str,
    messages: &[TextMessage],
    request: &chat::Request,
    dropped: &[String],
) -> Result<Outgoing, UpstreamError> {
    let target = databricks_target(base, Some(model.trim())).map_err(|reason| {
        tracing::debug!(reason, "databricks_agent_target_refused");
        refused(UpstreamErrorClass::BadRequest)
    })?;
    let mut input = Vec::with_capacity(messages.len());
    for message in messages {
        if !DATABRICKS_ROLES.contains(&message.role.as_str()) {
            return Err(unexpressible("databricks_agent_role"));
        }
        input.push(json!({"role": message.role, "content": message.text}));
    }
    let mut body = Map::new();
    if let Some(model) = target.body_model {
        body.insert("model".to_owned(), json!(model));
    }
    body.insert("input".to_owned(), Value::Array(input));
    let kept = |name: &str| !dropped.iter().any(|left_out| left_out == name);
    if let Some(temperature) = request.temperature.filter(|_| kept("temperature")) {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = request.top_p.filter(|_| kept("top_p")) {
        body.insert("top_p".to_owned(), json!(top_p));
    }
    let limit = request
        .max_completion_tokens
        .filter(|_| kept("max_completion_tokens"))
        .or(request.max_tokens.filter(|_| kept("max_tokens")));
    if let Some(limit) = limit {
        body.insert("max_output_tokens".to_owned(), json!(limit));
    }
    Ok(Outgoing {
        url: target.url,
        body: Value::Object(body),
    })
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => {
            let mut value = HeaderValue::from_str(value.expose())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            value.set_sensitive(true);
            headers.insert(name.clone(), value);
            Ok(())
        }
        ResolvedCredentials::None => Ok(()),
        _ => Err(refused(UpstreamErrorClass::Auth)),
    }
}

impl Provider for PlatformAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(self.platform.id().to_owned())
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(match self.platform {
            Platform::Langflow => ResolvedCredentials::Header {
                name: HeaderName::from_static(LANGFLOW_KEY_HEADER),
                value: SecretValue::new(key.expose().to_owned()),
            },
            Platform::Langgraph | Platform::DatabricksAgent => ResolvedCredentials::Header {
                name: http::header::AUTHORIZATION,
                value: SecretValue::new(format!("Bearer {}", key.expose())),
            },
        })
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Chat);
        Capabilities {
            native,
            params: ParamMatrix {
                supported: self
                    .platform
                    .supported()
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect(),
            },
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

impl ChatProvider for PlatformAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for PlatformAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        bound(
            self.prices.as_ref(),
            &self.id(),
            d,
            req,
            price,
            self.platform.reports(),
        )
    }
}
