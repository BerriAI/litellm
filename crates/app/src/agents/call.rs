//! Serving A2A requests (design §8.23.7): the agent card the gateway shows, and the JSON-RPC
//! methods it forwards to the agent behind it. A call has the Call lifecycle (authorize, admit,
//! dispatch, settle); the methods that send a message are admitted and billed, the rest are
//! counted in the request rate and forwarded as they are.

use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::billing::{
    BillingEvent, ChargePolicy, OperationRole, PartialReason, SettlementBasis, SettlementContract,
    Slot, UsageOrigin,
};
use litellm_domain::cost::apply::{CostBreakdown, CostLine};
use litellm_domain::cost::bound::{PRICE_MISSING, Unboundable, UpperBound};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{AgentId, ModelGroupId, RequestId};
use litellm_domain::money::{Money, Quantity, UnitPrice};
use litellm_domain::platform::agent::access::{AccessSet, NarrowHeaders, Restriction, agent_access};
use litellm_domain::platform::agent::bridge::BridgeConfig;
use litellm_domain::platform::agent::card::{rpc_endpoint, served};
use litellm_domain::platform::agent::headers::{AgentCfg, CallerFacts, outbound};
use litellm_domain::platform::agent::price::{
    AgentRate, Estimate, cost, estimate_tokens, rate, upper_bound,
};
use litellm_domain::platform::agent::record::{
    A2A_BACKEND, Agent, AgentMcpTool, CardVersion, MODEL_GROUP_BACKEND, ModelGroupRef,
};
use litellm_domain::platform::agent::rpc::{
    ErrorCode, Method, RpcRequest, error_body, parse_request,
};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::event::{AgentAttribution, TraceRef};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::a2a::{
    A2aClient, A2aError, AgentBackend, AgentBridge, BridgeBackend, BridgeCredential, BridgeReply,
    BridgeRequest, BridgeUsage, DEFAULT_AGENT_TIMEOUT, RpcCall, SseEvent,
};
use litellm_ports::billing::{AdmittedOp, EventMeta, OperationKey, SettleItem};
use litellm_ports::passthrough::PassthroughCredentials;
use litellm_ports::platform::{AgentGrantFacts, AgentGrants, AgentRepo, AgentScope, NetworkScope};
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_ports::telemetry::ShapeLabel;
use litellm_protocol::a2a::{
    FAILED_STATES, Unrepresentable, chat_request, message_of_chat, result_text, state_of,
    unsent_params,
};
use litellm_protocol::chat;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};
use tokio_util::task::TaskTracker;
use tokio_util::task::task_tracker::TaskTrackerToken;
use ulid::Ulid;
use url::Url;

use super::guardrails::{AgentGuardrails, GuardrailAnswer};
use super::session;
use crate::admission::{AdmissionShape, CallPlan, PlannedOp, Ticket};
use crate::auth::{AuthError, Credentials, Principal, RequestContext};
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::inference::{CallAdmission, Inbound, settle_with_retries};
use crate::platform::error::PlatformError;

const FORWARD_TIMEOUT: Duration = Duration::from_secs(60);
const TRACE_HEADER: &str = "x-litellm-trace-id";
const A2A_VERSION_HEADER: &str = "a2a-version";
const PROVIDER_LABEL: &str = "a2a";
const MAX_OUTPUT_KEY: &str = "max_output_tokens";
const TIMEOUT_KEY: &str = "timeout_seconds";
const STREAM_BROKEN: &str = "the agent stream was interrupted";
const UNBOUNDABLE: Unboundable = Unboundable {
    unit: "agent_query",
    reason: "max_output_tokens_missing",
};
/// An agent whose price leaves a unit a call is metered by without a rate: refused under every
/// scope (ruling 71), never billed as 0.
const UNPRICED: Unboundable = Unboundable {
    unit: "agent_query",
    reason: PRICE_MISSING,
};

/// A call to an agent is counted in the request and token rates and takes a concurrency permit;
/// it is judged by the agent, not by a model group.
pub const AGENT_SHAPE: AdmissionShape = AdmissionShape {
    name: ShapeLabel::Agent,
    counts_rpm: true,
    counts_tpm: true,
    counts_concurrency: true,
    billable: true,
    checks_model_access: false,
};

/// A stream the gateway relays and does not bill (`tasks/resubscribe`): the task was billed when it
/// started, but the stream holds a concurrency permit while it is open.
pub const AGENT_STREAM_SHAPE: AdmissionShape = AdmissionShape {
    name: ShapeLabel::AgentStream,
    counts_rpm: true,
    counts_tpm: false,
    counts_concurrency: true,
    billable: false,
    checks_model_access: false,
};

/// A method the gateway forwards and does not bill: one request, no permit, no operation.
pub const AGENT_FORWARD_SHAPE: AdmissionShape = AdmissionShape {
    name: ShapeLabel::AgentForward,
    counts_rpm: true,
    counts_tpm: false,
    counts_concurrency: false,
    billable: false,
    checks_model_access: false,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentCallConfig {
    pub settle_retries: u32,
    /// How long a forwarded method (`tasks/*`, push configuration, the extended card) may take.
    pub forward_timeout: Duration,
}

impl Default for AgentCallConfig {
    fn default() -> AgentCallConfig {
        AgentCallConfig {
            settle_retries: 3,
            forward_timeout: FORWARD_TIMEOUT,
        }
    }
}

pub struct AgentCallParts<R> {
    pub repo: Arc<R>,
    pub client: Arc<dyn A2aClient>,
    /// The bridges to the agent platforms that do not speak A2A, by `backend_kind`. An agent of
    /// a kind with no bridge here answers 501.
    pub bridges: Vec<Arc<dyn AgentBridge>>,
    pub credentials: Arc<dyn PassthroughCredentials>,
    /// The grants of keys and teams on agents; a call is served only to a caller both allow.
    pub grants: Arc<dyn AgentGrants>,
    /// Checks the message sent to an agent that names guardrails.
    pub guardrails: Arc<dyn AgentGuardrails>,
    pub admission: Arc<dyn CallAdmission>,
    pub snapshot: SnapshotHandle,
    pub tasks: TaskTracker,
    pub cfg: AgentCallConfig,
    /// The model calls of stored agent definitions (§8.23.7.1); `None` answers a definition 501.
    pub models: Option<Arc<dyn AgentModelCalls>>,
}

/// One request to `/a2a/{agent}`.
pub struct AgentRequest {
    pub headers: Vec<(String, String)>,
    pub body: Bytes,
    pub gateway_url: String,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
    /// The caller's credentials for the model call of a stored agent definition (§8.23.7.1).
    pub caller: Option<CallerCall>,
}

pub enum AgentBody {
    /// A JSON-RPC answer, or a JSON-RPC refusal with the status it travels under.
    Json {
        status: u16,
        value: Value,
    },
    Sse(BoxStream<'static, Result<Bytes, io::Error>>),
}

pub struct AgentResponse {
    /// The agent the call resolved to, for the request log.
    pub agent: AgentId,
    pub ratelimit: Option<RateLimitHeaders>,
    pub body: AgentBody,
}

impl std::fmt::Debug for AgentResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentResponse").finish_non_exhaustive()
    }
}

/// What the HTTP edge of the A2A routes calls, behind one trait so that a route group holds one
/// service type.
pub trait AgentCalls: Send + Sync + 'static {
    fn card(
        &self,
        principal: &Principal,
        agent: &str,
        gateway_url: &str,
        client_headers: &[(String, String)],
    ) -> impl Future<Output = Result<Value, AppError>> + Send;

    fn call(
        &self,
        principal: &Principal,
        agent: &str,
        request: AgentRequest,
    ) -> impl Future<Output = Result<AgentResponse, AppError>> + Send;

    /// A chat completion request addressed to an agent by its model name (`a2a/<agent>`).
    fn chat(
        &self,
        principal: &Principal,
        request: AgentChatRequest,
    ) -> impl Future<Output = Result<AgentChatResponse, AppError>> + Send;
}

pub struct AgentCaller<R> {
    p: AgentCallParts<R>,
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

/// The top-level params each forwarded method takes besides `message/send` and `message/stream`,
/// whose params are read into their protocol type (A2A 0.3 §7).
fn method_params(method: Method) -> &'static [&'static str] {
    match method {
        Method::MessageSend | Method::MessageStream => &[],
        Method::TasksGet => &["id", "historyLength", "metadata"],
        Method::TasksList => &[
            "contextId",
            "status",
            "pageSize",
            "pageToken",
            "historyLength",
            "lastUpdatedAfter",
            "includeArtifacts",
            "metadata",
        ],
        Method::TasksCancel | Method::TasksResubscribe | Method::PushConfigList => {
            &["id", "metadata"]
        }
        Method::PushConfigSet => &["taskId", "pushNotificationConfig"],
        Method::PushConfigGet | Method::PushConfigDelete => {
            &["id", "pushNotificationConfigId", "metadata"]
        }
        Method::GetAuthenticatedExtendedCard => &[],
    }
}

/// Whether the card the administrator stored for `agent` declares push notifications.
fn pushes(agent: &Agent) -> bool {
    agent.spec.card.pointer("/capabilities/pushNotifications") == Some(&Value::Bool(true))
}

/// The first key `extra` holds below `at`, as the refusal names it.
fn unknown_in(at: &str, extra: &litellm_protocol::Extra) -> Result<(), String> {
    match extra.keys().next() {
        Some(key) if at.is_empty() => Err(format!("Invalid params: `{key}` is not accepted")),
        Some(key) => Err(format!("Invalid params: `{at}.{key}` is not accepted")),
        None => Ok(()),
    }
}

/// Why the params of a request for a native A2A agent may not go to it under the agent's
/// credential headers (user ruling 122): a key its method does not take, at the top level or in
/// the message, its parts and its configuration; or a push notification configuration (a
/// callback the agent would call) for an agent whose stored card does not declare push
/// notifications.
fn screened_params(agent: &Agent, request: &RpcRequest) -> Result<(), String> {
    let push = matches!(
        request.method,
        Method::PushConfigSet
            | Method::PushConfigGet
            | Method::PushConfigList
            | Method::PushConfigDelete
    );
    if push && !pushes(agent) {
        return Err("Invalid params: this agent takes no push notifications".to_owned());
    }
    if !matches!(request.method, Method::MessageSend | Method::MessageStream) {
        let allowed = method_params(request.method);
        let unknown = request
            .params
            .as_object()
            .and_then(|fields| fields.keys().find(|key| !allowed.contains(&key.as_str())));
        return match unknown {
            Some(key) => Err(format!("Invalid params: `{key}` is not accepted")),
            None => Ok(()),
        };
    }
    let params: litellm_protocol::a2a::MessageSendParams =
        serde_json::from_value(request.params.clone())
            .map_err(|_| "Invalid params: the message cannot be read".to_owned())?;
    unknown_in("", &params.extra)?;
    unknown_in("message", &params.message.extra)?;
    for part in &params.message.parts {
        match part {
            litellm_protocol::a2a::Part::Text(text) => unknown_in("message.parts", &text.extra)?,
            litellm_protocol::a2a::Part::Data(data) => unknown_in("message.parts", &data.extra)?,
            litellm_protocol::a2a::Part::File(file) => {
                unknown_in("message.parts", &file.extra)?;
                match &file.file {
                    litellm_protocol::a2a::File::Bytes(inline) => {
                        unknown_in("message.parts.file", &inline.extra)?;
                    }
                    litellm_protocol::a2a::File::Uri(uri) => {
                        unknown_in("message.parts.file", &uri.extra)?;
                    }
                }
            }
            litellm_protocol::a2a::Part::Other(_) => {
                return Err("Invalid params: a message part kind is not accepted".to_owned());
            }
        }
    }
    if let Some(configuration) = &params.configuration {
        unknown_in("configuration", &configuration.extra)?;
        if configuration.push_notification_config.is_some() && !pushes(agent) {
            return Err("Invalid params: this agent takes no push notifications".to_owned());
        }
    }
    Ok(())
}

fn rpc(status: u16, id: &Value, code: ErrorCode, message: &str) -> AgentBody {
    AgentBody::Json {
        status,
        value: error_body(id, code, message),
    }
}

fn unavailable() -> AppError {
    AppError::Admission(crate::admission::AdmissionFailure::PersistenceUnavailable)
}

fn origin_of(url: &Url) -> String {
    format!(
        "{}://{}:{}",
        url.scheme(),
        url.host_str().unwrap_or_default(),
        url.port_or_known_default().unwrap_or_default()
    )
}

fn network_of(agent: &Agent) -> NetworkScope {
    match agent.spec.owner_org {
        Some(_) => NetworkScope::PublicOnly,
        None => NetworkScope::PrivateAllowed,
    }
}

fn policy_number(agent: &Agent, key: &str) -> Option<u64> {
    agent.spec.limit_policy.as_ref()?.get(key)?.as_u64()
}

fn agent_timeout(agent: &Agent) -> Duration {
    policy_number(agent, TIMEOUT_KEY)
        .filter(|seconds| *seconds > 0)
        .map_or(DEFAULT_AGENT_TIMEOUT, Duration::from_secs)
}

fn served_version(agent: &Agent, client_headers: &[(String, String)]) -> CardVersion {
    let configured = agent
        .spec
        .card
        .get("protocolVersion")
        .and_then(Value::as_str);
    match configured {
        Some(version) if version.starts_with("1.") => CardVersion::V1_0,
        Some(version) if version.starts_with("0.3") => CardVersion::V0_3,
        _ if header(client_headers, A2A_VERSION_HEADER).is_some_and(|v| v.starts_with("1.")) => {
            CardVersion::V1_0
        }
        _ => agent.spec.card_version,
    }
}

fn backend_method(method: Method, backend: CardVersion) -> &'static str {
    match backend {
        CardVersion::V0_3 => method.wire_name(),
        CardVersion::V1_0 => method.pascal_name(),
    }
}

fn is_error_answer(answer: &Value) -> bool {
    answer.get("error").is_some_and(|error| !error.is_null())
}

fn input_text(request: &RpcRequest) -> String {
    request.params.to_string()
}

/// What the guardrails of an agent read of a call: the text of every text part of its message, and
/// the JSON of every other part, so that no part escapes the check. Params that carry no parts are
/// read whole.
fn guarded_text(request: &RpcRequest) -> String {
    let Some(parts) = request
        .params
        .get("message")
        .and_then(|message| message.get("parts"))
        .and_then(Value::as_array)
    else {
        return input_text(request);
    };
    parts
        .iter()
        .map(|part| {
            match (
                part.get("kind").and_then(Value::as_str),
                part.get("text").and_then(Value::as_str),
            ) {
                (None | Some("") | Some("text"), Some(text)) => text.to_owned(),
                _ => part.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// How an agent is reached: its A2A server, or the bridge of its platform.
enum Upstream {
    A2a {
        backend: AgentBackend,
        endpoint: Url,
    },
    Bridge(BridgeTarget),
}

/// A call to a bridged platform. What the bridge may send is fixed by the registration: the
/// operator's parameters, the credential, and the text and conversation id of the message.
struct BridgeTarget {
    bridge: Arc<dyn AgentBridge>,
    backend: BridgeBackend,
    params: Map<String, Value>,
    session: Option<String>,
    request_id: String,
}

/// The parameters of a bridged agent, read through the typed configuration of its kind; one that
/// does not parse is empty, which its bridge refuses.
fn bridge_params(agent: &Agent) -> Map<String, Value> {
    agent
        .spec
        .bridge_config
        .as_ref()
        .and_then(|value| BridgeConfig::parse(&agent.spec.backend_kind, value).ok())
        .map(|config| config.params())
        .unwrap_or_default()
}

/// The text of the message of `message/send` params, when every part is a text part: a bridge
/// carries text and nothing else, and a part it would drop is refused instead.
fn message_text(params: &Value) -> Option<String> {
    let parts = params.get("message")?.get("parts")?.as_array()?;
    let mut texts = Vec::with_capacity(parts.len());
    for part in parts {
        let kind = part.get("kind").and_then(Value::as_str);
        if !matches!(kind, None | Some("") | Some("text")) {
            return None;
        }
        if let Some(text) = part
            .get("text")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            texts.push(text);
        }
    }
    (!texts.is_empty()).then(|| texts.join("\n"))
}

/// The conversation id of a message bound to the calling key, so that two keys that name the same
/// id never share a conversation of the platform behind the agent. The key is hashed: the platform
/// sees a prefix of the hash and the id the client chose.
fn scoped_session(params: &Value, principal: &Principal) -> Option<String> {
    let context = params
        .get("message")?
        .get("contextId")?
        .as_str()
        .filter(|context| !context.is_empty())?;
    let caller = principal
        .key
        .map_or_else(|| principal.team.to_string(), |key| key.to_string());
    let digest = format!("{:x}", Sha256::digest(caller.as_bytes()));
    Some(format!("{}-{context}", &digest[..16]))
}

fn message_answer(id: &Value, text: &str, message_id: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "kind": "message",
            "role": "agent",
            "parts": [{"kind": "text", "text": text}],
            "messageId": message_id,
        },
    })
}

/// The events of an A2A stream for an answer already in hand: the task, its working state, the
/// answer as one artifact and the final state. A bridge asks its platform for the whole answer
/// first, so the stream starts after the answer exists and nothing is sent that is not settled.
fn answer_events(id: &Value, text: &str, task: &str, context: &str) -> Vec<SseEvent> {
    let status = |state: &str, last: bool| {
        json!({"jsonrpc": "2.0", "id": id, "result": {
            "kind": "status-update", "taskId": task, "contextId": context,
            "status": {"state": state}, "final": last,
        }})
    };
    [
        json!({"jsonrpc": "2.0", "id": id, "result": {
            "kind": "task", "id": task, "contextId": context, "status": {"state": "submitted"},
        }}),
        status("working", false),
        json!({"jsonrpc": "2.0", "id": id, "result": {
            "kind": "artifact-update", "taskId": task, "contextId": context,
            "append": false, "lastChunk": true,
            "artifact": {"artifactId": task, "parts": [{"kind": "text", "text": text}]},
        }}),
        status("completed", true),
    ]
    .into_iter()
    .map(|event| SseEvent {
        event: None,
        data: event.to_string(),
    })
    .collect()
}

impl BridgeTarget {
    async fn answer(&self, call: &RpcCall) -> Result<BridgeReply, A2aError> {
        let text = message_text(&call.params).ok_or(A2aError::Malformed)?;
        let reply = self
            .bridge
            .call(BridgeRequest {
                backend: &self.backend,
                params: &self.params,
                text: &text,
                session: self.session.as_deref(),
                request_id: &self.request_id,
            })
            .await?;
        Ok(reply)
    }

    async fn send(&self, call: &RpcCall) -> Result<(Value, Option<BridgeUsage>), A2aError> {
        let reply = self.answer(call).await?;
        Ok((
            message_answer(&call.id, &reply.text, &self.request_id),
            reply.usage,
        ))
    }

    async fn stream(
        &self,
        call: &RpcCall,
    ) -> Result<
        (
            BoxStream<'static, Result<SseEvent, A2aError>>,
            Option<BridgeUsage>,
        ),
        A2aError,
    > {
        let reply = self.answer(call).await?;
        let context = self.session.as_deref().unwrap_or(&self.request_id);
        let events = answer_events(&call.id, &reply.text, &self.request_id, context);
        let stream = futures_util::stream::iter(events.into_iter().map(Ok)).boxed();
        Ok((stream, reply.usage))
    }
}

/// The agents the grants of a caller's key and team allow: the two allowlists intersect, and a
/// column that is NULL restricts nothing (§8.23.7).
pub(crate) fn granted_agents(facts: &AgentGrantFacts) -> AccessSet {
    let restriction = |list: &Option<Vec<AgentId>>| match list {
        None => Restriction::Unrestricted,
        Some(ids) => Restriction::Restricted(ids.iter().copied().collect()),
    };
    agent_access(
        restriction(&facts.key),
        restriction(&facts.team),
        false,
        &NarrowHeaders::default(),
    )
}

/// Whether a data-plane caller reaches `agent`, one of the agents visible to its organization,
/// team and project: enabled, not identity-managed, inside the agent's owner scope, and allowed
/// by `granted`. The A2A card and call and the `/v1/agents` listing share this one rule, so a
/// listed agent is always reachable (design §8.23.7, ruling 124).
pub(crate) fn reachable_by(agent: &Agent, principal: &Principal, granted: &AccessSet) -> bool {
    agent.spec.enabled
        && !agent.identity_managed
        && agent.spec.admits_caller(principal.team, principal.user)
        && granted.allows(&agent.id)
}

/// The enabled agent `key` (an id or a name) names that `principal` may reach: one of the agents
/// visible to its scope that [`reachable_by`] admits (visible-scope SSOT of the A2A card, the call
/// and `x-litellm-agent-id`). Every cause of a refusal is `NotFound`; a registry that cannot
/// answer is a 503 and never an allow.
pub async fn reachable_agent<R: AgentRepo>(
    repo: &R,
    grants: &dyn AgentGrants,
    principal: &Principal,
    key: &str,
) -> Result<(Agent, Option<AgentId>), AppError> {
    let scope = AgentScope {
        org: principal.org,
        team: Some(principal.team),
        project: principal.project,
    };
    let visible = repo.list_visible(scope).await.map_err(|error| {
        tracing::error!(event = "a2a_registry_unavailable", %error);
        unavailable()
    })?;
    let by_id = key.parse::<AgentId>().ok();
    let named = |agent: &&Agent| {
        let named = match by_id {
            Some(id) => agent.id == id,
            None => agent.spec.name == key,
        };
        named && agent.spec.admits_caller(principal.team, principal.user)
    };
    let found = visible
        .iter()
        .filter(named)
        .min_by_key(|agent| agent.spec.owner_org.is_none());
    let agent = found.ok_or(AppError::NotFound)?;
    let facts = grants
        .facts(principal.key, principal.team)
        .await
        .map_err(|error| {
            tracing::error!(event = "a2a_grants_unavailable", %error);
            unavailable()
        })?;
    if !reachable_by(agent, principal, &granted_agents(&facts)) {
        return Err(AppError::NotFound);
    }
    Ok((agent.clone(), facts.actor))
}

/// What the inference pipeline asks about the agent a request names with `x-litellm-agent-id`
/// (A.3.13.1, ruling 138).
pub trait AgentCallGate: Send + Sync {
    /// `Ok` when `agent` is the id of a registered agent `principal` may call; otherwise 403.
    fn may_call<'a>(
        &'a self,
        principal: &'a Principal,
        agent: &'a str,
    ) -> BoxFuture<'a, Result<(), AppError>>;
}

/// [`AgentCallGate`] over the agent registry and the key and team grants, through
/// [`reachable_agent`].
pub struct AgentReach<R> {
    pub repo: Arc<R>,
    pub grants: Arc<dyn AgentGrants>,
}

impl<R: AgentRepo + 'static> AgentCallGate for AgentReach<R> {
    fn may_call<'a>(
        &'a self,
        principal: &'a Principal,
        agent: &'a str,
    ) -> BoxFuture<'a, Result<(), AppError>> {
        Box::pin(async move {
            // The header names an agent by id; a name or any other value names no agent.
            let Ok(id) = agent.parse::<AgentId>() else {
                return Err(AppError::Auth(AuthError::Forbidden));
            };
            match reachable_agent(&*self.repo, &*self.grants, principal, &id.to_string()).await {
                Ok(_) => Ok(()),
                Err(AppError::NotFound) => Err(AppError::Auth(AuthError::Forbidden)),
                Err(other) => Err(other),
            }
        })
    }
}

impl<R: AgentRepo + 'static> AgentCaller<R> {
    pub fn new(p: AgentCallParts<R>) -> AgentCaller<R> {
        AgentCaller { p }
    }

    async fn reachable(
        &self,
        principal: &Principal,
        key: &str,
    ) -> Result<(Agent, Option<AgentId>), AppError> {
        reachable_agent(&*self.p.repo, &*self.p.grants, principal, key).await
    }

    pub async fn card(
        &self,
        principal: &Principal,
        agent: &str,
        gateway_url: &str,
        client_headers: &[(String, String)],
    ) -> Result<Value, AppError> {
        let (agent, _) = self.reachable(principal, agent).await?;
        let version = served_version(&agent, client_headers);
        Ok(served(&agent.spec.card, gateway_url, version))
    }

    pub async fn call(
        &self,
        principal: &Principal,
        agent: &str,
        request: AgentRequest,
    ) -> Result<AgentResponse, AppError> {
        let (agent, actor) = self.reachable(principal, agent).await?;
        let plain = |body| AgentResponse {
            agent: agent.id,
            ratelimit: None,
            body,
        };
        let Ok(body) = serde_json::from_slice::<Value>(&request.body) else {
            let message = "Invalid Request: the body must be JSON";
            return Ok(plain(rpc(
                400,
                &Value::Null,
                ErrorCode::InvalidRequest,
                message,
            )));
        };
        let rpc_request = match parse_request(&body) {
            Ok(parsed) => parsed,
            Err(failure) => {
                return Ok(plain(rpc(400, &failure.id, failure.code, &failure.message)));
            }
        };
        if agent.spec.backend_kind == MODEL_GROUP_BACKEND {
            return self
                .call_defined(principal, &agent, request, &rpc_request)
                .await;
        }
        let id = rpc_request.id.clone();
        if let Some(refusal) = self.refusal(&agent, &request, &id) {
            return Ok(plain(refusal));
        }
        let sends = matches!(
            rpc_request.method,
            Method::MessageSend | Method::MessageStream
        );
        let rate = if sends {
            Some(agent_rate(&agent)?)
        } else {
            None
        };
        if agent.spec.backend_kind == A2A_BACKEND
            && let Err(message) = screened_params(&agent, &rpc_request)
        {
            return Ok(plain(rpc(400, &id, ErrorCode::InvalidParams, &message)));
        }
        if sends && let Some(refusal) = self.guarded(principal, &agent, &rpc_request).await {
            return Ok(plain(refusal));
        }
        if sends && self.bridge_of(&agent).is_some() && message_text(&rpc_request.params).is_none()
        {
            return Ok(plain(rpc(
                400,
                &id,
                ErrorCode::InvalidParams,
                "this agent takes a message of text parts only",
            )));
        }
        let upstream = self
            .prepare(principal, &agent, &request, &rpc_request)
            .await?;
        if let Some(rate) = rate {
            return self
                .billed(
                    principal,
                    (&agent, actor, rate),
                    &request,
                    rpc_request,
                    upstream,
                )
                .await;
        }
        self.forwarded(principal, &agent, &request, rpc_request, upstream)
            .await
    }

    /// The refusal of the guardrails an agent names, when they refuse the message or cannot be
    /// applied; none when the agent names none or they allow it.
    async fn guarded(
        &self,
        principal: &Principal,
        agent: &Agent,
        rpc_request: &RpcRequest,
    ) -> Option<AgentBody> {
        if agent.spec.guardrails.is_empty() {
            return None;
        }
        let answer = self
            .p
            .guardrails
            .check_input(
                principal,
                &agent.spec.guardrails,
                &guarded_text(rpc_request),
            )
            .await;
        guardrail_refusal(answer, (agent, &rpc_request.id), "message")
    }

    /// The answer of the agent the guardrails it names allow: `body` itself, or the refusal that
    /// takes its place. An answer that cannot be read or checked is never returned, and a stream
    /// of an agent with an output check is held whole and sent only after it was checked.
    async fn guard_output(
        &self,
        principal: &Principal,
        (agent, call_id): (&Agent, &Value),
        body: AgentBody,
        cancel: &CancellationToken,
    ) -> AgentBody {
        let names = &agent.spec.guardrails;
        if names.is_empty() || !self.p.guardrails.checks_output(principal, names) {
            return body;
        }
        let (body, text) = match body {
            AgentBody::Json { status: 200, value } if !is_error_answer(&value) => {
                let text = answer_text(&value);
                (AgentBody::Json { status: 200, value }, text)
            }
            error @ AgentBody::Json { .. } => return error,
            AgentBody::Sse(mut stream) => {
                let mut frames = Vec::new();
                let mut text = Some(String::new());
                loop {
                    let next = tokio::select! {
                        () = cancel.cancelled() => {
                            return rpc(499, call_id, ErrorCode::Internal, "the client went away");
                        }
                        next = stream.next() => next,
                    };
                    match next {
                        None => break,
                        Some(Ok(chunk)) => {
                            text = text.and_then(|held| held_text(held, &chunk));
                            frames.push(chunk);
                        }
                        Some(Err(error)) => {
                            tracing::error!(event = "a2a_agent_stream_unreadable", %error);
                            return rpc(502, call_id, ErrorCode::Internal, STREAM_BROKEN);
                        }
                    }
                }
                let held = futures_util::stream::iter(frames.into_iter().map(Ok)).boxed();
                (AgentBody::Sse(held), text)
            }
        };
        let answer = match text {
            Some(text) => {
                self.p
                    .guardrails
                    .check_output(principal, names, &text)
                    .await
            }
            None => GuardrailAnswer::Unavailable,
        };
        guardrail_refusal(answer, (agent, call_id), "answer").unwrap_or(body)
    }

    fn bridge_of(&self, agent: &Agent) -> Option<&Arc<dyn AgentBridge>> {
        if agent.spec.backend_kind == A2A_BACKEND {
            return None;
        }
        self.p
            .bridges
            .iter()
            .find(|bridge| bridge.kind() == agent.spec.backend_kind)
    }

    /// Why a bridged agent cannot be served: a registration the bridge cannot call with, refused
    /// before anything is admitted. A price gap is refused by [`agent_rate`] for every backend.
    fn bridge_refusal(
        &self,
        agent: &Agent,
        bridge: &Arc<dyn AgentBridge>,
        id: &Value,
    ) -> Option<AgentBody> {
        let url = agent
            .spec
            .backend_url
            .as_deref()
            .and_then(|t| Url::parse(t).ok());
        if let Err(error) = bridge.validate(&bridge_params(agent), url.as_ref()) {
            tracing::error!(event = "agent_bridge_not_configured", agent = %agent.id, %error);
            return Some(rpc(
                503,
                id,
                ErrorCode::Server,
                "the backend of this agent is not configured",
            ));
        }
        None
    }

    fn refusal(&self, agent: &Agent, request: &AgentRequest, id: &Value) -> Option<AgentBody> {
        if agent.spec.backend_kind != A2A_BACKEND {
            let Some(bridge) = self.bridge_of(agent) else {
                return Some(rpc(
                    501,
                    id,
                    ErrorCode::Server,
                    "this agent backend is not served by the gateway",
                ));
            };
            if let Some(refusal) = self.bridge_refusal(agent, bridge, id) {
                return Some(refusal);
            }
        }
        if agent.spec.require_trace_id && header(&request.headers, TRACE_HEADER).is_none() {
            return Some(rpc(
                400,
                id,
                ErrorCode::InvalidRequest,
                "this agent requires the x-litellm-trace-id header on all requests",
            ));
        }
        None
    }

    async fn prepare(
        &self,
        principal: &Principal,
        agent: &Agent,
        request: &AgentRequest,
        rpc_request: &RpcRequest,
    ) -> Result<Upstream, AppError> {
        let registered = agent
            .spec
            .backend_url
            .as_deref()
            .and_then(|text| Url::parse(text).ok());
        let cfg = AgentCfg {
            id: agent.id,
            name: agent.spec.name.clone(),
            static_headers: agent
                .spec
                .static_headers
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
            passthrough_headers: agent.spec.passthrough_headers.clone(),
        };
        let caller = CallerFacts {
            user_id: principal.user.map(|user| user.to_string()),
            team_id: Some(principal.team.to_string()),
            trace_id: Some(
                header(&request.headers, TRACE_HEADER)
                    .map_or_else(|| request.request_id.to_string(), str::to_owned),
            ),
        };
        let mut headers: Vec<(String, SecretValue)> = outbound(&cfg, &request.headers, &caller)
            .into_iter()
            .map(|(name, value)| (name, SecretValue::new(value)))
            .collect();
        if let Some(bridge) = self.bridge_of(agent) {
            headers.retain(|(name, _)| !bridge.reserves(name));
            return self
                .bridge_target(
                    principal,
                    agent,
                    bridge,
                    headers,
                    registered,
                    (request, rpc_request),
                )
                .await;
        }
        let url = registered.ok_or(AppError::Internal(
            "the agent has no usable backend address",
        ))?;
        if let Some(credential) = agent.spec.credential_id {
            let resolved = self
                .p
                .credentials
                .resolve(agent.spec.owner_org, credential, &origin_of(&url))
                .await
                .map_err(|refusal| {
                    tracing::error!(event = "a2a_credential_refused", agent = %agent.id, %refusal);
                    AppError::Internal("the agent credential is unavailable")
                })?;
            let ResolvedCredentials::Header { name, value } = resolved else {
                return Err(AppError::Internal(
                    "the agent credential cannot be sent as a header",
                ));
            };
            headers.retain(|(existing, _)| !existing.eq_ignore_ascii_case(name.as_str()));
            headers.push((name.as_str().to_owned(), value));
        }
        let backend = AgentBackend {
            url,
            network: network_of(agent),
            headers,
            timeout: agent_timeout(agent),
            binding: agent.id.to_string(),
        };
        let endpoint = endpoint_of(agent, &backend);
        Ok(Upstream::A2a { backend, endpoint })
    }

    /// The target of a call to a bridged agent. The credential is resolved for the origin the
    /// bridge names, by the agent's own owner: an organization's agent never gets a credential of
    /// the platform or of the host.
    async fn bridge_target(
        &self,
        principal: &Principal,
        agent: &Agent,
        bridge: &Arc<dyn AgentBridge>,
        mut headers: Vec<(String, SecretValue)>,
        url: Option<Url>,
        (request, rpc_request): (&AgentRequest, &RpcRequest),
    ) -> Result<Upstream, AppError> {
        let params = bridge_params(agent);
        let credential = match agent.spec.credential_id {
            None => BridgeCredential::None,
            Some(credential) => {
                let origin = bridge
                    .credential_origin(&params, url.as_ref())
                    .ok_or(AppError::Internal("the agent has no credential origin"))?;
                let resolved = self
                    .p
                    .credentials
                    .resolve(agent.spec.owner_org, credential, &origin)
                    .await
                    .map_err(|refusal| {
                        tracing::error!(event = "a2a_credential_refused", agent = %agent.id, %refusal);
                        AppError::Internal("the agent credential is unavailable")
                    })?;
                match resolved {
                    ResolvedCredentials::Header { name, value } => {
                        headers
                            .retain(|(existing, _)| !existing.eq_ignore_ascii_case(name.as_str()));
                        BridgeCredential::Header {
                            name: name.as_str().to_owned(),
                            value,
                        }
                    }
                    ResolvedCredentials::AwsSigV4(signer) => BridgeCredential::AwsSigV4(signer),
                    _ => {
                        return Err(AppError::Internal(
                            "the agent credential is of a kind its backend cannot use",
                        ));
                    }
                }
            }
        };
        Ok(Upstream::Bridge(BridgeTarget {
            bridge: Arc::clone(bridge),
            backend: BridgeBackend {
                url,
                network: network_of(agent),
                headers,
                credential,
                timeout: agent_timeout(agent),
                binding: agent.id.to_string(),
            },
            params,
            session: scoped_session(&rpc_request.params, principal),
            request_id: request.request_id.to_string(),
        }))
    }

    fn call_for(&self, agent: &Agent, request: &RpcRequest) -> RpcCall {
        let id = match &request.id {
            Value::Null => Value::String(String::new()),
            id => id.clone(),
        };
        RpcCall {
            id,
            method: backend_method(request.method, agent.spec.card_version).to_owned(),
            params: request.params.clone(),
        }
    }

    async fn forwarded(
        &self,
        principal: &Principal,
        agent: &Agent,
        request: &AgentRequest,
        rpc_request: RpcRequest,
        upstream: Upstream,
    ) -> Result<AgentResponse, AppError> {
        let id = rpc_request.id.clone();
        let (backend, endpoint) = match &upstream {
            Upstream::A2a { backend, endpoint } => (backend, endpoint),
            Upstream::Bridge(_) => {
                self.p
                    .admission
                    .count_request(principal, AGENT_FORWARD_SHAPE)
                    .await?;
                return Ok(AgentResponse {
                    agent: agent.id,
                    ratelimit: None,
                    body: AgentBody::Json {
                        status: 200,
                        value: error_body(
                            &id,
                            ErrorCode::MethodNotFound,
                            "this agent has no tasks, push notifications or extended card",
                        ),
                    },
                });
            }
        };
        let call = self.call_for(agent, &rpc_request);
        let body = if rpc_request.method == Method::TasksResubscribe {
            let permit = self.permit(principal, agent, request).await?;
            self.resubscribe(permit, backend, endpoint, &call, &id, request)
                .await
        } else {
            self.p
                .admission
                .count_request(principal, AGENT_FORWARD_SHAPE)
                .await?;
            self.forward_once(agent, backend, endpoint, &call, rpc_request.method, request)
                .await
        };
        Ok(AgentResponse {
            agent: agent.id,
            ratelimit: None,
            body,
        })
    }

    async fn forward_once(
        &self,
        agent: &Agent,
        backend: &AgentBackend,
        endpoint: &Url,
        call: &RpcCall,
        method: Method,
        request: &AgentRequest,
    ) -> AgentBody {
        let sent = tokio::select! {
            () = request.cancel.cancelled() => None,
            result = self.p.client.forward(backend, endpoint, call, self.p.cfg.forward_timeout) => Some(result),
        };
        match sent {
            None => rpc(499, &call.id, ErrorCode::Internal, "the client went away"),
            Some(Ok(mut answer)) => {
                if method == Method::GetAuthenticatedExtendedCard {
                    self.rewrite_extended_card(agent, &mut answer, request);
                }
                AgentBody::Json {
                    status: 200,
                    value: answer,
                }
            }
            Some(Err(error)) => upstream_failure(&call.id, &error),
        }
    }

    fn rewrite_extended_card(&self, agent: &Agent, answer: &mut Value, request: &AgentRequest) {
        let version = served_version(agent, &request.headers);
        let Some(card) = answer.get_mut("result").filter(|card| card.is_object()) else {
            return;
        };
        *card = served(card, &request.gateway_url, version);
    }

    /// The concurrency permit a relayed stream holds, taken by an admission that reserves nothing.
    async fn permit(
        &self,
        principal: &Principal,
        agent: &Agent,
        request: &AgentRequest,
    ) -> Result<Permit, AppError> {
        let version = self.price_version()?;
        let key = OperationKey {
            request_id: request.request_id,
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let plan = CallPlan {
            ops: Vec::new(),
            unboundable: None,
            ..self.plan(agent, key, version, 0, None, None)
        };
        let ticket = self
            .p
            .admission
            .admit(principal, AGENT_STREAM_SHAPE, plan)
            .await?;
        Ok(Permit {
            admission: Arc::clone(&self.p.admission),
            ticket,
            retries: self.p.cfg.settle_retries,
        })
    }

    async fn resubscribe(
        &self,
        permit: Permit,
        backend: &AgentBackend,
        endpoint: &Url,
        call: &RpcCall,
        id: &Value,
        request: &AgentRequest,
    ) -> AgentBody {
        let opened = tokio::select! {
            () = request.cancel.cancelled() => {
                permit.release().await;
                return rpc(499, id, ErrorCode::Internal, "the client went away");
            }
            result = self.p.client.stream(backend, endpoint, call) => result,
        };
        let mut upstream = match opened {
            Ok(stream) => stream,
            Err(error) => {
                permit.release().await;
                return upstream_failure(id, &error);
            }
        };
        let first = upstream.next().await;
        let (head, rest) = match first {
            Some(Ok(event)) => (event, upstream),
            Some(Err(error)) => {
                permit.release().await;
                return upstream_failure(id, &error);
            }
            None => {
                permit.release().await;
                return rpc(502, id, ErrorCode::Internal, "the agent sent no event");
            }
        };
        let stream = Relay::new(rest, Some(head), id.clone(), None, self.p.tasks.clone())
            .until_shutdown(&request.cancel)
            .holding(permit);
        AgentBody::Sse(stream.boxed())
    }
}

fn endpoint_of(agent: &Agent, backend: &AgentBackend) -> Url {
    rpc_endpoint(&backend.url, &agent.spec.card)
}

fn upstream_failure(id: &Value, error: &A2aError) -> AgentBody {
    tracing::warn!(event = "a2a_upstream_failed", %error);
    match error {
        A2aError::Timeout => rpc(
            504,
            id,
            ErrorCode::Internal,
            "the agent did not answer in time",
        ),
        A2aError::Refused
        | A2aError::Unreachable
        | A2aError::Status { .. }
        | A2aError::TooLarge
        | A2aError::Malformed => rpc(
            502,
            id,
            ErrorCode::Internal,
            "the agent could not be reached",
        ),
    }
}

/// How a call of the agent ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Completed,
    UpstreamError,
    NotInvoked,
    Unknown,
    Cut(PartialReason),
}

fn end_of(error: &A2aError) -> End {
    match error {
        A2aError::Refused | A2aError::Unreachable => End::NotInvoked,
        A2aError::Status { .. } => End::UpstreamError,
        A2aError::Timeout | A2aError::TooLarge | A2aError::Malformed => End::Unknown,
    }
}

/// The text the call moved, for the token estimate of its settlement.
#[derive(Debug, Clone, Copy, Default)]
struct Tally {
    input_tokens: u64,
    output_tokens: u64,
    /// The platform reported these tokens and the operator registered its endpoint, so they are
    /// not an estimate.
    reported: bool,
    /// What a platform reported that the operator did not register: evidence that raises the
    /// estimate and never lowers it.
    upstream: Option<BridgeUsage>,
}

/// The admitted operation of one billed call and what its settlement needs.
struct Ledger {
    admission: Arc<dyn CallAdmission>,
    ticket: Ticket,
    op: AdmittedOp,
    version: PriceVersion,
    agent: AgentId,
    /// The agent a key of an agent identity acts as, when the call is made by one.
    actor: Option<AgentId>,
    rate: AgentRate,
    bound: Option<Money>,
    retries: u32,
    input_tokens: u64,
    /// The endpoint is the platform operator's: what it reports is believed. An organization's
    /// endpoint is its own, and it could report fewer tokens than it moved.
    platform_owned: bool,
}

/// The rate a sent message is billed at. An agent with no price, a price with no rate, or a token
/// price with one side missing is refused at admission under every scope (ruling 71), before its
/// guardrails or its backend are called; a free agent states `cost_per_query` 0.
fn agent_rate(agent: &Agent) -> Result<AgentRate, AppError> {
    rate(agent.spec.price.as_ref()).map_err(|gap| {
        tracing::error!(event = "agent_price_missing", agent = %agent.id, %gap);
        AppError::Admission(crate::admission::AdmissionFailure::Unboundable(UNPRICED))
    })
}

fn breakdown(version: PriceVersion, amount: Money) -> CostBreakdown {
    let lines = UnitPrice::new(amount.amount())
        .ok()
        .filter(|_| amount != Money::ZERO)
        .map(|unit_price| CostLine {
            meter: Meter::Input(InputUnit::Request),
            quantity: Quantity::from_u64(1),
            unit_price,
            amount,
        })
        .into_iter()
        .collect();
    CostBreakdown {
        total: amount,
        lines,
        price_missing: Default::default(),
        price_tier_fallback: Default::default(),
        price_version: version,
    }
}

impl Tally {
    /// The tokens of a platform the operator did not register, raised to what the gateway
    /// estimated: a reported figure below the estimate is not believed.
    fn floored(mut self) -> Tally {
        if let (Some(upstream), false) = (self.upstream, self.reported) {
            self.input_tokens = self.input_tokens.max(upstream.input_tokens);
            self.output_tokens = self.output_tokens.max(upstream.output_tokens);
        }
        self
    }

    /// The evidence of a completed settlement: an estimate says so and keeps what the platform
    /// reported next to it.
    fn evidence(&self) -> Value {
        match self.upstream {
            Some(upstream) => json!({
                "estimated": !self.reported,
                "upstream_usage": {
                    "input_tokens": upstream.input_tokens,
                    "output_tokens": upstream.output_tokens,
                },
            }),
            None => json!({"estimated": !self.reported}),
        }
    }
}

/// What the guardrails of an agent answered, as the JSON-RPC refusal that replaces the message or the
/// answer they refused; none when they allow it. `what` is `message` or `answer`.
fn guardrail_refusal(
    answer: GuardrailAnswer,
    (agent, id): (&Agent, &Value),
    what: &str,
) -> Option<AgentBody> {
    match answer {
        GuardrailAnswer::Allow => None,
        GuardrailAnswer::Blocked(reason) => Some(rpc(
            400,
            id,
            ErrorCode::InvalidRequest,
            &format!("the {what} was refused by a guardrail of this agent: {reason}"),
        )),
        GuardrailAnswer::Unavailable => {
            tracing::error!(event = "a2a_agent_guardrails_unavailable", agent = %agent.id, what);
            Some(rpc(
                503,
                id,
                ErrorCode::Server,
                "the guardrails of this agent cannot be applied",
            ))
        }
    }
}

/// The text of the answer of a JSON-RPC success body; none when it holds no result object.
fn answer_text(value: &Value) -> Option<String> {
    value
        .get("result")
        .and_then(Value::as_object)
        .map(result_text)
}

/// `held` with the text of the events a chunk of an agent stream carries. A `data` line that is
/// not a JSON object with a result is unreadable, so none: it cannot be checked.
fn held_text(mut held: String, chunk: &Bytes) -> Option<String> {
    let text = std::str::from_utf8(chunk).ok()?;
    for line in text.lines() {
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let event: Value = serde_json::from_str(payload.trim()).ok()?;
        let result = event.get("result").and_then(Value::as_object)?;
        held.push_str(&result_text(result));
        held.push('\n');
    }
    Some(held)
}

fn usage_of(requests: u64, tally: Tally) -> Usage {
    Usage {
        requests,
        usage_source: if tally.reported {
            UsageSource::Upstream
        } else {
            UsageSource::Estimated
        },
        input_uncached: tally.input_tokens,
        output_text: tally.output_tokens,
        ..Usage::default()
    }
}

impl Ledger {
    fn charge(&self, tally: Tally) -> Money {
        let estimate = Estimate {
            input_tokens: if tally.reported {
                tally.input_tokens
            } else {
                tally.input_tokens.max(self.input_tokens)
            },
            output_tokens: tally.output_tokens,
        };
        let amount = cost(&self.rate, &estimate).unwrap_or_else(|error| {
            tracing::error!(event = "a2a_cost_overflow", %error);
            self.bound.unwrap_or(Money::ZERO)
        });
        match self.bound {
            Some(bound) if bound.amount() < amount.amount() => bound,
            _ => amount,
        }
    }

    fn item(&self, end: End, tally: Tally) -> SettleItem {
        let (event, usage, amount, evidence) = match end {
            End::NotInvoked => (
                BillingEvent::SettleNotInvoked,
                usage_of(0, Tally::default()),
                Money::ZERO,
                None,
            ),
            End::UpstreamError => (
                BillingEvent::Settle {
                    basis: SettlementBasis::ProvenZero,
                },
                usage_of(0, Tally::default()),
                Money::ZERO,
                None,
            ),
            End::Completed => {
                let tally = tally.floored();
                (
                    BillingEvent::Settle {
                        basis: if tally.reported {
                            SettlementBasis::Authoritative
                        } else {
                            SettlementBasis::ContractEstimated
                        },
                    },
                    usage_of(1, tally),
                    self.charge(tally),
                    Some(tally.evidence()),
                )
            }
            End::Unknown => (
                BillingEvent::Settle {
                    basis: SettlementBasis::Unknown,
                },
                usage_of(1, tally),
                self.charge(tally),
                Some(json!({"estimated": true})),
            ),
            End::Cut(reason) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::PartialEvidence,
                },
                usage_of(1, tally),
                self.charge(tally),
                Some(json!({"estimated": true, "reason": reason})),
            ),
        };
        SettleItem {
            op: self.op.id,
            event,
            usage_detail: UsageDetail::Service {
                family: EndpointFamily::A2a,
                target: TargetRef::Agent(self.agent),
                deployment: None,
                provider: PROVIDER_LABEL.to_owned(),
                usage,
            },
            cost: breakdown(self.version, amount),
            evidence,
            meta: EventMeta {
                agent: Some(AgentAttribution {
                    actor: self.actor,
                    target: Some(self.agent),
                }),
                ..EventMeta::default()
            },
            free_quota: None,
            settle_at_reservation: None,
        }
    }

    /// Settles the operation; a failure is logged, the reconciliation of the ledger owns what is
    /// left of it.
    async fn settle(self, end: End, tally: Tally) {
        let item = self.item(end, tally);
        let result =
            settle_with_retries(&*self.admission, self.retries, self.ticket, vec![item], 0).await;
        if let Err(error) = result {
            tracing::error!(event = "a2a_settlement_failed", agent = %self.agent, %error);
        }
    }
}

impl<R: AgentRepo + 'static> AgentCaller<R> {
    fn price_version(&self) -> Result<PriceVersion, AppError> {
        let snapshot = self.p.snapshot.load();
        let catalog = snapshot
            .global
            .active_catalog
            .as_ref()
            .ok_or(AppError::Admission(
                crate::admission::AdmissionFailure::NotReady,
            ))?;
        Ok(PriceVersion {
            catalog: catalog.id,
            overrides: OverridesRevision(snapshot.global.overrides_revision),
        })
    }

    fn plan(
        &self,
        agent: &Agent,
        key: OperationKey,
        version: PriceVersion,
        input_tokens: u64,
        max_output: Option<u64>,
        bound: Option<Money>,
    ) -> CallPlan {
        let amount = bound.unwrap_or(Money::ZERO);
        CallPlan {
            captured_model: None,
            admit_effects: Vec::new(),
            served_group: ModelGroupId::new(agent.id.ulid()),
            deployment: None,
            provider: None,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            input: InputTokens {
                uncached: input_tokens,
                cache_read: 0,
            },
            max_output: max_output.unwrap_or(0),
            unboundable: bound.is_none().then_some(UNBOUNDABLE),
            n: 1,
            ops: vec![PlannedOp {
                key,
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::User,
                resource: ResourceRef::Agent(agent.id),
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound: UpperBound {
                    amount,
                    units: [(Meter::Input(InputUnit::Request), Quantity::from_u64(1))].into(),
                    price_version: version,
                },
                // A flat per-request price: no cost adjustment applies to it.
                priced_at: jiff::Timestamp::now(),
            }],
        }
    }

    async fn admit(
        &self,
        principal: &Principal,
        (agent, actor, rate): (&Agent, Option<AgentId>, AgentRate),
        request: &AgentRequest,
        rpc_request: &RpcRequest,
    ) -> Result<(Ledger, RateLimitHeaders), AppError> {
        let version = self.price_version()?;
        let key = OperationKey {
            request_id: request.request_id,
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let input_tokens = estimate_tokens(&input_text(rpc_request));
        let max_output = policy_number(agent, MAX_OUTPUT_KEY);
        let bound = upper_bound(&rate, input_tokens, max_output).map_err(|error| {
            tracing::error!(event = "a2a_bound_overflow", %error);
            AppError::Internal("the agent price cannot be bounded")
        })?;
        let session = session::limits(
            agent.spec.limit_policy.as_ref(),
            &request.headers,
            &rpc_request.params,
        )
        .map_err(|error| {
            tracing::error!(event = "a2a_session_policy_invalid", agent = %agent.id, %error);
            AppError::Internal("the session limits of the agent are not valid")
        })?;
        let plan = self.plan(agent, key, version, input_tokens, max_output, bound);
        let mut ticket = match &session {
            Some(session) => {
                self.p
                    .admission
                    .admit_session(principal, AGENT_SHAPE, plan, session)
                    .await?
            }
            None => self.p.admission.admit(principal, AGENT_SHAPE, plan).await?,
        };
        let op = ticket
            .operations()
            .iter()
            .find(|op| op.key == key)
            .cloned()
            .ok_or(AppError::Internal("the agent operation was not admitted"))?;
        if request.cancel.is_cancelled() {
            self.p.admission.abandon(ticket).await;
            return Err(AppError::Cancelled);
        }
        if let Err(error) = self.p.admission.dispatch(&mut ticket, &[key]).await {
            self.p.admission.abandon(ticket).await;
            return Err(error.into());
        }
        let headers = ticket.headers().clone();
        Ok((
            Ledger {
                admission: Arc::clone(&self.p.admission),
                ticket,
                op,
                version,
                agent: agent.id,
                actor,
                rate,
                bound,
                retries: self.p.cfg.settle_retries,
                input_tokens,
                platform_owned: agent.spec.owner_org.is_none(),
            },
            headers,
        ))
    }

    async fn billed(
        &self,
        principal: &Principal,
        (agent, actor, rate): (&Agent, Option<AgentId>, AgentRate),
        request: &AgentRequest,
        rpc_request: RpcRequest,
        upstream: Upstream,
    ) -> Result<AgentResponse, AppError> {
        let (ledger, headers) = self
            .admit(principal, (agent, actor, rate), request, &rpc_request)
            .await?;
        let call = self.call_for(agent, &rpc_request);
        let answered = if rpc_request.method == Method::MessageStream {
            self.streamed(ledger, &upstream, &call, request).await
        } else {
            self.sent(ledger, &upstream, &call, request).await
        };
        let body = self
            .guard_output(principal, (agent, &call.id), answered, &request.cancel)
            .await;
        Ok(AgentResponse {
            agent: agent.id,
            ratelimit: Some(headers),
            body,
        })
    }

    async fn sent(
        &self,
        ledger: Ledger,
        upstream: &Upstream,
        call: &RpcCall,
        request: &AgentRequest,
    ) -> AgentBody {
        let input_tokens = ledger.input_tokens;
        let sent = tokio::select! {
            () = request.cancel.cancelled() => None,
            result = self.upstream_send(upstream, call) => Some(result),
        };
        match sent {
            None => {
                let tally = Tally {
                    input_tokens,
                    output_tokens: 0,
                    ..Tally::default()
                };
                ledger
                    .settle(End::Cut(PartialReason::ClientCancelled), tally)
                    .await;
                rpc(499, &call.id, ErrorCode::Internal, "the client went away")
            }
            Some(Ok((answer, reported))) => {
                let (end, tally) = if is_error_answer(&answer) {
                    (End::UpstreamError, Tally::default())
                } else if let (Some(usage), true) = (reported, ledger.platform_owned) {
                    (
                        End::Completed,
                        Tally {
                            input_tokens: usage.input_tokens,
                            output_tokens: usage.output_tokens,
                            reported: true,
                            upstream: None,
                        },
                    )
                } else {
                    let output = estimate_tokens(&answer.to_string());
                    (
                        End::Completed,
                        Tally {
                            input_tokens,
                            output_tokens: output,
                            reported: false,
                            upstream: reported,
                        },
                    )
                };
                ledger.settle(end, tally).await;
                AgentBody::Json {
                    status: 200,
                    value: answer,
                }
            }
            Some(Err(error)) => {
                ledger.settle(end_of(&error), Tally::default()).await;
                upstream_failure(&call.id, &error)
            }
        }
    }

    async fn upstream_send(
        &self,
        upstream: &Upstream,
        call: &RpcCall,
    ) -> Result<(Value, Option<BridgeUsage>), A2aError> {
        match upstream {
            Upstream::A2a { backend, endpoint } => self
                .p
                .client
                .send(backend, endpoint, call)
                .await
                .map(|answer| (answer, None)),
            Upstream::Bridge(target) => target.send(call).await,
        }
    }

    async fn upstream_stream(
        &self,
        upstream: &Upstream,
        call: &RpcCall,
    ) -> Result<
        (
            BoxStream<'static, Result<SseEvent, A2aError>>,
            Option<BridgeUsage>,
        ),
        A2aError,
    > {
        match upstream {
            Upstream::A2a { backend, endpoint } => self
                .p
                .client
                .stream(backend, endpoint, call)
                .await
                .map(|events| (events, None)),
            Upstream::Bridge(target) => target.stream(call).await,
        }
    }

    async fn streamed(
        &self,
        ledger: Ledger,
        upstream: &Upstream,
        call: &RpcCall,
        request: &AgentRequest,
    ) -> AgentBody {
        let opened = tokio::select! {
            () = request.cancel.cancelled() => None,
            result = self.upstream_stream(upstream, call) => Some(result),
        };
        let (mut upstream, reported) = match opened {
            None => {
                let tally = Tally {
                    input_tokens: ledger.input_tokens,
                    output_tokens: 0,
                    ..Tally::default()
                };
                ledger
                    .settle(End::Cut(PartialReason::ClientCancelled), tally)
                    .await;
                return rpc(499, &call.id, ErrorCode::Internal, "the client went away");
            }
            Some(Err(error)) => {
                ledger.settle(end_of(&error), Tally::default()).await;
                return upstream_failure(&call.id, &error);
            }
            Some(Ok(opened)) => opened,
        };
        let first = tokio::select! {
            () = request.cancel.cancelled() => None,
            event = upstream.next() => Some(event),
        };
        match first {
            None => {
                let tally = Tally {
                    input_tokens: ledger.input_tokens,
                    output_tokens: 0,
                    ..Tally::default()
                };
                ledger
                    .settle(End::Cut(PartialReason::ClientCancelled), tally)
                    .await;
                rpc(499, &call.id, ErrorCode::Internal, "the client went away")
            }
            Some(Some(Ok(head))) => {
                let platform_owned = ledger.platform_owned;
                let relay = Relay::new(
                    upstream,
                    Some(head),
                    call.id.clone(),
                    Some(ledger),
                    self.p.tasks.clone(),
                )
                .until_shutdown(&request.cancel)
                .reporting(reported, platform_owned);
                AgentBody::Sse(relay.boxed())
            }
            Some(Some(Err(error))) => {
                ledger.settle(end_of(&error), Tally::default()).await;
                upstream_failure(&call.id, &error)
            }
            Some(None) => {
                ledger.settle(End::Unknown, Tally::default()).await;
                rpc(
                    502,
                    &call.id,
                    ErrorCode::Internal,
                    "the agent sent no event",
                )
            }
        }
    }
}

/// The concurrency permit of a relayed stream that is not billed; releasing it counts the request
/// and gives the permit back.
struct Permit {
    admission: Arc<dyn CallAdmission>,
    ticket: Ticket,
    retries: u32,
}

impl Permit {
    async fn release(self) {
        let result =
            settle_with_retries(&*self.admission, self.retries, self.ticket, Vec::new(), 0).await;
        if let Err(error) = result {
            tracing::error!(event = "a2a_permit_release_failed", %error);
        }
    }
}

fn frame(payload: &str) -> Bytes {
    Bytes::from(format!("data: {payload}\n\n"))
}

/// The events of an agent stream on their way to the client, committed once the first event was
/// read. An error after that ends the stream with one JSON-RPC error event; a billed call settles
/// when the stream has ended, was cut, or the client went away.
struct Relay {
    upstream: Option<BoxStream<'static, Result<SseEvent, A2aError>>>,
    head: Option<SseEvent>,
    out: VecDeque<Bytes>,
    id: Value,
    ledger: Option<Ledger>,
    permit: Option<Permit>,
    tally: Tally,
    settling: Option<JoinHandle<()>>,
    tasks: TaskTracker,
    answered: bool,
    /// Ends the relay when the gateway shuts down, and keeps the drain waiting for it until then.
    shutdown: Option<(Pin<Box<WaitForCancellationFutureOwned>>, TaskTrackerToken)>,
}

impl Relay {
    fn new(
        upstream: BoxStream<'static, Result<SseEvent, A2aError>>,
        head: Option<SseEvent>,
        id: Value,
        ledger: Option<Ledger>,
        tasks: TaskTracker,
    ) -> Relay {
        let tally = Tally {
            input_tokens: ledger.as_ref().map_or(0, |ledger| ledger.input_tokens),
            output_tokens: 0,
            ..Tally::default()
        };
        Relay {
            upstream: Some(upstream),
            head,
            out: VecDeque::new(),
            id,
            ledger,
            permit: None,
            tally,
            settling: None,
            tasks,
            answered: false,
            shutdown: None,
        }
    }

    /// The relay is part of the calls shutdown waits for, and is cut with partial evidence when
    /// `cancel` fires (design §3: a signalled server cancels the relay once the drain grace is over).
    fn until_shutdown(mut self, cancel: &CancellationToken) -> Relay {
        self.shutdown = Some((
            Box::pin(cancel.clone().cancelled_owned()),
            self.tasks.token(),
        ));
        self
    }

    /// The platform reported the tokens of the whole answer. Those of a platform the operator
    /// registered are the settlement, without an estimate of the events added on top; those of any
    /// other are evidence the settlement is floored with.
    fn reporting(mut self, usage: Option<BridgeUsage>, platform_owned: bool) -> Relay {
        match usage {
            Some(usage) if platform_owned => {
                self.tally = Tally {
                    input_tokens: usage.input_tokens,
                    output_tokens: usage.output_tokens,
                    reported: true,
                    upstream: None,
                };
            }
            Some(usage) => self.tally.upstream = Some(usage),
            None => {}
        }
        self
    }

    fn holding(mut self, permit: Permit) -> Relay {
        self.permit = Some(permit);
        self
    }

    fn accept(&mut self, event: &SseEvent) {
        let Ok(payload) = serde_json::from_str::<Value>(&event.data) else {
            tracing::warn!(event = "a2a_stream_event_dropped", reason = "not_json");
            return;
        };
        if !is_error_answer(&payload) {
            self.answered = true;
            if !self.tally.reported {
                self.tally.output_tokens = self
                    .tally
                    .output_tokens
                    .saturating_add(estimate_tokens(&event.data));
            }
        }
        self.out.push_back(frame(&payload.to_string()));
    }

    fn finish(&mut self, end: End) {
        self.upstream = None;
        if let Some(ledger) = self.ledger.take() {
            let tally = self.tally;
            self.settling = Some(self.tasks.spawn(ledger.settle(end, tally)));
        } else if let Some(permit) = self.permit.take() {
            self.settling = Some(self.tasks.spawn(permit.release()));
        }
    }

    fn interrupted(&mut self) {
        let error = error_body(&self.id, ErrorCode::Internal, STREAM_BROKEN);
        self.out.push_back(frame(&error.to_string()));
        self.finish(End::Cut(PartialReason::StreamInterrupted));
    }
}

impl futures_util::Stream for Relay {
    type Item = Result<Bytes, io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(head) = this.head.take() {
                this.accept(&head);
            }
            if let Some(chunk) = this.out.pop_front() {
                return Poll::Ready(Some(Ok(chunk)));
            }
            if let Some(handle) = this.settling.as_mut() {
                drop(ready!(Pin::new(handle).poll(cx)));
                this.settling = None;
                return Poll::Ready(None);
            }
            if this.upstream.is_some()
                && let Some((cancelled, _)) = this.shutdown.as_mut()
                && cancelled.as_mut().poll(cx).is_ready()
            {
                this.interrupted();
                continue;
            }
            let Some(upstream) = this.upstream.as_mut() else {
                return Poll::Ready(None);
            };
            match ready!(upstream.poll_next_unpin(cx)) {
                Some(Ok(event)) => this.accept(&event),
                Some(Err(error)) => {
                    tracing::warn!(event = "a2a_stream_cut", %error);
                    this.interrupted();
                }
                None => {
                    let end = if this.answered {
                        End::Completed
                    } else {
                        End::UpstreamError
                    };
                    this.finish(end);
                }
            }
        }
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        if let Some(ledger) = self.ledger.take() {
            let tally = self.tally;
            self.tasks
                .spawn(ledger.settle(End::Cut(PartialReason::ClientCancelled), tally));
        } else if let Some(permit) = self.permit.take() {
            self.tasks.spawn(permit.release());
        }
    }
}

/// The model prefix that addresses a registered agent on a chat request (`a2a/<agent>`).
pub const AGENT_MODEL_PREFIX: &str = "a2a/";

/// A chat completion request addressed to a registered agent.
pub struct AgentChatRequest {
    pub request: chat::Request,
    pub headers: Vec<(String, String)>,
    pub request_id: RequestId,
    pub cancel: CancellationToken,
    /// The caller's credentials for the model call of a stored agent definition (§8.23.7.1).
    pub caller: Option<CallerCall>,
}

/// What a chat to an agent answers with.
#[derive(Debug)]
pub enum AgentChatBody {
    /// The chat completion object.
    Complete(Value),
    /// The frames of a chat completion stream, `[DONE]` last. An agent chat is always asked for
    /// its whole answer, which a stream carries as one chunk: the stream starts after the agent
    /// has answered, so nothing is ever sent that the settlement does not cover.
    Frames(Vec<Bytes>),
}

pub struct AgentChatResponse {
    /// The agent the model name resolved to, for the request log.
    pub agent: AgentId,
    pub ratelimit: Option<RateLimitHeaders>,
    pub body: AgentChatBody,
}

impl std::fmt::Debug for AgentChatResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentChatResponse").finish_non_exhaustive()
    }
}

fn agent_failure(status: u16) -> AppError {
    let class = if status == 504 {
        UpstreamErrorClass::Timeout
    } else {
        UpstreamErrorClass::Server
    };
    AppError::Upstream(UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    })
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn chat_frame(value: &Value) -> Bytes {
    Bytes::from(format!("data: {value}\n\n"))
}

fn chat_chunk(id: &str, created: u64, model: &str, delta: Value, finish: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    })
}

impl<R: AgentRepo + 'static> AgentCaller<R> {
    /// A chat to the agent `request.request.model` names (`a2a/<agent>`): the same lookup,
    /// authorization, admission, dispatch and settlement as a `message/send` to it, with the
    /// conversation as the message and the agent's answer as the completion. A parameter the
    /// message cannot carry, a tool and a part that is not text or an inline image are refused
    /// before anything is admitted.
    pub async fn chat(
        &self,
        principal: &Principal,
        request: AgentChatRequest,
    ) -> Result<AgentChatResponse, AppError> {
        let name = request
            .request
            .model
            .strip_prefix(AGENT_MODEL_PREFIX)
            .filter(|name| !name.is_empty())
            .ok_or(AppError::ModelNotFound)?
            .to_owned();
        let (agent, _) = self.reachable(principal, &name).await?;
        if agent.spec.backend_kind == MODEL_GROUP_BACKEND {
            return self.chat_defined(principal, &agent, request).await;
        }
        let AgentChatRequest {
            request: chat,
            headers,
            request_id,
            cancel,
            caller,
        } = request;
        if !unsent_params(&chat).is_empty() {
            return Err(invalid(
                "an agent takes the conversation only, the request names a parameter it cannot carry",
            ));
        }
        let id = request_id.to_string();
        let message = message_of_chat(&chat.messages, &Ulid::new().to_string())
            .map_err(|Unrepresentable| invalid("the conversation cannot be sent to an agent"))?;
        let body = chat_request(message, false, &id);
        let answered = self
            .call(
                principal,
                &name,
                AgentRequest {
                    headers,
                    body: Bytes::from(body.to_string()),
                    gateway_url: String::new(),
                    request_id,
                    cancel,
                    caller,
                },
            )
            .await?;
        let AgentBody::Json { status, value } = answered.body else {
            return Err(AppError::Internal("an agent chat was answered by a stream"));
        };
        if status == 400 {
            return Err(invalid("the agent refused the request"));
        }
        if status != 200 || is_error_answer(&value) {
            return Err(agent_failure(status));
        }
        let result = value
            .get("result")
            .and_then(Value::as_object)
            .ok_or_else(|| agent_failure(502))?;
        let text = result_text(result);
        if text.is_empty() && state_of(result).is_some_and(|state| FAILED_STATES.contains(&state)) {
            return Err(agent_failure(502));
        }
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        let completion = format!("chatcmpl-{id}");
        let body = if chat.stream == Some(true) {
            AgentChatBody::Frames(vec![
                chat_frame(&chat_chunk(
                    &completion,
                    created,
                    &chat.model,
                    json!({"role": "assistant", "content": text}),
                    Value::Null,
                )),
                chat_frame(&chat_chunk(
                    &completion,
                    created,
                    &chat.model,
                    json!({}),
                    json!("stop"),
                )),
                Bytes::from_static(b"data: [DONE]\n\n"),
            ])
        } else {
            AgentChatBody::Complete(json!({
                "id": completion,
                "object": "chat.completion",
                "created": created,
                "model": chat.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
            }))
        };
        Ok(AgentChatResponse {
            agent: answered.agent,
            ratelimit: answered.ratelimit,
            body,
        })
    }
}

impl<R: AgentRepo + 'static> AgentCalls for AgentCaller<R> {
    fn card(
        &self,
        principal: &Principal,
        agent: &str,
        gateway_url: &str,
        client_headers: &[(String, String)],
    ) -> impl Future<Output = Result<Value, AppError>> + Send {
        AgentCaller::card(self, principal, agent, gateway_url, client_headers)
    }

    fn call(
        &self,
        principal: &Principal,
        agent: &str,
        request: AgentRequest,
    ) -> impl Future<Output = Result<AgentResponse, AppError>> + Send {
        AgentCaller::call(self, principal, agent, request)
    }

    fn chat(
        &self,
        principal: &Principal,
        request: AgentChatRequest,
    ) -> impl Future<Output = Result<AgentChatResponse, AppError>> + Send {
        AgentCaller::chat(self, principal, request)
    }
}

/// The caller's own credentials and chat-route context, which the model call of a stored agent
/// definition is made with (§8.23.7.1): the call is authenticated, admitted, limited and billed
/// as the caller's own chat completion, never as the agent's. An entry without them serves no
/// definition.
pub struct CallerCall {
    pub creds: Option<Credentials>,
    /// The context of the chat completions route: the key's route allowlist is judged against it
    /// for the model call, after the agent route allowed the call to the agent.
    pub ctx: RequestContext,
    pub trace: Option<TraceRef>,
}

/// Runs the chat completion a stored agent definition makes, through the caller's normal pipeline
/// (and its tool loop when the definition offers MCP servers): the caller's key is authenticated,
/// admitted, rate limited and billed for it like any chat call (§8.23.7.1). The answer is the
/// whole chat completion object; a definition asks for no stream. The principal names the
/// definition as its `agent_target`, which the usage events of the call keep as their agent
/// target; the caller's key still pays.
pub trait AgentModelCalls: Send + Sync {
    fn complete(
        &self,
        principal: Arc<Principal>,
        inbound: Inbound,
    ) -> BoxFuture<'static, Result<Value, AppError>>;
}

/// The chat request fields a client may not send to a definition: the definition alone decides
/// the tools its model is offered (§8.23.7.1).
const CLIENT_TOOL_FIELDS: [&str; 4] = ["tools", "tool_choice", "functions", "function_call"];

/// Why a definition is not called: refused before anything is admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefinitionRefusal {
    /// The client tried to set what the definition fixes (tools, or the system prompt).
    Overrides(&'static str),
    /// The trace header the agent requires is missing.
    TraceMissing,
    /// The pinned group or a server is deleted or out of the caller's reach (409).
    BackendUnavailable,
    /// No model runner is wired, or the entry did not carry the caller's credentials (501).
    NotServed,
    /// An A2A message to a definition with a tool that waits for the client's approval, which a
    /// text message cannot give (501): refused before the model is called.
    ApprovalUnservable,
}

impl DefinitionRefusal {
    fn status(self) -> u16 {
        match self {
            DefinitionRefusal::Overrides(_) | DefinitionRefusal::TraceMissing => 400,
            DefinitionRefusal::BackendUnavailable => 409,
            DefinitionRefusal::NotServed | DefinitionRefusal::ApprovalUnservable => 501,
        }
    }

    fn message(self) -> &'static str {
        match self {
            DefinitionRefusal::Overrides(message) => message,
            DefinitionRefusal::TraceMissing => {
                "this agent requires the x-litellm-trace-id header on all requests"
            }
            DefinitionRefusal::BackendUnavailable => {
                "the model group or an MCP server of this agent is not available to the caller"
            }
            DefinitionRefusal::NotServed => "this agent backend is not served by the gateway",
            DefinitionRefusal::ApprovalUnservable => {
                "a tool of this agent waits for the client's approval, which an A2A message cannot give"
            }
        }
    }

    fn app_error(self) -> AppError {
        match self {
            DefinitionRefusal::Overrides(_) | DefinitionRefusal::TraceMissing => {
                invalid(self.message())
            }
            DefinitionRefusal::BackendUnavailable => {
                AppError::Platform(PlatformError::AgentBackendUnavailable)
            }
            DefinitionRefusal::NotServed | DefinitionRefusal::ApprovalUnservable => {
                AppError::Platform(PlatformError::AgentBackendNotServed)
            }
        }
    }

    fn rpc(self, id: &Value) -> AgentBody {
        let code = match self {
            DefinitionRefusal::Overrides(_) | DefinitionRefusal::TraceMissing => {
                ErrorCode::InvalidRequest
            }
            DefinitionRefusal::BackendUnavailable
            | DefinitionRefusal::NotServed
            | DefinitionRefusal::ApprovalUnservable => ErrorCode::Server,
        };
        rpc(self.status(), id, code, self.message())
    }
}

/// Whether the client sent a value for `field` (an explicit `null` sends none).
fn sent(chat: &Map<String, Value>, field: &str) -> bool {
    chat.get(field).is_some_and(|value| !value.is_null())
}

/// The client's part of a chat to a definition, refused when it sets what the definition fixes:
/// any tool field, and a system or developer message when the definition has a system prompt.
fn client_overrides(chat: &Map<String, Value>, has_prompt: bool) -> Option<DefinitionRefusal> {
    if CLIENT_TOOL_FIELDS.iter().any(|field| sent(chat, field)) {
        return Some(DefinitionRefusal::Overrides(
            "the tools of this agent are set by its definition; the request may not name tools",
        ));
    }
    let instructs = chat
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                matches!(
                    message.get("role").and_then(Value::as_str),
                    Some("system" | "developer")
                )
            })
        });
    (has_prompt && instructs).then_some(DefinitionRefusal::Overrides(
        "the system prompt of this agent is set by its definition; the request may not send one",
    ))
}

/// The tool entry of one MCP server for the caller's tool loop (`litellm_proxy/mcp/<name>`).
fn tool_entry(server: &str, tool: &AgentMcpTool) -> Value {
    let mut entry = json!({
        "type": "mcp",
        "server_label": server,
        "server_url": format!("litellm_proxy/mcp/{server}"),
        "require_approval": if tool.auto_execute { "never" } else { "always" },
    });
    if let Some(names) = &tool.allowed_tools
        && let Some(object) = entry.as_object_mut()
    {
        object.insert("allowed_tools".to_owned(), json!(names));
    }
    entry
}

impl<R: AgentRepo + 'static> AgentCaller<R> {
    /// The chat request a definition makes of `chat` for `principal` (§8.23.7.1): the pinned group
    /// by its current name, the system prompt first, the definition's MCP servers as the only
    /// tools and no stream. The group and every server are judged again under the caller, with
    /// the same predicates keys are judged by, so a deleted, renamed-away, shadowed or ungranted
    /// one fails closed instead of reaching another group or offering fewer tools.
    fn defined_chat(
        &self,
        principal: &Principal,
        agent: &Agent,
        headers: &[(String, String)],
        mut chat: Map<String, Value>,
    ) -> Result<Value, DefinitionRefusal> {
        let definition = agent
            .spec
            .definition
            .as_ref()
            .ok_or(DefinitionRefusal::BackendUnavailable)?;
        if agent.spec.require_trace_id && header(headers, TRACE_HEADER).is_none() {
            return Err(DefinitionRefusal::TraceMissing);
        }
        if let Some(refusal) = client_overrides(&chat, definition.system_prompt.is_some()) {
            return Err(refusal);
        }
        let snapshot = self.p.snapshot.load();
        let ModelGroupRef::Pinned(pinned) = definition.model_group else {
            return Err(DefinitionRefusal::BackendUnavailable);
        };
        let reached = crate::auth::reachable_exact_group(
            &snapshot,
            principal.org,
            Some(principal.team),
            &ModelGroupRef::Pinned(pinned),
        );
        let same_group = |(_, name): &(ModelGroupId, String)| {
            crate::auth::resolve_requested_model(&snapshot, principal, name).group() == Some(pinned)
        };
        let Some((_, group)) = reached.filter(same_group) else {
            tracing::warn!(
                event = "agent_definition_backend_unavailable",
                agent = %agent.id,
                part = "model_group"
            );
            return Err(DefinitionRefusal::BackendUnavailable);
        };
        let mut tools = Vec::with_capacity(definition.mcp_tools.len());
        for tool in &definition.mcp_tools {
            let Some(server) = crate::mcp::authz::reachable_server(
                &snapshot,
                principal.org,
                Some(principal.team),
                principal.project,
                tool.server_id,
            ) else {
                tracing::warn!(
                    event = "agent_definition_backend_unavailable",
                    agent = %agent.id,
                    part = "mcp_server"
                );
                return Err(DefinitionRefusal::BackendUnavailable);
            };
            tools.push(tool_entry(&server.def.name, tool));
        }
        let mut messages = Vec::new();
        if let Some(prompt) = &definition.system_prompt {
            messages.push(json!({"role": "system", "content": prompt}));
        }
        if let Some(Value::Array(sent)) = chat.remove("messages") {
            messages.extend(sent);
        }
        chat.insert("model".to_owned(), Value::String(group));
        chat.insert("messages".to_owned(), Value::Array(messages));
        chat.insert("stream".to_owned(), Value::Bool(false));
        chat.remove("stream_options");
        for field in CLIENT_TOOL_FIELDS {
            chat.remove(field);
        }
        if !tools.is_empty() {
            chat.insert("tools".to_owned(), Value::Array(tools));
        }
        Ok(Value::Object(chat))
    }

    /// Runs the chat a definition made under the caller's own credentials, the caller paying and
    /// the definition named as the agent target of its usage events.
    async fn run_defined(
        &self,
        principal: &Principal,
        agent: AgentId,
        caller: Option<CallerCall>,
        (headers, request_id, cancel): (Vec<(String, String)>, RequestId, CancellationToken),
        body: Value,
    ) -> Result<Value, AppError> {
        let (Some(models), Some(caller)) = (self.p.models.as_ref(), caller) else {
            return Err(DefinitionRefusal::NotServed.app_error());
        };
        let inbound = Inbound {
            creds: caller.creds,
            ctx: caller.ctx,
            headers,
            api_version: None,
            body: Bytes::from(body.to_string()),
            request_id,
            trace: caller.trace,
            cancel,
        };
        let mut principal = principal.clone();
        principal.agent_target = Some(agent);
        models.complete(Arc::new(principal), inbound).await
    }

    /// A chat completion to a definition (`model = a2a/<agent>`): the client's conversation and
    /// parameters, the definition's group, prompt and tools, billed to the caller (§8.23.7.1). A
    /// stream is asked of the model whole and sent as one chunk, like any agent chat.
    async fn chat_defined(
        &self,
        principal: &Principal,
        agent: &Agent,
        request: AgentChatRequest,
    ) -> Result<AgentChatResponse, AppError> {
        let streamed = request.request.stream == Some(true);
        let model = request.request.model.clone();
        let Value::Object(chat) = serde_json::to_value(&request.request)
            .map_err(|_| AppError::Internal("request encoding"))?
        else {
            return Err(AppError::Internal("request encoding"));
        };
        let body = self
            .defined_chat(principal, agent, &request.headers, chat)
            .map_err(DefinitionRefusal::app_error)?;
        let mut completion = self
            .run_defined(
                principal,
                agent.id,
                request.caller,
                (request.headers, request.request_id, request.cancel),
                body,
            )
            .await?;
        if let Some(object) = completion.as_object_mut() {
            object.insert("model".to_owned(), Value::String(model.clone()));
        }
        let body = if streamed {
            let (delta, finish) = completion_delta(&completion);
            let id = completion
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let created = completion
                .get("created")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            AgentChatBody::Frames(vec![
                chat_frame(&chat_chunk(&id, created, &model, delta, Value::Null)),
                chat_frame(&chat_chunk(&id, created, &model, json!({}), finish)),
                Bytes::from_static(b"data: [DONE]\n\n"),
            ])
        } else {
            AgentChatBody::Complete(completion)
        };
        Ok(AgentChatResponse {
            agent: agent.id,
            ratelimit: None,
            body,
        })
    }

    /// An A2A call to a definition: `message/send` and `message/stream` of a text message become
    /// the definition's chat with that message, answered as a message or as the four events of a
    /// whole answer; the definition keeps no tasks, so every other method is not found.
    async fn call_defined(
        &self,
        principal: &Principal,
        agent: &Agent,
        request: AgentRequest,
        rpc_request: &RpcRequest,
    ) -> Result<AgentResponse, AppError> {
        let id = rpc_request.id.clone();
        let plain = |body| AgentResponse {
            agent: agent.id,
            ratelimit: None,
            body,
        };
        let stream = match rpc_request.method {
            Method::MessageSend => false,
            Method::MessageStream => true,
            _ => {
                return Ok(plain(rpc(
                    404,
                    &id,
                    ErrorCode::MethodNotFound,
                    "this agent keeps no tasks; it answers message/send and message/stream",
                )));
            }
        };
        let Some(text) = message_text(&rpc_request.params) else {
            return Ok(plain(rpc(
                400,
                &id,
                ErrorCode::InvalidParams,
                "this agent takes a message of text parts only",
            )));
        };
        let mut chat = Map::new();
        chat.insert(
            "messages".to_owned(),
            json!([{"role": "user", "content": text}]),
        );
        let body = match self.defined_chat(principal, agent, &request.headers, chat) {
            Ok(body) => body,
            Err(refusal) => return Ok(plain(refusal.rpc(&id))),
        };
        let waits_for_approval =
            agent.spec.definition.as_ref().is_some_and(|definition| {
                definition.mcp_tools.iter().any(|tool| !tool.auto_execute)
            });
        if waits_for_approval {
            return Ok(plain(DefinitionRefusal::ApprovalUnservable.rpc(&id)));
        }
        if self.p.models.is_none() || request.caller.is_none() {
            return Ok(plain(DefinitionRefusal::NotServed.rpc(&id)));
        }
        let completion = self
            .run_defined(
                principal,
                agent.id,
                request.caller,
                (request.headers, request.request_id, request.cancel),
                body,
            )
            .await?;
        let answer = completion_text(&completion);
        let message_id = Ulid::new().to_string();
        if !stream {
            return Ok(plain(AgentBody::Json {
                status: 200,
                value: message_answer(&id, &answer, &message_id),
            }));
        }
        let context = rpc_request
            .params
            .get("message")
            .and_then(|message| message.get("contextId"))
            .and_then(Value::as_str)
            .filter(|context| !context.is_empty())
            .map_or_else(|| Ulid::new().to_string(), str::to_owned);
        let frames: Vec<Result<Bytes, io::Error>> =
            answer_events(&id, &answer, &message_id, &context)
                .into_iter()
                .map(|event| Ok(frame(&event.data)))
                .collect();
        Ok(plain(AgentBody::Sse(
            futures_util::stream::iter(frames).boxed(),
        )))
    }
}

/// The first choice of a chat completion as one stream delta and its finish reason. A tool call
/// the loop handed back for the client's approval stays in the delta, each call with its stream
/// `index`, so a streamed answer asks for the same approval the whole one does.
fn completion_delta(completion: &Value) -> (Value, Value) {
    let mut delta = json!({"role": "assistant", "content": completion_text(completion)});
    if let Some(Value::Array(calls)) = completion.pointer("/choices/0/message/tool_calls") {
        let indexed: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                let mut call = call.clone();
                if let Some(object) = call.as_object_mut() {
                    object.insert("index".to_owned(), json!(index));
                }
                call
            })
            .collect();
        if let Some(object) = delta.as_object_mut() {
            object.insert("tool_calls".to_owned(), Value::Array(indexed));
        }
    }
    let finish = completion
        .pointer("/choices/0/finish_reason")
        .filter(|reason| reason.is_string())
        .cloned()
        .unwrap_or_else(|| json!("stop"));
    (delta, finish)
}

/// The text of the first choice of a chat completion object.
fn completion_text(completion: &Value) -> String {
    completion
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}
