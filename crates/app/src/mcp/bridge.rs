//! The LLM tool bridge (design §8.10.17): MCP tools named in a request's `tools` become function
//! tools, and the gateway runs the model and tool loop for the calls it may execute. Access is
//! always decided by the one tool call pipeline for the caller's own principal.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::ids::McpServerId;
use litellm_domain::mcp::session::RouteScope;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::McpPrincipal;
use super::call::{CallSource, McpCallError, ToolCallOutcome, ToolCallRequest};
use super::features::{FeatureError, ToolCatalog, ToolInvoker};

pub const DEFAULT_MAX_ROUNDS: u32 = 10;
const GATEWAY_SERVER_URL: &str = "litellm_proxy";
const GATEWAY_SERVER_PREFIX: &str = "litellm_proxy/mcp/";
const MAX_FUNCTION_NAME: usize = 64;
const MAX_TOOL_RESULT_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BridgeError {
    #[error("the tool catalog is unavailable")]
    Catalog,
    #[error("two tools map to the function name `{0}`")]
    NameCollision(String),
}

impl From<FeatureError> for BridgeError {
    fn from(_: FeatureError) -> BridgeError {
        BridgeError::Catalog
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedTool {
    pub function_name: String,
    pub tool_name: String,
    pub scope: RouteScope,
    pub auto_execute: bool,
    pub function: Value,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Expanded {
    pub tools: Vec<ExpandedTool>,
    /// The request's own tools, in order, that the bridge leaves to the client.
    pub passthrough: Vec<Value>,
}

impl Expanded {
    /// The `tools` array to send to the model: the client's own tools and the expanded functions.
    pub fn model_tools(&self) -> Vec<Value> {
        self.passthrough
            .iter()
            .cloned()
            .chain(self.tools.iter().map(|tool| tool.function.clone()))
            .collect()
    }

    fn expanded(&self, function_name: &str) -> Option<&ExpandedTool> {
        self.tools.iter().find(|t| t.function_name == function_name)
    }

    fn is_client_function(&self, name: &str) -> bool {
        self.passthrough.iter().any(|tool| {
            tool.pointer("/function/name").and_then(Value::as_str) == Some(name)
                || tool.get("name").and_then(Value::as_str) == Some(name)
        })
    }
}

fn scope_of(server_url: &str, gateway_base: &str) -> Option<RouteScope> {
    if server_url == GATEWAY_SERVER_URL {
        return Some(RouteScope::Aggregate);
    }
    if let Some(name) = server_url.strip_prefix(GATEWAY_SERVER_PREFIX) {
        return (!name.is_empty() && !name.contains('/'))
            .then(|| RouteScope::Server(name.to_owned()));
    }
    let rest = server_url
        .strip_prefix(gateway_base.trim_end_matches('/'))
        .filter(|rest| rest.starts_with('/'))?;
    let path = rest.split(['?', '#']).next().unwrap_or_default();
    match path.strip_prefix("/mcp/") {
        Some(name) if !name.is_empty() && !name.contains('/') => {
            Some(RouteScope::Server(name.to_owned()))
        }
        _ if path == "/mcp" => Some(RouteScope::Aggregate),
        _ => None,
    }
}

/// The route scope a request `tools` entry names, when it is an MCP entry for this gateway.
pub fn gateway_scope(spec: &Value, gateway_base: &str) -> Option<RouteScope> {
    (spec.get("type").and_then(Value::as_str) == Some("mcp"))
        .then(|| spec.get("server_url").and_then(Value::as_str))
        .flatten()
        .and_then(|url| scope_of(url, gateway_base))
}

pub(crate) fn function_name_of(tool_name: &str) -> String {
    tool_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_FUNCTION_NAME)
        .collect()
}

/// Whether a tool runs without asking the client: `require_approval` is `"never"`, or an object
/// naming the tool under `never.tool_names`. The default is to ask.
fn auto_execute(spec: &Value, tool_name: &str) -> bool {
    match spec.get("require_approval") {
        Some(Value::String(mode)) => mode == "never",
        Some(Value::Object(modes)) => modes
            .get("never")
            .and_then(|never| never.get("tool_names"))
            .and_then(Value::as_array)
            .is_some_and(|names| names.iter().any(|n| n.as_str() == Some(tool_name))),
        _ => false,
    }
}

fn allowed(spec: &Value, tool_name: &str) -> bool {
    match spec.get("allowed_tools") {
        Some(Value::Array(names)) => names.iter().any(|n| n.as_str() == Some(tool_name)),
        _ => true,
    }
}

/// Expands the MCP entries of `tools` into function tools. Only tools the principal can see
/// exist, so a principal without access to a server expands nothing for it.
pub async fn expand<C: ToolCatalog>(
    catalog: &C,
    principal: &McpPrincipal,
    gateway_base: &str,
    request_tools: &[Value],
) -> Result<Expanded, BridgeError> {
    let mut expanded = Expanded::default();
    let mut names: BTreeMap<String, (McpServerId, String)> = BTreeMap::new();
    for spec in request_tools {
        let Some(scope) = gateway_scope(spec, gateway_base) else {
            expanded.passthrough.push(spec.clone());
            continue;
        };
        for tool in catalog.all_tools(principal, &scope).await? {
            if !allowed(spec, &tool.name) {
                continue;
            }
            let function_name = function_name_of(&tool.name);
            let identity = (tool.server, tool.name.clone());
            match names.get(&function_name) {
                Some(existing) if *existing == identity => continue,
                Some(_) => return Err(BridgeError::NameCollision(function_name)),
                None => {
                    names.insert(function_name.clone(), identity);
                }
            }
            expanded.tools.push(ExpandedTool {
                auto_execute: auto_execute(spec, &tool.name),
                function: json!({
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }),
                function_name,
                tool_name: tool.name,
                scope: scope.clone(),
            });
        }
    }
    Ok(expanded)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoundUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

impl RoundUsage {
    fn add(self, other: RoundUsage) -> RoundUsage {
        RoundUsage {
            prompt_tokens: self.prompt_tokens + other.prompt_tokens,
            completion_tokens: self.completion_tokens + other.completion_tokens,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelReply {
    pub message: Value,
    pub usage: RoundUsage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundFailure {
    BudgetDenied,
    Cancelled,
    Failed,
}

/// One model call of the loop. Each round is its own attempt sequence under the request, so
/// `round` is the `part_index` the implementation books it under.
pub trait RoundModel: Send + Sync {
    fn round<'a>(
        &'a self,
        round: u32,
        messages: &'a [Value],
        tools: &'a [Value],
    ) -> BoxFuture<'a, Result<ModelReply, RoundFailure>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    Completed,
    MaxRounds,
    /// The model asked for tools the client must run or approve; nothing was executed for them.
    ClientAction,
    Cancelled,
    BudgetExhausted,
    ModelFailed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundRecord {
    pub round: u32,
    pub usage: RoundUsage,
    pub tool_calls: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopOutcome {
    pub messages: Vec<Value>,
    pub rounds: Vec<RoundRecord>,
    pub usage: RoundUsage,
    pub stop: StopReason,
}

#[derive(Debug, Clone, Copy)]
pub struct LoopConfig {
    pub max_rounds: u32,
}

impl Default for LoopConfig {
    fn default() -> LoopConfig {
        LoopConfig {
            max_rounds: DEFAULT_MAX_ROUNDS,
        }
    }
}

struct ModelCall {
    id: String,
    name: String,
    arguments: String,
}

fn calls_of(message: &Value) -> Vec<ModelCall> {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|call| ModelCall {
            id: call
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            name: call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            arguments: call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}")
                .to_owned(),
        })
        .collect()
}

fn tool_message(call_id: &str, content: String) -> Value {
    json!({ "role": "tool", "tool_call_id": call_id, "content": content })
}

fn clip(mut text: String) -> String {
    if text.len() > MAX_TOOL_RESULT_BYTES {
        let mut end = MAX_TOOL_RESULT_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push_str("\n[truncated]");
    }
    text
}

fn outcome_text(outcome: &ToolCallOutcome) -> String {
    let parts: Vec<String> = outcome
        .content
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|part| match part.get("text").and_then(Value::as_str) {
            Some(text) => text.to_owned(),
            None => "[non-text content]".to_owned(),
        })
        .collect();
    let text = parts.join("\n");
    clip(if outcome.is_error {
        format!("error: {text}")
    } else {
        text
    })
}

fn failure_text(error: &McpCallError) -> String {
    match error {
        McpCallError::UnknownTool | McpCallError::Ambiguous => "error: unknown tool".to_owned(),
        McpCallError::Cancelled => "error: cancelled".to_owned(),
        McpCallError::InvalidParams(_) => "error: the arguments are not allowed".to_owned(),
        McpCallError::Admission(_) => "error: the call was not admitted".to_owned(),
        McpCallError::PolicyDenied | McpCallError::ApprovalRequired => {
            "error: the tool is not allowed".to_owned()
        }
        McpCallError::Unauthorized { .. } | McpCallError::SetupRequired { .. } => {
            "error: the tool needs authorization".to_owned()
        }
        McpCallError::ServerUnavailable(_)
        | McpCallError::PolicyUnavailable
        | McpCallError::Internal => "error: the tool is unavailable".to_owned(),
    }
}

fn no_identities() -> RequestIdentities {
    RequestIdentities {
        header: None,
        body_user: None,
        anthropic_user_id: None,
        safety_identifier: None,
    }
}

async fn run_call<I: ToolInvoker>(
    invoker: &I,
    principal: &McpPrincipal,
    tool: &ExpandedTool,
    call: &ModelCall,
    cancel: &CancellationToken,
) -> (String, bool) {
    let arguments: Map<String, Value> = match serde_json::from_str(&call.arguments) {
        Ok(Value::Object(map)) => map,
        _ => {
            return (
                "error: the arguments are not a JSON object".to_owned(),
                false,
            );
        }
    };
    let request = ToolCallRequest {
        name: tool.tool_name.clone(),
        arguments,
        meta: None,
        source: CallSource::Bridge,
        tags: Vec::new(),
        resume: None,
        end_user: no_identities(),
    };
    match invoker
        .invoke(principal, &tool.scope, request, cancel.child_token())
        .await
    {
        Ok(outcome) => (outcome_text(&outcome), false),
        Err(McpCallError::Cancelled) => (failure_text(&McpCallError::Cancelled), true),
        Err(error) => (failure_text(&error), false),
    }
}

/// Runs the loop until the model answers without tools, asks for something the client must do,
/// reaches `max_rounds`, or the request is cancelled. A failed round keeps the rounds before it.
pub async fn run_loop<M: RoundModel, I: ToolInvoker>(
    model: &M,
    invoker: &I,
    principal: &McpPrincipal,
    expanded: &Expanded,
    messages: Vec<Value>,
    config: LoopConfig,
    cancel: &CancellationToken,
) -> LoopOutcome {
    run_loop_observed(
        model,
        invoker,
        principal,
        expanded,
        messages,
        config,
        cancel,
        &mut |_| {},
    )
    .await
}

/// What the loop did between two model rounds, for a client that is streamed the loop.
#[derive(Debug, Clone, PartialEq)]
pub enum LoopEvent {
    ToolCall {
        round: u32,
        call_id: String,
        name: String,
        arguments: String,
        /// The arguments were left out: the request's guardrails cannot judge them.
        withheld: bool,
    },
    ToolResult {
        round: u32,
        call_id: String,
        name: String,
        content: String,
        /// The content was left out: the request's guardrails cannot judge it.
        withheld: bool,
    },
}

impl LoopEvent {
    /// The event with what the model wrote or a tool returned taken out.
    pub fn withheld(self) -> LoopEvent {
        match self {
            LoopEvent::ToolCall {
                round,
                call_id,
                name,
                ..
            } => LoopEvent::ToolCall {
                round,
                call_id,
                name,
                arguments: String::new(),
                withheld: true,
            },
            LoopEvent::ToolResult {
                round,
                call_id,
                name,
                ..
            } => LoopEvent::ToolResult {
                round,
                call_id,
                name,
                content: String::new(),
                withheld: true,
            },
        }
    }
}

/// [`run_loop`] that reports every tool call and its result as it happens.
#[allow(clippy::too_many_arguments)]
pub async fn run_loop_observed<M: RoundModel, I: ToolInvoker>(
    model: &M,
    invoker: &I,
    principal: &McpPrincipal,
    expanded: &Expanded,
    mut messages: Vec<Value>,
    config: LoopConfig,
    cancel: &CancellationToken,
    observe: &mut (dyn FnMut(LoopEvent) + Send),
) -> LoopOutcome {
    let tools = expanded.model_tools();
    let mut rounds: Vec<RoundRecord> = Vec::new();
    let mut usage = RoundUsage::default();
    for round in 0..config.max_rounds {
        if cancel.is_cancelled() {
            return finished(messages, rounds, usage, StopReason::Cancelled);
        }
        let reply = match model.round(round, &messages, &tools).await {
            Ok(reply) => reply,
            Err(failure) => {
                let stop = match failure {
                    RoundFailure::BudgetDenied => StopReason::BudgetExhausted,
                    RoundFailure::Cancelled => StopReason::Cancelled,
                    RoundFailure::Failed => StopReason::ModelFailed,
                };
                return finished(messages, rounds, usage, stop);
            }
        };
        usage = usage.add(reply.usage);
        let calls = calls_of(&reply.message);
        rounds.push(RoundRecord {
            round,
            usage: reply.usage,
            tool_calls: u32::try_from(calls.len()).unwrap_or(u32::MAX),
        });
        messages.push(reply.message);
        if calls.is_empty() {
            return finished(messages, rounds, usage, StopReason::Completed);
        }
        let executable: Vec<Option<&ExpandedTool>> = calls
            .iter()
            .map(|call| {
                expanded
                    .expanded(&call.name)
                    .filter(|tool| tool.auto_execute)
            })
            .collect();
        let needs_client = calls
            .iter()
            .any(|call| match expanded.expanded(&call.name) {
                Some(tool) => !tool.auto_execute,
                None => expanded.is_client_function(&call.name),
            });
        if needs_client {
            return finished(messages, rounds, usage, StopReason::ClientAction);
        }
        for (call, tool) in calls.iter().zip(&executable) {
            observe(LoopEvent::ToolCall {
                round,
                call_id: call.id.clone(),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
                withheld: false,
            });
            let (content, cancelled) = match tool {
                Some(tool) => run_call(invoker, principal, tool, call, cancel).await,
                None => ("error: unknown tool".to_owned(), false),
            };
            observe(LoopEvent::ToolResult {
                round,
                call_id: call.id.clone(),
                name: call.name.clone(),
                content: content.clone(),
                withheld: false,
            });
            messages.push(tool_message(&call.id, content));
            if cancelled {
                return finished(messages, rounds, usage, StopReason::Cancelled);
            }
        }
    }
    finished(messages, rounds, usage, StopReason::MaxRounds)
}

fn finished(
    messages: Vec<Value>,
    rounds: Vec<RoundRecord>,
    usage: RoundUsage,
    stop: StopReason,
) -> LoopOutcome {
    LoopOutcome {
        messages,
        rounds,
        usage,
        stop,
    }
}

/// The per-round usage as the response lists it.
pub fn usage_breakdown(outcome: &LoopOutcome) -> Value {
    let rounds: BTreeMap<String, Value> = outcome
        .rounds
        .iter()
        .map(|r| {
            (
                r.round.to_string(),
                json!({
                    "prompt_tokens": r.usage.prompt_tokens,
                    "completion_tokens": r.usage.completion_tokens,
                    "tool_calls": r.tool_calls,
                }),
            )
        })
        .collect();
    json!({
        "prompt_tokens": outcome.usage.prompt_tokens,
        "completion_tokens": outcome.usage.completion_tokens,
        "rounds": rounds,
    })
}
