//! The model side of the tool loop on the real call pipeline (design §8.10.17, §8.18.8). Every
//! round is a call under the one request: it shares the request id and is booked under
//! `part_index = round`, so the request settles as one and each round has its own operation.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_domain::admission::models::Resolution;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::controls::parse_controls;
use litellm_domain::guardrails::mounts::RequestGuardrails;
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::passthrough::headers::client_floor;
use litellm_ports::mcp::McpPermissionRepo;
use litellm_protocol::{chat, sse};
use serde_json::{Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::McpPrincipal;
use super::authz::{McpAuthorizer, McpRequest};
use super::bridge::{
    self, LoopConfig, LoopEvent, ModelReply, RoundFailure, RoundModel, RoundUsage, StopReason,
    run_loop_observed, usage_breakdown,
};
use super::call::{McpCallError, ToolCallOutcome, ToolCallRequest};
use super::catalog::CatalogTool;
use super::features::{FeatureError, ToolCatalog, ToolInvoker};
use crate::admission::AdmissionFailure;
use crate::auth::{Principal, RequestContext, resolve_requested_model};
use crate::error::AppError;
use crate::guardrails::binder::EarlyBindCtx;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    CallEndpoint, CallPipeline, CallResponse, ChatEndpoint, ClientStream, Inbound, InternalCall,
    LoopAnswer, PipelineServices, ResponseBody, ResponsesEndpoint, post_commit_error_frames,
};
use crate::subcall::internal_inbound;

const ROUTE: &str = "/internal/mcp-tool-loop";

/// The wire shape of an endpoint the tool loop serves: how the request body becomes the loop's
/// chat-style messages, how a round is written for the endpoint and its answer read back, and how
/// the loop's end is shaped as the endpoint's response, whole or as stream frames.
pub trait LoopWire: CallEndpoint {
    /// The body fields a round sets itself.
    const OWNED: &'static [&'static str];
    /// The prefix of the id the loop's response carries.
    const ID_PREFIX: &'static str;

    /// The conversation of the request as chat messages.
    fn messages_of(body: &Map<String, Value>) -> Result<Vec<Value>, AppError>;
    /// Writes the conversation and the tools (chat function tools) of a round into `body`.
    fn shape(body: &mut Map<String, Value>, messages: &[Value], tools: &[Value]);
    /// The assistant message and usage of a round's answer.
    fn reply_of(response: &Value) -> Result<ModelReply, RoundFailure>;
    /// The response of a loop that was not streamed.
    fn complete(finished: &Finished, ident: &Ident) -> Value;
    /// The frames that end a streamed loop.
    fn closing(finished: &Finished, ident: &Ident, include_usage: bool) -> Vec<Bytes>;
    /// A tool call or result between rounds, as a frame.
    fn event_frame(ident: &Ident, event: &LoopEvent) -> Option<Bytes>;

    /// What the endpoint keeps of the loop's answer, prepared before the first round so that a
    /// request the endpoint refuses is refused before anything is called; nothing by default.
    fn open<'a, A: ApiAuthentication + 'static>(
        _services: &'a PipelineServices<A>,
        _principal: &'a Principal,
        _group: ModelGroupId,
        _body: &'a Map<String, Value>,
    ) -> BoxFuture<'a, Result<Option<LoopAnswer>, AppError>> {
        Box::pin(std::future::ready(Ok(None)))
    }
}

pub struct PipelineRoundModel<A: ApiAuthentication + 'static, E: LoopWire = ChatEndpoint> {
    pipeline: CallPipeline<E, A>,
    principal: Arc<Principal>,
    template: Map<String, Value>,
    request_id: RequestId,
    cancel: CancellationToken,
    client: Option<ClientRounds>,
    failure: Mutex<Option<AppError>>,
}

/// What a loop that serves a client request carries into every round: the headers the request
/// controls are read from. Such rounds run the guardrails of the request.
struct ClientRounds {
    headers: Vec<(String, String)>,
}

impl<A: ApiAuthentication + 'static> PipelineRoundModel<A, ChatEndpoint> {
    /// The rounds of `request`, which supplies the model and every parameter but the messages and
    /// tools of a round. The loop is not streamed and asks for one choice.
    pub fn new(
        services: Arc<PipelineServices<A>>,
        principal: Arc<Principal>,
        request: &chat::Request,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> Result<PipelineRoundModel<A, ChatEndpoint>, RoundFailure> {
        let Value::Object(template) =
            serde_json::to_value(request).map_err(|_| RoundFailure::Failed)?
        else {
            return Err(RoundFailure::Failed);
        };
        Ok(PipelineRoundModel::over(
            services, principal, template, request_id, cancel,
        ))
    }
}

impl<A: ApiAuthentication + 'static, E: LoopWire> PipelineRoundModel<A, E> {
    fn over(
        services: Arc<PipelineServices<A>>,
        principal: Arc<Principal>,
        mut template: Map<String, Value>,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> PipelineRoundModel<A, E> {
        E::OWNED.iter().for_each(|key| {
            template.remove(*key);
        });
        PipelineRoundModel {
            pipeline: CallPipeline::new(services),
            principal,
            template,
            request_id,
            cancel,
            client: None,
            failure: Mutex::new(None),
        }
    }

    /// The rounds of the client's own request: `body` is the request body as the client sent it
    /// (its `litellm` controls and guardrail fields included) and `headers` its headers. Every
    /// round then reads the controls and runs the guardrails of the request.
    pub fn for_client(
        services: Arc<PipelineServices<A>>,
        principal: Arc<Principal>,
        body: Map<String, Value>,
        headers: Vec<(String, String)>,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> PipelineRoundModel<A, E> {
        let mut model = PipelineRoundModel::over(services, principal, body, request_id, cancel);
        model.client = Some(ClientRounds { headers });
        model
    }

    /// The error the last failed round ended with, for the caller that answers the client with it.
    pub fn take_failure(&self) -> Option<AppError> {
        self.failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    fn failed(&self, error: AppError) -> RoundFailure {
        let failure = failure_of(&error);
        *self.failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
        failure
    }

    async fn run(
        &self,
        round: u32,
        messages: &[Value],
        tools: &[Value],
    ) -> Result<ModelReply, RoundFailure> {
        let mut body = self.template.clone();
        E::shape(&mut body, messages, tools);
        // The typed request is what the pipeline forwards: the controls and guardrail fields of a
        // client request are read from the body by the pipeline and never go upstream.
        let mut typed = body.clone();
        if self.client.is_some() {
            typed.remove("litellm");
            RequestGuardrails::take_from(&mut typed).map_err(|_| RoundFailure::Failed)?;
        }
        let request: E::Req =
            serde_json::from_value(Value::Object(typed)).map_err(|_| RoundFailure::Failed)?;
        let mut inbound = internal_inbound(ROUTE, self.cancel.clone());
        inbound.request_id = self.request_id;
        inbound.body = Bytes::from(
            serde_json::to_vec(&Value::Object(body)).map_err(|_| RoundFailure::Failed)?,
        );
        if let Some(client) = &self.client {
            inbound.headers = client.headers.clone();
        }
        let call = InternalCall {
            parent: None,
            origin: UsageOrigin::User,
            single_attempt: false,
            part_index: round,
            guarded: self.client.is_some(),
            run_gateway_plugins: true,
            job_budget: None,
        };
        let CallResponse { body, .. } = self
            .pipeline
            .run_internal(Arc::clone(&self.principal), inbound, request, call)
            .await
            .map_err(|error| self.failed(error))?;
        let ResponseBody::Complete(response) = body else {
            return Err(RoundFailure::Failed);
        };
        let value = serde_json::to_value(&response).map_err(|_| RoundFailure::Failed)?;
        E::reply_of(&value)
    }
}

fn failure_of(error: &AppError) -> RoundFailure {
    match error {
        AppError::Admission(AdmissionFailure::BudgetExceeded { .. }) => RoundFailure::BudgetDenied,
        AppError::Cancelled => RoundFailure::Cancelled,
        other => {
            tracing::warn!(error = %other, "a tool loop round failed");
            RoundFailure::Failed
        }
    }
}

impl<A: ApiAuthentication + 'static, E: LoopWire> RoundModel for PipelineRoundModel<A, E> {
    fn round<'a>(
        &'a self,
        round: u32,
        messages: &'a [Value],
        tools: &'a [Value],
    ) -> BoxFuture<'a, Result<ModelReply, RoundFailure>> {
        Box::pin(self.run(round, messages, tools))
    }
}

/// The text of a message content: a string as it is, the text parts of a list joined, nothing for
/// `null`. `None` when a part is not text.
fn text_of(content: &Value) -> Option<String> {
    match content {
        Value::Null => Some(String::new()),
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Option<Vec<_>>>()
            .map(|texts| texts.join("")),
        _ => None,
    }
}

fn count_of(value: &Value, pointer: &str) -> u64 {
    value.pointer(pointer).and_then(Value::as_u64).unwrap_or(0)
}

impl LoopWire for ChatEndpoint {
    const OWNED: &'static [&'static str] = &["messages", "tools", "stream", "stream_options", "n"];
    const ID_PREFIX: &'static str = "chatcmpl-";

    fn messages_of(body: &Map<String, Value>) -> Result<Vec<Value>, AppError> {
        body.get("messages")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| invalid("the request has no messages"))
    }

    fn shape(body: &mut Map<String, Value>, messages: &[Value], tools: &[Value]) {
        body.insert("messages".to_owned(), Value::Array(messages.to_vec()));
        if !tools.is_empty() {
            body.insert("tools".to_owned(), Value::Array(tools.to_vec()));
        }
    }

    fn reply_of(response: &Value) -> Result<ModelReply, RoundFailure> {
        let message = response
            .pointer("/choices/0/message")
            .cloned()
            .ok_or(RoundFailure::Failed)?;
        Ok(ModelReply {
            message,
            usage: RoundUsage {
                prompt_tokens: count_of(response, "/usage/prompt_tokens"),
                completion_tokens: count_of(response, "/usage/completion_tokens"),
            },
        })
    }

    fn complete(finished: &Finished, ident: &Ident) -> Value {
        serde_json::json!({
            "id": ident.id,
            "object": "chat.completion",
            "created": ident.created,
            "model": ident.model,
            "choices": [{
                "index": 0,
                "message": finished.message,
                "finish_reason": finished.finish_reason,
            }],
            "usage": finished.usage,
            "litellm_tool_loop": { "stop": finished.stop },
        })
    }

    fn closing(finished: &Finished, ident: &Ident, include_usage: bool) -> Vec<Bytes> {
        let mut delta = finished.message.clone();
        if let Some(calls) = delta.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for (index, call) in calls.iter_mut().enumerate() {
                if let Some(call) = call.as_object_mut() {
                    call.insert("index".to_owned(), serde_json::json!(index));
                }
            }
        }
        let mut frames = vec![
            data_frame(chunk_value(
                ident,
                serde_json::json!([{ "index": 0, "delta": delta, "finish_reason": null }]),
            )),
            data_frame(chunk_value(
                ident,
                serde_json::json!([{
                    "index": 0, "delta": {}, "finish_reason": finished.finish_reason,
                }]),
            )),
        ];
        if include_usage {
            let mut usage = chunk_value(ident, serde_json::json!([]));
            if let Some(object) = usage.as_object_mut() {
                object.insert("usage".to_owned(), finished.usage.clone());
            }
            frames.push(data_frame(usage));
        }
        frames
            .into_iter()
            .flatten()
            .chain([Bytes::from_static(sse::DONE)])
            .collect()
    }

    /// A chunk with no choices, which every chat client skips: the event rides in
    /// `litellm_tool_event`.
    fn event_frame(ident: &Ident, event: &LoopEvent) -> Option<Bytes> {
        let mut chunk = chunk_value(ident, serde_json::json!([]));
        chunk
            .as_object_mut()?
            .insert("litellm_tool_event".to_owned(), event_detail(event));
        data_frame(chunk)
    }
}

impl LoopWire for ResponsesEndpoint {
    const OWNED: &'static [&'static str] = &[
        "input",
        "tools",
        "stream",
        "stream_options",
        "store",
        "background",
    ];
    const ID_PREFIX: &'static str = "resp_";

    fn messages_of(body: &Map<String, Value>) -> Result<Vec<Value>, AppError> {
        let unsupported =
            || invalid("an input item of the request cannot take part in a tool loop");
        match body.get("input") {
            Some(Value::String(text)) => Ok(vec![serde_json::json!({
                "role": "user", "content": text,
            })]),
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| match item.get("type").and_then(Value::as_str) {
                    Some("message") | None if item.get("role").is_some() => {
                        let content = text_of(item.get("content").unwrap_or(&Value::Null))
                            .ok_or_else(unsupported)?;
                        Ok(serde_json::json!({ "role": item["role"], "content": content }))
                    }
                    Some("function_call") => Ok(serde_json::json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": item.get("call_id").cloned().unwrap_or(Value::Null),
                            "type": "function",
                            "function": {
                                "name": item.get("name").cloned().unwrap_or(Value::Null),
                                "arguments": item.get("arguments").cloned()
                                    .unwrap_or_else(|| Value::String("{}".to_owned())),
                            },
                        }],
                    })),
                    Some("function_call_output") => Ok(serde_json::json!({
                        "role": "tool",
                        "tool_call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
                        "content": item.get("output").cloned().unwrap_or(Value::Null),
                    })),
                    _ => Err(unsupported()),
                })
                .collect(),
            _ => Err(invalid("the request has no input")),
        }
    }

    fn shape(body: &mut Map<String, Value>, messages: &[Value], tools: &[Value]) {
        let mut input = Vec::new();
        for message in messages {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let text = message.get("content").and_then(text_of).unwrap_or_default();
            match role {
                "tool" => input.push(serde_json::json!({
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id").cloned().unwrap_or(Value::Null),
                    "output": text,
                })),
                "assistant" => {
                    if !text.is_empty() {
                        input.push(serde_json::json!({
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": text }],
                        }));
                    }
                    for call in message
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        input.push(serde_json::json!({
                            "type": "function_call",
                            "call_id": call.get("id").cloned().unwrap_or(Value::Null),
                            "name": call.pointer("/function/name").cloned().unwrap_or(Value::Null),
                            "arguments": call.pointer("/function/arguments").cloned()
                                .unwrap_or_else(|| Value::String("{}".to_owned())),
                        }));
                    }
                }
                _ => input.push(serde_json::json!({
                    "type": "message", "role": role, "content": text,
                })),
            }
        }
        body.insert("input".to_owned(), Value::Array(input));
        // The rounds of a loop are steps of one request, not stored responses of their own.
        body.insert("store".to_owned(), Value::Bool(false));
        let flat: Vec<Value> = tools
            .iter()
            .map(|tool| match tool.get("function") {
                Some(function) => {
                    let mut flat = serde_json::json!({ "type": "function" });
                    for key in ["name", "description", "parameters"] {
                        if let (Some(value), Some(object)) =
                            (function.get(key), flat.as_object_mut())
                        {
                            object.insert(key.to_owned(), value.clone());
                        }
                    }
                    flat
                }
                None => tool.clone(),
            })
            .collect();
        if !flat.is_empty() {
            body.insert("tools".to_owned(), Value::Array(flat));
        }
    }

    fn reply_of(response: &Value) -> Result<ModelReply, RoundFailure> {
        let items = response
            .get("output")
            .and_then(Value::as_array)
            .ok_or(RoundFailure::Failed)?;
        let mut text = String::new();
        let mut calls = Vec::new();
        for item in items {
            match item.get("type").and_then(Value::as_str) {
                Some("message") => {
                    for part in item
                        .get("content")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        if part.get("type").and_then(Value::as_str) == Some("output_text") {
                            text.push_str(
                                part.get("text").and_then(Value::as_str).unwrap_or_default(),
                            );
                        }
                    }
                }
                Some("function_call") => calls.push(serde_json::json!({
                    "id": item.get("call_id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {
                        "name": item.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": item.get("arguments").cloned()
                            .unwrap_or_else(|| Value::String("{}".to_owned())),
                    },
                })),
                _ => {}
            }
        }
        let mut message = serde_json::json!({ "role": "assistant", "content": text });
        if !calls.is_empty()
            && let Some(object) = message.as_object_mut()
        {
            object.insert("tool_calls".to_owned(), Value::Array(calls));
        }
        Ok(ModelReply {
            message,
            usage: RoundUsage {
                prompt_tokens: count_of(response, "/usage/input_tokens"),
                completion_tokens: count_of(response, "/usage/output_tokens"),
            },
        })
    }

    fn open<'a, A: ApiAuthentication + 'static>(
        services: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        body: &'a Map<String, Value>,
    ) -> BoxFuture<'a, Result<Option<LoopAnswer>, AppError>> {
        Box::pin(async move {
            LoopAnswer::open(services, principal, group, body.clone())
                .await
                .map(Some)
        })
    }

    fn complete(finished: &Finished, ident: &Ident) -> Value {
        let incomplete = finished.stop == "max_rounds";
        let usage = &finished.usage;
        let mut response = serde_json::json!({
            "id": ident.id,
            "object": "response",
            "created_at": ident.created,
            "model": ident.model,
            "status": if incomplete { "incomplete" } else { "completed" },
            "incomplete_details": incomplete.then(|| serde_json::json!({ "reason": "max_tool_rounds" })),
            "output": output_items(&finished.message),
            "usage": {
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
                "litellm_rounds": usage["litellm_rounds"],
            },
            "litellm_tool_loop": { "stop": finished.stop },
        });
        if let Some(object) = response.as_object_mut() {
            object.extend(
                ident
                    .echo
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), value.clone())),
            );
        }
        response
    }

    fn closing(finished: &Finished, ident: &Ident, _include_usage: bool) -> Vec<Bytes> {
        let response = Self::complete(finished, ident);
        let named =
            |name: &str, value: Value| sse::encode_event(Some(name), &value.to_string()).ok();
        let mut frames: Vec<Option<Bytes>> = output_items(&finished.message)
            .into_iter()
            .enumerate()
            .map(|(index, item)| {
                named(
                    "response.output_item.done",
                    serde_json::json!({
                        "type": "response.output_item.done", "output_index": index, "item": item,
                    }),
                )
            })
            .collect();
        frames.push(named(
            "response.completed",
            serde_json::json!({ "type": "response.completed", "response": response }),
        ));
        frames.into_iter().flatten().collect()
    }

    fn event_frame(_: &Ident, event: &LoopEvent) -> Option<Bytes> {
        let name = match event {
            LoopEvent::ToolCall { .. } => "litellm.tool_call",
            LoopEvent::ToolResult { .. } => "litellm.tool_result",
        };
        sse::encode_event(Some(name), &event_detail(event).to_string()).ok()
    }
}

/// The output items of a Responses answer for an assistant message of the loop.
fn output_items(message: &Value) -> Vec<Value> {
    let mut items = Vec::new();
    let text = message.get("content").and_then(text_of).unwrap_or_default();
    if !text.is_empty() {
        items.push(serde_json::json!({
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": text, "annotations": [] }],
        }));
    }
    for call in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        items.push(serde_json::json!({
            "type": "function_call",
            "status": "completed",
            "call_id": call.get("id").cloned().unwrap_or(Value::Null),
            "name": call.pointer("/function/name").cloned().unwrap_or(Value::Null),
            "arguments": call.pointer("/function/arguments").cloned()
                .unwrap_or_else(|| Value::String("{}".to_owned())),
        }));
    }
    items
}

fn event_detail(event: &LoopEvent) -> Value {
    match event {
        LoopEvent::ToolCall {
            round,
            call_id,
            name,
            arguments,
            withheld,
        } => serde_json::json!({
            "type": "tool_call", "round": round, "id": call_id, "name": name,
            "arguments": arguments, "withheld": withheld,
        }),
        LoopEvent::ToolResult {
            round,
            call_id,
            name,
            content,
            withheld,
        } => serde_json::json!({
            "type": "tool_result", "round": round, "id": call_id, "name": name,
            "content": content, "withheld": withheld,
        }),
    }
}

/// The MCP side of the tool loop: who the caller is for MCP, the tools it can see and the one way
/// a tool is called. The server wires the real catalog, authorizer and call pipeline behind it.
pub trait BridgeMcp: Send + Sync {
    /// The caller of `principal` as an MCP caller over the whole gateway.
    fn principal<'a>(
        &'a self,
        principal: Arc<Principal>,
        ctx: &'a RequestContext,
        headers: http::HeaderMap,
        consumed: HashSet<http::HeaderName>,
    ) -> BoxFuture<'a, Result<McpPrincipal, AccessDenied>>;

    fn tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>>;

    fn call<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>>;
}

/// The caller may not reach the MCP gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccessDenied;

/// [`BridgeMcp`] over the catalog, the tool call pipeline and the authorizer of the gateway.
pub struct McpBridge<C, I, R> {
    catalog: Arc<C>,
    invoker: Arc<I>,
    authorizer: Arc<McpAuthorizer<R>>,
}

impl<C, I, R> McpBridge<C, I, R> {
    pub fn new(
        catalog: Arc<C>,
        invoker: Arc<I>,
        authorizer: Arc<McpAuthorizer<R>>,
    ) -> McpBridge<C, I, R> {
        McpBridge {
            catalog,
            invoker,
            authorizer,
        }
    }
}

impl<C, I, R> BridgeMcp for McpBridge<C, I, R>
where
    C: ToolCatalog,
    I: ToolInvoker,
    R: McpPermissionRepo + Send + Sync,
{
    fn principal<'a>(
        &'a self,
        principal: Arc<Principal>,
        ctx: &'a RequestContext,
        headers: http::HeaderMap,
        consumed: HashSet<http::HeaderName>,
    ) -> BoxFuture<'a, Result<McpPrincipal, AccessDenied>> {
        Box::pin(async move {
            let request = McpRequest {
                ctx,
                scope: &RouteScope::Aggregate,
                headers: &headers,
                agent: None,
                end_user: None,
                jwt_client_id: None,
            };
            let access = self
                .authorizer
                .effective(&principal, &request)
                .await
                .map_err(|_| AccessDenied)?;
            Ok(McpPrincipal {
                principal,
                access,
                upstream_credential: None,
                consumed,
                headers,
                client_ip: None,
                agent: None,
            })
        })
    }

    fn tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>> {
        self.catalog.all_tools(principal, scope)
    }

    fn call<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        self.invoker.invoke(principal, scope, request, cancel)
    }
}

/// [`BridgeMcp`] as the catalog and invoker the loop reads.
struct Mcp<'a>(&'a dyn BridgeMcp);

impl ToolCatalog for Mcp<'_> {
    fn all_tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>> {
        self.0.tools(principal, scope)
    }
}

impl ToolInvoker for Mcp<'_> {
    fn invoke<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        self.0.call(principal, scope, request, cancel)
    }
}

/// What the loop answers the client with.
pub enum ToolLoopReply {
    /// The response of a loop that was not streamed.
    Complete(Value),
    /// The SSE frames of a streamed loop, past its first frame.
    Stream(ClientStream),
}

/// The endpoint family of a request the loop serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolWire {
    Chat,
    Responses,
}

/// The hook of the chat and Responses routes: a request whose `tools` name this gateway's MCP
/// servers is served by the model and tool loop instead of one call. The edge has authenticated
/// the caller once and hands the principal over.
pub trait ToolLoopEntry: Send + Sync {
    /// Whether the request body names MCP tools of this gateway.
    fn wants(&self, body: &[u8]) -> bool;

    fn serve(
        self: Arc<Self>,
        wire: ToolWire,
        principal: Arc<Principal>,
        inbound: Inbound,
    ) -> BoxFuture<'static, Result<ToolLoopReply, AppError>>;
}

/// The identity every chunk and the final response of one loop carry.
#[derive(Clone)]
pub struct Ident {
    pub id: String,
    pub created: u64,
    pub model: String,
    /// The request fields a Responses answer repeats back; none on the chat wire.
    pub echo: Vec<(&'static str, Value)>,
}

/// What the loop ended with, before it is shaped as a response or as frames.
pub struct Finished {
    pub message: Value,
    pub finish_reason: &'static str,
    pub usage: Value,
    pub stop: &'static str,
}

fn chunk_value(ident: &Ident, choices: Value) -> Value {
    serde_json::json!({
        "id": ident.id,
        "object": "chat.completion.chunk",
        "created": ident.created,
        "model": ident.model,
        "choices": choices,
    })
}

fn data_frame(value: Value) -> Option<Bytes> {
    sse::encode_event(None, &value.to_string()).ok()
}

enum Message {
    Frame(Bytes),
    Failed(AppError),
}

/// The frames of a streamed loop: `first` is the one that decided the stream would start.
fn frames_of<E: LoopWire>(first: Message, rx: mpsc::UnboundedReceiver<Message>) -> ClientStream {
    futures_util::stream::unfold((Some(first), rx), |(pending, mut rx)| async move {
        let message = match pending {
            Some(message) => message,
            None => rx.recv().await?,
        };
        let frames = match message {
            Message::Frame(frame) => vec![frame],
            Message::Failed(error) => post_commit_error_frames(E::PROTOCOL, &error),
        };
        Some((futures_util::stream::iter(frames), (None, rx)))
    })
    .flatten()
    .boxed()
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The request headers as the MCP side reads them, split the way the gateway never lets a caller's
/// credential cross: the names of the client floor (the gateway credentials and cookies) go to the
/// consumed set and are left out of the headers an upstream server may be configured to receive.
/// A header that is not valid is left out.
fn split_headers(headers: &[(String, String)]) -> (http::HeaderMap, HashSet<http::HeaderName>) {
    let mut forwardable = http::HeaderMap::new();
    let mut consumed = HashSet::new();
    for (name, value) in headers {
        let (Ok(name), Ok(value)) = (
            http::HeaderName::from_bytes(name.as_bytes()),
            http::HeaderValue::from_str(value),
        ) else {
            continue;
        };
        if client_floor(name.as_str()) {
            consumed.insert(name);
        } else {
            forwardable.append(name, value);
        }
    }
    (forwardable, consumed)
}

/// Serves the chat and Responses requests that name MCP tools of the gateway with the model and
/// tool loop.
pub struct ToolLoopService<A: ApiAuthentication + 'static> {
    services: Arc<PipelineServices<A>>,
    mcp: Arc<dyn BridgeMcp>,
    gateway_base: String,
    config: LoopConfig,
}

impl<A: ApiAuthentication + 'static> ToolLoopService<A> {
    pub fn new(
        services: Arc<PipelineServices<A>>,
        mcp: Arc<dyn BridgeMcp>,
        gateway_base: String,
        config: LoopConfig,
    ) -> ToolLoopService<A> {
        ToolLoopService {
            services,
            mcp,
            gateway_base,
            config,
        }
    }

    async fn run<E: LoopWire>(
        &self,
        principal: Arc<Principal>,
        inbound: &Inbound,
        body: Map<String, Value>,
        cancel: &CancellationToken,
        observe: &mut (dyn FnMut(LoopEvent) + Send),
    ) -> Result<Finished, AppError> {
        let (headers, consumed) = split_headers(&inbound.headers);
        let access = self
            .mcp
            .principal(Arc::clone(&principal), &inbound.ctx, headers, consumed)
            .await
            .map_err(|_| invalid("the MCP tools are not available to this caller"))?;
        let request_tools = body
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mcp = Mcp(self.mcp.as_ref());
        let expanded = bridge::expand(&mcp, &access, &self.gateway_base, &request_tools)
            .await
            .map_err(|error| {
                tracing::warn!(%error, "the MCP tools of a request could not be expanded");
                invalid("the MCP tools of the request cannot be expanded")
            })?;
        let messages = E::messages_of(&body)?;
        let request_model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut guarded = body.clone();
        guarded.remove("litellm");
        let guardrails = RequestGuardrails::take_from(&mut guarded)
            .map_err(|_| invalid("the guardrails or policies field of the request is malformed"))?;
        let open = self
            .unguarded(
                &principal,
                inbound,
                body.get("litellm"),
                guardrails,
                &request_model,
            )
            .await;
        let model = PipelineRoundModel::<A, E>::for_client(
            Arc::clone(&self.services),
            Arc::clone(&principal),
            body,
            inbound.headers.clone(),
            inbound.request_id,
            cancel.clone(),
        );
        // What the model wrote and what a tool returned reach the client only when no guardrail
        // applies to the request: the guardrails judge the rounds, not the events between them.
        let mut gated = |event: LoopEvent| observe(if open { event } else { event.withheld() });
        let outcome = run_loop_observed(
            &model,
            &mcp,
            &access,
            &expanded,
            messages,
            self.config,
            cancel,
            &mut gated,
        )
        .await;
        let (finish_reason, stop) = match outcome.stop {
            StopReason::Completed => ("stop", "completed"),
            StopReason::ClientAction => ("tool_calls", "client_action"),
            StopReason::MaxRounds => ("tool_rounds_exceeded", "max_rounds"),
            StopReason::Cancelled => {
                return Err(model.take_failure().unwrap_or(AppError::Cancelled));
            }
            StopReason::BudgetExhausted | StopReason::ModelFailed => {
                return Err(model
                    .take_failure()
                    .unwrap_or(AppError::Internal("the tool loop failed")));
            }
        };
        if outcome.rounds.is_empty() {
            return Err(AppError::Internal("the tool loop ran no round"));
        }
        let message = outcome
            .messages
            .iter()
            .rev()
            .find(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
            .cloned()
            .ok_or(AppError::Internal("the tool loop produced no answer"))?;
        let breakdown = usage_breakdown(&outcome);
        let total = outcome
            .usage
            .prompt_tokens
            .saturating_add(outcome.usage.completion_tokens);
        Ok(Finished {
            message,
            finish_reason,
            usage: serde_json::json!({
                "prompt_tokens": outcome.usage.prompt_tokens,
                "completion_tokens": outcome.usage.completion_tokens,
                "total_tokens": total,
                "litellm_rounds": breakdown.get("rounds").cloned().unwrap_or(Value::Null),
            }),
            stop,
        })
    }

    /// The model group `model` names for the caller, if it names one.
    fn group_of(&self, principal: &Principal, model: &str) -> Option<ModelGroupId> {
        match resolve_requested_model(&self.services.snapshot.load(), principal, model) {
            Resolution::Resolved(resolved) => Some(resolved.group),
            Resolution::Unavailable(group) => Some(group),
            Resolution::NotFound => None,
        }
    }

    /// Whether the resolution of the request's guardrails completed with nothing to run; unknown
    /// (a control that does not parse, a resolution that failed) is not none.
    async fn unguarded(
        &self,
        principal: &Principal,
        inbound: &Inbound,
        litellm: Option<&Value>,
        guardrails: RequestGuardrails,
        model: &str,
    ) -> bool {
        let Ok(mut controls) = parse_controls(&inbound.headers, litellm) else {
            return false;
        };
        controls.guardrails = guardrails;
        self.services
            .guardrails
            .none_apply(&EarlyBindCtx {
                principal,
                group: self.group_of(principal, model),
                controls: &controls,
                model: Some(model),
            })
            .await
    }

    async fn serve_as<E: LoopWire>(
        self: Arc<Self>,
        principal: Arc<Principal>,
        inbound: Inbound,
    ) -> Result<ToolLoopReply, AppError> {
        let Value::Object(body) = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request body is not valid JSON"))?
        else {
            return Err(invalid("the request body must be a JSON object"));
        };
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);
        let include_usage = body
            .get("stream_options")
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            == Some(true);
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let answer = match self.group_of(&principal, &model) {
            Some(group) => E::open(self.services.as_ref(), &principal, group, &body).await?,
            None => None,
        };
        let ident = Ident {
            id: answer.as_ref().map_or_else(
                || format!("{}{}", E::ID_PREFIX, inbound.request_id),
                |answer| answer.id().to_string(),
            ),
            created: u64::try_from(
                answer
                    .as_ref()
                    .map_or_else(|| self.services.clock.now(), LoopAnswer::created_at)
                    .as_second(),
            )
            .unwrap_or(0),
            model,
            echo: answer.as_ref().map(LoopAnswer::echo).unwrap_or_default(),
        };
        let cancel = inbound.cancel.child_token();
        if !streaming {
            let finished = self
                .run::<E>(principal, &inbound, body, &cancel, &mut |_| {})
                .await?;
            let response = E::complete(&finished, &ident);
            if let Some(answer) = &answer {
                answer.keep(self.services.as_ref(), &response).await?;
            }
            return Ok(ToolLoopReply::Complete(response));
        }
        let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
        let log = crate::request_log::RequestLogContext::current();
        if let Some(log) = &log {
            log.set_stream(true);
        }
        let hold = log
            .as_ref()
            .map(crate::request_log::RequestLogContext::hold_end);
        let worker = Arc::clone(&self);
        self.services.tasks.spawn(
            async move {
                let work = async {
                    let (events, gone, named) = (tx.clone(), cancel.clone(), ident.clone());
                    let mut observe = move |event: LoopEvent| {
                        if let Some(frame) = E::event_frame(&named, &event)
                            && events.send(Message::Frame(frame)).is_err()
                        {
                            gone.cancel();
                        }
                    };
                    match worker
                        .run::<E>(principal, &inbound, body, &cancel, &mut observe)
                        .await
                    {
                        Ok(finished) => {
                            let kept = match &answer {
                                Some(answer) => {
                                    answer
                                        .keep(
                                            worker.services.as_ref(),
                                            &E::complete(&finished, &ident),
                                        )
                                        .await
                                }
                                None => Ok(()),
                            };
                            match kept {
                                Ok(()) => E::closing(&finished, &ident, include_usage)
                                    .into_iter()
                                    .for_each(|frame| {
                                        tx.send(Message::Frame(frame)).ok();
                                    }),
                                Err(error) => {
                                    tx.send(Message::Failed(error)).ok();
                                }
                            }
                        }
                        Err(error) => {
                            tx.send(Message::Failed(error)).ok();
                        }
                    }
                };
                match log {
                    Some(log) => log.scope(work).await,
                    None => work.await,
                }
                drop(hold);
            }
            .instrument(tracing::Span::current()),
        );
        match rx.recv().await {
            Some(Message::Failed(error)) => Err(error),
            Some(first) => Ok(ToolLoopReply::Stream(frames_of::<E>(first, rx))),
            None => Err(AppError::Internal("the tool loop ended without output")),
        }
    }
}

impl<A: ApiAuthentication + 'static> ToolLoopEntry for ToolLoopService<A> {
    fn wants(&self, body: &[u8]) -> bool {
        #[derive(serde::Deserialize)]
        struct Probe {
            tools: Option<Vec<Value>>,
        }
        serde_json::from_slice::<Probe>(body)
            .ok()
            .and_then(|probe| probe.tools)
            .is_some_and(|tools| {
                tools
                    .iter()
                    .any(|spec| bridge::gateway_scope(spec, &self.gateway_base).is_some())
            })
    }

    fn serve(
        self: Arc<Self>,
        wire: ToolWire,
        principal: Arc<Principal>,
        inbound: Inbound,
    ) -> BoxFuture<'static, Result<ToolLoopReply, AppError>> {
        match wire {
            ToolWire::Chat => Box::pin(self.serve_as::<ChatEndpoint>(principal, inbound)),
            ToolWire::Responses => Box::pin(self.serve_as::<ResponsesEndpoint>(principal, inbound)),
        }
    }
}
