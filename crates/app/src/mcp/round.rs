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
use litellm_domain::ids::RequestId;
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::passthrough::headers::client_floor;
use litellm_ports::mcp::McpPermissionRepo;
use litellm_ports::provider::Protocol;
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
use crate::guardrails::binder::EarlyBindCtx;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    CallPipeline, CallResponse, ChatEndpoint, ClientStream, Inbound, InternalCall, PipelineServices,
    ResponseBody, post_commit_error_frames,
};
use crate::subcall::internal_inbound;

const ROUTE: &str = "/internal/mcp-tool-loop";
const OWNED_KEYS: [&str; 5] = ["messages", "tools", "stream", "stream_options", "n"];

pub struct PipelineRoundModel<A: ApiAuthentication + 'static> {
    pipeline: CallPipeline<ChatEndpoint, A>,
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

impl<A: ApiAuthentication + 'static> PipelineRoundModel<A> {
    /// The rounds of `request`, which supplies the model and every parameter but the messages and
    /// tools of a round. The loop is not streamed and asks for one choice.
    pub fn new(
        services: Arc<PipelineServices<A>>,
        principal: Arc<Principal>,
        request: &chat::Request,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> Result<PipelineRoundModel<A>, RoundFailure> {
        let Value::Object(mut template) =
            serde_json::to_value(request).map_err(|_| RoundFailure::Failed)?
        else {
            return Err(RoundFailure::Failed);
        };
        OWNED_KEYS.iter().for_each(|key| {
            template.remove(*key);
        });
        Ok(PipelineRoundModel {
            pipeline: CallPipeline::new(services),
            principal,
            template,
            request_id,
            cancel,
            client: None,
            failure: Mutex::new(None),
        })
    }

    /// Serves the rounds as the client's own request: `body` is the request body as the client
    /// sent it (its `litellm` controls and guardrail fields included) and `headers` its headers.
    /// Every round then reads the controls and runs the guardrails of the request.
    pub fn for_client(
        mut self,
        mut body: Map<String, Value>,
        headers: Vec<(String, String)>,
    ) -> PipelineRoundModel<A> {
        OWNED_KEYS.iter().for_each(|key| {
            body.remove(*key);
        });
        self.template = body;
        self.client = Some(ClientRounds { headers });
        self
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
        body.insert("messages".to_owned(), Value::Array(messages.to_vec()));
        if !tools.is_empty() {
            body.insert("tools".to_owned(), Value::Array(tools.to_vec()));
        }
        // The typed request is what the pipeline forwards: the controls and guardrail fields of a
        // client request are read from the body by the pipeline and never go upstream.
        let request_model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut typed = body.clone();
        if self.client.is_some() {
            typed.remove("litellm");
            RequestGuardrails::take_from(&mut typed).map_err(|_| RoundFailure::Failed)?;
        }
        let request: chat::Request =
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
        };
        let CallResponse { body, .. } = self
            .pipeline
            .run_internal(Arc::clone(&self.principal), inbound, request, call)
            .await
            .map_err(|error| self.failed(error))?;
        let ResponseBody::Complete(response) = body else {
            return Err(RoundFailure::Failed);
        };
        reply_of(&response)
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

fn reply_of(response: &chat::Response) -> Result<ModelReply, RoundFailure> {
    let value = serde_json::to_value(response).map_err(|_| RoundFailure::Failed)?;
    let message = value
        .pointer("/choices/0/message")
        .cloned()
        .ok_or(RoundFailure::Failed)?;
    let count = |name: &str| {
        value
            .pointer(&format!("/usage/{name}"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    Ok(ModelReply {
        message,
        usage: RoundUsage {
            prompt_tokens: count("prompt_tokens"),
            completion_tokens: count("completion_tokens"),
        },
    })
}

impl<A: ApiAuthentication + 'static> RoundModel for PipelineRoundModel<A> {
    fn round<'a>(
        &'a self,
        round: u32,
        messages: &'a [Value],
        tools: &'a [Value],
    ) -> BoxFuture<'a, Result<ModelReply, RoundFailure>> {
        Box::pin(self.run(round, messages, tools))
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
    /// The chat completion of a loop that was not streamed.
    Complete(Value),
    /// The SSE frames of a streamed loop, past its first frame.
    Stream(ClientStream),
}

/// The hook of the chat route: a request whose `tools` name this gateway's MCP servers is served
/// by the model and tool loop instead of one call.
pub trait ToolLoopEntry: Send + Sync {
    /// Whether the request body names MCP tools of this gateway.
    fn wants(&self, body: &[u8]) -> bool;

    fn chat(
        self: Arc<Self>,
        inbound: Inbound,
    ) -> BoxFuture<'static, Result<ToolLoopReply, AppError>>;
}

/// The identity every chunk and the final response of one loop carry.
#[derive(Clone)]
struct Ident {
    id: String,
    created: u64,
    model: String,
}

/// What the loop ended with, before it is shaped as a response or as frames.
struct Finished {
    message: Value,
    finish_reason: &'static str,
    usage: Value,
    stop: &'static str,
}

impl Finished {
    fn response(&self, ident: &Ident) -> Value {
        serde_json::json!({
            "id": ident.id,
            "object": "chat.completion",
            "created": ident.created,
            "model": ident.model,
            "choices": [{
                "index": 0,
                "message": self.message,
                "finish_reason": self.finish_reason,
            }],
            "usage": self.usage,
            "litellm_tool_loop": { "stop": self.stop },
        })
    }

    fn frames(&self, ident: &Ident, include_usage: bool) -> Vec<Bytes> {
        let mut delta = self.message.clone();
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
                serde_json::json!([{ "index": 0, "delta": {}, "finish_reason": self.finish_reason }]),
            )),
        ];
        if include_usage {
            let mut usage = chunk_value(ident, serde_json::json!([]));
            if let Some(object) = usage.as_object_mut() {
                object.insert("usage".to_owned(), self.usage.clone());
            }
            frames.push(data_frame(usage));
        }
        frames
            .into_iter()
            .flatten()
            .chain([Bytes::from_static(sse::DONE)])
            .collect()
    }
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

/// A tool call or its result as a chunk with no choices, which every chat client skips: the
/// event rides in `litellm_tool_event`.
fn tool_event_frame(ident: &Ident, event: &LoopEvent) -> Option<Bytes> {
    let detail = match event {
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
    };
    let mut chunk = chunk_value(ident, serde_json::json!([]));
    chunk
        .as_object_mut()?
        .insert("litellm_tool_event".to_owned(), detail);
    data_frame(chunk)
}

enum Message {
    Frame(Bytes),
    Failed(AppError),
}

/// The frames of a streamed loop: `first` is the one that decided the stream would start.
fn frames_of(first: Message, rx: mpsc::UnboundedReceiver<Message>) -> ClientStream {
    futures_util::stream::unfold((Some(first), rx), |(pending, mut rx)| async move {
        let message = match pending {
            Some(message) => message,
            None => rx.recv().await?,
        };
        let frames = match message {
            Message::Frame(frame) => vec![frame],
            Message::Failed(error) => post_commit_error_frames(Protocol::Chat, &error),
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

/// Serves chat requests that name MCP tools of the gateway with the model and tool loop.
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

    async fn run(
        &self,
        inbound: &Inbound,
        body: Map<String, Value>,
        cancel: &CancellationToken,
        observe: &mut (dyn FnMut(LoopEvent) + Send),
    ) -> Result<Finished, AppError> {
        let principal = self
            .services
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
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
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| invalid("the request has no messages"))?;
        let mut typed = body.clone();
        typed.remove("tools");
        typed.remove("litellm");
        let guardrails = RequestGuardrails::take_from(&mut typed)
            .map_err(|_| invalid("the guardrails or policies field of the request is malformed"))?;
        let open = self
            .unguarded(&principal, inbound, body.get("litellm"), guardrails, &request_model)
            .await;
        let request: chat::Request = serde_json::from_value(Value::Object(typed))
            .map_err(|_| invalid("the request does not match the endpoint's schema"))?;
        let model = PipelineRoundModel::new(
            Arc::clone(&self.services),
            Arc::clone(&principal),
            &request,
            inbound.request_id,
            cancel.clone(),
        )
        .map_err(|_| AppError::Internal("the tool loop request could not be encoded"))?
        .for_client(body, inbound.headers.clone());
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
        let group = match resolve_requested_model(&self.services.snapshot.load(), principal, model) {
            Resolution::Resolved(resolved) => Some(resolved.group),
            Resolution::Unavailable(group) => Some(group),
            Resolution::NotFound => None,
        };
        self.services
            .guardrails
            .none_apply(&EarlyBindCtx {
                principal,
                group,
                controls: &controls,
                model: Some(model),
            })
            .await
    }

    async fn serve(self: Arc<Self>, inbound: Inbound) -> Result<ToolLoopReply, AppError> {
        let Value::Object(body) = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request body is not valid JSON"))?
        else {
            return Err(invalid("the request body must be a JSON object"));
        };
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);
        let include_usage = body
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            == Some(true);
        let ident = Ident {
            id: format!("chatcmpl-{}", inbound.request_id),
            created: u64::try_from(self.services.clock.now().as_second()).unwrap_or(0),
            model: body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        };
        let cancel = inbound.cancel.child_token();
        if !streaming {
            let finished = self.run(&inbound, body, &cancel, &mut |_| {}).await?;
            return Ok(ToolLoopReply::Complete(finished.response(&ident)));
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
                        if let Some(frame) = tool_event_frame(&named, &event)
                            && events.send(Message::Frame(frame)).is_err()
                        {
                            gone.cancel();
                        }
                    };
                    match worker.run(&inbound, body, &cancel, &mut observe).await {
                        Ok(finished) => finished
                            .frames(&ident, include_usage)
                            .into_iter()
                            .for_each(|frame| {
                                tx.send(Message::Frame(frame)).ok();
                            }),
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
            Some(first) => Ok(ToolLoopReply::Stream(frames_of(first, rx))),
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

    fn chat(
        self: Arc<Self>,
        inbound: Inbound,
    ) -> BoxFuture<'static, Result<ToolLoopReply, AppError>> {
        Box::pin(self.serve(inbound))
    }
}
