//! The rmcp `ServerHandler` of the gateway (design §8.10.5, §8.10.8): every method reads the
//! caller the routes authenticated for *this* request, so authorization is recomputed per request
//! and a change of grants applies to an open session at once.

use std::borrow::Cow;
use std::sync::Arc;

use litellm_app::mcp::call::{CallSource, McpCallError, RequestMeta, ToolCallRequest, ToolResume};
use litellm_app::mcp::catalog::CatalogError;
use litellm_app::mcp::features::{
    ListenCtx, PeerLease, PeerRegistry, SessionCtx, SessionFeatureError, SessionFlows,
    SubscribeError,
};
use litellm_app::mcp::session::{McpFlowError, McpFlows, ToolReply};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::authz::KeyScope;
use litellm_domain::mcp::session::SessionId;
use litellm_domain::usage::event::TraceRef;
use rmcp::ErrorData;
use rmcp::handler::server::ServerHandler;
#[allow(
    deprecated,
    reason = "logging is deprecated in the newest protocol, older clients still set a level"
)]
use rmcp::model::SetLevelRequestParams;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, CompleteRequestParams, CompleteResult,
    ErrorCode, ListPromptsResult, ListResourceTemplatesResult, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ServerCapabilities, ServerConfig,
    SubscribeRequestParams, SubscriptionFilter, UnsubscribeRequestParams,
};
use rmcp::service::{RequestContext, RoleServer, SubscriptionContext};
use serde_json::{Map, Value, json};

use super::Authenticated;
use super::peer::{ListenPeer, RmcpPeer};
use super::policy::{Capability, ProtocolPolicy};

/// The request header that asks for the redacted diagnostics of a tool call.
const DEBUG_HEADER: &str = "x-litellm-mcp-debug";
const SESSION_HEADER: &str = "mcp-session-id";

pub struct GatewayHandler<F> {
    flows: Arc<F>,
    protocol: ProtocolPolicy,
    peers: Option<Arc<PeerRegistry>>,
    sessions: Option<Arc<dyn SessionFlows>>,
    /// The id of the legacy SSE session this handler serves, which that transport keeps in the
    /// endpoint url and not in a header.
    legacy_session: Option<String>,
}

impl<F> GatewayHandler<F> {
    pub fn new(flows: Arc<F>, protocol: ProtocolPolicy) -> GatewayHandler<F> {
        GatewayHandler {
            flows,
            protocol,
            peers: None,
            sessions: None,
            legacy_session: None,
        }
    }

    /// Makes this the handler of the legacy SSE session `id`, the id the gateway made for it when
    /// the stream opened. The session of every request it serves is that id, whatever header the
    /// client sent, so the client of that stream is the one the session's peers are looked up by.
    pub fn with_legacy_session(mut self, id: String) -> GatewayHandler<F> {
        self.legacy_session = Some(id);
        self
    }

    /// Serves `resources/subscribe`, `resources/unsubscribe` and `logging/setLevel`; without it
    /// those methods do not exist and the capabilities are not advertised.
    pub fn with_sessions(mut self, sessions: Option<Arc<dyn SessionFlows>>) -> GatewayHandler<F> {
        self.sessions = sessions;
        self
    }

    /// Lets the upstream servers of a call reach the client of its session (sampling, elicitation
    /// and roots relay, log lines).
    pub fn with_peers(mut self, peers: Option<Arc<PeerRegistry>>) -> GatewayHandler<F> {
        self.peers = peers;
        self
    }
}

fn error(code: i64, message: impl Into<Cow<'static, str>>) -> ErrorData {
    let code = i32::try_from(code).unwrap_or(ErrorCode::INTERNAL_ERROR.0);
    ErrorData::new(ErrorCode(code), message, None)
}

fn error_with(code: i64, message: &'static str) -> ErrorData {
    error(code, message)
}

fn invalid_params(message: &'static str) -> ErrorData {
    ErrorData::new(ErrorCode::INVALID_PARAMS, message, None)
}

fn internal(message: &'static str) -> ErrorData {
    ErrorData::new(ErrorCode::INTERNAL_ERROR, message, None)
}

fn method_not_found() -> ErrorData {
    ErrorData::new(ErrorCode::METHOD_NOT_FOUND, "method not found", None)
}

/// The caller of the request behind `context`. A request that reaches the handler without one did
/// not pass the routes, so it is refused rather than served as anyone.
fn caller(context: &RequestContext<RoleServer>) -> Result<Authenticated, ErrorData> {
    context
        .extensions
        .get::<http::request::Parts>()
        .and_then(|parts| parts.extensions.get::<Authenticated>())
        .cloned()
        .ok_or_else(|| {
            tracing::error!("mcp_request_without_caller");
            internal("request is not authenticated")
        })
}

fn flow_error(error: &McpFlowError) -> ErrorData {
    match error {
        McpFlowError::Catalog(
            CatalogError::InvalidCursor | CatalogError::Cursor(_) | CatalogError::CatalogChanged,
        ) => invalid_params("the cursor is not valid"),
        McpFlowError::Catalog(CatalogError::UnknownScope) => invalid_params("unknown scope"),
        McpFlowError::Catalog(CatalogError::AllServersFailed { .. }) => {
            internal("every server of the scope failed")
        }
        McpFlowError::Catalog(CatalogError::KeyUnavailable)
        | McpFlowError::Catalog(CatalogError::PolicyUnavailable)
        | McpFlowError::Features => internal("the catalog is unavailable"),
    }
}

/// The resume fields of a `tools/call`; the token stays opaque here and is opened by the gateway.
fn resume_of(request: &CallToolRequestParams) -> Result<Option<ToolResume>, ErrorData> {
    if request.request_state.is_none() && request.input_responses.is_none() {
        return Ok(None);
    }
    let input_responses = request
        .input_responses
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|_| invalid_params("the input responses are not valid"))?;
    Ok(Some(ToolResume {
        request_state: request.request_state.clone(),
        input_responses,
    }))
}

/// The `_meta` of a `tools/call` the pipeline acts on: the W3C trace context the client sent, and
/// the diagnostics request, which only a caller holding `admin:read` can make. Without that scope
/// the header is ignored, so the answer reveals nothing about it.
fn call_meta(
    request: &CallToolRequestParams,
    context: &RequestContext<RoleServer>,
    caller: &Authenticated,
) -> Option<RequestMeta> {
    let trace = request
        .meta
        .as_ref()
        .and_then(|meta| meta.get_traceparent())
        .and_then(TraceRef::from_traceparent);
    let asked = context
        .extensions
        .get::<http::request::Parts>()
        .and_then(|parts| parts.headers.get(DEBUG_HEADER))
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("true"));
    let debug = asked
        && caller
            .principal
            .principal
            .scopes
            .contains(&KeyScope::AdminRead);
    let progress_token = request
        .meta
        .as_ref()
        .and_then(|meta| meta.get_progress_token())
        .and_then(|token| serde_json::to_value(token).ok());
    (trace.is_some() || debug || progress_token.is_some()).then_some(RequestMeta {
        trace,
        progress_token,
        debug,
    })
}

/// The part of a listen filter the negotiated protocol allows: a class whose capability is not
/// enabled is dropped, so it can neither be acknowledged nor sent.
pub fn subscription_filter(
    protocol: &ProtocolPolicy,
    requested: &SubscriptionFilter,
) -> SubscriptionFilter {
    let mut allowed = requested.clone();
    if !protocol.enabled(Capability::Tools) {
        allowed.tools_list_changed = None;
    }
    if !protocol.enabled(Capability::Prompts) {
        allowed.prompts_list_changed = None;
    }
    if !protocol.enabled(Capability::Resources) {
        allowed.resources_list_changed = None;
        allowed.resource_subscriptions = None;
    }
    allowed
}

/// A listen that names resources needs the resources capability, as `resources/subscribe` does.
pub fn check_listen(
    protocol: &ProtocolPolicy,
    accepted: &SubscriptionFilter,
) -> Result<(), ErrorData> {
    let names_resources = accepted
        .resource_subscriptions
        .as_ref()
        .is_some_and(|uris| !uris.is_empty());
    if names_resources && !protocol.enabled(Capability::Resources) {
        return Err(method_not_found());
    }
    Ok(())
}

/// What the session features need of this request: the session it belongs to, the authenticated
/// caller, its route and address, and the client to notify. A request outside a stateful session
/// has nothing to subscribe on.
fn session_of(
    caller: &Authenticated,
    context: &RequestContext<RoleServer>,
) -> Result<SessionCtx, ErrorData> {
    let sid = caller
        .principal
        .headers
        .get(SESSION_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(SessionId::new)
        .ok_or_else(|| invalid_params("this needs a session"))?;
    Ok(SessionCtx {
        sid,
        principal: caller.principal.clone(),
        scope: caller.scope.clone(),
        client_ip: caller.client_ip,
        peer: Arc::new(RmcpPeer::new(context.peer.clone())),
    })
}

fn session_error(error: &SessionFeatureError) -> ErrorData {
    match error {
        SessionFeatureError::UnknownResource => invalid_params("the resource is unknown"),
        SessionFeatureError::Subscribe(SubscribeError::NotVisible) => {
            invalid_params("the server is not available")
        }
        SessionFeatureError::Subscribe(SubscribeError::InvalidUri) => {
            invalid_params("the resource uri is too long")
        }
        SessionFeatureError::Subscribe(SubscribeError::TooMany) => {
            error_with(-32000, "the session holds as many subscriptions as it may")
        }
        SessionFeatureError::Subscribe(SubscribeError::Refused(failure)) => {
            call_error(&McpCallError::Admission(failure.clone()))
        }
        SessionFeatureError::Logging(_) => invalid_params("the log level is not valid"),
        SessionFeatureError::Subscribe(SubscribeError::Unavailable)
        | SessionFeatureError::Store(_) => internal("the subscription is unavailable"),
    }
}

fn call_error(error: &McpCallError) -> ErrorData {
    let mapping = error.mapping();
    self::error(mapping.rpc_code, mapping.kind)
}

fn from_value<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, ErrorData> {
    serde_json::from_value(value).map_err(|_| internal("the result could not be formed"))
}

fn page_result(
    key: &str,
    items: Vec<Value>,
    next_cursor: Option<String>,
    meta: Option<Value>,
) -> Value {
    let mut map = Map::new();
    map.insert(key.to_owned(), Value::Array(items));
    if let Some(cursor) = next_cursor {
        map.insert("nextCursor".to_owned(), Value::String(cursor));
    }
    if let Some(meta) = meta {
        map.insert("_meta".to_owned(), meta);
    }
    Value::Object(map)
}

impl<F: McpFlows> GatewayHandler<F> {
    /// The caller of the request behind `context`; on a legacy SSE session its session id is the
    /// stream's own, set here over anything the client sent.
    fn authenticated(
        &self,
        context: &RequestContext<RoleServer>,
    ) -> Result<Authenticated, ErrorData> {
        let mut authenticated = caller(context)?;
        if let Some(id) = &self.legacy_session {
            let value = http::HeaderValue::from_str(id)
                .map_err(|_| internal("the session id is not valid"))?;
            authenticated
                .principal
                .headers
                .insert(http::HeaderName::from_static(SESSION_HEADER), value);
        }
        Ok(authenticated)
    }

    /// Registers the client of this request's session for as long as the call runs, so that a
    /// server working for the call can reach it. Only the session the ownership layer admitted
    /// for this caller is ever used: the id is read from the request that was authenticated.
    fn lease_peer(
        &self,
        caller: &Authenticated,
        context: &RequestContext<RoleServer>,
    ) -> Option<PeerLease> {
        let peers = self.peers.as_ref()?;
        let session = caller
            .principal
            .headers
            .get(SESSION_HEADER)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())?;
        Some(peers.register(session, Arc::new(RmcpPeer::new(context.peer.clone()))))
    }

    fn require(&self, capability: Capability) -> Result<(), ErrorData> {
        if self.protocol.enabled(capability) {
            Ok(())
        } else {
            Err(method_not_found())
        }
    }
}

impl<F: McpFlows> ServerHandler for GatewayHandler<F> {
    fn get_info(&self) -> ServerConfig {
        let mut capabilities = Map::new();
        if self.protocol.enabled(Capability::Tools) {
            capabilities.insert("tools".to_owned(), json!({ "listChanged": true }));
        }
        for (capability, name) in [
            (Capability::Prompts, "prompts"),
            (Capability::Resources, "resources"),
            (Capability::Completions, "completions"),
        ] {
            if self.protocol.enabled(capability) {
                let wired = self.sessions.is_some();
                let value = match capability {
                    Capability::Resources if wired => {
                        json!({ "subscribe": true, "listChanged": true })
                    }
                    Capability::Prompts if wired => json!({ "listChanged": true }),
                    _ => json!({}),
                };
                capabilities.insert(name.to_owned(), value);
            }
        }
        if self.sessions.is_some() {
            capabilities.insert("logging".to_owned(), json!({}));
        }
        let capabilities: ServerCapabilities =
            serde_json::from_value(Value::Object(capabilities)).unwrap_or_default();
        ServerConfig::new(capabilities)
    }

    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        Cow::Owned(
            ProtocolVersion::KNOWN_VERSIONS
                .iter()
                .filter(|version| self.protocol.serves(version.as_str()))
                .cloned()
                .collect(),
        )
    }

    async fn list_tools(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        self.require(Capability::Tools)?;
        let caller = self.authenticated(&context)?;
        let cursor = request.and_then(|params| params.cursor);
        let listed = self
            .flows
            .list_tools(&caller.principal, &caller.scope, cursor.as_deref())
            .await
            .map_err(|e| flow_error(&e))?;
        from_value(page_result(
            "tools",
            listed.tools,
            listed.next_cursor,
            listed.meta,
        ))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        self.require(Capability::Tools)?;
        let caller = self.authenticated(&context)?;
        let resume = resume_of(&request)?;
        let meta = call_meta(&request, &context, &caller);
        let _lease = self.lease_peer(&caller, &context);
        let call = ToolCallRequest {
            name: request.name.into_owned(),
            arguments: request.arguments.unwrap_or_default(),
            meta,
            source: CallSource::JsonRpc,
            tags: Vec::new(),
            resume,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
        };
        let reply = self
            .flows
            .call_tool(&caller.principal, &caller.scope, call, context.ct.clone())
            .await
            .map_err(|e| flow_error(&e))?;
        match reply {
            ToolReply::Result(result) => {
                let result: CallToolResult = from_value(result)?;
                Ok(result.into())
            }
            ToolReply::Failed(failure) => Err(call_error(&failure)),
            ToolReply::InvalidArguments => {
                Err(invalid_params("the arguments do not match the schema"))
            }
            ToolReply::UnknownTool => Err(invalid_params("unknown tool")),
            ToolReply::InvalidContinuation => Err(invalid_params("the continuation is not valid")),
        }
    }

    async fn list_prompts(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, ErrorData> {
        self.require(Capability::Prompts)?;
        let caller = self.authenticated(&context)?;
        let cursor = request.and_then(|params| params.cursor);
        let page = self
            .flows
            .list_prompts(&caller.principal, &caller.scope, cursor.as_deref())
            .await
            .map_err(|e| flow_error(&e))?;
        from_value(page_result("prompts", page.items, page.next_cursor, None))
    }

    async fn list_resources(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, ErrorData> {
        self.require(Capability::Resources)?;
        let caller = self.authenticated(&context)?;
        let cursor = request.and_then(|params| params.cursor);
        let page = self
            .flows
            .list_resources(&caller.principal, &caller.scope, cursor.as_deref())
            .await
            .map_err(|e| flow_error(&e))?;
        from_value(page_result("resources", page.items, page.next_cursor, None))
    }

    async fn list_resource_templates(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, ErrorData> {
        self.require(Capability::Resources)?;
        let caller = self.authenticated(&context)?;
        let cursor = request.and_then(|params| params.cursor);
        let page = self
            .flows
            .list_resource_templates(&caller.principal, &caller.scope, cursor.as_deref())
            .await
            .map_err(|e| flow_error(&e))?;
        from_value(page_result(
            "resourceTemplates",
            page.items,
            page.next_cursor,
            None,
        ))
    }

    fn accepted_subscription_filter(
        &self,
        requested: &SubscriptionFilter,
    ) -> Option<SubscriptionFilter> {
        // What a caller may hear is decided in `listen`, with the caller in hand; here only the
        // classes the negotiated capabilities enable stay.
        self.sessions
            .as_ref()
            .map(|_| subscription_filter(&self.protocol, requested))
    }

    async fn listen(&self, context: SubscriptionContext) -> Result<(), ErrorData> {
        let sessions = self.sessions.as_ref().ok_or_else(method_not_found)?;
        let request = context.request_context();
        let caller = self.authenticated(request)?;
        check_listen(&self.protocol, context.requested())?;
        let uris = context
            .accepted()
            .resource_subscriptions
            .clone()
            .unwrap_or_default();
        let session = ListenCtx {
            principal: caller.principal.clone(),
            scope: caller.scope.clone(),
            client_ip: caller.client_ip,
            peer: Arc::new(ListenPeer::new(context.sink().clone())),
        };
        sessions
            .listen(session, uris, request.ct.clone())
            .await
            .map_err(|error| session_error(&error))
    }

    #[allow(
        deprecated,
        reason = "resources/subscribe is the protocol of the versions before 2026-07-28"
    )]
    async fn subscribe(
        &self,
        request: SubscribeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<(), ErrorData> {
        let sessions = self.sessions.as_ref().ok_or_else(method_not_found)?;
        self.require(Capability::Resources)?;
        let session = session_of(&self.authenticated(&context)?, &context)?;
        sessions
            .subscribe(session, &request.uri)
            .await
            .map_err(|error| session_error(&error))
    }

    #[allow(
        deprecated,
        reason = "resources/unsubscribe is the protocol of the versions before 2026-07-28"
    )]
    async fn unsubscribe(
        &self,
        request: UnsubscribeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<(), ErrorData> {
        let sessions = self.sessions.as_ref().ok_or_else(method_not_found)?;
        self.require(Capability::Resources)?;
        let session = session_of(&self.authenticated(&context)?, &context)?;
        sessions
            .unsubscribe(session, &request.uri)
            .await
            .map_err(|error| session_error(&error))
    }

    #[allow(deprecated, reason = "logging is deprecated in the newest protocol")]
    async fn set_level(
        &self,
        request: SetLevelRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<(), ErrorData> {
        let sessions = self.sessions.as_ref().ok_or_else(method_not_found)?;
        let session = session_of(&self.authenticated(&context)?, &context)?;
        let level = serde_json::to_value(request.level)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .ok_or_else(|| invalid_params("the log level is not valid"))?;
        sessions
            .set_level(session, &level)
            .await
            .map_err(|error| session_error(&error))
    }

    async fn complete(
        &self,
        _request: CompleteRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CompleteResult, ErrorData> {
        self.require(Capability::Completions)?;
        Ok(CompleteResult::default())
    }
}
