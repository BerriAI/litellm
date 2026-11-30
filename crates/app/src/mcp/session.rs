//! The use-case seam of the downstream MCP transports (design §8.10.5, §8.10.8, D13): one request
//! is authenticated and authorized, then listed from the catalog or called through the pipeline.
//! `api-http` holds this trait and no port or infrastructure type, and every downstream surface
//! (streamable HTTP, legacy SSE, REST) goes through the same implementation.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::HeaderMap;
use jiff::Timestamp;
use litellm_domain::mcp::continuation::{ContinuationState, Expect};
use litellm_domain::mcp::session::{RouteScope, SessionMeta, SessionOrigin, owner_fingerprint};
use litellm_ports::mcp::McpPermissionRepo;
pub use litellm_ports::mcp::{LegacyRelay, RelayError};
use litellm_ports::secrets::SubkeySource;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::McpPrincipal;
use super::authz::{McpAuthorizer, McpDenied, McpRequest};
use super::call::{CallSource, McpCallError, ToolCallOutcome, ToolCallRequest};
use super::catalog::{CatalogError, CatalogService, ItemPage, ToolPage};
use super::continuation::{self, ContinuationError, ContinuationSealer};
use super::features::{
    CALL_TOOL, PROXY_CALL_TOOL, PROXY_SCHEMA_TOOL, PROXY_SEARCH_TOOL, SEARCH_TOOL, ToolCatalog,
    ToolInvoker, ToolSearch, VirtualCall, proxy_tools,
};
use crate::auth::{ApiCredentials, AuthError, RequestContext};
use crate::identity::api_auth::ApiAuthentication;

/// Why a request does not get a principal. The transport maps both to its own statuses.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpAccessError {
    #[error(transparent)]
    Auth(#[from] AuthError),
    #[error(transparent)]
    Denied(#[from] McpDenied),
}

/// The catalog listings the transports serve.
pub trait CatalogLists: Send + Sync {
    fn tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ToolPage, CatalogError>>;

    fn prompts<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>>;

    fn resources<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>>;

    fn resource_templates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>>;
}

impl<K, C, H, R> CatalogLists for CatalogService<K, C, H, R>
where
    K: litellm_ports::secrets::SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
{
    fn tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ToolPage, CatalogError>> {
        Box::pin(self.list_tools(principal, scope, cursor))
    }

    fn prompts<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>> {
        Box::pin(self.list_prompts(principal, scope, cursor))
    }

    fn resources<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>> {
        Box::pin(self.list_resources(principal, scope, cursor))
    }

    fn resource_templates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, CatalogError>> {
        Box::pin(self.list_resource_templates(principal, scope, cursor))
    }
}

/// One tool list as the transport shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct ListedTools {
    pub tools: Vec<Value>,
    pub next_cursor: Option<String>,
    /// The per-server outcomes (`_meta`); `None` for the virtual listings.
    pub meta: Option<Value>,
}

/// What a tool call came to on a transport.
#[derive(Debug)]
pub enum ToolReply {
    /// The tool's result, `isError` included.
    Result(Value),
    /// A refusal before or instead of a result.
    Failed(McpCallError),
    /// The arguments of a virtual tool do not match its schema.
    InvalidArguments,
    UnknownTool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpFlowError {
    #[error("the catalog is unavailable")]
    Catalog(CatalogError),
    #[error("the tool catalog is unavailable")]
    Features,
}

/// What every downstream MCP surface needs of the gateway.
pub trait McpFlows: Send + Sync + 'static {
    /// The caller of one request: authentication with the gateway credentials of `creds`, then
    /// authorization over the route scope and the headers.
    fn authenticate<'a>(
        &'a self,
        creds: ApiCredentials,
        ctx: &'a RequestContext,
        scope: &'a RouteScope,
        headers: &'a HeaderMap,
    ) -> BoxFuture<'a, Result<McpPrincipal, McpAccessError>>;

    fn list_tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ListedTools, McpFlowError>>;

    fn list_prompts<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>>;

    fn list_resources<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>>;

    fn list_resource_templates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>>;

    fn call_tool<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolReply, McpFlowError>>;

    /// Checks the continuation token a resuming `tools/call` carries: it must be one this gateway
    /// sealed for this caller, this call and this route, and must not have expired.
    fn check_continuation(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        request: &ToolCallRequest,
        token: &str,
    ) -> Result<(), ContinuationError>;
}

/// The tool search presentation of `tools/list` (design §8.10.11): on or off by default, and the
/// tools that stay listed beside the two virtual ones.
#[derive(Debug, Clone, Default)]
pub struct ToolSearchPresentation {
    pub default_on: bool,
    pub core_tools: BTreeSet<String>,
}

/// The one implementation of [`McpFlows`]: authentication, authorization, the catalog, the call
/// pipeline and the virtual tools of tool search and proxy mode.
pub struct McpGateway<A, P, Cat, Inv, K> {
    sealer: ContinuationSealer<K>,
    auth: Arc<A>,
    authorizer: Arc<McpAuthorizer<P>>,
    catalog: Arc<Cat>,
    invoker: Arc<Inv>,
    search: Arc<ToolSearch<Cat, Inv>>,
    presentation: ToolSearchPresentation,
}

impl<A, P, Cat, Inv, K> McpGateway<A, P, Cat, Inv, K>
where
    Cat: ToolCatalog + CatalogLists,
    Inv: ToolInvoker,
    K: SubkeySource,
{
    pub fn new(
        auth: Arc<A>,
        authorizer: Arc<McpAuthorizer<P>>,
        catalog: Arc<Cat>,
        invoker: Arc<Inv>,
        search: Arc<ToolSearch<Cat, Inv>>,
        presentation: ToolSearchPresentation,
        sealer: ContinuationSealer<K>,
    ) -> McpGateway<A, P, Cat, Inv, K> {
        McpGateway {
            sealer,
            auth,
            authorizer,
            catalog,
            invoker,
            search,
            presentation,
        }
    }

    async fn tools_of(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        cursor: Option<&str>,
    ) -> Result<ListedTools, McpFlowError> {
        if matches!(scope, RouteScope::Proxy) {
            let tools = proxy_tools()
                .into_iter()
                .map(|def| {
                    json!({
                        "name": def.name,
                        "description": def.description,
                        "inputSchema": def.input_schema,
                    })
                })
                .collect();
            return Ok(ListedTools {
                tools,
                next_cursor: None,
                meta: None,
            });
        }
        let core = &self.presentation.core_tools;
        let is_core = |tool: &super::catalog::CatalogTool| core.contains(&tool.name);
        if let Some(listed) = self
            .search
            .list(principal, scope, self.presentation.default_on, &is_core)
            .await
            .map_err(|_| McpFlowError::Features)?
        {
            return Ok(ListedTools {
                tools: listed,
                next_cursor: None,
                meta: None,
            });
        }
        let page = self
            .catalog
            .tools(principal, scope, cursor)
            .await
            .map_err(McpFlowError::Catalog)?;
        let meta = page.meta();
        let tools = page
            .items
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                })
            })
            .collect();
        Ok(ListedTools {
            tools,
            next_cursor: page.next_cursor,
            meta: Some(meta),
        })
    }

    /// An upstream that asks for input gets its `requestState` replaced by a sealed continuation, so
    /// the upstream's own state never reaches the client. A state that cannot be sealed is an
    /// internal error rather than a leak.
    fn guard_input_required(&self, value: Value, issuer: &IssueFor) -> Result<Value, McpCallError> {
        if value.get("resultType").and_then(Value::as_str) != Some("input_required") {
            return Ok(value);
        }
        let upstream = value
            .get("requestState")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let state = ContinuationState::first_issue(
            issuer.principal.clone(),
            issuer.op,
            issuer.target,
            upstream,
            continuation::fresh_nonce(),
            Timestamp::now(),
        )
        .ok_or(McpCallError::Internal)?;
        let token = self
            .sealer
            .seal(&state)
            .map_err(|_| McpCallError::Internal)?;
        let Value::Object(mut map) = value else {
            return Err(McpCallError::Internal);
        };
        map.insert("requestState".to_owned(), Value::String(token));
        Ok(Value::Object(map))
    }

    async fn call_of(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> Result<ToolReply, McpFlowError> {
        let virtual_call = match (scope, request.name.as_str()) {
            (RouteScope::Proxy, PROXY_SEARCH_TOOL) => {
                return self
                    .search
                    .proxy_search(principal, scope, &request.arguments)
                    .await
                    .map(ToolReply::Result)
                    .map_err(|_| McpFlowError::Features);
            }
            (RouteScope::Proxy, PROXY_SCHEMA_TOOL) => {
                return self
                    .search
                    .proxy_schema(principal, scope, &request.arguments)
                    .await
                    .map(ToolReply::Result)
                    .map_err(|_| McpFlowError::Features);
            }
            (RouteScope::Proxy, PROXY_CALL_TOOL) => {
                self.search
                    .proxy_call(principal, scope, &request.arguments, cancel)
                    .await
            }
            (RouteScope::Proxy, _) => return Ok(ToolReply::UnknownTool),
            (_, SEARCH_TOOL) => {
                return self
                    .search
                    .search(principal, scope, &request.arguments)
                    .await
                    .map(ToolReply::Result)
                    .map_err(|_| McpFlowError::Features);
            }
            (_, CALL_TOOL) => {
                self.search
                    .call(principal, scope, &request.arguments, cancel)
                    .await
            }
            _ => {
                let request = ToolCallRequest {
                    source: if request.source == CallSource::Rest {
                        CallSource::Rest
                    } else {
                        CallSource::JsonRpc
                    },
                    ..request
                };
                let issuer = IssueFor::of(principal, scope, &request);
                return Ok(
                    match self.invoker.invoke(principal, scope, request, cancel).await {
                        Ok(outcome) => {
                            match self.guard_input_required(outcome_value(&outcome), &issuer) {
                                Ok(value) => ToolReply::Result(value),
                                Err(error) => ToolReply::Failed(error),
                            }
                        }
                        Err(error) => ToolReply::Failed(error),
                    },
                );
            }
        };
        Ok(match virtual_call.map_err(|_| McpFlowError::Features)? {
            VirtualCall::Outcome(outcome) => ToolReply::Result(outcome_value(&outcome)),
            VirtualCall::Failed(error) => ToolReply::Failed(error),
            VirtualCall::InvalidArguments(_) => ToolReply::InvalidArguments,
            VirtualCall::UnknownTool => ToolReply::UnknownTool,
        })
    }
}

/// The result object of a tool call as the protocol carries it. Upstream result fields beyond
/// `content`, `structuredContent` and `isError` are the pipeline's to keep or drop; this takes the
/// pipeline's content as it stands.
fn outcome_value(outcome: &ToolCallOutcome) -> Value {
    match &outcome.content {
        Value::Object(map) => {
            let mut map: Map<String, Value> = map.clone();
            map.insert("isError".to_owned(), Value::Bool(outcome.is_error));
            Value::Object(map)
        }
        other => json!({ "content": other, "isError": outcome.is_error }),
    }
}

impl<A, P, Cat, Inv, K> McpFlows for McpGateway<A, P, Cat, Inv, K>
where
    A: ApiAuthentication + 'static,
    P: McpPermissionRepo + 'static,
    Cat: ToolCatalog + CatalogLists + 'static,
    Inv: ToolInvoker + 'static,
    K: SubkeySource + 'static,
{
    fn authenticate<'a>(
        &'a self,
        creds: ApiCredentials,
        ctx: &'a RequestContext,
        scope: &'a RouteScope,
        headers: &'a HeaderMap,
    ) -> BoxFuture<'a, Result<McpPrincipal, McpAccessError>> {
        Box::pin(async move {
            let authenticated = self.auth.authenticate_mcp(&creds, ctx).await?;
            let request = McpRequest {
                ctx,
                scope,
                headers,
                agent: None,
                end_user: None,
                jwt_client_id: None,
            };
            Ok(self.authorizer.authorize(authenticated, &request).await?)
        })
    }

    fn list_tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ListedTools, McpFlowError>> {
        Box::pin(self.tools_of(principal, scope, cursor))
    }

    fn list_prompts<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        Box::pin(async move {
            self.catalog
                .prompts(principal, scope, cursor)
                .await
                .map_err(McpFlowError::Catalog)
        })
    }

    fn list_resources<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        Box::pin(async move {
            self.catalog
                .resources(principal, scope, cursor)
                .await
                .map_err(McpFlowError::Catalog)
        })
    }

    fn list_resource_templates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        Box::pin(async move {
            self.catalog
                .resource_templates(principal, scope, cursor)
                .await
                .map_err(McpFlowError::Catalog)
        })
    }

    fn call_tool<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolReply, McpFlowError>> {
        Box::pin(self.call_of(principal, scope, request, cancel))
    }

    fn check_continuation(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        request: &ToolCallRequest,
        token: &str,
    ) -> Result<(), ContinuationError> {
        let owner = continuation::principal_ref(principal);
        let expect = Expect {
            principal: &owner,
            op_digest: call_digest(request),
            target_digest: continuation::target_digest(scope, &request.name),
        };
        self.sealer
            .open(token, &expect, Timestamp::now())
            .map(|_| ())
    }
}

/// Who owns the sessions of `principal` on `scope`: the stable id of the key, user or service
/// account, else the digest of the identity ids together with the scope and `x-mcp-servers`.
pub fn session_origin(
    principal: &McpPrincipal,
    scope: &RouteScope,
    client_ip: IpAddr,
    x_mcp_servers: Option<&str>,
) -> Option<SessionOrigin> {
    let p = &principal.principal;
    let principal_ref = p
        .key
        .map(|id| id.to_string())
        .or_else(|| p.user.map(|id| id.to_string()))
        .or_else(|| p.service_account.map(|id| id.to_string()))
        .unwrap_or_default();
    let owner_fp = owner_fingerprint(
        Some(&principal_ref),
        Some(principal.digest()),
        scope,
        x_mcp_servers,
    )?;
    Some(SessionOrigin {
        owner_fp,
        principal_ref,
        config_generation: p.snapshot_generation,
        scope: scope.clone(),
        meta: SessionMeta {
            org: Some(p.org),
            user: p.user,
            team: Some(p.team),
            key_alias: p.key_alias.clone(),
            client_ip,
        },
    })
}

/// What a continuation issued for one call is bound to.
struct IssueFor {
    principal: String,
    op: [u8; 32],
    target: [u8; 32],
}

impl IssueFor {
    fn of(principal: &McpPrincipal, scope: &RouteScope, request: &ToolCallRequest) -> IssueFor {
        IssueFor {
            principal: continuation::principal_ref(principal),
            op: call_digest(request),
            target: continuation::target_digest(scope, &request.name),
        }
    }
}

fn call_digest(request: &ToolCallRequest) -> [u8; 32] {
    continuation::op_digest(
        "tools/call",
        &json!({ "name": request.name, "arguments": request.arguments }),
    )
}
