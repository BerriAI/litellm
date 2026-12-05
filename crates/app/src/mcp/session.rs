//! The use-case seam of the downstream MCP transports (design §8.10.5, §8.10.8, D13): one request
//! is authenticated and authorized, then listed from the catalog or called through the pipeline.
//! `api-http` holds this trait and no port or infrastructure type, and every downstream surface
//! (streamable HTTP, legacy SSE, REST) goes through the same implementation.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use http::{HeaderMap, HeaderValue};
use jiff::Timestamp;
use litellm_domain::ids::McpServerId;
use litellm_domain::mcp::session::{RouteScope, SessionMeta, SessionOrigin, owner_fingerprint};
use litellm_ports::mcp::McpPermissionRepo;
pub use litellm_ports::mcp::{LegacyRelay, LegacySender, RelayError};
use litellm_ports::secrets::SubkeySource;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::McpPrincipal;
use super::authz::{McpAuthorizer, McpDenied, McpRequest};
use super::call::{CallSource, McpCallError, ToolCallOutcome, ToolCallRequest};
use super::catalog::{CatalogError, CatalogService, ItemPage, ToolPage};
use super::continuation::{CallBinding, ContinuationSealer, ResumeRefusal};
use super::features::{
    CALL_TOOL, PROXY_CALL_TOOL, PROXY_SCHEMA_TOOL, PROXY_SEARCH_TOOL, SEARCH_TOOL, ToolCatalog,
    ToolInvoker, ToolSearch, VirtualCall, proxy_tools,
};
use crate::auth::{ApiCredentials, AuthError, RequestContext};
use crate::identity::api_auth::{ApiAuthentication, GrantedMcp};
use crate::oauth::envelope::{Opened, same_principal};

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
    /// The `requestState` of a resuming call is not a continuation this gateway sealed for this
    /// caller, call and route (or has expired), or the call resumes a virtual tool, or carries
    /// answers without one. JSON-RPC `-32602`.
    InvalidContinuation,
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
}

/// The tool search presentation of `tools/list` (design §8.10.11): on or off by default, and the
/// tools that stay listed beside the two virtual ones.
#[derive(Debug, Clone, Default)]
pub struct ToolSearchPresentation {
    pub default_on: bool,
    pub core_tools: BTreeSet<String>,
}

/// What the gateway's own credentials decided about one request (design §8.10.12): a gateway
/// access token or a bridge envelope in the gateway credential slot selects the principal
/// (`granted`), a bridge envelope in the upstream slot or standing alone is `envelope`, and a
/// credential that is good for one server only names it in `only_server`. Nothing here means the
/// ordinary authentication chain judges the request.
#[derive(Debug, Default)]
pub struct Admission {
    pub granted: Option<GrantedMcp>,
    pub envelope: Option<Opened>,
    pub only_server: Option<McpServerId>,
}

/// Judges the credentials only the gateway can: its access tokens and its bridge envelopes. A
/// credential that is not one of them is `Admission::default()`; one that is, but is expired,
/// revoked, altered or for another resource, is refused.
pub trait McpAdmission: Send + Sync {
    fn admit<'a>(
        &'a self,
        creds: &'a ApiCredentials,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Admission, AuthError>>;
}

/// Judges the gateway's own credentials behind the source IP's failure throttle, the one a refused
/// bearer key or token feeds: an IP the throttle marks is refused before anything is verified, and
/// an access token or bridge envelope that is refused (expired, revoked, altered, for another
/// resource) counts as one failure of the IP. `Forbidden` is a credential that is genuine but
/// reaches nothing, not a guess, and does not count.
pub async fn admit_behind_throttle<A: ApiAuthentication>(
    auth: &A,
    admission: &dyn McpAdmission,
    creds: &ApiCredentials,
    ctx: &RequestContext,
    scope: &RouteScope,
) -> Result<Admission, AuthError> {
    auth.check_ip_refused(ctx.client_ip).await?;
    let admitted = admission.admit(creds, scope).await;
    if matches!(admitted, Err(AuthError::Unauthenticated)) {
        auth.count_ip_failure(ctx.client_ip, "gateway_credential_denied")
            .await;
    }
    admitted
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
    admission: Option<Arc<dyn McpAdmission>>,
}

/// The upstream `Authorization` of a request that presented a bridge envelope: the token inside,
/// for the one server the envelope was issued for. The envelope's user must be the principal the
/// request authenticated as, and the route must name exactly that server; the envelope itself is
/// never forwarded.
pub fn bind_envelope(
    principal: &mut McpPrincipal,
    opened: &Opened,
    sole: Option<McpServerId>,
) -> Result<(), McpAccessError> {
    let user = principal.principal.user.map(|user| user.to_string());
    let same = user
        .as_deref()
        .is_some_and(|user| same_principal(user, opened));
    if !same || sole != Some(opened.server) {
        tracing::info!(event = "mcp_envelope_refused", server = %opened.server);
        return Err(McpAccessError::Auth(AuthError::Forbidden));
    }
    let mut value = HeaderValue::from_str(&format!("Bearer {}", opened.token.expose()))
        .map_err(|_| McpAccessError::Auth(AuthError::Unauthenticated))?;
    value.set_sensitive(true);
    principal.headers.insert(AUTHORIZATION, value);
    principal.consumed.remove(&AUTHORIZATION);
    principal.upstream_credential = Some(opened.token.clone());
    Ok(())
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
            admission: None,
        }
    }

    /// Serves the gateway's own access tokens and bridge envelopes besides the ordinary
    /// credentials.
    pub fn with_admission(mut self, admission: Arc<dyn McpAdmission>) -> Self {
        self.admission = Some(admission);
        self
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

    async fn call_of(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        mut request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> Result<ToolReply, McpFlowError> {
        let is_virtual = matches!(
            (scope, request.name.as_str()),
            (RouteScope::Proxy, _) | (_, SEARCH_TOOL | CALL_TOOL)
        );
        if is_virtual && request.resume.is_some() {
            return Ok(ToolReply::InvalidContinuation);
        }
        let virtual_call = match (scope, request.name.as_str()) {
            (RouteScope::Proxy, PROXY_SEARCH_TOOL) => {
                return self
                    .search
                    .proxy_search(principal, scope, &request.arguments)
                    .await
                    .map(|found| found.map_or(ToolReply::InvalidArguments, ToolReply::Result))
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
                    .map(|found| found.map_or(ToolReply::InvalidArguments, ToolReply::Result))
                    .map_err(|_| McpFlowError::Features);
            }
            (_, CALL_TOOL) => {
                self.search
                    .call(principal, scope, &request.arguments, cancel)
                    .await
            }
            _ => {
                let binding = CallBinding::of(principal, scope, &request);
                let opened = match self
                    .sealer
                    .open_resume(&binding, &mut request, Timestamp::now())
                {
                    Ok(opened) => opened,
                    Err(ResumeRefusal::Invalid) => return Ok(ToolReply::InvalidContinuation),
                    Err(ResumeRefusal::KeyUnavailable) => {
                        return Ok(ToolReply::Failed(McpCallError::Internal));
                    }
                };
                let request = ToolCallRequest {
                    source: if request.source == CallSource::Rest {
                        CallSource::Rest
                    } else {
                        CallSource::JsonRpc
                    },
                    ..request
                };
                return Ok(
                    match self.invoker.invoke(principal, scope, request, cancel).await {
                        Ok(outcome) => {
                            match self.sealer.guard_input_required(
                                outcome_value(&outcome),
                                &binding,
                                opened.as_ref(),
                                Timestamp::now(),
                            ) {
                                Ok(value) => ToolReply::Result(value),
                                Err(_) => ToolReply::Failed(McpCallError::Internal),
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
/// The `_meta` key of the redacted diagnostics a caller with `admin:read` asked for.
pub const DEBUG_META_KEY: &str = "litellm/mcp_debug";

pub fn outcome_value(outcome: &ToolCallOutcome) -> Value {
    let mut map: Map<String, Value> = match &outcome.content {
        Value::Object(map) => map.clone(),
        other => {
            let mut map = Map::new();
            map.insert("content".to_owned(), other.clone());
            map
        }
    };
    map.insert("isError".to_owned(), Value::Bool(outcome.is_error));
    if let Some(diagnostics) = &outcome.diagnostics {
        let meta = map
            .entry("_meta".to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Value::Object(meta) = meta {
            meta.insert(DEBUG_META_KEY.to_owned(), diagnostics.clone());
        }
    }
    Value::Object(map)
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
            let Admission {
                granted,
                envelope,
                only_server,
            } = match &self.admission {
                Some(admission) => {
                    admit_behind_throttle(
                        self.auth.as_ref(),
                        admission.as_ref(),
                        &creds,
                        ctx,
                        scope,
                    )
                    .await?
                }
                None => Admission::default(),
            };
            let authenticated = match granted {
                Some(granted) => self.auth.authenticate_granted_mcp(granted, ctx).await?,
                None => self.auth.authenticate_mcp(&creds, ctx).await?,
            };
            let client_id = authenticated.client_id.clone();
            // The agent of the session is the one the gateway resolved for the authenticated key,
            // never a value of the request.
            let agent = authenticated.principal.agent;
            let request = McpRequest {
                ctx,
                scope,
                headers,
                agent,
                end_user: None,
                jwt_client_id: client_id.as_deref(),
            };
            let mut principal = self.authorizer.authorize(authenticated, &request).await?;
            if only_server.is_some() || envelope.is_some() {
                let sole =
                    self.authorizer
                        .sole_server(&principal.principal, &principal.access, &request);
                if only_server.is_some() && sole != only_server {
                    return Err(McpAccessError::Auth(AuthError::Forbidden));
                }
                if let Some(opened) = &envelope {
                    bind_envelope(&mut principal, opened, sole)?;
                }
            }
            Ok(principal)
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
