//! MCP server features: tool discovery helpers (design §8.10.11: the `mcp_tool_search` and
//! `mcp_tool_call` virtual tools, keyword ranking and the proxy mode with opaque tool ids, whose
//! calls go through the one `ToolCallPipeline`, so no access is decided here), and the requests an
//! upstream server makes of the gateway and its callers (§8.10.10: sampling, elicitation, roots,
//! progress, subscriptions, `list_changed` and logging).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use futures_util::future::BoxFuture;
use hmac::{Hmac, Mac};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{McpServerId, ModelGroupId, RequestId};
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::session::{RouteScope, SessionId};
use litellm_ports::config::ServerFeatures;
use litellm_ports::mcp::{ServerRequestError, ServerRequestHandler, UpstreamNotice};
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::secrets::SubkeySource;
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Map, Value, json};
use sha2::Sha256;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use super::McpPrincipal;
use super::call::{CallSource, McpCallError, ToolCallOutcome, ToolCallRequest};
use super::catalog::{CatalogError, CatalogTool};
use crate::admission::AdmissionFailure;
use crate::config::SnapshotHandle;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::models::{ModelListing, XLitellm};
use crate::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};

pub const SEARCH_TOOL: &str = "mcp_tool_search";
pub const CALL_TOOL: &str = "mcp_tool_call";
pub const PROXY_SEARCH_TOOL: &str = "search_tools";
pub const PROXY_SCHEMA_TOOL: &str = "get_tool_schema";
pub const PROXY_CALL_TOOL: &str = "call_tool";
pub const AGENT_SEARCH_TOOL: &str = "mcp_agent_search";
pub const SKILL_SEARCH_TOOL: &str = "mcp_skill_search";

const MAX_ARGUMENT_DEPTH: usize = 16;
const MAX_ARGUMENT_NODES: usize = 10_000;
const MAX_QUERY_LEN: usize = 512;
const DEFAULT_LIMIT: usize = 10;
const MAX_LIMIT: usize = 50;
const MAX_REGISTRY_TOP_K: usize = 100;
const DEFAULT_REGISTRY_TOP_K: usize = 5;
const MAX_CATALOG_PAGES: usize = 64;
const MAX_CATALOG_TOOLS: usize = 5_000;
const PROXY_ID_BYTES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ArgumentError {
    #[error("the arguments are nested deeper than {MAX_ARGUMENT_DEPTH} levels")]
    TooDeep,
    #[error("the arguments hold more than {MAX_ARGUMENT_NODES} values")]
    TooManyNodes,
    #[error("the arguments do not match the tool schema")]
    SchemaMismatch,
}

/// Depth and node count of `value`, walked without recursion so a hostile document cannot
/// exhaust the stack.
pub fn check_argument_limits(value: &Value) -> Result<(), ArgumentError> {
    let mut stack: Vec<(&Value, usize)> = vec![(value, 1)];
    let mut nodes = 0usize;
    while let Some((current, depth)) = stack.pop() {
        nodes += 1;
        if nodes > MAX_ARGUMENT_NODES {
            return Err(ArgumentError::TooManyNodes);
        }
        if depth > MAX_ARGUMENT_DEPTH {
            return Err(ArgumentError::TooDeep);
        }
        match current {
            Value::Array(items) => stack.extend(items.iter().map(|item| (item, depth + 1))),
            Value::Object(map) => stack.extend(map.values().map(|item| (item, depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

/// Limits first, then the tool's JSON Schema. A schema that cannot be compiled refuses the call.
pub fn validate_arguments(
    schema: &Value,
    arguments: &Map<String, Value>,
) -> Result<(), ArgumentError> {
    let document = Value::Object(arguments.clone());
    check_argument_limits(&document)?;
    let valid = jsonschema::validator_for(schema).is_ok_and(|v| v.is_valid(&document));
    if valid {
        Ok(())
    } else {
        Err(ArgumentError::SchemaMismatch)
    }
}

/// The principal layers decide with `Off` and `On`; `Inherit` takes the setting's default.
pub fn tool_search_enabled(state: TriState, default_on: bool) -> bool {
    match state {
        TriState::On => true,
        TriState::Off => false,
        TriState::Inherit => default_on,
    }
}

fn is_virtual_name(name: &str) -> bool {
    [
        SEARCH_TOOL,
        CALL_TOOL,
        PROXY_SEARCH_TOOL,
        PROXY_SCHEMA_TOOL,
        PROXY_CALL_TOOL,
        AGENT_SEARCH_TOOL,
        SKILL_SEARCH_TOOL,
    ]
    .contains(&name)
}

pub fn virtual_tools() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: SEARCH_TOOL.to_owned(),
            description: Some("Search the tools available to you by keyword.".to_owned()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "maxLength": MAX_QUERY_LEN },
                    "limit": { "type": "integer", "minimum": 1, "maximum": MAX_LIMIT },
                },
                "required": ["query"],
            }),
            read_only: false,
        },
        ToolDef {
            name: CALL_TOOL.to_owned(),
            description: Some("Call a tool found with mcp_tool_search by its name.".to_owned()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "arguments": { "type": "object" },
                },
                "required": ["name"],
            }),
            read_only: false,
        },
    ]
}

pub fn proxy_tools() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: PROXY_SEARCH_TOOL.to_owned(),
            description: Some("Search the tools available to you by keyword.".to_owned()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "maxLength": MAX_QUERY_LEN },
                    "limit": { "type": "integer", "minimum": 1, "maximum": MAX_LIMIT },
                },
                "required": ["query"],
            }),
            read_only: false,
        },
        ToolDef {
            name: PROXY_SCHEMA_TOOL.to_owned(),
            description: Some("The input schema of a tool by its id.".to_owned()),
            input_schema: json!({
                "type": "object",
                "properties": { "tool_id": { "type": "string" } },
                "required": ["tool_id"],
            }),
            read_only: false,
        },
        ToolDef {
            name: PROXY_CALL_TOOL.to_owned(),
            description: Some("Call a tool by its id.".to_owned()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "tool_id": { "type": "string" },
                    "arguments": { "type": "object" },
                },
                "required": ["tool_id"],
            }),
            read_only: false,
        },
    ]
}

fn tokens(text: &str) -> BTreeSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

fn score(query: &BTreeSet<String>, tool: &CatalogTool) -> u32 {
    let name = tool.name.to_lowercase();
    let name_tokens = tokens(&tool.name);
    let description = tool
        .description
        .as_deref()
        .unwrap_or_default()
        .to_lowercase();
    query
        .iter()
        .map(|token| {
            let in_name = if name_tokens.contains(token) {
                5
            } else if name.contains(token.as_str()) {
                3
            } else {
                0
            };
            in_name + u32::from(description.contains(token.as_str()))
        })
        .sum()
}

/// The best `limit` tools for `query`, best first, ties by name; a tool that matches no token is
/// not returned.
pub fn keyword_rank<'a>(
    tools: &'a [CatalogTool],
    query: &str,
    limit: usize,
) -> Vec<&'a CatalogTool> {
    let query = tokens(query);
    let mut scored: Vec<(u32, &CatalogTool)> = tools
        .iter()
        .map(|tool| (score(&query, tool), tool))
        .filter(|(points, _)| *points > 0)
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, tool)| tool)
        .collect()
}

type HmacSha256 = Hmac<Sha256>;

/// Opaque tool ids for the proxy surface: `HMAC(key, server_id | tool name)` truncated. The newest
/// key issues, every key of the ring resolves.
pub struct ProxyIds {
    ring: Vec<Zeroizing<[u8; 32]>>,
}

impl ProxyIds {
    pub fn new(ring: Vec<Zeroizing<[u8; 32]>>) -> Option<ProxyIds> {
        (!ring.is_empty()).then_some(ProxyIds { ring })
    }

    pub fn from_source(source: &dyn SubkeySource) -> Option<ProxyIds> {
        source
            .subkeys(SubkeyPurpose::McpProxyToolId)
            .ok()
            .and_then(ProxyIds::new)
    }

    fn id_with(key: &[u8; 32], server: McpServerId, name: &str) -> String {
        let Ok(mut mac) = <HmacSha256 as Mac>::new_from_slice(key) else {
            return String::new();
        };
        mac.update(server.to_string().as_bytes());
        mac.update(&[0]);
        mac.update(name.as_bytes());
        let tag = mac.finalize().into_bytes();
        URL_SAFE_NO_PAD.encode(tag.get(..PROXY_ID_BYTES).unwrap_or_default())
    }

    pub fn id_for(&self, server: McpServerId, name: &str) -> String {
        self.ring
            .first()
            .map(|key| Self::id_with(key, server, name))
            .unwrap_or_default()
    }

    pub fn resolve<'a>(&self, id: &str, tools: &'a [CatalogTool]) -> Option<&'a CatalogTool> {
        tools.iter().find(|tool| {
            self.ring
                .iter()
                .any(|key| Self::id_with(key, tool.server, &tool.name) == id)
        })
    }
}

/// What a virtual call came to: the pipeline's answer, or a refusal before the pipeline.
#[derive(Debug)]
pub enum VirtualCall {
    Outcome(ToolCallOutcome),
    Failed(McpCallError),
    InvalidArguments(ArgumentError),
    UnknownTool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FeatureError {
    #[error("the tool catalog is unavailable")]
    Catalog,
    #[error("the subscription store or the upstream is unavailable")]
    Store,
}

impl From<CatalogError> for FeatureError {
    fn from(_: CatalogError) -> FeatureError {
        FeatureError::Catalog
    }
}

/// Every tool the principal can see in a scope, across pages.
pub trait ToolCatalog: Send + Sync {
    fn all_tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>>;
}

/// The one way a tool is called.
pub trait ToolInvoker: Send + Sync {
    fn invoke<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>>;
}

/// One registry entry as a search result: metadata only, never a skill body or an agent credential.
#[derive(Debug, Clone, PartialEq)]
pub struct RegistryHit {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub score: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RegistrySearchError {
    #[error("semantic search needs an embedding model for the organization")]
    NotConfigured,
    #[error("the query could not be embedded within the caller's limits")]
    Budget,
    #[error("search is unavailable")]
    Unavailable,
}

/// A registry the search tools rank: it returns the entries the principal may use and nothing
/// else, by the same rule as the data plane listing of that registry.
pub trait RegistrySearch: Send + Sync {
    fn search<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        query: &'a str,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RegistryHit>, RegistrySearchError>>;
}

fn registry_search_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "query": { "type": "string", "minLength": 1, "maxLength": MAX_QUERY_LEN },
            "top_k": { "type": "integer", "minimum": 1, "maximum": MAX_REGISTRY_TOP_K },
        },
        "required": ["query"],
        "additionalProperties": false,
    })
}

fn no_identities() -> RequestIdentities {
    RequestIdentities {
        header: None,
        body_user: None,
        anthropic_user_id: None,
        safety_identifier: None,
    }
}

fn text_result(text: String, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
}

/// The `limit` argument of a search tool, `DEFAULT_LIMIT` when absent. Anything but an integer
/// in 1..=`MAX_LIMIT` makes the call's arguments invalid (JSON-RPC `-32602`), never clamped.
fn limit_of(arguments: &Map<String, Value>) -> Result<usize, ArgumentError> {
    let Some(value) = arguments.get("limit") else {
        return Ok(DEFAULT_LIMIT);
    };
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (1..=MAX_LIMIT).contains(n))
        .ok_or(ArgumentError::SchemaMismatch)
}

fn query_of(arguments: &Map<String, Value>) -> Option<&str> {
    arguments
        .get("query")
        .and_then(Value::as_str)
        .filter(|q| q.len() <= MAX_QUERY_LEN)
}

fn arguments_of(arguments: &Map<String, Value>) -> Option<Map<String, Value>> {
    match arguments.get("arguments") {
        None | Some(Value::Null) => Some(Map::new()),
        Some(Value::Object(map)) => Some(map.clone()),
        Some(_) => None,
    }
}

pub struct ToolSearch<C, I> {
    catalog: Arc<C>,
    invoker: Arc<I>,
    ids: Arc<ProxyIds>,
    agents: Option<Arc<dyn RegistrySearch>>,
    skills: Option<Arc<dyn RegistrySearch>>,
}

impl<C: ToolCatalog, I: ToolInvoker> ToolSearch<C, I> {
    pub fn new(catalog: Arc<C>, invoker: Arc<I>, ids: Arc<ProxyIds>) -> ToolSearch<C, I> {
        ToolSearch {
            catalog,
            invoker,
            ids,
            agents: None,
            skills: None,
        }
    }

    /// Adds the agent search and skill search virtual tools over the registries; a registry that
    /// is `None` has no tool.
    pub fn with_registries(
        mut self,
        agents: Option<Arc<dyn RegistrySearch>>,
        skills: Option<Arc<dyn RegistrySearch>>,
    ) -> ToolSearch<C, I> {
        self.agents = agents;
        self.skills = skills;
        self
    }

    /// The `tools/list` result under tool search: the core tools plus the two virtual tools, or
    /// `None` when tool search is off and the normal listing applies.
    pub async fn list(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        default_on: bool,
        is_core: &(dyn Fn(&CatalogTool) -> bool + Sync),
    ) -> Result<Option<Vec<Value>>, FeatureError> {
        if !tool_search_enabled(principal.access.tool_search, default_on) {
            return Ok(None);
        }
        let tools = self.catalog.all_tools(principal, scope).await?;
        let mut listed: Vec<Value> = tools
            .iter()
            .filter(|tool| is_core(tool))
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                })
            })
            .collect();
        let registry_tools = [
            (
                self.agents.is_some(),
                AGENT_SEARCH_TOOL,
                "Search the agents you may use by meaning.",
            ),
            (
                self.skills.is_some(),
                SKILL_SEARCH_TOOL,
                "Search the skills you may use by meaning.",
            ),
        ];
        listed.extend(
            registry_tools
                .into_iter()
                .filter(|(present, _, _)| *present)
                .map(|(_, name, description)| {
                    json!({ "name": name, "description": description, "inputSchema": registry_search_schema() })
                }),
        );
        listed.extend(virtual_tools().into_iter().map(|def| {
            json!({ "name": def.name, "description": def.description, "inputSchema": def.input_schema })
        }));
        Ok(Some(listed))
    }

    /// `mcp_agent_search` and `mcp_skill_search`. `None` for any other name, for a registry that is
    /// not configured and for a principal without tool search, so the tool does not exist for them.
    /// The arguments are checked against the tool's schema, depth and node limits first.
    pub async fn registry_search(
        &self,
        principal: &McpPrincipal,
        default_on: bool,
        name: &str,
        arguments: &Map<String, Value>,
    ) -> Option<Value> {
        let registry = match name {
            AGENT_SEARCH_TOOL => self.agents.as_ref(),
            SKILL_SEARCH_TOOL => self.skills.as_ref(),
            _ => None,
        }?;
        if !tool_search_enabled(principal.access.tool_search, default_on) {
            return None;
        }
        if validate_arguments(&registry_search_schema(), arguments).is_err() {
            return Some(text_result("the arguments are not valid".to_owned(), true));
        }
        let query = arguments.get("query").and_then(Value::as_str)?;
        let top_k = arguments
            .get("top_k")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(DEFAULT_REGISTRY_TOP_K);
        Some(match registry.search(principal, query, top_k).await {
            Ok(hits) => {
                let found: Vec<Value> = hits
                    .into_iter()
                    .map(|hit| {
                        json!({
                            "id": hit.id,
                            "name": hit.name,
                            "description": hit.description,
                            "score": hit.score,
                        })
                    })
                    .collect();
                text_result(Value::Array(found).to_string(), false)
            }
            Err(error) => text_result(error.to_string(), true),
        })
    }

    pub async fn search(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        arguments: &Map<String, Value>,
    ) -> Result<Result<Value, ArgumentError>, FeatureError> {
        let Some(query) = query_of(arguments) else {
            return Ok(Ok(text_result("query is required".to_owned(), true)));
        };
        let limit = match limit_of(arguments) {
            Ok(limit) => limit,
            Err(invalid) => return Ok(Err(invalid)),
        };
        let tools = self.catalog.all_tools(principal, scope).await?;
        let found: Vec<Value> = keyword_rank(&tools, query, limit)
            .into_iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                })
            })
            .collect();
        Ok(Ok(text_result(Value::Array(found).to_string(), false)))
    }

    /// `mcp_tool_call`: the tool must be one the principal can see, its arguments must match its
    /// schema, and the call runs through the pipeline that decides access.
    pub async fn call(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        arguments: &Map<String, Value>,
        cancel: CancellationToken,
    ) -> Result<VirtualCall, FeatureError> {
        let Some(name) = arguments.get("name").and_then(Value::as_str) else {
            return Ok(VirtualCall::UnknownTool);
        };
        let Some(call_arguments) = arguments_of(arguments) else {
            return Ok(VirtualCall::UnknownTool);
        };
        if is_virtual_name(name) {
            return Ok(VirtualCall::UnknownTool);
        }
        let tools = self.catalog.all_tools(principal, scope).await?;
        let Some(tool) = tools.iter().find(|tool| tool.name == name) else {
            return Ok(VirtualCall::UnknownTool);
        };
        self.dispatch(
            principal,
            scope,
            tool,
            call_arguments,
            CallSource::VirtualTool,
            cancel,
        )
        .await
    }

    async fn dispatch(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        tool: &CatalogTool,
        arguments: Map<String, Value>,
        source: CallSource,
        cancel: CancellationToken,
    ) -> Result<VirtualCall, FeatureError> {
        if let Err(error) = validate_arguments(&tool.input_schema, &arguments) {
            return Ok(VirtualCall::InvalidArguments(error));
        }
        let request = ToolCallRequest {
            name: tool.name.clone(),
            arguments,
            meta: None,
            source,
            tags: Vec::new(),
            resume: None,
            end_user: no_identities(),
        };
        Ok(
            match self.invoker.invoke(principal, scope, request, cancel).await {
                Ok(outcome) => VirtualCall::Outcome(outcome),
                Err(error) => VirtualCall::Failed(error),
            },
        )
    }

    pub async fn proxy_search(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        arguments: &Map<String, Value>,
    ) -> Result<Result<Value, ArgumentError>, FeatureError> {
        let Some(query) = query_of(arguments) else {
            return Ok(Ok(text_result("query is required".to_owned(), true)));
        };
        let limit = match limit_of(arguments) {
            Ok(limit) => limit,
            Err(invalid) => return Ok(Err(invalid)),
        };
        let tools = self.catalog.all_tools(principal, scope).await?;
        let found: Vec<Value> = keyword_rank(&tools, query, limit)
            .into_iter()
            .map(|tool| {
                json!({
                    "tool_id": self.ids.id_for(tool.server, &tool.name),
                    "description": tool.description,
                })
            })
            .collect();
        Ok(Ok(text_result(Value::Array(found).to_string(), false)))
    }

    pub async fn proxy_schema(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        arguments: &Map<String, Value>,
    ) -> Result<Value, FeatureError> {
        let tools = self.catalog.all_tools(principal, scope).await?;
        let found = arguments
            .get("tool_id")
            .and_then(Value::as_str)
            .and_then(|id| self.ids.resolve(id, &tools));
        Ok(match found {
            Some(tool) => text_result(tool.input_schema.to_string(), false),
            None => text_result("unknown tool_id".to_owned(), true),
        })
    }

    pub async fn proxy_call(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        arguments: &Map<String, Value>,
        cancel: CancellationToken,
    ) -> Result<VirtualCall, FeatureError> {
        let Some(call_arguments) = arguments_of(arguments) else {
            return Ok(VirtualCall::UnknownTool);
        };
        let tools = self.catalog.all_tools(principal, scope).await?;
        let found = arguments
            .get("tool_id")
            .and_then(Value::as_str)
            .and_then(|id| self.ids.resolve(id, &tools));
        let Some(tool) = found else {
            return Ok(VirtualCall::UnknownTool);
        };
        self.dispatch(
            principal,
            scope,
            tool,
            call_arguments,
            CallSource::Proxy,
            cancel,
        )
        .await
    }
}

impl<K, C, H, R> ToolCatalog for super::catalog::CatalogService<K, C, H, R>
where
    K: SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
{
    fn all_tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>> {
        Box::pin(async move {
            let mut tools = Vec::new();
            let mut cursor: Option<String> = None;
            for _ in 0..MAX_CATALOG_PAGES {
                let page = self.list_tools(principal, scope, cursor.as_deref()).await?;
                tools.extend(page.items);
                if tools.len() >= MAX_CATALOG_TOOLS {
                    tools.truncate(MAX_CATALOG_TOOLS);
                    break;
                }
                match page.next_cursor {
                    Some(next) => cursor = Some(next),
                    None => break,
                }
            }
            Ok(tools)
        })
    }
}

impl<K, C, H, R, B, L, E, Ck, G, U> ToolInvoker
    for super::call::ToolCallPipeline<K, C, H, R, B, L, E, Ck, G, U>
where
    K: SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
    B: litellm_ports::billing::BillingRepo + Clone + 'static,
    L: litellm_ports::limits::RateLimiter + litellm_ports::limits::ConcurrencyLimiter + 'static,
    E: litellm_ports::end_users::EndUserRepo + 'static,
    Ck: litellm_ports::clock::Clock + 'static,
    G: litellm_ports::clock::IdGen + 'static,
    U: litellm_ports::mcp::ToolUsageEmitter + 'static,
{
    fn invoke<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        Box::pin(self.call(principal, scope, request, cancel))
    }
}

// ---------------------------------------------------------------------------------------------
// Requests an upstream server makes during a call (design §8.10.10): sampling, elicitation, roots,
// progress and cancellation. The downstream client is reached through `DownstreamPeer`, a model
// through the full inference pipeline, and nothing here decides access beyond the server's own
// `allow_*` settings: the caller's authorization, budgets and guardrails are the pipeline's.
// ---------------------------------------------------------------------------------------------

/// Why a request to the downstream client gave no answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerError {
    /// The client has no connection of this kind (a stateless request, or no open stream).
    Unsupported,
    Disconnected,
    Timeout,
    /// The client answered with a JSON-RPC error, passed on as it came.
    Rpc {
        code: i64,
        message: String,
        data: Option<Value>,
    },
}

/// What the downstream client declared in `initialize`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClientCaps {
    pub sampling: bool,
    pub elicitation_form: bool,
    pub elicitation_url: bool,
    pub roots: bool,
}

impl ClientCaps {
    /// The capabilities of an `initialize` request's `capabilities` object. A bare
    /// `elicitation: {}` means form mode (the 2025-11-25 rule), and a declared `url` alone does not.
    pub fn from_json(capabilities: &Value) -> ClientCaps {
        let elicitation = capabilities.get("elicitation").and_then(Value::as_object);
        ClientCaps {
            sampling: capabilities.get("sampling").is_some_and(Value::is_object),
            elicitation_form: elicitation
                .is_some_and(|e| e.contains_key("form") || !e.contains_key("url")),
            elicitation_url: elicitation.is_some_and(|e| e.contains_key("url")),
            roots: capabilities.get("roots").is_some_and(Value::is_object),
        }
    }
}

/// The downstream client of one session, as an upstream request is relayed to it.
pub trait DownstreamPeer: Send + Sync {
    fn caps(&self) -> ClientCaps;

    /// A server-to-client request; the answer is the client's `result` as it came.
    fn request<'a>(
        &'a self,
        method: &'a str,
        params: Value,
        timeout: Duration,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, PeerError>>;

    fn notify<'a>(&'a self, method: &'a str, params: Value)
    -> BoxFuture<'a, Result<(), PeerError>>;
}

pub const SAMPLING_METHOD: &str = "sampling/createMessage";
pub const ELICITATION_METHOD: &str = "elicitation/create";
pub const ROOTS_METHOD: &str = "roots/list";
const RPC_METHOD_NOT_FOUND: i64 = -32601;
const RPC_INVALID_PARAMS: i64 = -32602;
const RPC_INTERNAL: i64 = -32603;
const RPC_REFUSED: i64 = -32000;
const RPC_UNAUTHENTICATED: i64 = -32001;
const RPC_CANCELLED: i64 = -32800;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SamplingError {
    #[error("sampling is not available for this server")]
    MethodNotFound,
    #[error("sampling needs an authenticated caller")]
    NoAuthenticatedCaller,
    #[error("the sampling request is not valid: {0}")]
    InvalidParams(&'static str),
    #[error("no model could be chosen for the caller")]
    NoModel,
    #[error("the sampling call was refused")]
    Refused(AdmissionFailure),
    #[error("the model failed")]
    Model,
    #[error("the model answered with something sampling cannot carry")]
    UnreadableReply,
    #[error("the sampling call timed out")]
    Timeout,
    #[error("the sampling call was cancelled")]
    Cancelled,
    #[error("the client refused the sampling request")]
    Client { code: i64, message: String },
}

impl SamplingError {
    pub fn rpc_code(&self) -> i64 {
        match self {
            SamplingError::MethodNotFound => RPC_METHOD_NOT_FOUND,
            SamplingError::NoAuthenticatedCaller => RPC_UNAUTHENTICATED,
            SamplingError::InvalidParams(_) => RPC_INVALID_PARAMS,
            SamplingError::NoModel | SamplingError::Refused(_) | SamplingError::Timeout => {
                RPC_REFUSED
            }
            SamplingError::Model | SamplingError::UnreadableReply => RPC_INTERNAL,
            SamplingError::Cancelled => RPC_CANCELLED,
            SamplingError::Client { code, .. } => *code,
        }
    }

    /// The HTTP status a refused admission has on the data plane (a spent hard budget is 402).
    pub fn admission_status(&self) -> Option<u16> {
        match self {
            SamplingError::Refused(AdmissionFailure::BudgetExceeded { .. }) => Some(402),
            SamplingError::Refused(AdmissionFailure::RateLimited(_)) => Some(429),
            SamplingError::Refused(_) => Some(403),
            _ => None,
        }
    }
}

fn peer_failure(error: PeerError) -> SamplingError {
    match error {
        PeerError::Unsupported => SamplingError::MethodNotFound,
        PeerError::Disconnected | PeerError::Timeout => SamplingError::Timeout,
        PeerError::Rpc { code, message, .. } => SamplingError::Client { code, message },
    }
}

/// A model the caller may use, with what the catalog says of it.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCandidate {
    pub name: String,
    /// Input plus output price per million tokens; `None` for a model the catalog does not price.
    pub cost_per_mtok: Option<f64>,
    pub max_output_tokens: Option<u64>,
}

/// The models the caller may use, never a wider set.
pub trait SamplingModels: Send + Sync {
    fn candidates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
    ) -> BoxFuture<'a, Result<Vec<ModelCandidate>, SamplingError>>;

    /// The name of `group` when the caller may use it.
    fn group_name<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Option<String>>;
}

/// One inference call of a sampling request: it runs as the caller, as a child of the tool call.
pub struct SamplingChatCall<'a> {
    pub principal: &'a McpPrincipal,
    pub parent: RequestId,
    pub request: Value,
    pub cancel: CancellationToken,
    pub deadline: std::time::Instant,
    pub timeout: Duration,
}

/// The full inference pipeline for one non-streamed chat completion (authorization, budgets,
/// guardrails and billing are its own).
pub trait SamplingChat: Send + Sync {
    fn chat<'a>(
        &'a self,
        call: SamplingChatCall<'a>,
    ) -> BoxFuture<'a, Result<Value, SamplingError>>;
}

fn sampling_failure(error: SubCallError) -> SamplingError {
    match error {
        SubCallError::BudgetDenied(failure) => SamplingError::Refused(failure),
        SubCallError::Timeout => SamplingError::Timeout,
        SubCallError::Cancelled => SamplingError::Cancelled,
        SubCallError::Upstream(_) | SubCallError::Internal(_) => SamplingError::Model,
    }
}

impl<A: ApiAuthentication + 'static> SamplingChat for SubCallRunner<A> {
    fn chat<'a>(
        &'a self,
        call: SamplingChatCall<'a>,
    ) -> BoxFuture<'a, Result<Value, SamplingError>> {
        Box::pin(async move {
            let request: litellm_protocol::chat::Request = serde_json::from_value(call.request)
                .map_err(|_| SamplingError::InvalidParams("messages"))?;
            let parent = SubCallParent {
                principal: Arc::clone(&call.principal.principal),
                request_id: Some(call.parent),
                origin: UsageOrigin::User,
                cancel: call.cancel,
                deadline: call.deadline,
            };
            let opts = SubCallOpts {
                timeout: call.timeout,
                shape: SubCallShape::Independent,
            };
            let response = self
                .chat_completion(&parent, request, opts)
                .await
                .map_err(sampling_failure)?;
            serde_json::to_value(response).map_err(|_| SamplingError::UnreadableReply)
        })
    }
}

/// The models of the caller's own listing, and the groups of the snapshot for the default.
pub struct ListedSamplingModels {
    listing: Arc<dyn ModelListing>,
    snapshot: SnapshotHandle,
}

impl ListedSamplingModels {
    pub fn new(listing: Arc<dyn ModelListing>, snapshot: SnapshotHandle) -> ListedSamplingModels {
        ListedSamplingModels { listing, snapshot }
    }
}

fn per_mtok_total(entry: &XLitellm) -> Option<f64> {
    let input = entry.input_cost_per_mtok?.to_f64()?;
    let output = entry.output_cost_per_mtok?.to_f64()?;
    Some(input + output)
}

impl SamplingModels for ListedSamplingModels {
    fn candidates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
    ) -> BoxFuture<'a, Result<Vec<ModelCandidate>, SamplingError>> {
        Box::pin(async move {
            let list = self
                .listing
                .list(&principal.principal, true)
                .await
                .map_err(|_| SamplingError::NoModel)?;
            Ok(list
                .data
                .into_iter()
                .filter(|model| {
                    model
                        .x_litellm
                        .mode
                        .as_deref()
                        .is_none_or(|mode| mode == "chat")
                })
                .map(|model| ModelCandidate {
                    cost_per_mtok: per_mtok_total(&model.x_litellm),
                    max_output_tokens: model.x_litellm.max_output_tokens,
                    name: model.id,
                })
                .collect())
        })
    }

    fn group_name<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Option<String>> {
        Box::pin(async move {
            let snapshot = self.snapshot.load();
            let own = snapshot
                .orgs
                .get(&principal.principal.org)
                .map(|org| org.model_groups.as_slice())
                .unwrap_or_default();
            snapshot
                .global
                .model_groups
                .iter()
                .chain(own)
                .find(|row| row.id == group)
                .map(|row| row.name.clone())
        })
    }
}

fn priority(preferences: &Value, key: &str) -> f64 {
    preferences
        .get(key)
        .and_then(Value::as_f64)
        .filter(|weight| weight.is_finite() && *weight > 0.0)
        .unwrap_or(0.0)
}

fn normalised(values: &[f64], invert: bool) -> Vec<f64> {
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if high == low {
        return vec![0.5; values.len()];
    }
    values
        .iter()
        .map(|value| {
            let scaled = (value - low) / (high - low);
            if invert { 1.0 - scaled } else { scaled }
        })
        .collect()
}

/// The model a sampling request's `modelPreferences` name among the models the caller may use:
/// a hint (exact, then as a substring of a model name), else the best by the cost, speed and
/// intelligence weights (min-max normalised: cheaper, and larger `max_output_tokens`, score
/// higher; no model has a speed figure, so speed is neutral), else `default`. A model the catalog
/// does not price is never chosen by weights, because it would be refused at admission.
pub fn resolve_model(
    preferences: Option<&Value>,
    candidates: &[ModelCandidate],
    default: Option<&str>,
) -> Option<String> {
    if let Some(hints) = preferences
        .and_then(|p| p.get("hints"))
        .and_then(Value::as_array)
    {
        for hint in hints
            .iter()
            .filter_map(|hint| hint.get("name").and_then(Value::as_str))
            .filter(|name| !name.is_empty())
        {
            if let Some(found) = candidates.iter().find(|c| c.name == hint) {
                return Some(found.name.clone());
            }
            let lower = hint.to_lowercase();
            if let Some(found) = candidates
                .iter()
                .find(|c| c.name.to_lowercase().contains(&lower))
            {
                return Some(found.name.clone());
            }
        }
    }
    if let Some(preferences) = preferences {
        let (cost, speed, intelligence) = (
            priority(preferences, "costPriority"),
            priority(preferences, "speedPriority"),
            priority(preferences, "intelligencePriority"),
        );
        if cost + speed + intelligence > 0.0 {
            let mut priced: Vec<&ModelCandidate> = candidates
                .iter()
                .filter(|c| c.cost_per_mtok.is_some())
                .collect();
            priced.sort_by(|a, b| a.name.cmp(&b.name));
            let costs: Vec<f64> = priced.iter().filter_map(|c| c.cost_per_mtok).collect();
            let outputs: Vec<f64> = priced
                .iter()
                .map(|c| c.max_output_tokens.unwrap_or_default() as f64)
                .collect();
            let cost_scores = normalised(&costs, true);
            let intelligence_scores = normalised(&outputs, false);
            let mut best: Option<(f64, &str)> = None;
            let scores = cost_scores.iter().zip(&intelligence_scores);
            for (candidate, (cost_score, intelligence_score)) in priced.iter().zip(scores) {
                let score = cost * cost_score + speed * 0.5 + intelligence * intelligence_score;
                if best.is_none_or(|(top, _)| score > top) {
                    best = Some((score, candidate.name.as_str()));
                }
            }
            if let Some((_, name)) = best {
                return Some(name.to_owned());
            }
        }
    }
    default
        .and_then(|name| candidates.iter().find(|c| c.name == name))
        .map(|c| c.name.clone())
}

fn blocks_of(content: &Value) -> Result<Vec<&Value>, SamplingError> {
    match content {
        Value::Array(blocks) => Ok(blocks.iter().collect()),
        Value::Object(_) => Ok(vec![content]),
        _ => Err(SamplingError::InvalidParams("content")),
    }
}

fn text_of_block(block: &Value) -> Result<&str, SamplingError> {
    match (block.get("type").and_then(Value::as_str), block.get("text")) {
        (Some("text"), Some(Value::String(text))) => Ok(text),
        _ => Err(SamplingError::InvalidParams("tool_result_content")),
    }
}

fn user_messages(content: &Value) -> Result<Vec<Value>, SamplingError> {
    let mut tools = Vec::new();
    let mut parts = Vec::new();
    for block in blocks_of(content)? {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or(SamplingError::InvalidParams("text"))?;
                parts.push(json!({ "type": "text", "text": text }));
            }
            Some("image") => {
                let (data, mime) = (
                    block.get("data").and_then(Value::as_str),
                    block.get("mimeType").and_then(Value::as_str),
                );
                let (Some(data), Some(mime)) = (data, mime) else {
                    return Err(SamplingError::InvalidParams("image"));
                };
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:{mime};base64,{data}") },
                }));
            }
            Some("audio") => {
                let (data, mime) = (
                    block.get("data").and_then(Value::as_str),
                    block.get("mimeType").and_then(Value::as_str),
                );
                let (Some(data), Some(format)) =
                    (data, mime.and_then(|m| m.strip_prefix("audio/")))
                else {
                    return Err(SamplingError::InvalidParams("audio"));
                };
                parts.push(json!({
                    "type": "input_audio",
                    "input_audio": { "data": data, "format": format },
                }));
            }
            Some("tool_result") => {
                let id = block
                    .get("toolUseId")
                    .and_then(Value::as_str)
                    .ok_or(SamplingError::InvalidParams("toolUseId"))?;
                let mut text = String::new();
                for inner in block
                    .get("content")
                    .map(blocks_of)
                    .transpose()?
                    .unwrap_or_default()
                {
                    text.push_str(text_of_block(inner)?);
                }
                if block.get("isError").and_then(Value::as_bool) == Some(true) {
                    text.insert_str(0, "Error: ");
                }
                tools.push(json!({ "role": "tool", "tool_call_id": id, "content": text }));
            }
            _ => return Err(SamplingError::InvalidParams("content_type")),
        }
    }
    if !parts.is_empty() {
        tools.push(json!({ "role": "user", "content": parts }));
    }
    Ok(tools)
}

fn assistant_message(content: &Value) -> Result<Value, SamplingError> {
    let mut text = String::new();
    let mut calls = Vec::new();
    for block in blocks_of(content)? {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(
                block
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or(SamplingError::InvalidParams("text"))?,
            ),
            Some("tool_use") => {
                let (id, name) = (
                    block.get("id").and_then(Value::as_str),
                    block.get("name").and_then(Value::as_str),
                );
                let (Some(id), Some(name)) = (id, name) else {
                    return Err(SamplingError::InvalidParams("tool_use"));
                };
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": input.to_string() },
                }));
            }
            _ => return Err(SamplingError::InvalidParams("content_type")),
        }
    }
    let mut message = Map::new();
    message.insert("role".to_owned(), json!("assistant"));
    message.insert(
        "content".to_owned(),
        if text.is_empty() {
            Value::Null
        } else {
            json!(text)
        },
    );
    if !calls.is_empty() {
        message.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    Ok(Value::Object(message))
}

fn chat_tools(tools: &Value) -> Result<Value, SamplingError> {
    let tools = tools
        .as_array()
        .ok_or(SamplingError::InvalidParams("tools"))?;
    tools
        .iter()
        .map(|tool| -> Result<Value, SamplingError> {
            let name = tool
                .get("name")
                .and_then(Value::as_str)
                .ok_or(SamplingError::InvalidParams("tools"))?;
            Ok(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description"),
                    "parameters": tool.get("inputSchema").cloned().unwrap_or_else(|| json!({"type": "object"})),
                },
            }))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Value::Array)
}

/// The OpenAI chat request a `sampling/createMessage` request stands for (the conversion table of
/// the old gateway, with `tool_use` and `tool_result`). Content this table does not cover is
/// refused, never dropped.
pub fn sampling_to_chat(params: &Value, model: &str) -> Result<Value, SamplingError> {
    let messages = params
        .get("messages")
        .and_then(Value::as_array)
        .filter(|messages| !messages.is_empty())
        .ok_or(SamplingError::InvalidParams("messages"))?;
    let max_tokens = params
        .get("maxTokens")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .ok_or(SamplingError::InvalidParams("maxTokens"))?;
    let mut chat = Vec::new();
    if let Some(system) = params.get("systemPrompt").and_then(Value::as_str)
        && !system.is_empty()
    {
        chat.push(json!({ "role": "system", "content": system }));
    }
    for message in messages {
        let content = message
            .get("content")
            .ok_or(SamplingError::InvalidParams("content"))?;
        match message.get("role").and_then(Value::as_str) {
            Some("user") => chat.extend(user_messages(content)?),
            Some("assistant") => chat.push(assistant_message(content)?),
            _ => return Err(SamplingError::InvalidParams("role")),
        }
    }
    let mut request = Map::new();
    request.insert("model".to_owned(), json!(model));
    request.insert("messages".to_owned(), Value::Array(chat));
    request.insert("max_tokens".to_owned(), json!(max_tokens));
    request.insert("stream".to_owned(), json!(false));
    if let Some(temperature) = params.get("temperature").and_then(Value::as_f64) {
        request.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(stop) = params.get("stopSequences").filter(|s| s.is_array()) {
        request.insert("stop".to_owned(), stop.clone());
    }
    if let Some(tools) = params.get("tools") {
        request.insert("tools".to_owned(), chat_tools(tools)?);
    }
    if let Some(mode) = params
        .pointer("/toolChoice/mode")
        .and_then(Value::as_str)
        .filter(|mode| ["auto", "required", "none"].contains(mode))
    {
        request.insert("tool_choice".to_owned(), json!(mode));
    }
    Ok(Value::Object(request))
}

fn stop_reason(finish: Option<&str>) -> &str {
    match finish {
        None | Some("stop") => "endTurn",
        Some("length") => "maxTokens",
        Some("tool_calls" | "function_call") => "toolUse",
        Some(other) => other,
    }
}

/// The `CreateMessageResult` of a chat completion: text and `tool_use` blocks, the model that
/// answered and the stop reason.
pub fn chat_to_sampling(response: &Value) -> Result<Value, SamplingError> {
    let choice = response
        .pointer("/choices/0")
        .ok_or(SamplingError::UnreadableReply)?;
    let message = choice
        .get("message")
        .ok_or(SamplingError::UnreadableReply)?;
    let mut blocks = Vec::new();
    for text in [message.get("content"), message.get("refusal")]
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|text| !text.is_empty())
    {
        blocks.push(json!({ "type": "text", "text": text }));
    }
    for call in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let (id, name, arguments) = (
            call.get("id").and_then(Value::as_str),
            call.pointer("/function/name").and_then(Value::as_str),
            call.pointer("/function/arguments").and_then(Value::as_str),
        );
        let (Some(id), Some(name), Some(arguments)) = (id, name, arguments) else {
            return Err(SamplingError::UnreadableReply);
        };
        let input: Value = serde_json::from_str(if arguments.is_empty() {
            "{}"
        } else {
            arguments
        })
        .map_err(|_| SamplingError::UnreadableReply)?;
        if !input.is_object() {
            return Err(SamplingError::UnreadableReply);
        }
        blocks.push(json!({ "type": "tool_use", "id": id, "name": name, "input": input }));
    }
    let content = match blocks.len() {
        0 => return Err(SamplingError::UnreadableReply),
        1 => blocks.remove(0),
        _ => Value::Array(blocks),
    };
    Ok(json!({
        "role": "assistant",
        "content": content,
        "model": response.get("model"),
        "stopReason": stop_reason(choice.get("finish_reason").and_then(Value::as_str)),
    }))
}

/// What a sampling request needs of the call it belongs to.
pub struct SamplingCall<'a> {
    /// `None` for work no caller started (a health check): sampling is refused.
    pub principal: Option<&'a McpPrincipal>,
    pub features: &'a ServerFeatures,
    /// The tool call the server is working for; the sampling usage is booked as its child.
    pub parent: RequestId,
    pub peer: Option<&'a dyn DownstreamPeer>,
    pub cancel: CancellationToken,
    pub deadline: std::time::Instant,
}

pub struct SamplingService<M, C> {
    models: Arc<M>,
    chat: Arc<C>,
    timeout: Duration,
}

impl<M: SamplingModels, C: SamplingChat> SamplingService<M, C> {
    pub fn new(models: Arc<M>, chat: Arc<C>, timeout: Duration) -> SamplingService<M, C> {
        SamplingService {
            models,
            chat,
            timeout,
        }
    }

    /// `sampling/createMessage` from an upstream server. A server that may not sample is relayed
    /// to the downstream client when the client declared the capability, and refused with
    /// `-32601` otherwise; the gateway never spends the caller's budget for it.
    pub async fn handle(
        &self,
        call: SamplingCall<'_>,
        params: Value,
    ) -> Result<Value, SamplingError> {
        if !call.features.allow_sampling {
            let peer = call
                .peer
                .filter(|peer| peer.caps().sampling)
                .ok_or(SamplingError::MethodNotFound)?;
            return peer
                .request(SAMPLING_METHOD, params, self.timeout, &call.cancel)
                .await
                .map_err(peer_failure);
        }
        let principal = call.principal.ok_or(SamplingError::NoAuthenticatedCaller)?;
        let candidates = self.models.candidates(principal).await?;
        let default = match call.features.sampling_default_model_group {
            Some(group) => self.models.group_name(principal, group).await,
            None => None,
        };
        let model = resolve_model(
            params.get("modelPreferences"),
            &candidates,
            default.as_deref(),
        )
        .ok_or(SamplingError::NoModel)?;
        let request = sampling_to_chat(&params, &model)?;
        let response = self
            .chat
            .chat(SamplingChatCall {
                principal,
                parent: call.parent,
                request,
                cancel: call.cancel,
                deadline: call.deadline,
                timeout: self.timeout,
            })
            .await?;
        chat_to_sampling(&response)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ElicitationError {
    #[error("elicitation is not available for this server")]
    NotAllowed,
    #[error("the elicitation mode is not supported by the client")]
    UnsupportedMode,
    #[error("the client disconnected")]
    Disconnected,
    #[error("the client did not answer in time")]
    Timeout,
    #[error("the client answered with an error")]
    Client { code: i64, message: String },
}

impl ElicitationError {
    pub fn rpc_code(&self) -> i64 {
        match self {
            ElicitationError::NotAllowed => RPC_METHOD_NOT_FOUND,
            ElicitationError::UnsupportedMode => RPC_INVALID_PARAMS,
            ElicitationError::Disconnected | ElicitationError::Timeout => RPC_REFUSED,
            ElicitationError::Client { code, .. } => *code,
        }
    }
}

/// Relays `elicitation/create` to the downstream client. The user's accept, decline and cancel
/// come back exactly as the client sent them; a mode the client did not declare, a client that is
/// gone and a client that does not answer are errors, never a made-up "decline".
pub struct ElicitationRelay {
    timeout: Duration,
}

impl ElicitationRelay {
    pub fn new(timeout: Duration) -> ElicitationRelay {
        ElicitationRelay { timeout }
    }

    pub async fn handle(
        &self,
        features: &ServerFeatures,
        peer: Option<&dyn DownstreamPeer>,
        params: Value,
        cancel: &CancellationToken,
    ) -> Result<Value, ElicitationError> {
        if !features.allow_elicitation {
            return Err(ElicitationError::NotAllowed);
        }
        let peer = peer.ok_or(ElicitationError::Disconnected)?;
        let caps = peer.caps();
        let supported = match params.get("mode").and_then(Value::as_str).unwrap_or("form") {
            "form" => caps.elicitation_form,
            "url" => caps.elicitation_url,
            _ => false,
        };
        if !supported {
            return Err(ElicitationError::UnsupportedMode);
        }
        peer.request(ELICITATION_METHOD, params, self.timeout, cancel)
            .await
            .map_err(|error| match error {
                PeerError::Unsupported => ElicitationError::UnsupportedMode,
                PeerError::Disconnected => ElicitationError::Disconnected,
                PeerError::Timeout => ElicitationError::Timeout,
                PeerError::Rpc { code, message, .. } => ElicitationError::Client { code, message },
            })
    }
}

/// Relays `roots/list` to a client that declared roots.
pub struct RootsRelay {
    timeout: Duration,
}

impl RootsRelay {
    pub fn new(timeout: Duration) -> RootsRelay {
        RootsRelay { timeout }
    }

    pub async fn list(
        &self,
        peer: Option<&dyn DownstreamPeer>,
        cancel: &CancellationToken,
    ) -> Result<Value, PeerError> {
        let peer = peer.ok_or(PeerError::Disconnected)?;
        if !peer.caps().roots {
            return Err(PeerError::Unsupported);
        }
        peer.request(ROOTS_METHOD, json!({}), self.timeout, cancel)
            .await
    }
}

/// The progress tokens of one downstream call. The upstream request carries a token the gateway
/// chose; its progress notifications are rewritten to the token the downstream client sent. A
/// token the map did not issue is dropped, so one call never receives another's progress.
#[derive(Default)]
pub struct ProgressMap {
    issued: std::sync::Mutex<std::collections::HashMap<String, Value>>,
    next: std::sync::atomic::AtomicU64,
}

impl ProgressMap {
    /// The token to send upstream for a request that carried `downstream`.
    pub fn issue(&self, downstream: Value) -> Value {
        let upstream = format!(
            "gw-{}",
            self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        self.issued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(upstream.clone(), downstream);
        Value::String(upstream)
    }

    /// The params of a `notifications/progress` for the downstream client, `None` when the token
    /// is not one this map issued.
    pub fn remap(&self, params: &Value) -> Option<Value> {
        let token = params.get("progressToken")?.as_str()?;
        let downstream = self
            .issued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(token)
            .cloned()?;
        let mut remapped = params.clone();
        remapped
            .as_object_mut()?
            .insert("progressToken".to_owned(), downstream);
        Some(remapped)
    }

    pub fn release(&self, upstream: &Value) {
        if let Some(token) = upstream.as_str() {
            self.issued
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(token);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Subscriptions, `list_changed` and logging (design §8.10.10). One downstream session is a
// `SessionSubscriber`; what it may see is always asked again (`current`) before anything is sent,
// so a client never learns of a server it can no longer reach.
// ---------------------------------------------------------------------------------------------

/// The longest resource uri and the most subscriptions one session may hold.
pub const MAX_SUBSCRIPTION_URI: usize = 2048;
pub const MAX_SUBSCRIPTIONS: usize = 100;
pub const PROGRESS_NOTIFICATION: &str = "notifications/progress";
pub const RESOURCE_UPDATED: &str = "notifications/resources/updated";
pub const MESSAGE_NOTIFICATION: &str = "notifications/message";
pub const LOG_LEVELS: [&str; 8] = [
    "debug",
    "info",
    "notice",
    "warning",
    "error",
    "critical",
    "alert",
    "emergency",
];

/// One downstream session as the subscription manager sees it.
pub trait SessionSubscriber: Send + Sync {
    /// The caller of the session as authorization resolves it now, `None` when the session or its
    /// authorization is gone.
    fn current<'a>(&'a self) -> BoxFuture<'a, Option<McpPrincipal>>;

    fn notify<'a>(&'a self, method: &'a str, params: Value)
    -> BoxFuture<'a, Result<(), PeerError>>;
}

/// The subscription set, kept on the session record so that it outlives the instance that holds
/// the stream.
pub trait SubscriptionStore: Send + Sync {
    fn add<'a>(
        &'a self,
        sid: &'a SessionId,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>>;

    fn remove<'a>(
        &'a self,
        sid: &'a SessionId,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>>;

    fn list<'a>(
        &'a self,
        sid: &'a SessionId,
    ) -> BoxFuture<'a, Result<Vec<(McpServerId, String)>, FeatureError>>;
}

/// What a held upstream listen occupies on the server: one concurrency permit, released when the
/// value is dropped.
pub type ListenPermit = Box<dyn std::any::Any + Send + Sync>;

/// Admission of an upstream listen: one request against the server's `rpm` and one of its
/// concurrency permits.
pub trait ListenAdmission: Send + Sync {
    fn admit<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        server: McpServerId,
    ) -> BoxFuture<'a, Result<ListenPermit, AdmissionFailure>>;
}

/// The upstream side of a listen.
pub trait UpstreamListen: Send + Sync {
    fn listen<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubscribeError {
    /// The caller cannot reach the server, or the session is gone. Both read the same.
    #[error("the server is not available to the caller")]
    NotVisible,
    #[error("the listen was refused")]
    Refused(AdmissionFailure),
    #[error("the subscription could not be set up")]
    Unavailable,
    #[error("the resource uri is too long")]
    InvalidUri,
    #[error("the session holds as many subscriptions as it may")]
    TooMany,
}

struct Listener {
    session: Arc<dyn SessionSubscriber>,
    _permit: ListenPermit,
}

type ListenerKey = (SessionId, McpServerId);

/// The subscriptions this instance holds the streams of. A session holds one permit per server
/// however many resources it subscribed to; the set of resources lives in the store.
pub struct SubscriptionManager<S, A, U> {
    store: Arc<S>,
    admission: Arc<A>,
    upstream: Arc<U>,
    listeners: std::sync::Mutex<std::collections::HashMap<ListenerKey, Listener>>,
}

fn locked<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn closed_notice() -> Value {
    json!({ "level": "warning", "logger": "litellm", "data": "a subscription was closed because access changed" })
}

impl<S: SubscriptionStore, A: ListenAdmission, U: UpstreamListen> SubscriptionManager<S, A, U> {
    pub fn new(store: Arc<S>, admission: Arc<A>, upstream: Arc<U>) -> SubscriptionManager<S, A, U> {
        SubscriptionManager {
            store,
            admission,
            upstream,
            listeners: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn holds(&self, key: &ListenerKey) -> bool {
        locked(&self.listeners).contains_key(key)
    }

    /// Takes the permit of a first subscription of `sid` to `server`. A session that already
    /// holds one takes none.
    async fn hold(
        &self,
        sid: &SessionId,
        session: &Arc<dyn SessionSubscriber>,
        principal: &McpPrincipal,
        server: McpServerId,
    ) -> Result<(), SubscribeError> {
        let key = (sid.clone(), server);
        if self.holds(&key) {
            return Ok(());
        }
        let permit = self
            .admission
            .admit(principal, server)
            .await
            .map_err(SubscribeError::Refused)?;
        locked(&self.listeners).insert(
            key,
            Listener {
                session: Arc::clone(session),
                _permit: permit,
            },
        );
        Ok(())
    }

    /// `resources/subscribe`.
    pub async fn subscribe(
        &self,
        sid: &SessionId,
        session: Arc<dyn SessionSubscriber>,
        server: McpServerId,
        uri: &str,
    ) -> Result<(), SubscribeError> {
        if uri.len() > MAX_SUBSCRIPTION_URI {
            return Err(SubscribeError::InvalidUri);
        }
        let principal = session
            .current()
            .await
            .filter(|p| p.access.servers.contains(&server))
            .ok_or(SubscribeError::NotVisible)?;
        let held = self
            .store
            .list(sid)
            .await
            .map_err(|_| SubscribeError::Unavailable)?;
        if held.len() >= MAX_SUBSCRIPTIONS && !held.iter().any(|(s, u)| *s == server && u == uri) {
            return Err(SubscribeError::TooMany);
        }
        self.hold(sid, &session, &principal, server).await?;
        let listened = self.upstream.listen(&principal, server, uri).await;
        let stored = match listened {
            Ok(()) => self.store.add(sid, server, uri).await,
            Err(error) => Err(error),
        };
        if stored.is_err() {
            self.release_if_empty(sid, server).await;
            return Err(SubscribeError::Unavailable);
        }
        Ok(())
    }

    /// `resources/unsubscribe`; the permit goes back with the last resource of the server.
    pub async fn unsubscribe(
        &self,
        sid: &SessionId,
        server: McpServerId,
        uri: &str,
    ) -> Result<(), FeatureError> {
        self.store.remove(sid, server, uri).await?;
        self.release_if_empty(sid, server).await;
        Ok(())
    }

    async fn release_if_empty(&self, sid: &SessionId, server: McpServerId) {
        let remaining = self.store.list(sid).await.unwrap_or_default();
        if !remaining.iter().any(|(held, _)| *held == server) {
            locked(&self.listeners).remove(&(sid.clone(), server));
        }
    }

    /// The upstream announced that `uri` changed. Every session on this instance that subscribed
    /// is asked who it is now: a caller that lost the server gets its subscription closed and a
    /// `notifications/message`, never the update.
    pub async fn resource_updated(&self, server: McpServerId, uri: &str) {
        let targets: Vec<(SessionId, Arc<dyn SessionSubscriber>)> = locked(&self.listeners)
            .iter()
            .filter(|((_, held), _)| *held == server)
            .map(|((sid, _), listener)| (sid.clone(), Arc::clone(&listener.session)))
            .collect();
        for (sid, session) in targets {
            let subscribed = self
                .store
                .list(&sid)
                .await
                .is_ok_and(|set| set.iter().any(|(s, u)| *s == server && u == uri));
            if !subscribed {
                continue;
            }
            let visible = session
                .current()
                .await
                .is_some_and(|p| p.access.servers.contains(&server));
            if visible {
                if session
                    .notify(RESOURCE_UPDATED, json!({ "uri": uri }))
                    .await
                    .is_err()
                {
                    tracing::debug!(%server, "mcp_subscription_push_failed");
                }
            } else {
                self.close(&sid, server, &session).await;
            }
        }
    }

    async fn close(
        &self,
        sid: &SessionId,
        server: McpServerId,
        session: &Arc<dyn SessionSubscriber>,
    ) {
        for (held, uri) in self.store.list(sid).await.unwrap_or_default() {
            if held == server && self.store.remove(sid, held, &uri).await.is_err() {
                tracing::warn!(%server, "mcp_subscription_not_removed");
            }
        }
        locked(&self.listeners).remove(&(sid.clone(), server));
        if session
            .notify(MESSAGE_NOTIFICATION, closed_notice())
            .await
            .is_err()
        {
            tracing::debug!(%server, "mcp_subscription_close_notice_failed");
        }
    }

    /// Access was revoked for the session: every subscription of it closes.
    pub async fn revoke(&self, sid: &SessionId) {
        let held: Vec<(McpServerId, Arc<dyn SessionSubscriber>)> = locked(&self.listeners)
            .iter()
            .filter(|((held_sid, _), _)| held_sid == sid)
            .map(|((_, server), listener)| (*server, Arc::clone(&listener.session)))
            .collect();
        for (server, session) in held {
            self.close(sid, server, &session).await;
        }
    }

    /// The stream of `sid` moved to another instance: this one gives up its permits and listens.
    /// The subscription set stays in the store for the new holder.
    pub fn stream_moved(&self, sid: &SessionId) {
        self.release(sid);
    }

    /// Gives the permits of `sid` back at once and tells nobody; the stored set stays.
    pub fn release(&self, sid: &SessionId) {
        locked(&self.listeners).retain(|(held, _), _| held != sid);
    }

    /// Removes the stored subscriptions of `sid`, for a session that will not come back.
    pub async fn forget(&self, sid: &SessionId) {
        for (server, uri) in self.store.list(sid).await.unwrap_or_default() {
            if self.store.remove(sid, server, &uri).await.is_err() {
                tracing::warn!(%server, "mcp_subscription_not_removed");
            }
        }
    }

    /// This instance now holds the stream of `sid`: it listens upstream again for every stored
    /// subscription the caller can still reach and takes one permit per server.
    pub async fn adopt(&self, sid: &SessionId, session: Arc<dyn SessionSubscriber>) {
        let stored = self.store.list(sid).await.unwrap_or_default();
        let Some(principal) = session.current().await else {
            return;
        };
        let mut closed = BTreeSet::new();
        for (server, uri) in stored {
            if closed.contains(&server) {
                continue;
            }
            if !principal.access.servers.contains(&server) {
                self.close(sid, server, &session).await;
                closed.insert(server);
                continue;
            }
            if self.hold(sid, &session, &principal, server).await.is_err() {
                tracing::warn!(%server, "mcp_subscription_not_readmitted");
                continue;
            }
            if self
                .upstream
                .listen(&principal, server, &uri)
                .await
                .is_err()
            {
                tracing::warn!(%server, "mcp_subscription_not_relistened");
            }
        }
    }

    /// The server a subscription of `sid` to `uri` is held at, when it is exactly one.
    pub async fn held_server(&self, sid: &SessionId, uri: &str) -> Option<McpServerId> {
        let held = self.store.list(sid).await.ok()?;
        let mut servers = held
            .iter()
            .filter(|(_, held)| held == uri)
            .map(|(server, _)| *server);
        match (servers.next(), servers.next()) {
            (Some(server), None) => Some(server),
            _ => None,
        }
    }

    /// Permits this instance holds, for diagnostics and tests.
    pub fn held_permits(&self) -> usize {
        locked(&self.listeners).len()
    }
}

/// What a catalog does when an upstream announces `list_changed`.
pub trait ListChangedSink: Send + Sync {
    fn list_changed(&self, server: McpServerId);
}

impl<K, C, H, R> ListChangedSink for super::catalog::CatalogService<K, C, H, R>
where
    K: SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
{
    fn list_changed(&self, server: McpServerId) {
        super::catalog::CatalogService::list_changed(self, server);
    }
}

/// Forwards `list_changed` of an upstream to the sessions of this instance that may still see the
/// server, after the catalog dropped what it cached of it.
pub struct ListChangedRouter<K> {
    catalog: Arc<K>,
    sessions: std::sync::Mutex<std::collections::HashMap<SessionId, Arc<dyn SessionSubscriber>>>,
}

impl<K: ListChangedSink> ListChangedRouter<K> {
    pub fn new(catalog: Arc<K>) -> ListChangedRouter<K> {
        ListChangedRouter {
            catalog,
            sessions: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    pub fn register(&self, sid: SessionId, session: Arc<dyn SessionSubscriber>) {
        locked(&self.sessions).insert(sid, session);
    }

    /// Registers `session` under a key nobody holds; `false` when the key is taken.
    pub fn try_register(&self, sid: SessionId, session: Arc<dyn SessionSubscriber>) -> bool {
        match locked(&self.sessions).entry(sid) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(session);
                true
            }
            std::collections::hash_map::Entry::Occupied(_) => false,
        }
    }

    pub fn unregister(&self, sid: &SessionId) {
        locked(&self.sessions).remove(sid);
    }

    /// `method` is `notifications/tools/list_changed` (or its prompts and resources peers). A
    /// session whose caller can no longer reach `server` is told nothing, so the notice cannot
    /// reveal that a server it may not see exists.
    pub async fn list_changed(&self, server: McpServerId, method: &str) {
        self.catalog.list_changed(server);
        let sessions: Vec<(SessionId, Arc<dyn SessionSubscriber>)> = locked(&self.sessions)
            .iter()
            .map(|(sid, session)| (sid.clone(), Arc::clone(session)))
            .collect();
        for (sid, session) in sessions {
            let visible = session
                .current()
                .await
                .is_some_and(|p| p.access.servers.contains(&server));
            if !visible {
                continue;
            }
            match session.notify(method, json!({})).await {
                Ok(()) => {}
                Err(PeerError::Disconnected) => {
                    locked(&self.sessions).remove(&sid);
                }
                Err(_) => tracing::debug!(%server, "mcp_list_changed_not_delivered"),
            }
        }
    }

    /// The sessions this router knows, for fan-out of what an upstream logs.
    pub fn sessions(&self) -> Vec<Arc<dyn SessionSubscriber>> {
        locked(&self.sessions).values().cloned().collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LoggingError {
    #[error("the log level is not one of the RFC 5424 levels")]
    InvalidLevel,
}

/// The upstream side of `logging/setLevel`.
pub trait UpstreamLogging: Send + Sync {
    fn set_level<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        server: McpServerId,
        level: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>>;
}

/// `logging/setLevel` of an aggregate session goes to every upstream the caller can reach, and
/// log notifications of an upstream go to the sessions that may see it. What an upstream logged
/// is data for the client: the gateway's own log carries the server and the level, never the text.
pub struct LoggingRelay<L> {
    upstream: Arc<L>,
}

impl<L: UpstreamLogging> LoggingRelay<L> {
    pub fn new(upstream: Arc<L>) -> LoggingRelay<L> {
        LoggingRelay { upstream }
    }

    /// Sets `level` at each of `servers` the caller can reach, and returns the servers that took
    /// it. A server that fails does not stop the others.
    pub async fn set_level(
        &self,
        principal: &McpPrincipal,
        servers: &[McpServerId],
        level: &str,
    ) -> Result<Vec<McpServerId>, LoggingError> {
        if !LOG_LEVELS.contains(&level) {
            return Err(LoggingError::InvalidLevel);
        }
        let mut set = Vec::new();
        for server in servers
            .iter()
            .filter(|server| principal.access.servers.contains(server))
        {
            match self.upstream.set_level(principal, *server, level).await {
                Ok(()) => set.push(*server),
                Err(_) => tracing::warn!(%server, level, "mcp_upstream_log_level_not_set"),
            }
        }
        Ok(set)
    }

    /// A `notifications/message` of an upstream, for the sessions that may see `server`.
    pub async fn forward(
        &self,
        server: McpServerId,
        params: &Value,
        sessions: &[Arc<dyn SessionSubscriber>],
    ) {
        let level = params
            .get("level")
            .and_then(Value::as_str)
            .unwrap_or("info");
        tracing::debug!(%server, level, "mcp_upstream_log_forwarded");
        for session in sessions {
            let visible = session
                .current()
                .await
                .is_some_and(|p| p.access.servers.contains(&server));
            if visible
                && session
                    .notify(MESSAGE_NOTIFICATION, params.clone())
                    .await
                    .is_err()
            {
                tracing::debug!(%server, "mcp_upstream_log_not_delivered");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The production seam of the requests an upstream makes during one call: the pipeline gives a
// server that may sample or elicit its own connection and a `ServerRequestHandler` bound to the
// call (caller, ledger request id, downstream session), so a request can only ever be answered
// for the call it belongs to.
// ---------------------------------------------------------------------------------------------

/// The peer of a session and the number of requests in flight that registered it.
type SessionPeers = std::collections::HashMap<String, (Arc<dyn DownstreamPeer>, usize)>;

/// The downstream clients of the sessions with a request in flight on this instance. A peer is
/// registered for the duration of a request and found by the session id the ownership layer has
/// already proved belongs to the caller.
#[derive(Default)]
pub struct PeerRegistry {
    peers: std::sync::Mutex<SessionPeers>,
}

/// Keeps a peer registered until the request that registered it ends.
pub struct PeerLease {
    registry: Arc<PeerRegistry>,
    session: String,
}

impl Drop for PeerLease {
    fn drop(&mut self) {
        let mut peers = locked(&self.registry.peers);
        if let Some((_, count)) = peers.get_mut(&self.session) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                peers.remove(&self.session);
            }
        }
    }
}

impl PeerRegistry {
    pub fn register(
        self: &Arc<PeerRegistry>,
        session: &str,
        peer: Arc<dyn DownstreamPeer>,
    ) -> PeerLease {
        let mut peers = locked(&self.peers);
        let entry = peers
            .entry(session.to_owned())
            .or_insert_with(|| (Arc::clone(&peer), 0));
        entry.0 = peer;
        entry.1 += 1;
        PeerLease {
            registry: Arc::clone(self),
            session: session.to_owned(),
        }
    }

    pub fn peer(&self, session: &str) -> Option<Arc<dyn DownstreamPeer>> {
        locked(&self.peers)
            .get(session)
            .map(|(peer, _)| Arc::clone(peer))
    }
}

/// What the handler of one call is built from.
pub struct UpstreamCall {
    pub principal: McpPrincipal,
    pub features: ServerFeatures,
    /// The ledger request id of the tool call.
    pub parent: RequestId,
    pub cancel: CancellationToken,
    pub deadline: std::time::Instant,
    /// The progress tokens of the call, when the downstream client sent one.
    pub progress: Option<Arc<ProgressMap>>,
}

/// Builds the handler of one call of a server that may ask the gateway for something.
pub trait ServerRequestHosts: Send + Sync {
    fn handler(&self, call: UpstreamCall) -> Arc<dyn ServerRequestHandler>;
}

fn refusal(code: i64, message: String) -> ServerRequestError {
    ServerRequestError { code, message }
}

fn peer_refusal(error: PeerError) -> ServerRequestError {
    match error {
        PeerError::Unsupported => refusal(
            RPC_METHOD_NOT_FOUND,
            "not supported by the client".to_owned(),
        ),
        PeerError::Disconnected => refusal(RPC_REFUSED, "the client disconnected".to_owned()),
        PeerError::Timeout => refusal(RPC_REFUSED, "the client did not answer in time".to_owned()),
        PeerError::Rpc { code, message, .. } => refusal(code, message),
    }
}

/// The sampling, elicitation and roots services of the gateway as the hosts of every call.
pub struct CallServices<M, C> {
    sampling: Arc<SamplingService<M, C>>,
    elicitation: Arc<ElicitationRelay>,
    roots: Arc<RootsRelay>,
    peers: Arc<PeerRegistry>,
}

impl<M, C> CallServices<M, C> {
    pub fn new(
        sampling: Arc<SamplingService<M, C>>,
        elicitation: Arc<ElicitationRelay>,
        roots: Arc<RootsRelay>,
        peers: Arc<PeerRegistry>,
    ) -> CallServices<M, C> {
        CallServices {
            sampling,
            elicitation,
            roots,
            peers,
        }
    }
}

impl<M, C> ServerRequestHosts for CallServices<M, C>
where
    M: SamplingModels + 'static,
    C: SamplingChat + 'static,
{
    fn handler(&self, call: UpstreamCall) -> Arc<dyn ServerRequestHandler> {
        Arc::new(CallBridge {
            sampling: Arc::clone(&self.sampling),
            elicitation: Arc::clone(&self.elicitation),
            roots: Arc::clone(&self.roots),
            peers: Arc::clone(&self.peers),
            call,
        })
    }
}

struct CallBridge<M, C> {
    sampling: Arc<SamplingService<M, C>>,
    elicitation: Arc<ElicitationRelay>,
    roots: Arc<RootsRelay>,
    peers: Arc<PeerRegistry>,
    call: UpstreamCall,
}

impl<M, C> std::fmt::Debug for CallBridge<M, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CallBridge(..)")
    }
}

impl<M, C> CallBridge<M, C> {
    fn peer(&self) -> Option<Arc<dyn DownstreamPeer>> {
        self.call
            .principal
            .caller_scope()
            .session
            .and_then(|session| self.peers.peer(&session))
    }
}

impl<M, C> ServerRequestHandler for CallBridge<M, C>
where
    M: SamplingModels + 'static,
    C: SamplingChat + 'static,
{
    fn create_message<'a>(
        &'a self,
        params: Value,
    ) -> BoxFuture<'a, Result<Value, ServerRequestError>> {
        Box::pin(async move {
            let peer = self.peer();
            let call = SamplingCall {
                principal: Some(&self.call.principal),
                features: &self.call.features,
                parent: self.call.parent,
                peer: peer.as_deref(),
                cancel: self.call.cancel.clone(),
                deadline: self.call.deadline,
            };
            self.sampling
                .handle(call, params)
                .await
                .map_err(|error| refusal(error.rpc_code(), error.to_string()))
        })
    }

    fn elicit<'a>(&'a self, params: Value) -> BoxFuture<'a, Result<Value, ServerRequestError>> {
        Box::pin(async move {
            let peer = self.peer();
            self.elicitation
                .handle(
                    &self.call.features,
                    peer.as_deref(),
                    params,
                    &self.call.cancel,
                )
                .await
                .map_err(|error| refusal(error.rpc_code(), error.to_string()))
        })
    }

    fn list_roots<'a>(&'a self) -> BoxFuture<'a, Result<Value, ServerRequestError>> {
        Box::pin(async move {
            let peer = self.peer();
            self.roots
                .list(peer.as_deref(), &self.call.cancel)
                .await
                .map_err(peer_refusal)
        })
    }

    fn notice<'a>(&'a self, kind: UpstreamNotice, params: Value) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            // Only what is meant for the caller of this call goes to its session: the upstream's
            // log lines, and its progress under the token the caller sent. A progress token this call
            // did not issue is dropped. The rest is a pooled connection's business.
            let (method, params) = match kind {
                UpstreamNotice::Message => (MESSAGE_NOTIFICATION, params),
                UpstreamNotice::Progress => {
                    match self
                        .call
                        .progress
                        .as_ref()
                        .and_then(|map| map.remap(&params))
                    {
                        Some(remapped) => (PROGRESS_NOTIFICATION, remapped),
                        None => return,
                    }
                }
                _ => return,
            };
            if let Some(peer) = self.peer()
                && peer.notify(method, params).await.is_err()
            {
                tracing::debug!("mcp_upstream_notice_not_delivered");
            }
        })
    }
}

impl SamplingChat for Arc<dyn SamplingChat> {
    fn chat<'a>(
        &'a self,
        call: SamplingChatCall<'a>,
    ) -> BoxFuture<'a, Result<Value, SamplingError>> {
        (**self).chat(call)
    }
}

impl std::fmt::Debug for PeerRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PeerRegistry(..)")
    }
}

// ---------------------------------------------------------------------------------------------
// The production side of the subscription ports: the Redis session record as the store, the
// admission service as the listen admission, a catalog connection as the upstream, and a session
// whose caller is authorized again from the current configuration before anything is pushed.
// ---------------------------------------------------------------------------------------------

/// The subscription set of `litellm_ports::mcp::McpSubscriptions` as a `SubscriptionStore`.
pub struct PortSubscriptions<T>(pub Arc<T>);

impl<T: litellm_ports::mcp::McpSubscriptions + 'static> SubscriptionStore for PortSubscriptions<T> {
    fn add<'a>(
        &'a self,
        sid: &'a SessionId,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>> {
        Box::pin(async move {
            self.0
                .add(sid, server, uri)
                .await
                .map_err(|_| FeatureError::Store)
        })
    }

    fn remove<'a>(
        &'a self,
        sid: &'a SessionId,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>> {
        Box::pin(async move {
            self.0
                .remove(sid, server, uri)
                .await
                .map_err(|_| FeatureError::Store)
        })
    }

    fn list<'a>(
        &'a self,
        sid: &'a SessionId,
    ) -> BoxFuture<'a, Result<Vec<(McpServerId, String)>, FeatureError>> {
        Box::pin(async move { self.0.list(sid).await.map_err(|_| FeatureError::Store) })
    }
}

/// A permit of the admission service held for a listen; it goes back, with its rate window left
/// counted, when the value is dropped.
struct HeldListen<B, L, E, Ck, G>
where
    B: litellm_ports::billing::BillingRepo + Clone + 'static,
    L: litellm_ports::limits::RateLimiter + litellm_ports::limits::ConcurrencyLimiter + 'static,
    E: litellm_ports::end_users::EndUserRepo + 'static,
    Ck: litellm_ports::clock::Clock + 'static,
    G: litellm_ports::clock::IdGen + 'static,
{
    service: Arc<crate::admission::AdmissionService<B, L, E, Ck, G>>,
    ticket: std::sync::Mutex<Option<crate::admission::Ticket>>,
}

impl<B, L, E, Ck, G> Drop for HeldListen<B, L, E, Ck, G>
where
    B: litellm_ports::billing::BillingRepo + Clone + 'static,
    L: litellm_ports::limits::RateLimiter + litellm_ports::limits::ConcurrencyLimiter + 'static,
    E: litellm_ports::end_users::EndUserRepo + 'static,
    Ck: litellm_ports::clock::Clock + 'static,
    G: litellm_ports::clock::IdGen + 'static,
{
    fn drop(&mut self) {
        let Some(ticket) = locked(&self.ticket).take() else {
            return;
        };
        let service = Arc::clone(&self.service);
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                runtime.spawn(async move { service.abandon(ticket).await });
            }
            // Without a runtime the ticket's own drop gives the permit back.
            Err(_) => drop(ticket),
        }
    }
}

/// `ListenAdmission` over the admission service every call shares.
pub struct GatewayListenAdmission<B, L, E, Ck, G>
where
    B: litellm_ports::billing::BillingRepo + Clone + 'static,
    L: litellm_ports::limits::RateLimiter + litellm_ports::limits::ConcurrencyLimiter + 'static,
    E: litellm_ports::end_users::EndUserRepo,
    Ck: litellm_ports::clock::Clock,
    G: litellm_ports::clock::IdGen,
{
    service: Arc<crate::admission::AdmissionService<B, L, E, Ck, G>>,
}

impl<B, L, E, Ck, G> GatewayListenAdmission<B, L, E, Ck, G>
where
    B: litellm_ports::billing::BillingRepo + Clone + 'static,
    L: litellm_ports::limits::RateLimiter + litellm_ports::limits::ConcurrencyLimiter + 'static,
    E: litellm_ports::end_users::EndUserRepo,
    Ck: litellm_ports::clock::Clock,
    G: litellm_ports::clock::IdGen,
{
    pub fn new(
        service: Arc<crate::admission::AdmissionService<B, L, E, Ck, G>>,
    ) -> GatewayListenAdmission<B, L, E, Ck, G> {
        GatewayListenAdmission { service }
    }
}

impl<B, L, E, Ck, G> ListenAdmission for GatewayListenAdmission<B, L, E, Ck, G>
where
    B: litellm_ports::billing::BillingRepo + Clone + 'static,
    L: litellm_ports::limits::RateLimiter + litellm_ports::limits::ConcurrencyLimiter + 'static,
    E: litellm_ports::end_users::EndUserRepo + 'static,
    Ck: litellm_ports::clock::Clock + 'static,
    G: litellm_ports::clock::IdGen + 'static,
{
    fn admit<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        server: McpServerId,
    ) -> BoxFuture<'a, Result<ListenPermit, AdmissionFailure>> {
        Box::pin(async move {
            let ticket = self
                .service
                .admit_listen(&principal.principal, server)
                .await?;
            Ok(Box::new(HeldListen {
                service: Arc::clone(&self.service),
                ticket: std::sync::Mutex::new(Some(ticket)),
            }) as ListenPermit)
        })
    }
}

/// Listens and sets log levels at an upstream through a connection of the catalog, for a caller
/// that reaches the server.
pub struct UpstreamOps<K, C, H, R> {
    catalog: Arc<super::catalog::CatalogService<K, C, H, R>>,
}

impl<K, C, H, R> UpstreamOps<K, C, H, R> {
    pub fn new(
        catalog: Arc<super::catalog::CatalogService<K, C, H, R>>,
    ) -> UpstreamOps<K, C, H, R> {
        UpstreamOps { catalog }
    }
}

impl<K, C, H, R> UpstreamListen for UpstreamOps<K, C, H, R>
where
    K: SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
{
    fn listen<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>> {
        Box::pin(async move {
            let client = self
                .catalog
                .upstream_client(principal, server)
                .await
                .ok_or(FeatureError::Store)?;
            client
                .subscribe(uri, &CancellationToken::new())
                .await
                .map_err(|_| FeatureError::Store)
        })
    }
}

impl<K, C, H, R> UpstreamLogging for UpstreamOps<K, C, H, R>
where
    K: SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
{
    fn set_level<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        server: McpServerId,
        level: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>> {
        Box::pin(async move {
            let client = self
                .catalog
                .upstream_client(principal, server)
                .await
                .ok_or(FeatureError::Store)?;
            client
                .set_level(level, &CancellationToken::new())
                .await
                .map_err(|_| FeatureError::Store)
        })
    }
}

/// The session of a subscriber as the manager asks about it: the caller authorized once, asked
/// again from the current configuration and the address the session was opened from. A caller
/// whose access has gone is `None`.
pub struct CapturedSession<R> {
    authorizer: Arc<super::authz::McpAuthorizer<R>>,
    captured: McpPrincipal,
    scope: RouteScope,
    client_ip: std::net::IpAddr,
    peer: Arc<dyn DownstreamPeer>,
}

impl<R: litellm_ports::mcp::McpPermissionRepo + 'static> SessionSubscriber for CapturedSession<R> {
    fn current<'a>(&'a self) -> BoxFuture<'a, Option<McpPrincipal>> {
        Box::pin(async move {
            let ctx = crate::auth::RequestContext {
                peer: self.client_ip,
                client_ip: self.client_ip,
                method: "POST".to_owned(),
                route: "/mcp".to_owned(),
                trusted_peer: false,
                identity_headers: std::collections::BTreeMap::new(),
                webhook_headers: std::collections::BTreeMap::new(),
            };
            let request = super::authz::McpRequest {
                ctx: &ctx,
                scope: &self.scope,
                headers: &self.captured.headers,
                agent: self.captured.agent,
                end_user: None,
                jwt_client_id: None,
            };
            let access = self
                .authorizer
                .effective(&self.captured.principal, &request)
                .await
                .ok()?;
            Some(McpPrincipal {
                access,
                ..self.captured.clone()
            })
        })
    }

    fn notify<'a>(
        &'a self,
        method: &'a str,
        params: Value,
    ) -> BoxFuture<'a, Result<(), PeerError>> {
        self.peer.notify(method, params)
    }
}

/// What a downstream session says when it subscribes or sets a log level.
pub struct SessionCtx {
    pub sid: SessionId,
    pub principal: McpPrincipal,
    pub scope: RouteScope,
    pub client_ip: std::net::IpAddr,
    pub peer: Arc<dyn DownstreamPeer>,
}

/// What a `subscriptions/listen` says of its request: it has no session, and the key of the listen
/// is made by the server.
pub struct ListenCtx {
    pub principal: McpPrincipal,
    pub scope: RouteScope,
    pub client_ip: std::net::IpAddr,
    pub peer: Arc<dyn DownstreamPeer>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionFeatureError {
    #[error(transparent)]
    Subscribe(#[from] SubscribeError),
    #[error(transparent)]
    Store(#[from] FeatureError),
    #[error(transparent)]
    Logging(#[from] LoggingError),
    /// The uri is no resource of a server the caller reaches, or more than one server shows it.
    /// Both read the same, so the answer never tells a server the caller cannot reach exists.
    #[error("the resource is unknown")]
    UnknownResource,
}

/// `resources/subscribe`, `resources/unsubscribe` and `logging/setLevel` of a downstream session.
pub trait SessionFlows: Send + Sync + std::fmt::Debug + 'static {
    fn subscribe<'a>(
        &'a self,
        session: SessionCtx,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>>;

    fn unsubscribe<'a>(
        &'a self,
        session: SessionCtx,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>>;

    fn set_level<'a>(
        &'a self,
        session: SessionCtx,
        level: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>>;

    /// One `subscriptions/listen` of the 2026-07-28 protocol: the resources are subscribed to for as
    /// long as the stream lives, which ends when `cancel` does. A uri that maps to no server the
    /// caller reaches refuses the whole listen.
    fn listen<'a>(
        &'a self,
        session: ListenCtx,
        uris: Vec<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>>;
}

pub struct SessionServices<R, S, A, U, L, K, X> {
    authorizer: Arc<super::authz::McpAuthorizer<R>>,
    subscriptions: Arc<SubscriptionManager<S, A, U>>,
    logging: Arc<LoggingRelay<L>>,
    changes: Arc<ListChangedRouter<K>>,
    resources: Arc<X>,
    listens: Arc<SubscriptionManager<MemorySubscriptions, A, U>>,
}

impl<R, S, A, U, L, K, X> SessionServices<R, S, A, U, L, K, X> {
    pub fn new(
        authorizer: Arc<super::authz::McpAuthorizer<R>>,
        subscriptions: Arc<SubscriptionManager<S, A, U>>,
        logging: Arc<LoggingRelay<L>>,
        changes: Arc<ListChangedRouter<K>>,
        resources: Arc<X>,
        listens: Arc<SubscriptionManager<MemorySubscriptions, A, U>>,
    ) -> SessionServices<R, S, A, U, L, K, X> {
        SessionServices {
            authorizer,
            subscriptions,
            logging,
            changes,
            resources,
            listens,
        }
    }
}

impl<R, S, A, U, L, K, X> SessionServices<R, S, A, U, L, K, X>
where
    R: litellm_ports::mcp::McpPermissionRepo + 'static,
    X: ResourceServers + 'static,
{
    fn captured(&self, ctx: SessionCtx) -> (SessionId, Arc<CapturedSession<R>>) {
        let session = Arc::new(CapturedSession {
            authorizer: Arc::clone(&self.authorizer),
            captured: ctx.principal,
            scope: ctx.scope,
            client_ip: ctx.client_ip,
            peer: ctx.peer,
        });
        (ctx.sid, session)
    }

    /// The server a subscription to `uri` is for. A server route names it; on an aggregate or toolset
    /// route it is the one server of those the caller reaches whose listing shows the uri.
    async fn server_of(&self, session: &CapturedSession<R>, uri: &str) -> Option<McpServerId> {
        if let Some(server) = self.route_server(session) {
            return Some(server);
        }
        match session.scope {
            RouteScope::Aggregate | RouteScope::Toolset(_) => {
                self.resources
                    .server_of(&session.captured, &session.scope, uri)
                    .await
            }
            RouteScope::Server(_) | RouteScope::Proxy => None,
        }
    }

    /// The server a server route names among those the caller reaches.
    fn route_server(&self, session: &CapturedSession<R>) -> Option<McpServerId> {
        let ctx = crate::auth::RequestContext {
            peer: session.client_ip,
            client_ip: session.client_ip,
            method: "POST".to_owned(),
            route: "/mcp".to_owned(),
            trusted_peer: false,
            identity_headers: std::collections::BTreeMap::new(),
            webhook_headers: std::collections::BTreeMap::new(),
        };
        let request = super::authz::McpRequest {
            ctx: &ctx,
            scope: &session.scope,
            headers: &session.captured.headers,
            agent: session.captured.agent,
            end_user: None,
            jwt_client_id: None,
        };
        self.authorizer.sole_server(
            &session.captured.principal,
            &session.captured.access,
            &request,
        )
    }
}

impl<R, S, A, U, L, K, X> SessionFlows for SessionServices<R, S, A, U, L, K, X>
where
    X: ResourceServers + 'static,
    R: litellm_ports::mcp::McpPermissionRepo + 'static,
    S: SubscriptionStore + 'static,
    A: ListenAdmission + 'static,
    U: UpstreamListen + 'static,
    L: UpstreamLogging + 'static,
    K: ListChangedSink + 'static,
{
    fn subscribe<'a>(
        &'a self,
        session: SessionCtx,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
        Box::pin(async move {
            let (sid, session) = self.captured(session);
            let server = self
                .server_of(&session, uri)
                .await
                .ok_or(SessionFeatureError::UnknownResource)?;
            self.changes.register(sid.clone(), session.clone());
            self.subscriptions
                .subscribe(&sid, session, server, uri)
                .await
                .map_err(SessionFeatureError::from)
        })
    }

    fn unsubscribe<'a>(
        &'a self,
        session: SessionCtx,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
        Box::pin(async move {
            let (sid, _) = self.captured(session);
            let server = self
                .subscriptions
                .held_server(&sid, uri)
                .await
                .ok_or(SessionFeatureError::UnknownResource)?;
            self.subscriptions
                .unsubscribe(&sid, server, uri)
                .await
                .map_err(SessionFeatureError::from)
        })
    }

    fn set_level<'a>(
        &'a self,
        session: SessionCtx,
        level: &'a str,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
        Box::pin(async move {
            let (sid, session) = self.captured(session);
            let servers: Vec<McpServerId> = match self.route_server(&session) {
                Some(server) => vec![server],
                None if matches!(session.scope, RouteScope::Aggregate) => {
                    session.captured.access.servers.iter().copied().collect()
                }
                None => Vec::new(),
            };
            self.changes.register(sid, session.clone());
            self.logging
                .set_level(&session.captured, &servers, level)
                .await
                .map(drop)
                .map_err(SessionFeatureError::from)
        })
    }

    fn listen<'a>(
        &'a self,
        session: ListenCtx,
        uris: Vec<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
        Box::pin(async move {
            let captured = Arc::new(CapturedSession {
                authorizer: Arc::clone(&self.authorizer),
                captured: session.principal,
                scope: session.scope,
                client_ip: session.client_ip,
                peer: session.peer,
            });
            let route_server = self.route_server(&captured);
            let principal = captured.captured.clone();
            let scope = captured.scope.clone();
            ListenService::new(
                Arc::clone(&self.listens),
                Arc::clone(&self.changes),
                Arc::clone(&self.resources),
            )
            .run(captured, &principal, &scope, route_server, uris, cancel)
            .await
        })
    }
}

/// The most work a `subscriptions/listen` may ask for is settled before any of it is done: the
/// number and the length of the uris are capped on what the client sent, then duplicates go.
pub fn listen_uris(uris: Vec<String>) -> Result<Vec<String>, SubscribeError> {
    if uris.len() > MAX_SUBSCRIPTIONS {
        return Err(SubscribeError::TooMany);
    }
    if uris.iter().any(|uri| uri.len() > MAX_SUBSCRIPTION_URI) {
        return Err(SubscribeError::InvalidUri);
    }
    let mut seen = std::collections::BTreeSet::new();
    Ok(uris
        .into_iter()
        .filter(|uri| seen.insert(uri.clone()))
        .collect())
}

/// Gives back what a listen holds when its future ends, however it ends (the stream closed, the
/// client left, an error, the future dropped): the permits at once, the stored set and the
/// `list_changed` registration with it. Nothing is sent to the client.
struct ListenGuard<A, U, K>
where
    A: ListenAdmission + 'static,
    U: UpstreamListen + 'static,
    K: ListChangedSink + 'static,
{
    listens: Arc<SubscriptionManager<MemorySubscriptions, A, U>>,
    changes: Arc<ListChangedRouter<K>>,
    sid: SessionId,
}

impl<A, U, K> Drop for ListenGuard<A, U, K>
where
    A: ListenAdmission + 'static,
    U: UpstreamListen + 'static,
    K: ListChangedSink + 'static,
{
    fn drop(&mut self) {
        self.listens.release(&self.sid);
        self.changes.unregister(&self.sid);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let listens = Arc::clone(&self.listens);
            let sid = self.sid.clone();
            runtime.spawn(async move { listens.forget(&sid).await });
        }
    }
}

/// One `subscriptions/listen`: the resources are subscribed to under a key the server makes for
/// this listen alone, so a client's own ids can never make two streams share notifications.
pub struct ListenService<A, U, K, X> {
    listens: Arc<SubscriptionManager<MemorySubscriptions, A, U>>,
    changes: Arc<ListChangedRouter<K>>,
    resources: Arc<X>,
}

impl<A, U, K, X> ListenService<A, U, K, X> {
    pub fn new(
        listens: Arc<SubscriptionManager<MemorySubscriptions, A, U>>,
        changes: Arc<ListChangedRouter<K>>,
        resources: Arc<X>,
    ) -> ListenService<A, U, K, X> {
        ListenService {
            listens,
            changes,
            resources,
        }
    }
}

impl<A, U, K, X> ListenService<A, U, K, X>
where
    A: ListenAdmission + 'static,
    U: UpstreamListen + 'static,
    K: ListChangedSink + 'static,
    X: ResourceServers,
{
    /// Runs until `cancel` ends. `route_server` is the server a server route names. A uri that maps
    /// to no server the caller reaches refuses the whole listen.
    pub async fn run(
        &self,
        session: Arc<dyn SessionSubscriber>,
        principal: &McpPrincipal,
        scope: &RouteScope,
        route_server: Option<McpServerId>,
        uris: Vec<String>,
        cancel: CancellationToken,
    ) -> Result<(), SessionFeatureError> {
        let uris = listen_uris(uris)?;
        let mut targets = Vec::with_capacity(uris.len());
        for uri in uris {
            let server = match (route_server, scope) {
                (Some(server), _) => Some(server),
                (None, RouteScope::Aggregate | RouteScope::Toolset(_)) => {
                    self.resources.server_of(principal, scope, &uri).await
                }
                (None, RouteScope::Server(_) | RouteScope::Proxy) => None,
            };
            targets.push((server.ok_or(SessionFeatureError::UnknownResource)?, uri));
        }
        let sid = SessionId::new(format!("listen-{}", ulid::Ulid::new()))
            .ok_or(SubscribeError::Unavailable)?;
        if !self.changes.try_register(sid.clone(), Arc::clone(&session)) {
            return Err(SubscribeError::Unavailable.into());
        }
        let _guard = ListenGuard {
            listens: Arc::clone(&self.listens),
            changes: Arc::clone(&self.changes),
            sid: sid.clone(),
        };
        for (server, uri) in targets {
            self.listens
                .subscribe(&sid, Arc::clone(&session), server, &uri)
                .await?;
        }
        cancel.cancelled().await;
        Ok(())
    }
}

/// The subscriptions of the listens this instance holds. A listen lives and dies with its stream
/// and has no session record, so its set is kept here.
#[derive(Default)]
pub struct MemorySubscriptions {
    held: std::sync::Mutex<std::collections::BTreeSet<(SessionId, McpServerId, String)>>,
}

impl SubscriptionStore for MemorySubscriptions {
    fn add<'a>(
        &'a self,
        sid: &'a SessionId,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>> {
        Box::pin(async move {
            locked(&self.held).insert((sid.clone(), server, uri.to_owned()));
            Ok(())
        })
    }

    fn remove<'a>(
        &'a self,
        sid: &'a SessionId,
        server: McpServerId,
        uri: &'a str,
    ) -> BoxFuture<'a, Result<(), FeatureError>> {
        Box::pin(async move {
            locked(&self.held).remove(&(sid.clone(), server, uri.to_owned()));
            Ok(())
        })
    }

    fn list<'a>(
        &'a self,
        sid: &'a SessionId,
    ) -> BoxFuture<'a, Result<Vec<(McpServerId, String)>, FeatureError>> {
        Box::pin(async move {
            Ok(locked(&self.held)
                .iter()
                .filter(|(held, _, _)| held == sid)
                .map(|(_, server, uri)| (*server, uri.clone()))
                .collect())
        })
    }
}

/// What an upstream's `notifications/resources/updated` leads to.
pub trait ResourceUpdates: Send + Sync {
    fn resource_updated<'a>(&'a self, server: McpServerId, uri: &'a str) -> BoxFuture<'a, ()>;
}

impl<S, A, U> ResourceUpdates for SubscriptionManager<S, A, U>
where
    S: SubscriptionStore + 'static,
    A: ListenAdmission + 'static,
    U: UpstreamListen + 'static,
{
    fn resource_updated<'a>(&'a self, server: McpServerId, uri: &'a str) -> BoxFuture<'a, ()> {
        Box::pin(SubscriptionManager::resource_updated(self, server, uri))
    }
}

impl<R, S, A, U, L, K, X> std::fmt::Debug for SessionServices<R, S, A, U, L, K, X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SessionServices(..)")
    }
}

/// What the notifications of upstream servers lead to.
pub trait NoticeTargets: Send + Sync {
    fn list_changed<'a>(&'a self, server: McpServerId, method: &'static str) -> BoxFuture<'a, ()>;

    fn resource_updated<'a>(&'a self, server: McpServerId, uri: String) -> BoxFuture<'a, ()>;

    fn log<'a>(&'a self, server: McpServerId, params: Value) -> BoxFuture<'a, ()>;
}

/// The sink of the notifications of pooled upstream connections. It is made before the services it
/// leads to exist (the connector comes first) and bound once they do; a notification before that,
/// or from a server the configuration does not hold, is dropped.
pub struct NoticeRouter {
    snapshot: SnapshotHandle,
    targets: std::sync::OnceLock<Arc<dyn NoticeTargets>>,
}

impl NoticeRouter {
    pub fn new(snapshot: SnapshotHandle) -> NoticeRouter {
        NoticeRouter {
            snapshot,
            targets: std::sync::OnceLock::new(),
        }
    }

    pub fn bind(&self, targets: Arc<dyn NoticeTargets>) {
        if self.targets.set(targets).is_err() {
            tracing::warn!("mcp_notice_targets_bound_twice");
        }
    }

    fn server_id(&self, server: &litellm_ports::mcp::UpstreamServerRef) -> Option<McpServerId> {
        let snapshot = self.snapshot.load();
        let scope = match server.owner_org {
            None => Some(&snapshot.global.mcp.servers),
            Some(org) => snapshot.orgs.get(&org).map(|config| &config.mcp.servers),
        }?;
        scope
            .iter()
            .find(|row| row.def.owner_org == server.owner_org && row.def.name == server.name)
            .map(|row| row.id)
    }
}

impl litellm_ports::mcp::UpstreamNoticeSink for NoticeRouter {
    fn notice(
        &self,
        server: &litellm_ports::mcp::UpstreamServerRef,
        kind: UpstreamNotice,
        params: Value,
    ) {
        let (Some(targets), Some(id)) = (self.targets.get().cloned(), self.server_id(server))
        else {
            return;
        };
        tokio::spawn(async move {
            match kind {
                UpstreamNotice::ToolsListChanged => {
                    targets
                        .list_changed(id, "notifications/tools/list_changed")
                        .await;
                }
                UpstreamNotice::PromptsListChanged => {
                    targets
                        .list_changed(id, "notifications/prompts/list_changed")
                        .await;
                }
                UpstreamNotice::ResourcesListChanged => {
                    targets
                        .list_changed(id, "notifications/resources/list_changed")
                        .await;
                }
                UpstreamNotice::ResourceUpdated => {
                    if let Some(uri) = params.get("uri").and_then(Value::as_str) {
                        targets.resource_updated(id, uri.to_owned()).await;
                    }
                }
                UpstreamNotice::Message => targets.log(id, params).await,
                UpstreamNotice::Progress => {}
            }
        });
    }
}

/// The subscription manager, the `list_changed` router and the logging relay as the targets of
/// upstream notifications.
pub struct SessionNotices<K, L> {
    updates: Vec<Arc<dyn ResourceUpdates>>,
    changes: Arc<ListChangedRouter<K>>,
    logging: Arc<LoggingRelay<L>>,
}

impl<K, L> SessionNotices<K, L> {
    pub fn new(
        updates: Vec<Arc<dyn ResourceUpdates>>,
        changes: Arc<ListChangedRouter<K>>,
        logging: Arc<LoggingRelay<L>>,
    ) -> SessionNotices<K, L> {
        SessionNotices {
            updates,
            changes,
            logging,
        }
    }
}

impl<K, L> NoticeTargets for SessionNotices<K, L>
where
    K: ListChangedSink + 'static,
    L: UpstreamLogging + 'static,
{
    fn list_changed<'a>(&'a self, server: McpServerId, method: &'static str) -> BoxFuture<'a, ()> {
        Box::pin(self.changes.list_changed(server, method))
    }

    fn resource_updated<'a>(&'a self, server: McpServerId, uri: String) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            for updates in &self.updates {
                updates.resource_updated(server, &uri).await;
            }
        })
    }

    fn log<'a>(&'a self, server: McpServerId, params: Value) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let sessions = self.changes.sessions();
            self.logging.forward(server, &params, &sessions).await;
        })
    }
}

/// What ends with a session: its subscriptions close and it stops hearing of `list_changed`.
pub struct SessionCleanup<S, A, U, K> {
    subscriptions: Arc<SubscriptionManager<S, A, U>>,
    changes: Arc<ListChangedRouter<K>>,
}

impl<S, A, U, K> SessionCleanup<S, A, U, K> {
    pub fn new(
        subscriptions: Arc<SubscriptionManager<S, A, U>>,
        changes: Arc<ListChangedRouter<K>>,
    ) -> SessionCleanup<S, A, U, K> {
        SessionCleanup {
            subscriptions,
            changes,
        }
    }
}

impl<S, A, U, K> litellm_ports::mcp::SessionEndHook for SessionCleanup<S, A, U, K>
where
    S: SubscriptionStore + 'static,
    A: ListenAdmission + 'static,
    U: UpstreamListen + 'static,
    K: ListChangedSink + 'static,
{
    fn session_ended<'a>(&'a self, session_id: &'a str) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let Some(sid) = SessionId::new(session_id) else {
                return;
            };
            self.changes.unregister(&sid);
            self.subscriptions.revoke(&sid).await;
        })
    }
}

/// Several end-of-session hooks as one, run in order.
pub struct EndHooks(pub Vec<Arc<dyn litellm_ports::mcp::SessionEndHook>>);

impl litellm_ports::mcp::SessionEndHook for EndHooks {
    fn session_ended<'a>(&'a self, session_id: &'a str) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            for hook in &self.0 {
                hook.session_ended(session_id).await;
            }
        })
    }
}

/// The server a resource uri belongs to, for a resource the caller is shown.
pub trait ResourceServers: Send + Sync {
    fn server_of<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        uri: &'a str,
    ) -> BoxFuture<'a, Option<McpServerId>>;
}

impl<K, C, H, R> ResourceServers for super::catalog::CatalogService<K, C, H, R>
where
    K: SubkeySource + 'static,
    C: super::catalog::CatalogCredentials + 'static,
    H: super::McpCallHooks + 'static,
    R: litellm_ports::mcp::McpCatalogRepo + 'static,
{
    fn server_of<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        uri: &'a str,
    ) -> BoxFuture<'a, Option<McpServerId>> {
        Box::pin(async move { self.resource_server(principal, scope, uri).await.ok() })
    }
}
