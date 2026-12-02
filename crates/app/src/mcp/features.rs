//! Tool discovery helpers (design §8.10.11): the `mcp_tool_search` and `mcp_tool_call` virtual
//! tools, keyword ranking and the proxy mode with opaque tool ids. A call through either surface
//! goes through the one `ToolCallPipeline`, so no access is decided here.

use std::collections::BTreeSet;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use futures_util::future::BoxFuture;
use hmac::{Hmac, Mac};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::ids::McpServerId;
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::session::RouteScope;
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::secrets::SubkeySource;
use serde_json::{Map, Value, json};
use sha2::Sha256;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use super::McpPrincipal;
use super::call::{CallSource, McpCallError, ToolCallOutcome, ToolCallRequest};
use super::catalog::{CatalogError, CatalogTool};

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
        },
        ToolDef {
            name: PROXY_SCHEMA_TOOL.to_owned(),
            description: Some("The input schema of a tool by its id.".to_owned()),
            input_schema: json!({
                "type": "object",
                "properties": { "tool_id": { "type": "string" } },
                "required": ["tool_id"],
            }),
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

fn limit_of(arguments: &Map<String, Value>) -> usize {
    arguments
        .get("limit")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .map_or(DEFAULT_LIMIT, |n| n.clamp(1, MAX_LIMIT))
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
            .map_or(DEFAULT_REGISTRY_TOP_K, |n| n.clamp(1, MAX_REGISTRY_TOP_K));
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
    ) -> Result<Value, FeatureError> {
        let Some(query) = query_of(arguments) else {
            return Ok(text_result("query is required".to_owned(), true));
        };
        let tools = self.catalog.all_tools(principal, scope).await?;
        let found: Vec<Value> = keyword_rank(&tools, query, limit_of(arguments))
            .into_iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                })
            })
            .collect();
        Ok(text_result(Value::Array(found).to_string(), false))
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
    ) -> Result<Value, FeatureError> {
        let Some(query) = query_of(arguments) else {
            return Ok(text_result("query is required".to_owned(), true));
        };
        let tools = self.catalog.all_tools(principal, scope).await?;
        let found: Vec<Value> = keyword_rank(&tools, query, limit_of(arguments))
            .into_iter()
            .map(|tool| {
                json!({
                    "tool_id": self.ids.id_for(tool.server, &tool.name),
                    "description": tool.description,
                })
            })
            .collect();
        Ok(text_result(Value::Array(found).to_string(), false))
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
