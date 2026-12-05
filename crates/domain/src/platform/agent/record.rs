//! The agent registry record (§8.23.7) and the rules a write must meet before it is stored.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use super::bridge::BridgeConfig;
use super::kill_switch::{KillAuth, KillSwitchConfig};
use super::price::AgentPrice;
use crate::ids::{AgentId, CredentialId, McpServerId, ModelGroupId, OrgId, TeamId, UserId};

pub const NAME_MAX_CHARS: usize = 128;
pub const CARD_MAX_BYTES: usize = 256 * 1024;
pub const HEADERS_MAX: usize = 64;
pub const HEADER_VALUE_MAX_BYTES: usize = 8 * 1024;
const GATEWAY_HEADER_PREFIX: &str = "x-litellm-";
pub const A2A_BACKEND: &str = "a2a";
/// The `backend_kind` of a stored agent definition: an agent backed by a model group (§8.23.7.1).
pub const MODEL_GROUP_BACKEND: &str = "model_group";
pub const SYSTEM_PROMPT_MAX_BYTES: usize = 64 * 1024;
pub const DEFINITION_TOOLS_MAX: usize = 32;
pub const ALLOWED_TOOLS_MAX: usize = 256;
const GROUP_NAME_MAX_CHARS: usize = 256;

/// One MCP server a stored agent definition offers its model, by id (§8.23.7.1). The server is
/// not a foreign key: a server that was deleted or left the owner's scope makes the definition
/// fail when it is called, never quietly offer fewer tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentMcpTool {
    pub server_id: McpServerId,
    /// `None`: every tool of the server the caller may reach; otherwise only these names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// The gateway runs the server's tools without asking the client (`require_approval: never`).
    #[serde(default)]
    pub auto_execute: bool,
}

/// How a definition names its model group: by the name a write sends, or by the id it is stored
/// under. A write is resolved to the id before it is stored, so a stored definition never follows
/// a renamed group or a new group that took a deleted one's name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelGroupRef {
    Named(String),
    Pinned(ModelGroupId),
}

/// A stored agent definition (§8.23.7.1): the model group it calls, the system prompt it puts
/// first and the MCP servers it offers, owned by an organization, one of its teams, or a user in
/// one of its teams.
#[derive(Clone, PartialEq, Eq)]
pub struct AgentDefinition {
    pub owner_team: Option<TeamId>,
    pub owner_user: Option<UserId>,
    pub model_group: ModelGroupRef,
    pub system_prompt: Option<String>,
    pub mcp_tools: Vec<AgentMcpTool>,
}

impl AgentDefinition {
    /// The ids of the servers the definition offers, in order.
    pub fn server_ids(&self) -> Vec<McpServerId> {
        self.mcp_tools.iter().map(|tool| tool.server_id).collect()
    }

    fn validate(&self) -> Result<(), SpecInvalid> {
        if let ModelGroupRef::Named(name) = &self.model_group
            && (name.chars().count() > GROUP_NAME_MAX_CHARS || !printable(name))
        {
            return Err(SpecInvalid::Definition);
        }
        if let Some(prompt) = &self.system_prompt
            && (prompt.trim().is_empty()
                || prompt.len() > SYSTEM_PROMPT_MAX_BYTES
                || prompt.contains('\0'))
        {
            return Err(SpecInvalid::Definition);
        }
        if self.mcp_tools.len() > DEFINITION_TOOLS_MAX {
            return Err(SpecInvalid::Definition);
        }
        let mut servers = BTreeSet::new();
        for tool in &self.mcp_tools {
            if !servers.insert(tool.server_id) {
                return Err(SpecInvalid::Definition);
            }
            if let Some(names) = &tool.allowed_tools
                && (names.is_empty()
                    || names.len() > ALLOWED_TOOLS_MAX
                    || names.iter().any(|name| !printable(name)))
            {
                return Err(SpecInvalid::Definition);
            }
        }
        Ok(())
    }
}

// Manual: the system prompt is the author's text and stays out of logs.
impl std::fmt::Debug for AgentDefinition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentDefinition")
            .field("owner_team", &self.owner_team)
            .field("owner_user", &self.owner_user)
            .field("model_group", &self.model_group)
            .field("has_system_prompt", &self.system_prompt.is_some())
            .field("mcp_tools", &self.mcp_tools)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardVersion {
    V0_3,
    V1_0,
}

persisted_names!(CardVersion, as_str, {
    V0_3 => "0.3",
    V1_0 => "1.0",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Autonomous,
    Delegated,
}

persisted_names!(ExecutionMode, as_str, {
    Autonomous => "autonomous",
    Delegated => "delegated",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Publicity {
    Private,
    Public,
}

persisted_names!(Publicity, as_str, {
    Private => "private",
    Public => "public",
});

/// What a create or an update writes: everything an administrator controls.
#[derive(Clone, PartialEq)]
pub struct AgentSpec {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub card: Value,
    pub card_version: CardVersion,
    pub backend_kind: String,
    pub backend_url: Option<String>,
    pub credential_id: Option<CredentialId>,
    pub static_headers: BTreeMap<String, String>,
    pub passthrough_headers: Vec<String>,
    pub kill_switch: Option<KillSwitchConfig>,
    pub enabled: bool,
    pub execution_mode: ExecutionMode,
    pub price: Option<AgentPrice>,
    pub require_trace_id: bool,
    pub guardrails: Vec<String>,
    pub limit_policy: Option<Value>,
    /// The platform parameters of a bridged agent ([`super::bridge::BridgeConfig`]); `None` for an
    /// `a2a` agent.
    pub bridge_config: Option<Value>,
    /// The stored definition of a `model_group` agent (§8.23.7.1); `None` for every other kind.
    pub definition: Option<AgentDefinition>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Agent {
    pub id: AgentId,
    pub spec: AgentSpec,
    pub visibility: Publicity,
    pub identity_managed: bool,
    pub created_by: Option<UserId>,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

/// The first rule a spec breaks. The field names the part of the request, never its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpecInvalid {
    #[error("the name must be 1 to 128 printable characters")]
    Name,
    #[error("the card must be a JSON object of at most 256 KiB")]
    Card,
    #[error("the backend kind is empty")]
    BackendKind,
    #[error("the backend url must be an absolute http or https url without credentials")]
    BackendUrl,
    #[error("an a2a agent needs a backend url")]
    BackendUrlMissing,
    #[error("a header name is not valid or is reserved for the gateway")]
    HeaderName,
    #[error("a header value is not valid")]
    HeaderValue,
    #[error("there are too many headers")]
    HeaderCount,
    #[error("the kill switch is not valid")]
    KillSwitch,
    #[error("a guardrail name is empty")]
    Guardrail,
    #[error("the bridge configuration is missing, not for this backend kind or not valid")]
    BridgeConfig,
    #[error("the limit policy must be a JSON object")]
    LimitPolicy,
    #[error("the definition is missing for a model group agent, set on another kind or not valid")]
    Definition,
    #[error(
        "a model group agent holds no backend address, credential, headers, kill switch, price, guardrails, limit policy or bridge configuration"
    )]
    DefinitionField,
    #[error("a team owner needs an organization owner and a user owner needs a team owner")]
    OwnerScope,
}

fn printable(text: &str) -> bool {
    !text.trim().is_empty() && !text.chars().any(char::is_control)
}

pub fn is_header_token(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

fn is_gateway_header(name: &str) -> bool {
    name.to_ascii_lowercase().starts_with(GATEWAY_HEADER_PREFIX)
}

fn header_value_ok(value: &str) -> bool {
    value.len() <= HEADER_VALUE_MAX_BYTES && !value.contains(['\r', '\n', '\0'])
}

fn check_headers<'a>(
    pairs: impl Iterator<Item = (&'a String, &'a String)>,
) -> Result<(), SpecInvalid> {
    for (name, value) in pairs {
        if !is_header_token(name) || is_gateway_header(name) {
            return Err(SpecInvalid::HeaderName);
        }
        if !header_value_ok(value) {
            return Err(SpecInvalid::HeaderValue);
        }
    }
    Ok(())
}

pub fn parse_http_url(text: &str) -> Option<Url> {
    let url = Url::parse(text).ok()?;
    let plain = matches!(url.scheme(), "http" | "https")
        && url.host().is_some()
        && url.username().is_empty()
        && url.password().is_none();
    plain.then_some(url)
}

fn check_kill_switch(config: &KillSwitchConfig) -> Result<(), SpecInvalid> {
    parse_http_url(&config.url).ok_or(SpecInvalid::KillSwitch)?;
    check_headers(config.headers.iter()).map_err(|_| SpecInvalid::KillSwitch)?;
    if config.headers.len() + config.query_params.len() > HEADERS_MAX {
        return Err(SpecInvalid::KillSwitch);
    }
    if config
        .query_params
        .iter()
        .any(|(name, value)| name.is_empty() || value.chars().any(char::is_control))
    {
        return Err(SpecInvalid::KillSwitch);
    }
    let needs_secret = config.auth.is_some();
    if needs_secret != config.credential_id.is_some() {
        return Err(SpecInvalid::KillSwitch);
    }
    match &config.auth {
        Some(KillAuth::ApiKey { header_name }) if !is_header_token(header_name) => {
            Err(SpecInvalid::KillSwitch)
        }
        Some(KillAuth::Basic { username }) if username.contains(':') || username.is_empty() => {
            Err(SpecInvalid::KillSwitch)
        }
        _ => Ok(()),
    }
}

impl AgentSpec {
    /// An `a2a` agent has no bridge configuration; any other kind needs the one of its bridge.
    fn check_bridge_config(&self) -> Result<(), SpecInvalid> {
        if self.backend_kind == MODEL_GROUP_BACKEND {
            return Ok(());
        }
        match (self.backend_kind == A2A_BACKEND, &self.bridge_config) {
            (true, None) => Ok(()),
            (true, Some(_)) | (false, None) => Err(SpecInvalid::BridgeConfig),
            (false, Some(value)) => BridgeConfig::parse(&self.backend_kind, value)
                .map(|_| ())
                .map_err(|_| SpecInvalid::BridgeConfig),
        }
    }

    /// A `model_group` agent has a definition and nothing that reaches another backend or prices
    /// the call a second time; every other kind has no definition (§8.23.7.1).
    fn check_definition(&self) -> Result<(), SpecInvalid> {
        let is_definition = self.backend_kind == MODEL_GROUP_BACKEND;
        let Some(definition) = &self.definition else {
            return if is_definition {
                Err(SpecInvalid::Definition)
            } else {
                Ok(())
            };
        };
        if !is_definition {
            return Err(SpecInvalid::Definition);
        }
        let reaches_elsewhere = self.backend_url.is_some()
            || self.credential_id.is_some()
            || !self.static_headers.is_empty()
            || !self.passthrough_headers.is_empty()
            || self.kill_switch.is_some()
            || self.price.is_some()
            || !self.guardrails.is_empty()
            || self.limit_policy.is_some()
            || self.bridge_config.is_some();
        if reaches_elsewhere {
            return Err(SpecInvalid::DefinitionField);
        }
        if (definition.owner_team.is_some() && self.owner_org.is_none())
            || (definition.owner_user.is_some() && definition.owner_team.is_none())
        {
            return Err(SpecInvalid::OwnerScope);
        }
        definition.validate()
    }

    pub fn validate(&self) -> Result<(), SpecInvalid> {
        if self.name.chars().count() > NAME_MAX_CHARS || !printable(&self.name) {
            return Err(SpecInvalid::Name);
        }
        let card_size = serde_json::to_vec(&self.card).map_or(usize::MAX, |bytes| bytes.len());
        if !self.card.is_object() || card_size > CARD_MAX_BYTES {
            return Err(SpecInvalid::Card);
        }
        if !printable(&self.backend_kind) {
            return Err(SpecInvalid::BackendKind);
        }
        match (&self.backend_url, self.backend_kind == A2A_BACKEND) {
            (Some(url), _) if parse_http_url(url).is_none() => {
                return Err(SpecInvalid::BackendUrl);
            }
            (None, true) => return Err(SpecInvalid::BackendUrlMissing),
            _ => {}
        }
        self.check_bridge_config()?;
        self.check_definition()?;
        if self.static_headers.len() + self.passthrough_headers.len() > HEADERS_MAX {
            return Err(SpecInvalid::HeaderCount);
        }
        check_headers(self.static_headers.iter())?;
        if self
            .passthrough_headers
            .iter()
            .any(|name| !is_header_token(name) || is_gateway_header(name))
        {
            return Err(SpecInvalid::HeaderName);
        }
        if let Some(config) = &self.kill_switch {
            check_kill_switch(config)?;
        }
        if self.guardrails.iter().any(|name| !printable(name)) {
            return Err(SpecInvalid::Guardrail);
        }
        if self.limit_policy.as_ref().is_some_and(|v| !v.is_object()) {
            return Err(SpecInvalid::LimitPolicy);
        }
        Ok(())
    }

    /// What the agent is authorized against: its organization (none for a global agent) and, for a
    /// definition owned by a team or a user, that team and user (§8.23.7.1).
    pub fn target(&self) -> crate::authz::Target {
        let definition = self.definition.as_ref();
        crate::authz::Target {
            org: self.owner_org,
            team: definition.and_then(|d| d.owner_team),
            owner_user: definition.and_then(|d| d.owner_user),
            ..crate::authz::Target::default()
        }
    }

    /// Whether a caller of `team`, acting for `user`, is inside the owner scope of the agent: every
    /// caller of the organization for an organization-owned agent, the team's callers for a
    /// team-owned definition and only the owner's own keys for a user-owned one (§8.23.7.1). The
    /// organization and grant visibility is judged before this, by the registry.
    pub fn admits_caller(&self, team: TeamId, user: Option<UserId>) -> bool {
        let Some(definition) = &self.definition else {
            return true;
        };
        let team_ok = definition.owner_team.is_none_or(|owner| owner == team);
        let user_ok = definition
            .owner_user
            .is_none_or(|owner| user == Some(owner));
        team_ok && user_ok
    }

    /// The hosts of the backend and kill switch addresses that are internal literals: a write
    /// that names one needs the platform administrator's explicit say.
    pub fn names_internal_host(&self) -> bool {
        let backend = self.backend_url.as_deref().and_then(parse_http_url);
        let kill = self
            .kill_switch
            .as_ref()
            .and_then(|config| parse_http_url(&config.url));
        backend
            .iter()
            .chain(kill.iter())
            .any(crate::net::is_internal_host_literal)
    }
}

/// The text an agent is ranked by: its name, the card's description and its skills (name,
/// description and tags), one line each.
pub fn search_text(name: &str, card: &Value) -> String {
    let text = |value: Option<&Value>| value.and_then(Value::as_str).unwrap_or_default().to_owned();
    let skills = card
        .get("skills")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|skill| {
            let tags = skill
                .get("tags")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(" ");
            [
                text(skill.get("name")),
                text(skill.get("description")),
                tags,
            ]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
        });
    std::iter::once(name.to_owned())
        .chain(std::iter::once(text(card.get("description"))))
        .chain(skills)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

impl std::fmt::Debug for AgentSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentSpec")
            .field("owner_org", &self.owner_org)
            .field("name", &self.name)
            .field("card_version", &self.card_version)
            .field("backend_kind", &self.backend_kind)
            .field(
                "header_names",
                &self.static_headers.keys().collect::<Vec<_>>(),
            )
            .field("kill_switch", &self.kill_switch)
            .field("enabled", &self.enabled)
            .field("execution_mode", &self.execution_mode)
            .finish_non_exhaustive()
    }
}
