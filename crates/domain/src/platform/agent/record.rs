//! The agent registry record (§8.23.7) and the rules a write must meet before it is stored.

use std::collections::BTreeMap;

use serde_json::Value;
use url::Url;

use super::bridge::BridgeConfig;
use super::bridge::BridgeConfig;
use super::kill_switch::{KillAuth, KillSwitchConfig};
use super::price::AgentPrice;
use crate::ids::{AgentId, CredentialId, OrgId, UserId};

pub const NAME_MAX_CHARS: usize = 128;
pub const CARD_MAX_BYTES: usize = 256 * 1024;
pub const HEADERS_MAX: usize = 64;
pub const HEADER_VALUE_MAX_BYTES: usize = 8 * 1024;
const GATEWAY_HEADER_PREFIX: &str = "x-litellm-";
pub const A2A_BACKEND: &str = "a2a";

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
        match (self.backend_kind == A2A_BACKEND, &self.bridge_config) {
            (true, None) => Ok(()),
            (true, Some(_)) | (false, None) => Err(SpecInvalid::BridgeConfig),
            (false, Some(value)) => BridgeConfig::parse(&self.backend_kind, value)
                .map(|_| ())
                .map_err(|_| SpecInvalid::BridgeConfig),
        }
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
