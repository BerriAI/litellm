//! Outcome of firing an agent's kill switch webhook (§8.23.7): the webhook is called once and the
//! agent's state is not changed here.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ids::CredentialId;

pub const RESPONSE_BODY_MAX_CHARS: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KillMethod {
    #[default]
    #[serde(rename = "POST")]
    Post,
    #[serde(rename = "PUT")]
    Put,
    #[serde(rename = "PATCH")]
    Patch,
    #[serde(rename = "DELETE")]
    Delete,
    #[serde(rename = "GET")]
    Get,
}

impl KillMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            KillMethod::Post => "POST",
            KillMethod::Put => "PUT",
            KillMethod::Patch => "PATCH",
            KillMethod::Delete => "DELETE",
            KillMethod::Get => "GET",
        }
    }
}

/// How the credential's secret is presented to the webhook. The secret itself is never part of
/// the configuration: the configuration names a credential and this shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum KillAuth {
    Bearer,
    ApiKey { header_name: String },
    Basic { username: String },
}

/// The webhook an administrator fires to stop an agent out of band (§8.23.7). The gateway only
/// makes the call.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KillSwitchConfig {
    pub url: String,
    #[serde(default)]
    pub method: KillMethod,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub query_params: BTreeMap<String, String>,
    #[serde(default)]
    pub body: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub auth: Option<KillAuth>,
    #[serde(default)]
    pub credential_id: Option<CredentialId>,
    #[serde(default)]
    pub disable_on_fire: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KillOutcome {
    Ok200,
    BadGateway502,
    Unconfigured400,
}

impl KillOutcome {
    pub fn status(&self) -> u16 {
        match self {
            KillOutcome::Ok200 => 200,
            KillOutcome::BadGateway502 => 502,
            KillOutcome::Unconfigured400 => 400,
        }
    }
}

/// `status` is `None` when the webhook produced no HTTP response (connection failure, timeout).
pub fn outcome(configured: bool, status: Option<u16>) -> KillOutcome {
    match (configured, status) {
        (false, _) => KillOutcome::Unconfigured400,
        (true, Some(status)) if (200..300).contains(&status) => KillOutcome::Ok200,
        (true, _) => KillOutcome::BadGateway502,
    }
}

/// The first `max_chars` characters of `body`.
pub fn truncate(body: &str, max_chars: usize) -> &str {
    match body.char_indices().nth(max_chars) {
        Some((end, _)) => body.get(..end).unwrap_or(body),
        None => body,
    }
}

impl std::fmt::Debug for KillSwitchConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KillSwitchConfig")
            .field("method", &self.method)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("has_query", &!self.query_params.is_empty())
            .field("has_body", &self.body.is_some())
            .field("has_auth", &self.auth.is_some())
            .field("disable_on_fire", &self.disable_on_fire)
            .finish_non_exhaustive()
    }
}
