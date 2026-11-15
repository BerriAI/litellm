//! Custom auth and SSO webhook protocol (§8.21.8): HMAC request/response signatures and the
//! response shapes, which can only select existing entities and never carry privileges.

use std::{collections::BTreeMap, net::IpAddr};

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::Sha256;

use litellm_util::secret::SecretValue;

use crate::ids::{ApiKeyId, ServiceAccountId, TeamId, UserId};

pub const SIGNATURE_TOLERANCE_S: i64 = 300;
pub const SIGNATURE_HEADER: &str = "x-litellm-signature";

const AUTH_FIELDS: [&str; 3] = ["decision", "principal", "ttl_seconds"];
const PRINCIPAL_FIELDS: [&str; 4] = ["key_id", "user_id", "team_id", "service_account_id"];
const SSO_FIELDS: [&str; 2] = ["display_name", "groups"];
const MAX_SHOWN_FIELD_CHARS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum WebhookSigError {
    #[error("webhook secret is empty")]
    EmptySecret,
    #[error("webhook signature header is malformed")]
    Malformed,
    #[error("webhook signature timestamp is outside the tolerance window")]
    Stale,
    #[error("webhook signature does not match")]
    Mismatch,
    #[error("webhook signer rejected the secret")]
    KeyRejected,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
pub enum WebhookError {
    #[error("webhook response is malformed")]
    Malformed,
    #[error("webhook response carries the forbidden field `{0}`")]
    ForbiddenField(String),
    #[error("webhook response does not name exactly one principal for its decision")]
    InvalidPrincipal,
}

/// The body sent to a custom auth webhook; never the raw credential or request body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AuthWebhookRequest {
    pub method: String,
    pub path: String,
    pub client_ip: IpAddr,
    pub headers: BTreeMap<String, String>,
    pub credential_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebhookDecision {
    Allow,
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WebhookPrincipal {
    Key(ApiKeyId),
    UserTeam(UserId, TeamId),
    ServiceAccount(ServiceAccountId),
}

/// An allow names exactly one principal, a deny none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthWebhookResponse {
    pub decision: WebhookDecision,
    pub principal: Option<WebhookPrincipal>,
    pub ttl_seconds: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsoWebhookResponse {
    pub display_name: Option<String>,
    pub groups: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthWire {
    decision: WebhookDecision,
    #[serde(default)]
    principal: Option<PrincipalWire>,
    ttl_seconds: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PrincipalWire {
    #[serde(default)]
    key_id: Option<ApiKeyId>,
    #[serde(default)]
    user_id: Option<UserId>,
    #[serde(default)]
    team_id: Option<TeamId>,
    #[serde(default)]
    service_account_id: Option<ServiceAccountId>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SsoWire {
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    groups: Vec<String>,
}

/// `t=<t>,v1=<hex HMAC-SHA256(secret, "<t>.<body>")>`, no space after the comma (§8.20.9).
pub fn signature_header(secret: &[u8], t: i64, body: &[u8]) -> Result<String, WebhookSigError> {
    let tag = signed(keyed(secret)?, t, body).finalize().into_bytes();
    Ok(format!("t={t},v1={}", hex::encode(tag)))
}

/// One signature header value per secret: the current one, then the next one while a rotation is
/// under way. An empty secret fails the call, so a body is never sent unsigned.
pub fn signature_headers(
    secret: &SecretValue,
    secret_next: Option<&SecretValue>,
    now: i64,
    body: &[u8],
) -> Result<Vec<String>, WebhookSigError> {
    std::iter::once(secret)
        .chain(secret_next)
        .map(|secret| signature_header(secret.expose().as_bytes(), now, body))
        .collect()
}

/// Accepts a well-formed header whose timestamp is within `tolerance_s` of `now` (either side)
/// and whose tag matches, compared in constant time. Stale headers are refused, so a captured
/// message cannot be replayed after the window.
pub fn verify_signature(
    secret: &[u8],
    header: &str,
    body: &[u8],
    now: i64,
    tolerance_s: i64,
) -> Result<(), WebhookSigError> {
    let mac = keyed(secret)?;
    let (t, tag) = parse_header(header)?;
    if (i128::from(now) - i128::from(t)).abs() > i128::from(tolerance_s) {
        return Err(WebhookSigError::Stale);
    }
    signed(mac, t, body)
        .verify_slice(&tag)
        .map_err(|_| WebhookSigError::Mismatch)
}

fn keyed(secret: &[u8]) -> Result<Hmac<Sha256>, WebhookSigError> {
    if secret.is_empty() {
        return Err(WebhookSigError::EmptySecret);
    }
    <Hmac<Sha256> as Mac>::new_from_slice(secret).map_err(|_| WebhookSigError::KeyRejected)
}

fn signed(mut mac: Hmac<Sha256>, t: i64, body: &[u8]) -> Hmac<Sha256> {
    mac.update(t.to_string().as_bytes());
    mac.update(b".");
    mac.update(body);
    mac
}

/// Exactly one canonical decimal `t` and one 32-byte hex `v1`, separated by commas.
fn parse_header(header: &str) -> Result<(i64, Vec<u8>), WebhookSigError> {
    let mut t = None;
    let mut v1 = None;
    for part in header.split(',') {
        let (name, value) = part
            .trim()
            .split_once('=')
            .ok_or(WebhookSigError::Malformed)?;
        let slot = match name {
            "t" => &mut t,
            "v1" => &mut v1,
            _ => return Err(WebhookSigError::Malformed),
        };
        if slot.replace(value).is_some() {
            return Err(WebhookSigError::Malformed);
        }
    }
    let (Some(t), Some(v1)) = (t, v1) else {
        return Err(WebhookSigError::Malformed);
    };
    let timestamp: i64 = t.parse().map_err(|_| WebhookSigError::Malformed)?;
    let tag = hex::decode(v1).map_err(|_| WebhookSigError::Malformed)?;
    if timestamp.to_string() != t || tag.len() != 32 {
        return Err(WebhookSigError::Malformed);
    }
    Ok((timestamp, tag))
}

/// Any field beyond `decision`, `principal` and `ttl_seconds` (and the four principal ids) is
/// refused by name: roles, scopes, limits and models only ever come from the selected entity.
pub fn parse_auth_webhook_response(bytes: &[u8]) -> Result<AuthWebhookResponse, WebhookError> {
    let value = json_object(bytes)?;
    only_fields(&value, &AUTH_FIELDS)?;
    if let Some(Value::Object(principal)) = value.get("principal") {
        only_fields(principal, &PRINCIPAL_FIELDS)?;
    }
    let wire: AuthWire = serde_json::from_slice(bytes).map_err(|_| WebhookError::Malformed)?;
    let principal = match (wire.decision, wire.principal) {
        (WebhookDecision::Allow, Some(p)) => Some(principal_of(p)?),
        (WebhookDecision::Deny, None) => None,
        _ => return Err(WebhookError::InvalidPrincipal),
    };
    Ok(AuthWebhookResponse {
        decision: wire.decision,
        principal,
        ttl_seconds: wire.ttl_seconds,
    })
}

/// Only `display_name` and `groups`; groups act solely through role mappings.
pub fn parse_sso_webhook_response(bytes: &[u8]) -> Result<SsoWebhookResponse, WebhookError> {
    only_fields(&json_object(bytes)?, &SSO_FIELDS)?;
    let wire: SsoWire = serde_json::from_slice(bytes).map_err(|_| WebhookError::Malformed)?;
    Ok(SsoWebhookResponse {
        display_name: wire.display_name,
        groups: wire.groups,
    })
}

fn json_object(bytes: &[u8]) -> Result<Map<String, Value>, WebhookError> {
    match serde_json::from_slice(bytes) {
        Ok(Value::Object(object)) => Ok(object),
        _ => Err(WebhookError::Malformed),
    }
}

fn only_fields(object: &Map<String, Value>, allowed: &[&str]) -> Result<(), WebhookError> {
    object
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
        .map_or(Ok(()), |key| {
            Err(WebhookError::ForbiddenField(shown_field(key)))
        })
}

/// The field name comes from the webhook and may reach logs: at most 64 characters, escaped.
fn shown_field(key: &str) -> String {
    key.chars()
        .take(MAX_SHOWN_FIELD_CHARS)
        .flat_map(char::escape_default)
        .collect()
}

fn principal_of(p: PrincipalWire) -> Result<WebhookPrincipal, WebhookError> {
    match (p.key_id, p.user_id, p.team_id, p.service_account_id) {
        (Some(key), None, None, None) => Ok(WebhookPrincipal::Key(key)),
        (None, Some(user), Some(team), None) => Ok(WebhookPrincipal::UserTeam(user, team)),
        (None, None, None, Some(sa)) => Ok(WebhookPrincipal::ServiceAccount(sa)),
        _ => Err(WebhookError::InvalidPrincipal),
    }
}
