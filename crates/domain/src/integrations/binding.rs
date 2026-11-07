//! Which credential a destination may use, and where it may send it (§6.3, §8.13, §8.19.5).
//! A credential belongs to exactly one owner and is bound to the origins in `allowed_origins`,
//! so a tenant can neither borrow another owner's secret nor point its own at a host it does
//! not control.

use serde_json::Value;
use url::Url;

use crate::ids::{OrgId, UserId};
use crate::integrations::{IntegrationScope, Template};

/// The config key naming a destination's URL.
pub const ENDPOINT_KEY: &str = "endpoint";

/// The destination's URL, when its config names a valid one.
pub fn endpoint_of(config: &Value) -> Option<Url> {
    Url::parse(config.get(ENDPOINT_KEY)?.as_str()?).ok()
}

/// An exact `scheme://host[:port]` origin, or a `.suffix` of the host.
pub fn origin_matches(entry: &str, base: &Url) -> bool {
    match entry.strip_prefix('.') {
        Some(suffix) => base
            .host_str()
            .is_some_and(|host| host.ends_with(&format!(".{suffix}"))),
        None => base.origin().ascii_serialization() == entry,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BindingError {
    /// The credential does not exist or is not the destination's to use; the two are not told
    /// apart.
    #[error("credential not found")]
    NotFound,
    #[error("the destination endpoint is not an allowed origin of its credential")]
    OriginNotAllowed,
}

/// The credential facts the binding depends on.
#[derive(Debug, Clone, Copy)]
pub struct CredentialFacts<'a> {
    pub owner_org: Option<OrgId>,
    pub owner_user: Option<UserId>,
    pub allowed_origins: &'a [String],
}

/// The organization a destination of `scope` belongs to; `None` for platform destinations.
pub fn scope_owner(scope: &IntegrationScope) -> Option<OrgId> {
    match scope {
        IntegrationScope::Global => None,
        IntegrationScope::Org(org)
        | IntegrationScope::Team { org, .. }
        | IntegrationScope::Key { org, .. } => Some(*org),
    }
}

/// A platform destination may use only platform credentials; an organization, team or key
/// destination only credentials of its own organization. Personal credentials are never usable
/// by a destination. A secret only travels over https, and only to an origin the credential
/// lists: an exact entry matches as written, a `.suffix` entry only on the default port (none
/// listed means none allowed).
pub fn check_binding(
    scope: &IntegrationScope,
    endpoint: Option<&Url>,
    credential: CredentialFacts<'_>,
) -> Result<(), BindingError> {
    if credential.owner_org != scope_owner(scope) || credential.owner_user.is_some() {
        return Err(BindingError::NotFound);
    }
    let allowed = endpoint.is_some_and(|url| {
        url.scheme() == "https"
            && credential.allowed_origins.iter().any(|entry| {
                origin_matches(entry, url) && (!entry.starts_with('.') || url.port().is_none())
            })
    });
    if allowed {
        Ok(())
    } else {
        Err(BindingError::OriginNotAllowed)
    }
}

const SECRET_KEYS: [&str; 10] = [
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "private_key",
    "bearer",
    "credentials",
];

const SECRET_SUFFIXES: [&str; 5] = ["_token", "_secret", "_password", "_api_key", "_private_key"];

fn is_secret_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase().replace('-', "_");
    SECRET_KEYS.contains(&key.as_str()) || SECRET_SUFFIXES.iter().any(|s| key.ends_with(s))
}

fn is_secret_reference(value: &Value) -> bool {
    value
        .as_str()
        .and_then(|text| Template::parse(text).ok())
        .is_some_and(|template| template.is_secret_reference())
}

/// The path of the first field of a destination's config that is named like a secret and holds
/// a value: secrets live in credentials, the config only ever names them. A value that only
/// refers to a credential secret (`Bearer {{secrets.NAME}}`) holds none.
pub fn inline_secret_path(config: &Value) -> Option<String> {
    secret_field(config, "")
}

fn secret_field(config: &Value, path: &str) -> Option<String> {
    match config {
        Value::Object(map) => map.iter().find_map(|(key, value)| {
            let here = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            if is_secret_key(key) && !value.is_null() && !is_secret_reference(value) {
                return Some(here);
            }
            secret_field(value, &here)
        }),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(i, value)| secret_field(value, &format!("{path}[{i}]"))),
        _ => None,
    }
}
