//! The rules of UI plugins (design §8.23.21): what a plugin may be called and where it may live,
//! the headers the plugin proxy lets through in either direction, where a proxied path lands, and
//! when an identity claim is still good.

use serde::{Deserialize, Serialize};
use url::Url;

use crate::passthrough::headers::INBOUND_CREDENTIAL_HEADERS;

/// The header a plugin's own script sends a proxied write's identity claim in. A write through
/// the session cookie carries either the CSRF header or this claim, and it never goes on to the
/// plugin.
pub const PLUGIN_CLAIM_HEADER: &str = "x-litellm-plugin-claim";

const NAME_MAX: usize = 64;

/// Request headers the proxy never sends on: hop-by-hop, the caller's cookies and the gateway
/// credentials of the caller, whichever header they travel in (the old list), and the MCP routing
/// headers (added by the design, §8.23.21).
const REQUEST_STRIPPED: [&str; 18] = [
    "host",
    "connection",
    "transfer-encoding",
    "te",
    "trailers",
    "upgrade",
    "cookie",
    "api-key",
    "ocp-apim-subscription-key",
    "x-mcp-auth",
    "x-mcp-servers",
    "x-mcp-access-groups",
    "x-litellm-user-id",
    "x-litellm-user-role",
    PLUGIN_CLAIM_HEADER,
    "content-length",
    "proxy-authorization",
    "keep-alive",
];

/// Response headers the proxy drops; the rest of the plugin's headers pass.
const RESPONSE_STRIPPED: [&str; 4] = [
    "content-encoding",
    "transfer-encoding",
    "content-length",
    "set-cookie",
];

const FORCED_RESPONSE: [(&str, &str); 2] = [
    ("content-security-policy", "sandbox"),
    ("x-content-type-options", "nosniff"),
];

/// A plugin name is a path segment of `/plugin-proxy/{plugin}` and a claim's audience: lowercase
/// letters, digits, `-` and `_`, starting with a letter or digit.
pub fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    name.len() <= NAME_MAX
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UrlRefusal {
    #[error("the URL must be http or https with a host")]
    Scheme,
    #[error("the URL must not carry credentials, a query or a fragment")]
    Parts,
    #[error(
        "the console's own origin cannot host a plugin: the sandbox of its frame would not hold"
    )]
    ConsoleOrigin,
    #[error("the console's origin is not known, so a plugin cannot be checked against it")]
    ConsoleOriginUnknown,
}

/// Whether `url` may be registered as a plugin's root. The origin of the console is refused
/// (a frame of the console's own origin is not isolated by its sandbox); without a known console
/// origin nothing is registered.
pub fn check_plugin_url(url: &Url, console: Option<&Url>) -> Result<(), UrlRefusal> {
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(UrlRefusal::Scheme);
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(UrlRefusal::Parts);
    }
    let console = console.ok_or(UrlRefusal::ConsoleOriginUnknown)?;
    if url.origin() == console.origin() {
        return Err(UrlRefusal::ConsoleOrigin);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TargetRefusal {
    #[error("the path climbs out of the plugin's root or is not a plain path")]
    Path,
}

fn decoded(segment: &str) -> Option<String> {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'%' {
            let pair = segment.get(at + 1..at + 3)?;
            out.push(u8::from_str_radix(pair, 16).ok()?);
            at += 3;
        } else {
            out.push(bytes[at]);
            at += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Where `path` (the part of the request path after `/plugin-proxy/{plugin}/`, still encoded) and
/// `query` land: the plugin's root with a slash and the path appended, the query copied as it came.
/// A path with a dot segment (also percent-encoded), a backslash, a control character or an
/// encoded slash is refused, and so is a result that left the plugin's origin or root.
pub fn proxy_target(root: &Url, path: &str, query: Option<&str>) -> Result<Url, TargetRefusal> {
    for segment in path.split('/') {
        let plain = decoded(segment).ok_or(TargetRefusal::Path)?;
        let forbidden = plain == "."
            || plain == ".."
            || plain.contains(['\\', '/', '?', '#'])
            || plain.chars().any(char::is_control);
        if forbidden {
            return Err(TargetRefusal::Path);
        }
    }
    let base = root.as_str().trim_end_matches('/');
    let joined = match query {
        Some(query) if !query.is_empty() => format!("{base}/{path}?{query}"),
        _ => format!("{base}/{path}"),
    };
    let target = Url::parse(&joined).map_err(|_| TargetRefusal::Path)?;
    let root_path = format!("{}/", root.path().trim_end_matches('/'));
    if target.origin() != root.origin() || !target.path().starts_with(&root_path) {
        return Err(TargetRefusal::Path);
    }
    Ok(target)
}

/// The request headers that go on to the plugin: all but the stripped ones, the gateway
/// credential headers and the deployment's own `custom_key_headers`. Names compare in lowercase.
pub fn strip_request_headers(
    headers: &[(String, String)],
    custom_key_headers: &[String],
) -> Vec<(String, String)> {
    headers
        .iter()
        .filter(|(name, _)| {
            let name = name.to_ascii_lowercase();
            !REQUEST_STRIPPED.contains(&name.as_str())
                && !INBOUND_CREDENTIAL_HEADERS.contains(&name.as_str())
                && !custom_key_headers
                    .iter()
                    .any(|custom| custom.eq_ignore_ascii_case(&name))
        })
        .cloned()
        .collect()
}

/// The response headers the plugin's answer reaches the browser with: the stripped ones gone, and
/// a sandbox policy and `nosniff` that replace whatever the plugin sent under those names.
pub fn rewrite_response_headers(headers: &mut Vec<(String, String)>) {
    headers.retain(|(name, _)| {
        let name = name.to_ascii_lowercase();
        !RESPONSE_STRIPPED.contains(&name.as_str())
            && !FORCED_RESPONSE.iter().any(|(forced, _)| *forced == name)
    });
    headers.extend(
        FORCED_RESPONSE
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned())),
    );
}

/// What `auth-token` claims for a plugin: who the caller is, for how long, and for which plugin.
/// Empty values are written as empty strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdentityClaim {
    pub plugin: String,
    pub user_id: String,
    pub user_role: String,
    pub exp: i64,
}

impl IdentityClaim {
    /// Whether the claim is for `plugin` and not yet expired at `now` (Unix seconds), with an
    /// expiry no further away than the configured `lifetime_seconds`.
    pub fn holds_for(&self, plugin: &str, now: i64, lifetime_seconds: i64) -> bool {
        self.plugin == plugin && now < self.exp && self.exp - now <= lifetime_seconds
    }
}
