//! The header policy of a passthrough (design §8.18.9, OD-11). Requests are default-deny: only
//! the headers the provider adapter declares and the endpoint allows cross, and the client's own
//! credentials and routing headers never do. Responses lose what identifies or tracks the
//! upstream.

use std::collections::BTreeSet;
use std::fmt;

use litellm_util::secret::SecretValue;

const HOP_BY_HOP: [&str; 9] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// The headers the gateway accepts a caller's API key in. The one list: the HTTP edge reads its
/// credentials from these names, and none of them ever goes upstream.
pub const AUTHORIZATION: &str = "authorization";
pub const X_API_KEY: &str = "x-api-key";
pub const X_LITELLM_API_KEY: &str = "x-litellm-api-key";
pub const X_GOOG_API_KEY: &str = "x-goog-api-key";
pub const INBOUND_CREDENTIAL_HEADERS: [&str; 4] =
    [AUTHORIZATION, X_API_KEY, X_LITELLM_API_KEY, X_GOOG_API_KEY];

/// Never leave the gateway, whatever an endpoint allows: the caller's credentials and the
/// headers that name the caller's route.
const CLIENT_FLOOR: [&str; 12] = [
    "api-key",
    "anthropic-api-key",
    "ocp-apim-subscription-key",
    "cookie",
    "cookie2",
    "forwarded",
    "via",
    "host",
    "x-real-ip",
    "expect",
    "content-length",
    "content-type",
];

const CLIENT_FLOOR_PREFIXES: [&str; 2] = ["x-forwarded-", "proxy-"];

const RESPONSE_STRIPPED: [&str; 5] = [
    "set-cookie",
    "set-cookie2",
    "server",
    "x-powered-by",
    "content-length",
];

const CONTENT_ENCODINGS: [&str; 5] = ["gzip", "deflate", "br", "zstd", "identity"];
const MAX_BOUNDARY: usize = 70;

/// The request headers a provider's passthrough adapter declares as part of its protocol
/// (`anthropic-version`, the `x-goog-*`, `x-amz-*` and `x-ms-*` signing headers).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderHeaderDecl {
    exact: BTreeSet<String>,
    prefixes: Vec<String>,
}

impl ProviderHeaderDecl {
    pub fn new(exact: &[&str], prefixes: &[&str]) -> ProviderHeaderDecl {
        ProviderHeaderDecl {
            exact: exact.iter().map(|n| n.to_ascii_lowercase()).collect(),
            prefixes: prefixes.iter().map(|p| p.to_ascii_lowercase()).collect(),
        }
    }

    fn declares(&self, name: &str) -> bool {
        self.exact.contains(name) || self.prefixes.iter().any(|p| name.starts_with(p.as_str()))
    }
}

/// The headers of the upstream request. The injected credentials are kept apart: they are the
/// last word on their names and never print.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct UpstreamHeaders {
    pub forwarded: Vec<(String, String)>,
    pub injected: Vec<(String, SecretValue)>,
}

impl fmt::Debug for UpstreamHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamHeaders")
            .field(
                "forwarded",
                &self.forwarded.iter().map(|(n, _)| n).collect::<Vec<_>>(),
            )
            .field(
                "injected",
                &self.injected.iter().map(|(n, _)| n).collect::<Vec<_>>(),
            )
            .finish()
    }
}

fn is_token(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

fn is_field_value(value: &str) -> bool {
    value
        .bytes()
        .all(|b| b == b'\t' || (b >= 0x20 && b != 0x7f))
}

fn connection_tokens(headers: &[(String, String)]) -> BTreeSet<String> {
    headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("connection"))
        .flat_map(|(_, value)| value.split(','))
        .map(|token| token.trim().to_ascii_lowercase())
        .filter(|token| !token.is_empty())
        .collect()
}

/// A lower-case header name that never crosses the gateway: inbound credentials, the client floor,
/// hop-by-hop headers and `x-forwarded-*` or `proxy-*` names.
pub fn client_floor(name: &str) -> bool {
    INBOUND_CREDENTIAL_HEADERS.contains(&name)
        || CLIENT_FLOOR.contains(&name)
        || HOP_BY_HOP.contains(&name)
        || CLIENT_FLOOR_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// The headers of the upstream request: what the provider declares and the endpoint allows, minus
/// the client floor (an allow list cannot lift it); the content headers derived from the body
/// that is sent (`body_len`); then the injected credentials, which replace a same-named header.
pub fn request_headers(
    inbound: &[(String, String)],
    provider: &ProviderHeaderDecl,
    endpoint_allow: &BTreeSet<String>,
    injected: &[(String, SecretValue)],
    body_len: usize,
) -> UpstreamHeaders {
    let listed = connection_tokens(inbound);
    let injected: Vec<(String, SecretValue)> = injected
        .iter()
        .map(|(name, value)| (name.to_ascii_lowercase(), value.clone()))
        .filter(|(name, _)| is_token(name))
        .collect();
    let allowed = |name: &str| {
        is_token(name)
            && !client_floor(name)
            && !listed.contains(name)
            && (provider.declares(name) || endpoint_allow.contains(name))
            && !injected.iter().any(|(held, _)| held == name)
    };
    let forwarded = inbound
        .iter()
        .map(|(name, value)| (name.to_ascii_lowercase(), value))
        .filter(|(name, value)| allowed(name) && is_field_value(value))
        .map(|(name, value)| (name, value.clone()));
    let content = content_headers(inbound, body_len);
    UpstreamHeaders {
        forwarded: content.into_iter().chain(forwarded).collect(),
        injected,
    }
}

fn content_headers(inbound: &[(String, String)], body_len: usize) -> Vec<(String, String)> {
    let first = |wanted: &str| {
        inbound
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(wanted))
            .map(|(_, value)| value.as_str())
    };
    let mut headers = Vec::new();
    if let Some(content_type) = first("content-type").and_then(content_type) {
        headers.push(("content-type".to_owned(), content_type));
    }
    if let Some(encoding) = first("content-encoding")
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| CONTENT_ENCODINGS.contains(&value.as_str()))
    {
        headers.push(("content-encoding".to_owned(), encoding));
    }
    if body_len > 0 {
        headers.push(("content-length".to_owned(), body_len.to_string()));
    }
    headers
}

/// The media type of `raw` with the parameters that decide how the body is read (`charset`,
/// and `boundary` for `multipart/*`); everything else is dropped. A `multipart/*` without a
/// valid boundary has no usable type.
pub fn content_type(raw: &str) -> Option<String> {
    let mut parts = raw.split(';');
    let media = parts.next()?.trim().to_ascii_lowercase();
    let (kind, subtype) = media.split_once('/')?;
    if !is_token(kind) || !is_token(subtype) {
        return None;
    }
    let mut out = media.clone();
    let mut boundary = None;
    for param in parts {
        let Some((key, value)) = param.split_once('=') else {
            continue;
        };
        let value = value.trim();
        match key.trim().to_ascii_lowercase().as_str() {
            "charset" if is_token(value) => {
                out.push_str("; charset=");
                out.push_str(value);
            }
            "boundary" => boundary = valid_boundary(value),
            _ => {}
        }
    }
    if kind == "multipart" {
        out.push_str("; boundary=");
        out.push_str(&boundary?);
    }
    Some(out)
}

fn valid_boundary(raw: &str) -> Option<String> {
    let inner = raw.strip_prefix('"').and_then(|r| r.strip_suffix('"'));
    let bare = inner.unwrap_or(raw);
    let ok = !bare.is_empty()
        && bare.len() <= MAX_BOUNDARY
        && !bare.ends_with(' ')
        && bare
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"'()+_,-./:=? ".contains(&b));
    ok.then(|| raw.to_owned())
}

/// The gateway's own response headers (`x-litellm-*`) are set by the gateway alone: an upstream
/// cannot forge them, so none crosses the passthrough.
const GATEWAY_RESPONSE_PREFIX: &str = "x-litellm-";

/// The headers of the client response: the upstream's, without cookies, hop-by-hop headers (and
/// those the upstream's `Connection` names), the server's identity and the length, which the
/// forwarded stream sets itself.
pub fn response_headers(upstream: &[(String, String)]) -> Vec<(String, String)> {
    let listed = connection_tokens(upstream);
    upstream
        .iter()
        .map(|(name, value)| (name.to_ascii_lowercase(), value))
        .filter(|(name, value)| {
            is_token(name)
                && is_field_value(value)
                && !HOP_BY_HOP.contains(&name.as_str())
                && !RESPONSE_STRIPPED.contains(&name.as_str())
                && !name.starts_with(GATEWAY_RESPONSE_PREFIX)
                && !listed.contains(name)
        })
        .map(|(name, value)| (name, value.clone()))
        .collect()
}
