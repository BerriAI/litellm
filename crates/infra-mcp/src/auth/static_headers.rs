use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_domain::mcp::auth::{StaticScheme, UpstreamAuth};
use litellm_domain::mcp::variable::{Resolved, interpolate};
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_infra_http::PoolKey;
use litellm_ports::mcp::{OutboundHeaders, RequestSigner};
use litellm_util::secret::SecretValue;
use url::Url;

use super::sigv4::SigV4Signer;

const MAX_HEADER_VALUE: usize = 4096;
const AUTHORIZATION: &str = "authorization";
const API_KEY_HEADER: &str = "x-api-key";
const GLOBAL_OVERRIDE: &str = "x-mcp-auth";
const NEVER_FORWARD: [&str; 16] = [
    AUTHORIZATION,
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "host",
    "content-length",
    "content-type",
    "accept",
    "transfer-encoding",
    "connection",
    "upgrade",
    "te",
    "trailer",
    "mcp-session-id",
    "last-event-id",
    "mcp-protocol-version",
];
const NEVER_FORWARD_PREFIXES: [&str; 2] = ["x-litellm-", "x-mcp-"];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthBuildError {
    #[error("unresolved variables: {}", .0.join(", "))]
    UnresolvedVariable(Vec<String>),
    #[error("the secret does not fit the authentication variant")]
    SecretMismatch,
    #[error("header name is not allowed")]
    ReservedHeader,
    #[error("invalid header name or value")]
    InvalidHeader,
    #[error("target origin differs from the configured origin")]
    OriginMismatch,
}

/// Headers of the downstream request and the names the authentication layer consumed as
/// gateway credentials (virtual key, UI session, bridge token). A consumed header is never
/// forwarded, whatever the server configuration says.
#[derive(Clone, Default)]
pub struct InboundHeaders {
    pub headers: HeaderMap,
    pub consumed: HashSet<HeaderName>,
}

impl fmt::Debug for InboundHeaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InboundHeaders")
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("consumed", &self.consumed)
            .finish()
    }
}

#[derive(Clone)]
pub enum ResolvedSecret {
    None,
    Value(SecretValue),
    Aws(Arc<AwsAuth>),
}

impl fmt::Debug for ResolvedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResolvedSecret::None => f.write_str("ResolvedSecret::None"),
            ResolvedSecret::Value(_) => f.write_str("ResolvedSecret::Value([REDACTED])"),
            ResolvedSecret::Aws(_) => f.write_str("ResolvedSecret::Aws"),
        }
    }
}

#[derive(Debug)]
pub struct HeaderSpec<'a> {
    pub auth: &'a UpstreamAuth,
    pub alias: Option<&'a str>,
    pub configured: &'a Url,
    pub allow_caller_override: bool,
    pub static_headers: &'a BTreeMap<String, String>,
    pub forward_headers: &'a [String],
    pub variables: &'a Resolved,
}

pub struct BuiltAuth {
    pub headers: OutboundHeaders,
    pub signer: Option<Arc<dyn RequestSigner>>,
}

impl fmt::Debug for BuiltAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuiltAuth")
            .field("headers", &self.headers)
            .field("signed", &self.signer.is_some())
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HeaderBuilder;

type Built = BTreeMap<String, SecretValue>;

impl HeaderBuilder {
    pub fn build(
        spec: &HeaderSpec<'_>,
        secret: &ResolvedSecret,
        target: &Url,
        ctx: &InboundHeaders,
    ) -> Result<BuiltAuth, AuthBuildError> {
        if PoolKey::origin_of(target) != PoolKey::origin_of(spec.configured) {
            return Err(AuthBuildError::OriginMismatch);
        }
        let mut out = Built::new();
        forward(spec.forward_headers, ctx, &mut out);
        static_headers(spec, &mut out)?;
        let signer = authenticate(spec, secret, ctx, &mut out)?;
        if signer.is_none() {
            caller_override(spec, ctx, &mut out);
        }
        if ctx.headers.contains_key(GLOBAL_OVERRIDE) {
            tracing::warn!("global x-mcp-auth header ignored");
        }
        Ok(BuiltAuth {
            headers: OutboundHeaders::new(out),
            signer,
        })
    }
}

fn transport_reserved(name: &str) -> bool {
    NEVER_FORWARD.contains(&name) && name != AUTHORIZATION
}

fn usable_value(raw: &HeaderValue) -> Option<&str> {
    let text = raw.to_str().ok()?;
    (text.len() <= MAX_HEADER_VALUE && !text.chars().any(char::is_control)).then_some(text)
}

fn forward(names: &[String], ctx: &InboundHeaders, out: &mut Built) {
    for configured in names {
        let lower = configured.to_ascii_lowercase();
        let Ok(name) = HeaderName::from_bytes(lower.as_bytes()) else {
            continue;
        };
        let denied = NEVER_FORWARD.contains(&lower.as_str())
            || NEVER_FORWARD_PREFIXES.iter().any(|p| lower.starts_with(p))
            || ctx.consumed.contains(&name);
        if denied {
            continue;
        }
        let Some(value) = ctx.headers.get(&name) else {
            continue;
        };
        match usable_value(value) {
            Some(text) => {
                out.insert(lower, SecretValue::new(text));
            }
            None => tracing::warn!(header = %lower, "forwarded header dropped, value unusable"),
        }
    }
}

fn static_headers(spec: &HeaderSpec<'_>, out: &mut Built) -> Result<(), AuthBuildError> {
    for (name, template) in spec.static_headers {
        let lower = name.to_ascii_lowercase();
        if HeaderName::from_bytes(lower.as_bytes()).is_err() || transport_reserved(&lower) {
            return Err(AuthBuildError::ReservedHeader);
        }
        let value = interpolate(template, spec.variables)
            .map_err(|m| AuthBuildError::UnresolvedVariable(m.names))?;
        if HeaderValue::from_str(value.expose()).is_err() {
            return Err(AuthBuildError::InvalidHeader);
        }
        out.insert(lower, value);
    }
    Ok(())
}

fn scheme_header(
    scheme: StaticScheme,
    header_name: Option<&str>,
    value: &SecretValue,
) -> Result<(String, SecretValue), AuthBuildError> {
    let (default_name, text) = match scheme {
        StaticScheme::ApiKey => (API_KEY_HEADER, value.expose().to_owned()),
        StaticScheme::Bearer => (AUTHORIZATION, format!("Bearer {}", value.expose())),
        StaticScheme::Basic => (
            AUTHORIZATION,
            format!("Basic {}", STANDARD.encode(value.expose())),
        ),
        StaticScheme::Authorization => (AUTHORIZATION, value.expose().to_owned()),
        StaticScheme::Token => (AUTHORIZATION, format!("Token {}", value.expose())),
    };
    let name = header_name.unwrap_or(default_name).to_ascii_lowercase();
    if HeaderName::from_bytes(name.as_bytes()).is_err() || transport_reserved(&name) {
        return Err(AuthBuildError::ReservedHeader);
    }
    if HeaderValue::from_str(&text).is_err() {
        return Err(AuthBuildError::InvalidHeader);
    }
    Ok((name, SecretValue::new(text)))
}

fn bearer(secret: &ResolvedSecret, out: &mut Built) -> Result<(), AuthBuildError> {
    let ResolvedSecret::Value(token) = secret else {
        return Err(AuthBuildError::SecretMismatch);
    };
    let (name, value) = scheme_header(StaticScheme::Bearer, None, token)?;
    out.insert(name, value);
    Ok(())
}

fn forward_authorization(ctx: &InboundHeaders, out: &mut Built) {
    let name = HeaderName::from_static(AUTHORIZATION);
    if ctx.consumed.contains(&name) {
        return;
    }
    if let Some(text) = ctx.headers.get(&name).and_then(usable_value) {
        out.insert(AUTHORIZATION.to_owned(), SecretValue::new(text));
    }
}

fn authenticate(
    spec: &HeaderSpec<'_>,
    secret: &ResolvedSecret,
    ctx: &InboundHeaders,
    out: &mut Built,
) -> Result<Option<Arc<dyn RequestSigner>>, AuthBuildError> {
    match spec.auth {
        UpstreamAuth::None
        | UpstreamAuth::TruePassthrough
        | UpstreamAuth::OauthDelegate { .. }
        | UpstreamAuth::OauthPassthrough => {
            if !matches!(secret, ResolvedSecret::None) {
                return Err(AuthBuildError::SecretMismatch);
            }
            if !matches!(spec.auth, UpstreamAuth::None) {
                forward_authorization(ctx, out);
            }
            Ok(None)
        }
        UpstreamAuth::Static {
            scheme,
            header_name,
        } => {
            let ResolvedSecret::Value(value) = secret else {
                return Err(AuthBuildError::SecretMismatch);
            };
            let (name, value) = scheme_header(*scheme, header_name.as_deref(), value)?;
            out.insert(name, value);
            Ok(None)
        }
        UpstreamAuth::Byok { scheme } => {
            let ResolvedSecret::Value(value) = secret else {
                return Err(AuthBuildError::SecretMismatch);
            };
            let (name, value) = scheme_header(*scheme, None, value)?;
            out.insert(name, value);
            Ok(None)
        }
        UpstreamAuth::AwsSigv4 {
            region, service, ..
        } => {
            let ResolvedSecret::Aws(aws) = secret else {
                return Err(AuthBuildError::SecretMismatch);
            };
            let signer: Arc<dyn RequestSigner> =
                Arc::new(SigV4Signer::new(Arc::clone(aws), region, service)?);
            Ok(Some(signer))
        }
        UpstreamAuth::Oauth2ClientCredentials { .. }
        | UpstreamAuth::Oauth2AuthorizationCode { .. }
        | UpstreamAuth::Oauth2TokenExchange { .. }
        | UpstreamAuth::Oauth2IdJag { .. } => {
            bearer(secret, out)?;
            Ok(None)
        }
    }
}

fn caller_override(spec: &HeaderSpec<'_>, ctx: &InboundHeaders, out: &mut Built) {
    let (true, Some(alias)) = (spec.allow_caller_override, spec.alias) else {
        return;
    };
    let name = format!("x-mcp-{}-authorization", alias.to_ascii_lowercase());
    let Some(value) = HeaderName::from_bytes(name.as_bytes())
        .ok()
        .and_then(|name| ctx.headers.get(&name))
        .and_then(usable_value)
    else {
        return;
    };
    out.insert(AUTHORIZATION.to_owned(), SecretValue::new(value));
}
