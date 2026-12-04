use std::sync::Arc;
use std::time::Duration;

use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::mcp::TokenLock;
use litellm_ports::secrets::OrgRowSealer;
use litellm_ports::sessions::FlowStore;
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;

use super::client_auth::{Assertion, ClientAuthError, ClientCreds, apply};
use super::token_cache::{CacheFault, Cached, SharedTokens, Slot, TokenConfig, parse_token};
use super::{AccessToken, OAuthHttp, OAuthHttpError, OAuthResponse, Purpose, TokenForm};

const KEY_DOMAIN: &[u8] = b"litellm-mcp-client-credentials-token-v1\0";
const MAX_ERROR_CODE: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenError {
    #[error("the server does not authenticate with client credentials")]
    NotClientCredentials,
    #[error(transparent)]
    ClientAuth(#[from] ClientAuthError),
    #[error("the token endpoint refused the request")]
    Rejected { error: Option<String> },
    #[error("the token response is invalid")]
    InvalidResponse,
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("the token endpoint timed out")]
    Timeout,
    #[error("the token endpoint is unavailable")]
    Unavailable,
    #[error("another instance holds the refresh lock for too long")]
    Busy,
    #[error("the token lock or cache is unavailable")]
    StoreUnavailable,
    #[error("the organization key is unavailable")]
    Sealing,
}

impl From<CacheFault> for TokenError {
    fn from(fault: CacheFault) -> TokenError {
        match fault {
            CacheFault::Busy => TokenError::Busy,
            CacheFault::StoreUnavailable => TokenError::StoreUnavailable,
            CacheFault::Sealing => TokenError::Sealing,
        }
    }
}

struct Params<'a> {
    token_url: &'a Url,
    scopes: &'a [String],
    audience: Option<&'a str>,
    resource: Option<&'a str>,
    method: ClientAuthMethod,
}

impl<'a> Params<'a> {
    fn of(server: &'a McpServerDef) -> Result<Params<'a>, TokenError> {
        match &server.auth {
            UpstreamAuth::Oauth2ClientCredentials {
                token_url,
                scopes,
                audience,
                resource,
                token_endpoint_auth,
                ..
            } => Ok(Params {
                token_url,
                scopes,
                audience: audience.as_deref(),
                resource: resource.as_deref(),
                method: *token_endpoint_auth,
            }),
            _ => Err(TokenError::NotClientCredentials),
        }
    }
}

/// `client_credentials` access tokens of upstream MCP servers, cached and single-flighted by
/// `SharedTokens`.
pub struct TokenSource<F, S, L> {
    http: OAuthHttp,
    shared: SharedTokens<F, S, L>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
}

impl<F: FlowStore, S: OrgRowSealer, L: TokenLock> TokenSource<F, S, L> {
    /// Counts the refreshes that reach the token endpoint, by result.
    pub fn with_metrics(
        mut self,
        metrics: std::sync::Arc<dyn litellm_ports::telemetry::McpMetrics>,
    ) -> Self {
        self.shared = self.shared.with_metrics(metrics);
        self
    }

    pub fn new(
        http: OAuthHttp,
        flows: F,
        sealer: S,
        lock: L,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
        cfg: TokenConfig,
    ) -> TokenSource<F, S, L> {
        let wait = http.limits().timeout;
        TokenSource {
            http,
            shared: SharedTokens::new(flows, sealer, lock, Arc::clone(&clock), cfg, wait),
            clock,
            ids,
        }
    }

    pub async fn token(
        &self,
        server: &McpServerDef,
        creds: &ClientCreds,
    ) -> Result<AccessToken, TokenError> {
        let params = Params::of(server)?;
        let key = cache_key(server, &params, creds);
        let slot = Slot {
            local: key,
            flow: format!("tok:{}", hex::encode(key)),
            fingerprint: key,
            owner: server.owner_org,
        };
        self.shared
            .get(&slot, || self.request(&params, creds, &slot))
            .await
    }

    async fn request(
        &self,
        params: &Params<'_>,
        creds: &ClientCreds,
        slot: &Slot,
    ) -> Result<Cached, TokenError> {
        let mut form = TokenForm::new();
        form.push("grant_type", "client_credentials");
        if !params.scopes.is_empty() {
            form.push("scope", &params.scopes.join(" "));
        }
        if let Some(audience) = params.audience {
            form.push("audience", audience);
        }
        if let Some(resource) = params.resource {
            form.push("resource", resource);
        }
        let jti = self.ids.ulid().to_string();
        let assertion = Assertion {
            audience: params.token_url,
            now: self.clock.now(),
            jti: &jti,
        };
        let headers = apply(params.method, creds, &assertion, &mut form)?;
        let response = self
            .http
            .post_form(Purpose::Token, params.token_url, headers, &form)
            .await
            .map_err(token_error_of)?;
        let status = response.status;
        if status.is_success() {
            return self.parse(&response, slot);
        }
        if status.as_u16() == 400 || status.as_u16() == 401 {
            return Err(TokenError::Rejected {
                error: error_code(&response),
            });
        }
        Err(if status.is_server_error() {
            TokenError::Unavailable
        } else {
            TokenError::InvalidResponse
        })
    }

    fn parse(&self, response: &OAuthResponse, slot: &Slot) -> Result<Cached, TokenError> {
        let body: Value = response.json().ok_or(TokenError::InvalidResponse)?;
        parse_token(self.shared.config(), self.clock.now(), slot, &body)
            .ok_or(TokenError::InvalidResponse)
    }
}

pub(super) fn token_error_of(error: OAuthHttpError) -> TokenError {
    match error {
        OAuthHttpError::Blocked => TokenError::Blocked,
        OAuthHttpError::Timeout => TokenError::Timeout,
        OAuthHttpError::TooLarge | OAuthHttpError::Unavailable => TokenError::Unavailable,
    }
}

pub(super) fn error_code(response: &OAuthResponse) -> Option<String> {
    response
        .json()?
        .get("error")?
        .as_str()
        .filter(|code| {
            code.len() <= MAX_ERROR_CODE
                && code
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        })
        .map(str::to_owned)
}

pub(super) fn lifetime_of(raw: &Value) -> Option<Duration> {
    let seconds = raw
        .as_u64()
        .or_else(|| raw.as_str().and_then(|text| text.parse().ok()))?;
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

pub(super) fn is_header_safe(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic())
}

fn cache_key(server: &McpServerDef, params: &Params<'_>, creds: &ClientCreds) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KEY_DOMAIN);
    let owner = server
        .owner_org
        .map_or_else(|| "global".to_owned(), |org| format!("org:{org}"));
    let method = format!("{:?}", params.method);
    let scopes = params.scopes.join(" ");
    for part in [
        owner.as_str(),
        server.name.as_str(),
        params.token_url.as_str(),
        creds.client_id.as_str(),
        method.as_str(),
        scopes.as_str(),
        params.audience.unwrap_or_default(),
        params.resource.unwrap_or_default(),
    ] {
        hasher.update((part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}
