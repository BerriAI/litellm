use std::sync::Arc;

use http::HeaderMap;
use litellm_domain::mcp::auth::{ClientAuthMethod, ExchangeProfile, UpstreamAuth};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::clock::Clock;
use litellm_ports::mcp::{SubjectToken, TokenLock};
use litellm_ports::secrets::OrgRowSealer;
use litellm_ports::sessions::FlowStore;
use serde_json::Value;
use url::Url;

use super::client_auth::{Assertion, ClientAuthError, ClientCreds, apply};
use super::client_credentials::error_code;
use super::token_cache::{
    CacheFault, Cached, SharedTokens, Slot, TokenConfig, digest, parse_token,
};
use super::{AccessToken, OAuthHttp, OAuthHttpError, OAuthResponse, Purpose, TokenForm};

const KEY_DOMAIN: &[u8] = b"litellm-mcp-token-exchange-v1\0";
const TOKEN_EXCHANGE_GRANT: &str = "urn:ietf:params:oauth:grant-type:token-exchange";
const JWT_BEARER_GRANT: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
const OBO_USE: &str = "on_behalf_of";
const MAX_CLAIMS_BYTES: usize = 8192;
const NON_ACCESS_ISSUED_TYPES: [&str; 4] = [
    "urn:ietf:params:oauth:token-type:refresh_token",
    "urn:ietf:params:oauth:token-type:id_token",
    "urn:ietf:params:oauth:token-type:saml1",
    "urn:ietf:params:oauth:token-type:saml2",
];
const GATEWAY_FAULT_CODES: [&str; 5] = [
    "invalid_client",
    "unauthorized_client",
    "unsupported_grant_type",
    "invalid_target",
    "invalid_scope",
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubjectExchangeError {
    #[error("the server does not authenticate with this kind of token exchange")]
    NotApplicable,
    #[error(transparent)]
    ClientAuth(#[from] ClientAuthError),
    /// The IdP refused the subject token: the caller has to authenticate again.
    #[error("the identity provider refused the subject token")]
    SubjectRejected { error: Option<String> },
    /// The IdP asks for a stronger authentication, with the claims challenge to satisfy.
    #[error("the identity provider requires a step-up authentication")]
    StepUp { claims: String },
    /// The gateway's own client, audience or scope for this server was refused.
    #[error("the exchange configuration of this server was refused")]
    Misconfigured { error: Option<String> },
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

impl From<CacheFault> for SubjectExchangeError {
    fn from(fault: CacheFault) -> SubjectExchangeError {
        match fault {
            CacheFault::Busy => SubjectExchangeError::Busy,
            CacheFault::StoreUnavailable => SubjectExchangeError::StoreUnavailable,
            CacheFault::Sealing => SubjectExchangeError::Sealing,
        }
    }
}

pub(super) fn transport_error(error: OAuthHttpError) -> SubjectExchangeError {
    match error {
        OAuthHttpError::Blocked => SubjectExchangeError::Blocked,
        OAuthHttpError::Timeout => SubjectExchangeError::Timeout,
        OAuthHttpError::TooLarge | OAuthHttpError::Unavailable => SubjectExchangeError::Unavailable,
    }
}

fn claims_challenge(response: &OAuthResponse) -> Option<String> {
    let claims = response.json()?.get("claims")?.as_str()?.to_owned();
    (claims.len() <= MAX_CLAIMS_BYTES && !claims.chars().any(char::is_control)).then_some(claims)
}

pub(super) fn refusal(response: &OAuthResponse) -> SubjectExchangeError {
    let status = response.status.as_u16();
    if status != 400 && status != 401 {
        return if response.status.is_server_error() {
            SubjectExchangeError::Unavailable
        } else {
            SubjectExchangeError::InvalidResponse
        };
    }
    let error = error_code(response);
    match error.as_deref() {
        Some(code) if GATEWAY_FAULT_CODES.contains(&code) => {
            SubjectExchangeError::Misconfigured { error }
        }
        Some("insufficient_claims" | "interaction_required") => claims_challenge(response)
            .map_or(SubjectExchangeError::SubjectRejected { error }, |claims| {
                SubjectExchangeError::StepUp { claims }
            }),
        _ => SubjectExchangeError::SubjectRejected { error },
    }
}

pub(super) fn parse_access_token(
    cfg: &TokenConfig,
    now: jiff::Timestamp,
    slot: &Slot,
    response: &OAuthResponse,
) -> Result<Cached, SubjectExchangeError> {
    let body: Value = response
        .json()
        .ok_or(SubjectExchangeError::InvalidResponse)?;
    let issued_type = body.get("issued_token_type").and_then(Value::as_str);
    if issued_type.is_some_and(|kind| NON_ACCESS_ISSUED_TYPES.contains(&kind)) {
        return Err(SubjectExchangeError::InvalidResponse);
    }
    parse_token(cfg, now, slot, &body).ok_or(SubjectExchangeError::InvalidResponse)
}

fn exchange_form(
    profile: ExchangeProfile,
    subject: &SubjectToken,
    subject_token_type: &str,
    audience: &str,
) -> Result<TokenForm, SubjectExchangeError> {
    let mut form = TokenForm::new();
    match profile {
        ExchangeProfile::Rfc8693 => {
            form.push("grant_type", TOKEN_EXCHANGE_GRANT);
            form.push("subject_token", subject.value.expose());
            form.push("subject_token_type", subject_token_type);
            if !audience.is_empty() {
                form.push("audience", audience);
            }
        }
        ExchangeProfile::EntraObo => {
            if audience.is_empty() {
                return Err(SubjectExchangeError::Misconfigured { error: None });
            }
            form.push("grant_type", JWT_BEARER_GRANT);
            form.push("assertion", subject.value.expose());
            form.push("scope", audience);
            form.push("requested_token_use", OBO_USE);
        }
    }
    Ok(form)
}

struct Params<'a> {
    endpoint: &'a Url,
    audience: &'a str,
    subject_token_type: &'a str,
    profile: ExchangeProfile,
}

impl<'a> Params<'a> {
    fn of(server: &'a McpServerDef) -> Result<Params<'a>, SubjectExchangeError> {
        match &server.auth {
            UpstreamAuth::Oauth2TokenExchange {
                endpoint,
                audience,
                subject_token_type,
                profile,
            } => Ok(Params {
                endpoint,
                audience,
                subject_token_type,
                profile: *profile,
            }),
            _ => Err(SubjectExchangeError::NotApplicable),
        }
    }
}

/// RFC 8693 and Entra on-behalf-of token exchange for upstream servers. The exchanged token is
/// cached per (server, digest of the subject token) until shortly before it expires, so a
/// rotated subject token exchanges again.
pub struct TokenExchangeClient<F, S, L> {
    http: OAuthHttp,
    shared: SharedTokens<F, S, L>,
    clock: Arc<dyn Clock>,
}

impl<F: FlowStore, S: OrgRowSealer, L: TokenLock> TokenExchangeClient<F, S, L> {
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
        cfg: TokenConfig,
    ) -> TokenExchangeClient<F, S, L> {
        let wait = http.limits().timeout;
        TokenExchangeClient {
            http,
            shared: SharedTokens::new(flows, sealer, lock, Arc::clone(&clock), cfg, wait),
            clock,
        }
    }

    /// The client authenticates with `client_secret_basic` when it has a secret and sends only
    /// its id otherwise. Without `creds` the request carries no client identity.
    pub async fn token(
        &self,
        server: &McpServerDef,
        subject: &SubjectToken,
        creds: Option<&ClientCreds>,
    ) -> Result<AccessToken, SubjectExchangeError> {
        let params = Params::of(server)?;
        let slot = slot_of(server, &params, subject, creds);
        self.shared
            .get(&slot, || self.request(&params, subject, creds, &slot))
            .await
    }

    async fn request(
        &self,
        params: &Params<'_>,
        subject: &SubjectToken,
        creds: Option<&ClientCreds>,
        slot: &Slot,
    ) -> Result<Cached, SubjectExchangeError> {
        let mut form = exchange_form(
            params.profile,
            subject,
            params.subject_token_type,
            params.audience,
        )?;
        let headers = match creds {
            None => HeaderMap::new(),
            Some(creds) => {
                let method = if creds.secret.is_some() {
                    ClientAuthMethod::ClientSecretBasic
                } else {
                    ClientAuthMethod::None
                };
                let assertion = Assertion {
                    audience: params.endpoint,
                    now: self.clock.now(),
                    jti: "",
                };
                apply(method, creds, &assertion, &mut form)?
            }
        };
        let response = self
            .http
            .post_form(Purpose::Token, params.endpoint, headers, &form)
            .await
            .map_err(transport_error)?;
        if response.status.is_success() {
            return parse_access_token(self.shared.config(), self.clock.now(), slot, &response);
        }
        Err(refusal(&response))
    }
}

fn slot_of(
    server: &McpServerDef,
    params: &Params<'_>,
    subject: &SubjectToken,
    creds: Option<&ClientCreds>,
) -> Slot {
    let owner = server
        .owner_org
        .map_or_else(|| "global".to_owned(), |org| format!("org:{org}"));
    let subject_digest = hex::encode(digest(KEY_DOMAIN, &[subject.value.expose()]));
    let key = digest(
        KEY_DOMAIN,
        &[
            owner.as_str(),
            server.name.as_str(),
            params.endpoint.as_str(),
            params.audience,
            params.subject_token_type,
            &format!("{:?}", params.profile),
            creds.map_or("", |creds| creds.client_id.as_str()),
            subject_digest.as_str(),
        ],
    );
    Slot {
        local: key,
        flow: format!("xtok:{}", hex::encode(key)),
        fingerprint: key,
        owner: server.owner_org,
    }
}
