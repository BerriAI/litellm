//! Outbound OAuth of upstream MCP servers (design §8.10.9): metadata discovery, client
//! authentication and `client_credentials` tokens. Every request leaves through [`OAuthHttp`], so
//! the discovery GET, the token POST, dynamic registration and the JWKS fetch pass one URL policy.

use std::fmt;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use jiff::Timestamp;
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::failure::FailureClass;

mod authorization_code;
mod client_auth;
mod client_credentials;
mod discovery;
mod draft_upstream;
mod exchange;
mod id_token;
mod idjag;
mod token_cache;

pub use authorization_code::{
    AuthCodeConfig, AuthorizationCodeClient, AuthorizeUrl, ExchangeError, GatewayUser,
    InsufficientScope, Sources, UpstreamGrant, UpstreamOAuth, UserToken,
};
pub use client_auth::{Assertion, ClientAuthError, ClientCreds, apply};
pub use client_credentials::{TokenError, TokenSource};
pub use discovery::{
    AsMetadata, Corroboration, DiscoveryError, discover, protected_resource_servers,
};
pub use draft_upstream::DraftRelayClient;
pub use exchange::{SubjectExchangeError, TokenExchangeClient};
pub use id_token::JwksIdTokenVerifier;
pub use idjag::{IdJagClient, user_token_flow_id};
pub use token_cache::TokenConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Discovery,
    Token,
    Registration,
    Jwks,
}

impl Purpose {
    fn label(self) -> &'static str {
        match self {
            Purpose::Discovery => "mcp_oauth_discovery",
            Purpose::Token => "mcp_oauth_token",
            Purpose::Registration => "mcp_oauth_registration",
            Purpose::Jwks => "mcp_oauth_jwks",
        }
    }

    fn carries_credentials(self) -> bool {
        matches!(self, Purpose::Token | Purpose::Registration)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OAuthLimits {
    pub timeout: Duration,
    pub connect_timeout: Duration,
    pub max_body_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OAuthHttpError {
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("request timed out")]
    Timeout,
    #[error("response too large")]
    TooLarge,
    #[error("endpoint unavailable")]
    Unavailable,
}

impl OAuthHttpError {
    fn of(error: &HttpError) -> OAuthHttpError {
        match FailureClass::of_http(error) {
            FailureClass::Blocked => OAuthHttpError::Blocked,
            FailureClass::Timeout => OAuthHttpError::Timeout,
            FailureClass::TooLarge => OAuthHttpError::TooLarge,
            _ => OAuthHttpError::Unavailable,
        }
    }
}

pub struct OAuthResponse {
    pub status: StatusCode,
    pub body: Bytes,
}

impl OAuthResponse {
    pub fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }
}

/// A form body whose values are secrets: `Debug` shows names only.
#[derive(Clone, Default)]
pub struct TokenForm(Vec<(String, SecretValue)>);

impl TokenForm {
    pub fn new() -> TokenForm {
        TokenForm::default()
    }

    pub fn push(&mut self, name: &str, value: &str) {
        self.0
            .push((name.to_owned(), SecretValue::new(value.to_owned())));
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|(name, _)| name.as_str())
    }

    fn encode(&self) -> Bytes {
        let mut serializer = url::form_urlencoded::Serializer::new(String::new());
        for (name, value) in &self.0 {
            serializer.append_pair(name, value.expose());
        }
        Bytes::from(serializer.finish())
    }
}

impl fmt::Debug for TokenForm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.names()).finish()
    }
}

/// The single door of outbound OAuth traffic. Requests that carry client credentials go through
/// a client bound to the origin of the endpoint, and no request follows a redirect.
#[derive(Clone)]
pub struct OAuthHttp {
    clients: HttpClients,
    policy: UrlPolicy,
    egress: Egress,
    limits: OAuthLimits,
}

impl OAuthHttp {
    pub fn new(
        clients: HttpClients,
        policy: UrlPolicy,
        egress: Egress,
        limits: OAuthLimits,
    ) -> OAuthHttp {
        OAuthHttp {
            clients,
            policy,
            egress,
            limits,
        }
    }

    pub fn limits(&self) -> OAuthLimits {
        self.limits
    }

    pub async fn get(&self, purpose: Purpose, url: &Url) -> Result<OAuthResponse, OAuthHttpError> {
        self.send(
            purpose,
            Method::GET,
            url,
            HeaderMap::new(),
            None,
            Bytes::new(),
        )
        .await
    }

    pub async fn post_form(
        &self,
        purpose: Purpose,
        url: &Url,
        headers: HeaderMap,
        form: &TokenForm,
    ) -> Result<OAuthResponse, OAuthHttpError> {
        let content_type = HeaderValue::from_static("application/x-www-form-urlencoded");
        self.send(
            purpose,
            Method::POST,
            url,
            headers,
            Some(content_type),
            form.encode(),
        )
        .await
    }

    pub async fn post_json(
        &self,
        purpose: Purpose,
        url: &Url,
        headers: HeaderMap,
        body: &Value,
    ) -> Result<OAuthResponse, OAuthHttpError> {
        let body = serde_json::to_vec(body).map_err(|_| OAuthHttpError::Unavailable)?;
        self.send(
            purpose,
            Method::POST,
            url,
            headers,
            Some(HeaderValue::from_static("application/json")),
            Bytes::from(body),
        )
        .await
    }

    async fn send(
        &self,
        purpose: Purpose,
        method: Method,
        url: &Url,
        headers: HeaderMap,
        content_type: Option<HeaderValue>,
        body: Bytes,
    ) -> Result<OAuthResponse, OAuthHttpError> {
        self.policy
            .check_url(url)
            .map_err(|_| OAuthHttpError::Blocked)?;
        let origin = PoolKey::origin_of(url).ok_or(OAuthHttpError::Blocked)?;
        let client = self
            .clients
            .client_with(
                PoolKey {
                    purpose: purpose.label().to_owned(),
                    origin,
                    tls: TlsProfile::Default,
                    credential: purpose
                        .carries_credentials()
                        .then(|| purpose.label().to_owned()),
                },
                self.policy.clone(),
                ClientTimeouts {
                    connect: self.limits.connect_timeout,
                    total: Some(self.limits.timeout),
                },
                self.egress,
            )
            .map_err(|e| OAuthHttpError::of(&e))?;
        let mut request = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .header(header::ACCEPT, "application/json")
            .body(body)
            .map_err(|_| OAuthHttpError::Unavailable)?;
        request.headers_mut().extend(headers);
        if let Some(content_type) = content_type {
            request
                .headers_mut()
                .insert(header::CONTENT_TYPE, content_type);
        }
        let response = client
            .send(request)
            .await
            .map_err(|e| OAuthHttpError::of(&e))?;
        let status = response.status;
        let body = response
            .bytes_limited(self.limits.max_body_bytes)
            .await
            .map_err(|e| OAuthHttpError::of(&e))?;
        Ok(OAuthResponse { status, body })
    }
}

#[derive(Debug, Clone)]
pub struct AccessToken {
    pub value: SecretValue,
    pub expires_at: Timestamp,
    pub scope: Option<String>,
}
