//! The token request shared by the OAuth-style providers: one form POST through the outbound
//! client, the answer reduced to an access token and its lifetime. Errors name a category and
//! never carry the URL, the request body or the response body.

use bytes::Bytes;
use jiff::{SignedDuration, Timestamp};
use std::sync::Arc;

use litellm_infra_http::{
    Egress, HttpClients, HttpError, PoolKey, TlsProfile, TrustRoots, UrlPolicy,
};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use crate::CloudAuthError;
use crate::cache::Fetched;

const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const DEFAULT_LIFETIME: SignedDuration = SignedDuration::from_secs(300);
const MAX_LIFETIME: SignedDuration = SignedDuration::from_hours(24);

/// Where token requests may go. Plain `http` is accepted only when `policy` names private
/// networks, which is the operator's statement that the path to them is trusted.
#[derive(Clone)]
pub struct TokenEgress {
    http: HttpClients,
    policy: UrlPolicy,
    egress: Egress,
    tls: TlsProfile,
}

impl std::fmt::Debug for TokenEgress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenEgress")
            .field("policy", &self.policy)
            .field("egress", &self.egress)
            .finish_non_exhaustive()
    }
}

impl TokenEgress {
    pub fn new(http: HttpClients, policy: UrlPolicy, egress: Egress) -> TokenEgress {
        TokenEgress {
            http,
            policy,
            egress,
            tls: TlsProfile::Default,
        }
    }

    /// This egress with `roots` added to the platform roots for its token endpoints.
    pub fn with_trust_roots(mut self, roots: Arc<TrustRoots>) -> TokenEgress {
        self.tls = TlsProfile::ExtraRoots(roots);
        self
    }

    pub(crate) fn check_endpoint(&self, endpoint: &Url) -> Result<(), CloudAuthError> {
        let secure = endpoint.scheme() == "https"
            || (endpoint.scheme() == "http" && !self.policy.allow_private.is_empty());
        if !secure {
            return Err(token_error("the token endpoint must use https"));
        }
        self.policy
            .check_url(endpoint)
            .map_err(|_| token_error("the token endpoint is refused by the url policy"))
    }

    pub(crate) async fn send(
        &self,
        purpose: &str,
        request: http::Request<Bytes>,
    ) -> Result<TokenReply, CloudAuthError> {
        let url = Url::parse(&request.uri().to_string())
            .map_err(|_| token_error("the token endpoint is not a url"))?;
        self.check_endpoint(&url)?;
        let origin = PoolKey::origin_of(&url)
            .ok_or_else(|| token_error("the token endpoint has no host or port"))?;
        let key = PoolKey {
            purpose: purpose.to_owned(),
            origin,
            tls: self.tls.clone(),
            credential: Some(purpose.to_owned()),
        };
        let client = self
            .http
            .client_with(
                key,
                self.policy.clone(),
                litellm_infra_http::ClientTimeouts {
                    connect: std::time::Duration::from_secs(10),
                    total: Some(std::time::Duration::from_secs(30)),
                },
                self.egress,
            )
            .map_err(transport_error)?;
        let issued_at = Timestamp::now();
        let response = client.send(request).await.map_err(transport_error)?;
        let status = response.status;
        let body = response
            .bytes_limited(MAX_RESPONSE_BYTES)
            .await
            .map_err(transport_error)?;
        Ok(TokenReply {
            status,
            body,
            issued_at,
        })
    }

    pub(crate) async fn fetch(
        &self,
        purpose: &str,
        request: http::Request<Bytes>,
    ) -> Result<Fetched<SecretValue>, CloudAuthError> {
        let TokenReply {
            status,
            body,
            issued_at,
        } = self.send(purpose, request).await?;
        require_success(status)?;
        let granted: Granted = serde_json::from_slice(&body)
            .map_err(|_| token_error("the token endpoint did not answer with a token"))?;
        if granted.access_token.is_empty() {
            return Err(token_error(
                "the token endpoint answered with an empty token",
            ));
        }
        let lifetime = granted_lifetime(granted.expires_in);
        Ok(Fetched {
            value: SecretValue::new(granted.access_token),
            issued_at,
            expires_at: issued_at.checked_add(lifetime).ok(),
        })
    }
}

impl TokenEgress {
    /// `fetch` for a token endpoint that names the expiry as a millisecond epoch, `expires_at`.
    pub(crate) async fn fetch_expiring_at(
        &self,
        purpose: &str,
        request: http::Request<Bytes>,
    ) -> Result<Fetched<SecretValue>, CloudAuthError> {
        let TokenReply {
            status,
            body,
            issued_at,
        } = self.send(purpose, request).await?;
        require_success(status)?;
        let granted: GrantedAt = serde_json::from_slice(&body)
            .map_err(|_| token_error("the token endpoint did not answer with a token"))?;
        if granted.access_token.is_empty() {
            return Err(token_error(
                "the token endpoint answered with an empty token",
            ));
        }
        Ok(Fetched {
            value: SecretValue::new(granted.access_token),
            issued_at,
            expires_at: expiry_of(issued_at, granted.expires_at)?,
        })
    }
}

pub(crate) fn require_success(status: http::StatusCode) -> Result<(), CloudAuthError> {
    if status.is_success() {
        return Ok(());
    }
    Err(token_error(&format!(
        "the token endpoint answered {}",
        status.as_u16()
    )))
}

pub(crate) struct TokenReply {
    pub(crate) status: http::StatusCode,
    pub(crate) body: Bytes,
    pub(crate) issued_at: Timestamp,
}

#[derive(Deserialize)]
struct GrantedAt {
    #[serde(alias = "tok")]
    access_token: String,
    #[serde(alias = "exp")]
    expires_at: Option<u64>,
}

#[derive(Deserialize)]
struct Granted {
    access_token: String,
    expires_in: Option<u64>,
}

fn expiry_of(
    issued_at: Timestamp,
    expires_at_millis: Option<u64>,
) -> Result<Option<Timestamp>, CloudAuthError> {
    let latest = issued_at.checked_add(MAX_LIFETIME).ok();
    let Some(millis) = expires_at_millis else {
        return Ok(issued_at.checked_add(DEFAULT_LIFETIME).ok());
    };
    let expires_at = i64::try_from(millis)
        .ok()
        .and_then(|millis| Timestamp::from_millisecond(millis).ok())
        .filter(|at| *at > issued_at)
        .ok_or_else(|| token_error("the token endpoint answered with an expired token"))?;
    Ok(Some(
        latest.map_or(expires_at, |latest| expires_at.min(latest)),
    ))
}

pub(crate) fn granted_lifetime(expires_in: Option<u64>) -> SignedDuration {
    expires_in
        .filter(|seconds| *seconds > 0)
        .and_then(|seconds| i64::try_from(seconds).ok())
        .map_or(DEFAULT_LIFETIME, SignedDuration::from_secs)
        .min(MAX_LIFETIME)
}

pub(crate) fn token_error(message: &str) -> CloudAuthError {
    CloudAuthError::Token(message.to_owned())
}

fn transport_error(error: HttpError) -> CloudAuthError {
    token_error(match error {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } => {
            "the token endpoint is refused by the url policy"
        }
        HttpError::Timeout => "the token endpoint timed out",
        HttpError::BodyTooLarge { .. } => "the token endpoint answered with an oversized body",
        _ => "the token endpoint is unreachable",
    })
}

pub(crate) fn form_body(fields: &[(&str, &str)]) -> Bytes {
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for (name, value) in fields {
        serializer.append_pair(name, value);
    }
    Bytes::from(serializer.finish())
}

pub(crate) fn json_request(
    endpoint: &Url,
    body: &serde_json::Value,
) -> Result<http::Request<Bytes>, CloudAuthError> {
    let body =
        serde_json::to_vec(body).map_err(|_| token_error("the token request cannot be built"))?;
    http::Request::post(endpoint.as_str())
        .header(http::header::CONTENT_TYPE, "application/json")
        .header(http::header::ACCEPT, "application/json")
        .body(Bytes::from(body))
        .map_err(|_| token_error("the token request cannot be built"))
}

pub(crate) fn form_request(
    endpoint: &Url,
    authorization: Option<String>,
    body: Bytes,
) -> Result<http::Request<Bytes>, CloudAuthError> {
    let mut builder = http::Request::post(endpoint.as_str())
        .header(
            http::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .header(http::header::ACCEPT, "application/json");
    if let Some(value) = authorization {
        builder = builder.header(http::header::AUTHORIZATION, value);
    }
    builder
        .body(body)
        .map_err(|_| token_error("the token request cannot be built"))
}
