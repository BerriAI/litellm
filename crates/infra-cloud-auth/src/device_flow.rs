//! OAuth device authorization (RFC 8628), the refresh-token grant and the GitHub Copilot token
//! exchange. Errors name a category and never carry codes, tokens, URLs or response bodies.

use std::future::Future;
use std::time::Duration;

use bytes::Bytes;
use jiff::Timestamp;
use litellm_ports::credentials::{
    OauthExchange, OauthExchangeError, OauthExchangeRequest, OauthExchanger, OauthFlow,
};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use crate::CloudAuthError;
use crate::token_http::{TokenEgress, form_body, form_request, granted_lifetime, token_error};

pub const COPILOT_TOKEN_URL: &str = "https://api.github.com/copilot_internal/v2/token";

const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const DEFAULT_INTERVAL: Duration = Duration::from_secs(5);
const MIN_INTERVAL: Duration = Duration::from_secs(1);
const MAX_INTERVAL: Duration = Duration::from_secs(60);
const SLOW_DOWN_STEP: Duration = Duration::from_secs(5);
const DEFAULT_DEVICE_LIFETIME: Duration = Duration::from_secs(900);
const MAX_DEVICE_LIFETIME: Duration = Duration::from_secs(1800);

#[derive(Clone)]
pub struct DeviceChallenge {
    device_code: SecretValue,
    user_code: SecretValue,
    pub verification_uri: Url,
    pub interval: Duration,
    pub expires_in: Duration,
}

impl DeviceChallenge {
    pub fn user_code(&self) -> &SecretValue {
        &self.user_code
    }
}

impl std::fmt::Debug for DeviceChallenge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceChallenge")
            .field("interval", &self.interval)
            .field("expires_in", &self.expires_in)
            .finish_non_exhaustive()
    }
}

/// The long-lived secret a granted device flow ends in: the refresh token, or the access token
/// when the provider issues no refresh token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshToken(pub SecretValue);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollOutcome {
    Pending,
    SlowDown,
    Granted(RefreshToken),
    Denied,
    Expired,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DeviceFlowError {
    #[error("the user denied the request")]
    Denied,
    #[error("the device code expired")]
    Expired,
    #[error(transparent)]
    Failed(#[from] CloudAuthError),
}

pub struct DeviceFlow {
    egress: TokenEgress,
    device_endpoint: Url,
    token_endpoint: Url,
    client_id: String,
    scopes: Vec<String>,
}

impl std::fmt::Debug for DeviceFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceFlow")
            .field("client_id", &self.client_id)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct DeviceReply {
    device_code: String,
    user_code: String,
    #[serde(alias = "verification_url")]
    verification_uri: String,
    expires_in: Option<u64>,
    interval: Option<u64>,
}

#[derive(Deserialize)]
struct PollReply {
    access_token: Option<String>,
    refresh_token: Option<String>,
    error: Option<String>,
}

impl DeviceFlow {
    pub fn new(
        egress: TokenEgress,
        device_endpoint: Url,
        token_endpoint: Url,
        client_id: String,
        scopes: Vec<String>,
    ) -> Result<DeviceFlow, CloudAuthError> {
        egress.check_endpoint(&device_endpoint)?;
        egress.check_endpoint(&token_endpoint)?;
        Ok(DeviceFlow {
            egress,
            device_endpoint,
            token_endpoint,
            client_id,
            scopes,
        })
    }

    pub async fn start(&self) -> Result<DeviceChallenge, CloudAuthError> {
        let scope = self.scopes.join(" ");
        let mut fields = vec![("client_id", self.client_id.as_str())];
        if !scope.is_empty() {
            fields.push(("scope", scope.as_str()));
        }
        let request = form_request(&self.device_endpoint, None, form_body(&fields))?;
        let reply = self.egress.send("oauth_device", request).await?;
        if !reply.status.is_success() {
            return Err(token_error(&format!(
                "the device endpoint answered {}",
                reply.status.as_u16()
            )));
        }
        let raw: DeviceReply = serde_json::from_slice(&reply.body)
            .map_err(|_| token_error("the device endpoint did not answer with a device code"))?;
        if raw.device_code.is_empty() || raw.user_code.is_empty() {
            return Err(token_error(
                "the device endpoint answered with an empty code",
            ));
        }
        let verification_uri = Url::parse(&raw.verification_uri)
            .ok()
            .filter(|uri| self.egress.check_endpoint(uri).is_ok())
            .ok_or_else(|| token_error("the verification uri is refused by the url policy"))?;
        Ok(DeviceChallenge {
            device_code: SecretValue::new(raw.device_code),
            user_code: SecretValue::new(raw.user_code),
            verification_uri,
            interval: raw
                .interval
                .map_or(DEFAULT_INTERVAL, Duration::from_secs)
                .clamp(MIN_INTERVAL, MAX_INTERVAL),
            expires_in: raw
                .expires_in
                .filter(|seconds| *seconds > 0)
                .map_or(DEFAULT_DEVICE_LIFETIME, Duration::from_secs)
                .min(MAX_DEVICE_LIFETIME),
        })
    }

    pub async fn poll(&self, challenge: &DeviceChallenge) -> Result<PollOutcome, CloudAuthError> {
        let request = form_request(
            &self.token_endpoint,
            None,
            form_body(&[
                ("grant_type", DEVICE_GRANT),
                ("device_code", challenge.device_code.expose()),
                ("client_id", self.client_id.as_str()),
            ]),
        )?;
        let reply = self.egress.send("oauth_device", request).await?;
        let parsed: Option<PollReply> = serde_json::from_slice(&reply.body).ok();
        let Some(parsed) = parsed else {
            return Err(token_error(
                "the token endpoint did not answer the device grant",
            ));
        };
        if let Some(error) = parsed.error {
            return match error.as_str() {
                "authorization_pending" => Ok(PollOutcome::Pending),
                "slow_down" => Ok(PollOutcome::SlowDown),
                "access_denied" => Ok(PollOutcome::Denied),
                "expired_token" => Ok(PollOutcome::Expired),
                _ => Err(token_error("the token endpoint refused the device grant")),
            };
        }
        if !reply.status.is_success() {
            return Err(token_error(&format!(
                "the token endpoint answered {}",
                reply.status.as_u16()
            )));
        }
        let secret = parsed
            .refresh_token
            .filter(|token| !token.is_empty())
            .or(parsed.access_token.filter(|token| !token.is_empty()))
            .ok_or_else(|| token_error("the token endpoint answered with an empty token"))?;
        Ok(PollOutcome::Granted(RefreshToken(SecretValue::new(secret))))
    }

    pub async fn await_grant<S, F>(
        &self,
        challenge: &DeviceChallenge,
        sleep: S,
    ) -> Result<RefreshToken, DeviceFlowError>
    where
        S: Fn(Duration) -> F,
        F: Future<Output = ()>,
    {
        let mut interval = challenge.interval;
        let mut waited = Duration::ZERO;
        loop {
            if waited >= challenge.expires_in {
                return Err(DeviceFlowError::Expired);
            }
            sleep(interval).await;
            waited += interval;
            match self.poll(challenge).await? {
                PollOutcome::Pending => {}
                PollOutcome::SlowDown => {
                    interval = (interval + SLOW_DOWN_STEP).min(MAX_INTERVAL);
                }
                PollOutcome::Granted(token) => return Ok(token),
                PollOutcome::Denied => return Err(DeviceFlowError::Denied),
                PollOutcome::Expired => return Err(DeviceFlowError::Expired),
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopilotToken {
    pub token: SecretValue,
    pub expires_at: Option<Timestamp>,
}

#[derive(Debug)]
pub enum CopilotExchangeError {
    Rejected,
    Failed(CloudAuthError),
}

pub struct CopilotTokenExchange {
    egress: TokenEgress,
    endpoint: Url,
}

impl std::fmt::Debug for CopilotTokenExchange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopilotTokenExchange")
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct CopilotReply {
    token: String,
    expires_at: Option<i64>,
}

impl CopilotTokenExchange {
    pub fn new(egress: TokenEgress, endpoint: Url) -> Result<CopilotTokenExchange, CloudAuthError> {
        egress.check_endpoint(&endpoint)?;
        Ok(CopilotTokenExchange { egress, endpoint })
    }

    pub async fn exchange(
        &self,
        github_token: &SecretValue,
    ) -> Result<CopilotToken, CopilotExchangeError> {
        let request = http::Request::get(self.endpoint.as_str())
            .header(http::header::ACCEPT, "application/json")
            .header(
                http::header::AUTHORIZATION,
                format!("token {}", github_token.expose()),
            )
            .header("editor-version", "vscode/1.85.1")
            .header("editor-plugin-version", "copilot/1.155.0")
            .header(http::header::USER_AGENT, "GithubCopilot/1.155.0")
            .body(Bytes::new())
            .map_err(|_| {
                CopilotExchangeError::Failed(token_error("the token request cannot be built"))
            })?;
        let reply = self
            .egress
            .send("github_copilot", request)
            .await
            .map_err(CopilotExchangeError::Failed)?;
        if matches!(reply.status.as_u16(), 401 | 403 | 404) {
            return Err(CopilotExchangeError::Rejected);
        }
        if !reply.status.is_success() {
            return Err(CopilotExchangeError::Failed(token_error(&format!(
                "the token endpoint answered {}",
                reply.status.as_u16()
            ))));
        }
        let parsed: CopilotReply = serde_json::from_slice(&reply.body).map_err(|_| {
            CopilotExchangeError::Failed(token_error(
                "the token endpoint did not answer with a token",
            ))
        })?;
        if parsed.token.is_empty() {
            return Err(CopilotExchangeError::Failed(token_error(
                "the token endpoint answered with an empty token",
            )));
        }
        Ok(CopilotToken {
            token: SecretValue::new(parsed.token),
            expires_at: parsed
                .expires_at
                .and_then(|seconds| Timestamp::from_second(seconds).ok()),
        })
    }
}

#[derive(Deserialize)]
struct RefreshReply {
    access_token: Option<String>,
    refresh_token: Option<String>,
    expires_in: Option<u64>,
    error: Option<String>,
}

/// Turns the refresh token of an `oauth_device` credential into an access token.
pub struct OauthTokenExchange {
    egress: TokenEgress,
    copilot: CopilotTokenExchange,
}

impl std::fmt::Debug for OauthTokenExchange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OauthTokenExchange").finish_non_exhaustive()
    }
}

impl OauthTokenExchange {
    pub fn new(egress: TokenEgress, copilot: CopilotTokenExchange) -> OauthTokenExchange {
        OauthTokenExchange { egress, copilot }
    }

    async fn refresh(
        &self,
        request: &OauthExchangeRequest,
    ) -> Result<OauthExchange, OauthExchangeError> {
        let scope = request.scopes.join(" ");
        let mut fields = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", request.refresh_token.expose()),
            ("client_id", request.client_id.as_str()),
        ];
        if !scope.is_empty() {
            fields.push(("scope", scope.as_str()));
        }
        let built =
            form_request(&request.token_endpoint, None, form_body(&fields)).map_err(unavailable)?;
        let reply = self
            .egress
            .send("oauth_device", built)
            .await
            .map_err(unavailable)?;
        let parsed: Option<RefreshReply> = serde_json::from_slice(&reply.body).ok();
        if let Some(RefreshReply {
            error: Some(error), ..
        }) = &parsed
        {
            return Err(if error == "invalid_grant" {
                OauthExchangeError::InvalidGrant
            } else {
                OauthExchangeError::Unavailable("the token endpoint refused the refresh".to_owned())
            });
        }
        if !reply.status.is_success() {
            return Err(OauthExchangeError::Unavailable(format!(
                "the token endpoint answered {}",
                reply.status.as_u16()
            )));
        }
        let Some(RefreshReply {
            access_token: Some(access_token),
            refresh_token: rotated,
            expires_in,
            ..
        }) = parsed.filter(|p| p.access_token.as_deref().is_some_and(|t| !t.is_empty()))
        else {
            return Err(OauthExchangeError::Unavailable(
                "the token endpoint did not answer with a token".to_owned(),
            ));
        };
        let expires_at = reply
            .issued_at
            .checked_add(granted_lifetime(expires_in))
            .ok();
        Ok(OauthExchange {
            access_token: SecretValue::new(access_token),
            expires_at,
            rotated_refresh_token: rotated
                .filter(|token| !token.is_empty())
                .map(SecretValue::new),
        })
    }

    async fn copilot(
        &self,
        request: &OauthExchangeRequest,
    ) -> Result<OauthExchange, OauthExchangeError> {
        match self.copilot.exchange(&request.refresh_token).await {
            Ok(token) => Ok(OauthExchange {
                access_token: token.token,
                expires_at: token.expires_at,
                rotated_refresh_token: None,
            }),
            Err(CopilotExchangeError::Rejected) => Err(OauthExchangeError::InvalidGrant),
            Err(CopilotExchangeError::Failed(error)) => Err(unavailable(error)),
        }
    }
}

fn unavailable(error: CloudAuthError) -> OauthExchangeError {
    OauthExchangeError::Unavailable(error.to_string())
}

impl OauthExchanger for OauthTokenExchange {
    async fn exchange(
        &self,
        request: &OauthExchangeRequest,
    ) -> Result<OauthExchange, OauthExchangeError> {
        match request.flow {
            OauthFlow::Standard => self.refresh(request).await,
            OauthFlow::GithubCopilot => self.copilot(request).await,
        }
    }
}
