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
use crate::token_http::{
    TokenEgress, form_body, form_request, granted_lifetime, json_request, token_error,
};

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

/// The [`OauthExchanger`]: trades a refresh token (RFC 6749 section 6) or, for GitHub Copilot, a
/// GitHub token for an access token.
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

impl DeviceChallenge {
    /// The device code, for a caller that must keep the flow across requests (sealed, never
    /// logged).
    pub fn device_code(&self) -> &SecretValue {
        &self.device_code
    }

    /// A challenge rebuilt from what [`DeviceChallenge::device_code`] and the public fields gave.
    pub fn restore(
        device_code: SecretValue,
        verification_uri: Url,
        interval: Duration,
        expires_in: Duration,
    ) -> DeviceChallenge {
        DeviceChallenge {
            device_code,
            user_code: SecretValue::new(String::new()),
            verification_uri,
            interval,
            expires_in,
        }
    }
}

const GITHUB_USER_URL: &str = "https://api.github.com/user";

/// The login name of a GitHub token's account.
pub struct GithubIdentity {
    egress: TokenEgress,
    endpoint: Url,
}

impl std::fmt::Debug for GithubIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GithubIdentity").finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct GithubUser {
    login: String,
}

impl GithubIdentity {
    pub fn new(egress: TokenEgress, endpoint: Url) -> Result<GithubIdentity, CloudAuthError> {
        egress.check_endpoint(&endpoint)?;
        Ok(GithubIdentity { egress, endpoint })
    }

    /// The endpoint GitHub serves the account at.
    pub fn github_url() -> Result<Url, CloudAuthError> {
        Url::parse(GITHUB_USER_URL)
            .map_err(|_| token_error("the GitHub user endpoint is not a url"))
    }

    /// `None` when GitHub does not answer a login: the connection still works without it.
    pub async fn login(&self, github_token: &SecretValue) -> Option<String> {
        let request = http::Request::get(self.endpoint.as_str())
            .header(http::header::ACCEPT, "application/json")
            .header(
                http::header::AUTHORIZATION,
                format!("token {}", github_token.expose()),
            )
            .header(http::header::USER_AGENT, "litellm-gateway")
            .body(Bytes::new())
            .ok()?;
        let reply = self.egress.send("github_user", request).await.ok()?;
        if !reply.status.is_success() {
            return None;
        }
        serde_json::from_slice::<GithubUser>(&reply.body)
            .ok()
            .map(|user| user.login)
            .filter(|login| !login.is_empty())
    }
}

/// The GitHub Copilot connection of a user: the device flow, the seat check and the account's
/// login, as the personal flow the management API drives.
pub struct GithubPersonalFlow {
    device: DeviceFlow,
    seat: CopilotTokenExchange,
    identity: Option<GithubIdentity>,
    host: String,
}

impl GithubPersonalFlow {
    pub fn new(
        device: DeviceFlow,
        seat: CopilotTokenExchange,
        identity: Option<GithubIdentity>,
        host: String,
    ) -> GithubPersonalFlow {
        GithubPersonalFlow {
            device,
            seat,
            identity,
            host,
        }
    }
}

impl litellm_ports::provider_connections::PersonalFlow for GithubPersonalFlow {
    fn host(&self) -> &str {
        &self.host
    }

    fn start(
        &self,
    ) -> futures_util::future::BoxFuture<
        '_,
        Result<
            litellm_ports::provider_connections::FlowStart,
            litellm_ports::provider_connections::FlowError,
        >,
    > {
        Box::pin(async move {
            let challenge = self.device.start().await.map_err(|error| {
                litellm_ports::provider_connections::FlowError::Provider(error.to_string())
            })?;
            Ok(litellm_ports::provider_connections::FlowStart {
                user_code: challenge.user_code().expose().to_owned(),
                verification_uri: challenge.verification_uri.to_string(),
                interval_s: challenge.interval.as_secs(),
                expires_in_s: challenge.expires_in.as_secs(),
                host: self.host.clone(),
                device_code: challenge.device_code().clone(),
            })
        })
    }

    fn poll<'a>(
        &'a self,
        resume: &'a litellm_ports::provider_connections::FlowResume,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<
            litellm_ports::provider_connections::FlowPoll,
            litellm_ports::provider_connections::FlowError,
        >,
    > {
        use litellm_ports::provider_connections::{FlowError, FlowPoll};
        Box::pin(async move {
            let uri = Url::parse(&resume.verification_uri)
                .map_err(|_| FlowError::Provider("the flow handle is unusable".to_owned()))?;
            let challenge = DeviceChallenge::restore(
                resume.device_code.clone(),
                uri,
                Duration::from_secs(resume.interval_s),
                Duration::from_secs(resume.expires_in_s),
            );
            match self
                .device
                .poll(&challenge)
                .await
                .map_err(|error| FlowError::Provider(error.to_string()))?
            {
                PollOutcome::Pending => Ok(FlowPoll::Pending),
                PollOutcome::SlowDown => Ok(FlowPoll::SlowDown),
                PollOutcome::Denied => Ok(FlowPoll::Denied),
                PollOutcome::Expired => Ok(FlowPoll::Expired),
                PollOutcome::Granted(RefreshToken(token)) => {
                    match self.seat.exchange(&token).await {
                        Err(CopilotExchangeError::Rejected) => Ok(FlowPoll::NoCopilotSeat),
                        Err(CopilotExchangeError::Failed(error)) => {
                            Err(FlowError::Provider(error.to_string()))
                        }
                        Ok(_) => {
                            let login = match &self.identity {
                                Some(identity) => identity.login(&token).await,
                                None => None,
                            };
                            Ok(FlowPoll::Granted { token, login })
                        }
                    }
                }
            }
        })
    }
}

const CHATGPT_USER_CODE_PATH: &str = "/api/accounts/deviceauth/usercode";
const CHATGPT_DEVICE_TOKEN_PATH: &str = "/api/accounts/deviceauth/token";
const CHATGPT_VERIFY_PATH: &str = "/codex/device";
const CHATGPT_CALLBACK_PATH: &str = "/deviceauth/callback";
/// The token path a ChatGPT credential's `token_endpoint` must have; the device endpoints are
/// on the same origin.
pub const CHATGPT_TOKEN_PATH: &str = "/oauth/token";

#[derive(Deserialize)]
struct ChatgptUserCode {
    device_auth_id: String,
    #[serde(alias = "usercode")]
    user_code: String,
    interval: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ChatgptAuthorization {
    authorization_code: String,
    code_verifier: String,
}

#[derive(Deserialize)]
struct ChatgptTokens {
    refresh_token: Option<String>,
}

/// What a ChatGPT poll needs besides the user's approval, carried as the flow's opaque device
/// code inside the sealed flow handle.
#[derive(serde::Serialize, Deserialize)]
struct ChatgptDeviceCode {
    device_auth_id: String,
    user_code: String,
}

/// The ChatGPT subscription connection of a user (design §7.3.5, user ruling 28 of 2026-12-04):
/// OpenAI's device authorization (user code, then an authorization code with a PKCE verifier the
/// device endpoint hands back), exchanged at the token endpoint for the refresh token that is
/// stored. Built from a `per_user_oauth` credential's settings; every endpoint is on the token
/// endpoint's origin.
pub struct ChatgptPersonalFlow {
    egress: TokenEgress,
    token_endpoint: Url,
    client_id: String,
    host: String,
}

impl std::fmt::Debug for ChatgptPersonalFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatgptPersonalFlow")
            .field("host", &self.host)
            .finish_non_exhaustive()
    }
}

impl ChatgptPersonalFlow {
    pub fn new(
        egress: TokenEgress,
        token_endpoint: Url,
        client_id: String,
    ) -> Result<ChatgptPersonalFlow, CloudAuthError> {
        if token_endpoint.path() != CHATGPT_TOKEN_PATH || client_id.is_empty() {
            return Err(token_error("the ChatGPT device flow is not configured"));
        }
        egress.check_endpoint(&token_endpoint)?;
        let host = token_endpoint
            .host_str()
            .ok_or_else(|| token_error("the token endpoint has no host"))?
            .to_owned();
        Ok(ChatgptPersonalFlow {
            egress,
            token_endpoint,
            client_id,
            host,
        })
    }

    fn on_origin(&self, path: &str) -> Url {
        let mut url = self.token_endpoint.clone();
        url.set_path(path);
        url.set_query(None);
        url
    }

    async fn user_code(&self) -> Result<(ChatgptDeviceCode, Duration), CloudAuthError> {
        let request = json_request(
            &self.on_origin(CHATGPT_USER_CODE_PATH),
            &serde_json::json!({ "client_id": self.client_id }),
        )?;
        let reply = self.egress.send("chatgpt", request).await?;
        if !reply.status.is_success() {
            return Err(token_error(&format!(
                "the device endpoint answered {}",
                reply.status.as_u16()
            )));
        }
        let raw: ChatgptUserCode = serde_json::from_slice(&reply.body)
            .map_err(|_| token_error("the device endpoint did not answer with a user code"))?;
        if raw.device_auth_id.is_empty() || raw.user_code.is_empty() {
            return Err(token_error(
                "the device endpoint answered with an empty code",
            ));
        }
        let interval = match raw.interval {
            Some(serde_json::Value::Number(n)) => n.as_u64(),
            Some(serde_json::Value::String(s)) => s.parse().ok(),
            _ => None,
        }
        .map_or(DEFAULT_INTERVAL, Duration::from_secs)
        .clamp(MIN_INTERVAL, MAX_INTERVAL);
        Ok((
            ChatgptDeviceCode {
                device_auth_id: raw.device_auth_id,
                user_code: raw.user_code,
            },
            interval,
        ))
    }

    /// The device endpoint's answer: `None` while the user has not approved (403 and 404).
    async fn authorization(
        &self,
        code: &ChatgptDeviceCode,
    ) -> Result<Option<ChatgptAuthorization>, CloudAuthError> {
        let request = json_request(
            &self.on_origin(CHATGPT_DEVICE_TOKEN_PATH),
            &serde_json::json!({
                "device_auth_id": code.device_auth_id,
                "user_code": code.user_code,
            }),
        )?;
        let reply = self.egress.send("chatgpt", request).await?;
        if matches!(reply.status.as_u16(), 403 | 404) {
            return Ok(None);
        }
        if !reply.status.is_success() {
            return Err(token_error(&format!(
                "the device endpoint answered {}",
                reply.status.as_u16()
            )));
        }
        let granted: ChatgptAuthorization = serde_json::from_slice(&reply.body).map_err(|_| {
            token_error("the device endpoint did not answer with an authorization code")
        })?;
        if granted.authorization_code.is_empty() || granted.code_verifier.is_empty() {
            return Err(token_error(
                "the device endpoint answered with an empty authorization code",
            ));
        }
        Ok(Some(granted))
    }

    async fn refresh_token(
        &self,
        granted: &ChatgptAuthorization,
    ) -> Result<SecretValue, CloudAuthError> {
        let redirect = self.on_origin(CHATGPT_CALLBACK_PATH);
        let request = form_request(
            &self.token_endpoint,
            None,
            form_body(&[
                ("grant_type", "authorization_code"),
                ("code", granted.authorization_code.as_str()),
                ("redirect_uri", redirect.as_str()),
                ("client_id", self.client_id.as_str()),
                ("code_verifier", granted.code_verifier.as_str()),
            ]),
        )?;
        let reply = self.egress.send("chatgpt", request).await?;
        if !reply.status.is_success() {
            return Err(token_error(&format!(
                "the token endpoint answered {}",
                reply.status.as_u16()
            )));
        }
        let tokens: ChatgptTokens = serde_json::from_slice(&reply.body)
            .map_err(|_| token_error("the token endpoint did not answer with tokens"))?;
        tokens
            .refresh_token
            .filter(|token| !token.is_empty())
            .map(SecretValue::new)
            .ok_or_else(|| token_error("the token endpoint answered without a refresh token"))
    }
}

impl litellm_ports::provider_connections::PersonalFlow for ChatgptPersonalFlow {
    fn host(&self) -> &str {
        &self.host
    }

    fn start(
        &self,
    ) -> futures_util::future::BoxFuture<
        '_,
        Result<
            litellm_ports::provider_connections::FlowStart,
            litellm_ports::provider_connections::FlowError,
        >,
    > {
        use litellm_ports::provider_connections::{FlowError, FlowStart};
        Box::pin(async move {
            let (code, interval) = self
                .user_code()
                .await
                .map_err(|error| FlowError::Provider(error.to_string()))?;
            let user_code = code.user_code.clone();
            let device_code = serde_json::to_string(&code)
                .map_err(|_| FlowError::Provider("the device code cannot be kept".to_owned()))?;
            Ok(FlowStart {
                user_code,
                verification_uri: self.on_origin(CHATGPT_VERIFY_PATH).to_string(),
                interval_s: interval.as_secs(),
                expires_in_s: DEFAULT_DEVICE_LIFETIME.as_secs(),
                host: self.host.clone(),
                device_code: SecretValue::new(device_code),
            })
        })
    }

    fn poll<'a>(
        &'a self,
        resume: &'a litellm_ports::provider_connections::FlowResume,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<
            litellm_ports::provider_connections::FlowPoll,
            litellm_ports::provider_connections::FlowError,
        >,
    > {
        use litellm_ports::provider_connections::{FlowError, FlowPoll};
        Box::pin(async move {
            let code: ChatgptDeviceCode = serde_json::from_str(resume.device_code.expose())
                .map_err(|_| FlowError::Provider("the flow handle is unusable".to_owned()))?;
            let Some(granted) = self
                .authorization(&code)
                .await
                .map_err(|error| FlowError::Provider(error.to_string()))?
            else {
                return Ok(FlowPoll::Pending);
            };
            let token = self
                .refresh_token(&granted)
                .await
                .map_err(|error| FlowError::Provider(error.to_string()))?;
            Ok(FlowPoll::Granted { token, login: None })
        })
    }
}

/// OpenAI's auth host (reference `chatgpt/common_utils.py` `CHATGPT_AUTH_BASE`): the only host a
/// ChatGPT connection's device and token endpoints may be on.
pub const CHATGPT_AUTH_HOST: &str = "auth.openai.com";
/// GitHub.com, the default host of a GitHub Copilot connection.
pub const GITHUB_HOST: &str = "github.com";
const GITHUB_API_HOST: &str = "api.github.com";
const GITHUB_TOKEN_PATH: &str = "/login/oauth/access_token";
const GITHUB_DEVICE_PATH: &str = "/login/device/code";
const COPILOT_TOKEN_PATH: &str = "/copilot_internal/v2/token";
const GHE_SUFFIX: &str = ".ghe.com";
const GHE_LABEL_MAX: usize = 63;
const GITHUB_COPILOT: &str = "github_copilot";
const CHATGPT: &str = "chatgpt";

/// An endpoint of a personal connection that is not on its provider's pinned origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the endpoint is not on the provider's pinned origin")]
pub struct UnpinnedEndpoint;

/// The host of an https URL that has no userinfo, explicit port, query or fragment.
fn pinned_host(url: &Url) -> Result<String, UnpinnedEndpoint> {
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(UnpinnedEndpoint);
    }
    match url.host() {
        Some(url::Host::Domain(domain)) => Ok(domain.to_ascii_lowercase()),
        _ => Err(UnpinnedEndpoint),
    }
}

/// `<name>.ghe.com` with one DNS label as the name (reference `github_host.py`).
fn ghe_name(host: &str) -> Option<&str> {
    let name = host.strip_suffix(GHE_SUFFIX)?;
    let bytes = name.as_bytes();
    let edge = |b: &u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    let valid = !name.is_empty()
        && name.len() <= GHE_LABEL_MAX
        && bytes.first().is_some_and(edge)
        && bytes.last().is_some_and(edge)
        && bytes.iter().all(|b| edge(b) || *b == b'-');
    valid.then_some(name)
}

/// The endpoints a GitHub Copilot connection uses, all on GitHub's own origins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GithubEndpoints {
    /// The host the connection is bound to.
    pub host: String,
    pub device: Url,
    pub token: Url,
    pub copilot: Url,
    /// Where the account login is read; GitHub.com only.
    pub user: Option<Url>,
}

/// The only origins a personal connection's device flow and call-time exchange may reach
/// (design §7.3.5, [用户裁定 2026-12-04：ruling 28]): ChatGPT on `auth.openai.com`; GitHub
/// Copilot on GitHub.com (Copilot tokens from `api.github.com`) or on a GHE.com host the operator
/// lists. A credential's settings are written by administrators, so its token endpoint is checked
/// here and a user's token never leaves for another host.
#[derive(Debug, Clone)]
pub struct PersonalOrigins {
    enterprise_hosts: Vec<String>,
    copilot_url: Url,
}

impl PersonalOrigins {
    /// `enterprise_hosts`: the GHE.com hosts (`<name>.ghe.com`) allowed besides GitHub.com;
    /// `copilot_url`: where a GitHub.com token is exchanged, `api.github.com`'s Copilot token
    /// endpoint.
    pub fn new(
        enterprise_hosts: &[String],
        copilot_url: Url,
    ) -> Result<PersonalOrigins, UnpinnedEndpoint> {
        if pinned_host(&copilot_url)? != GITHUB_API_HOST || copilot_url.path() != COPILOT_TOKEN_PATH
        {
            return Err(UnpinnedEndpoint);
        }
        let enterprise_hosts = enterprise_hosts
            .iter()
            .map(|host| {
                let host = host.to_ascii_lowercase();
                ghe_name(&host).ok_or(UnpinnedEndpoint)?;
                Ok(host)
            })
            .collect::<Result<Vec<String>, UnpinnedEndpoint>>()?;
        Ok(PersonalOrigins {
            enterprise_hosts,
            copilot_url,
        })
    }

    /// The host a ChatGPT connection is bound to: the token endpoint must be
    /// `https://auth.openai.com/oauth/token`.
    pub fn chatgpt(&self, token_endpoint: &Url) -> Result<String, UnpinnedEndpoint> {
        let host = pinned_host(token_endpoint)?;
        if host != CHATGPT_AUTH_HOST || token_endpoint.path() != CHATGPT_TOKEN_PATH {
            return Err(UnpinnedEndpoint);
        }
        Ok(host)
    }

    /// The endpoints of a GitHub Copilot connection: the token endpoint must be
    /// `https://<github.com or a listed GHE.com host>/login/oauth/access_token`.
    pub fn github(&self, token_endpoint: &Url) -> Result<GithubEndpoints, UnpinnedEndpoint> {
        let host = pinned_host(token_endpoint)?;
        if token_endpoint.path() != GITHUB_TOKEN_PATH {
            return Err(UnpinnedEndpoint);
        }
        let (copilot, user) = if host == GITHUB_HOST {
            let user = Url::parse(GITHUB_USER_URL).map_err(|_| UnpinnedEndpoint)?;
            (self.copilot_url.clone(), Some(user))
        } else if self.enterprise_hosts.contains(&host) {
            let name = ghe_name(&host).ok_or(UnpinnedEndpoint)?;
            let copilot = Url::parse(&format!(
                "https://api.{name}{GHE_SUFFIX}{COPILOT_TOKEN_PATH}"
            ))
            .map_err(|_| UnpinnedEndpoint)?;
            (copilot, None)
        } else {
            return Err(UnpinnedEndpoint);
        };
        let mut device = token_endpoint.clone();
        device.set_path(GITHUB_DEVICE_PATH);
        Ok(GithubEndpoints {
            host,
            device,
            token: token_endpoint.clone(),
            copilot,
            user,
        })
    }
}

/// What a `per_user_oauth` credential's settings give a connection.
#[derive(Debug, Clone, Copy)]
pub struct PersonalSettings<'a> {
    pub token_endpoint: &'a Url,
    pub client_id: &'a str,
    pub scopes: &'a [String],
}

/// The device flows and call-time exchanges of personal connections, selected by the credential's
/// provider and built only on [`PersonalOrigins`]: an endpoint off its provider's origin is
/// refused before any request is made.
#[derive(Clone)]
pub struct PersonalConnector {
    egress: TokenEgress,
    origins: PersonalOrigins,
}

impl std::fmt::Debug for PersonalConnector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersonalConnector")
            .field("origins", &self.origins)
            .finish_non_exhaustive()
    }
}

fn unpinned(provider: &str) {
    tracing::error!(
        provider,
        "a personal credential's token endpoint is off its provider's pinned origin"
    );
}

impl PersonalConnector {
    pub fn new(egress: TokenEgress, origins: PersonalOrigins) -> PersonalConnector {
        PersonalConnector { egress, origins }
    }

    /// The device flow of a credential of `provider`.
    pub fn flow(
        &self,
        provider: &str,
        settings: PersonalSettings<'_>,
    ) -> Result<
        std::sync::Arc<dyn litellm_ports::provider_connections::PersonalFlow>,
        litellm_ports::provider_connections::FlowError,
    > {
        use litellm_ports::provider_connections::{FlowError, PersonalFlow};
        match provider {
            GITHUB_COPILOT => {
                let pinned = self.origins.github(settings.token_endpoint).map_err(|_| {
                    unpinned(provider);
                    FlowError::NotConfigured
                })?;
                let device = DeviceFlow::new(
                    self.egress.clone(),
                    pinned.device,
                    pinned.token,
                    settings.client_id.to_owned(),
                    settings.scopes.to_vec(),
                )
                .map_err(|_| FlowError::NotConfigured)?;
                let seat = CopilotTokenExchange::new(self.egress.clone(), pinned.copilot)
                    .map_err(|_| FlowError::NotConfigured)?;
                let identity = pinned
                    .user
                    .and_then(|url| GithubIdentity::new(self.egress.clone(), url).ok());
                Ok(
                    std::sync::Arc::new(GithubPersonalFlow::new(
                        device,
                        seat,
                        identity,
                        pinned.host,
                    )) as std::sync::Arc<dyn PersonalFlow>,
                )
            }
            CHATGPT => {
                self.origins.chatgpt(settings.token_endpoint).map_err(|_| {
                    unpinned(provider);
                    FlowError::NotConfigured
                })?;
                ChatgptPersonalFlow::new(
                    self.egress.clone(),
                    settings.token_endpoint.clone(),
                    settings.client_id.to_owned(),
                )
                .map(|flow| std::sync::Arc::new(flow) as std::sync::Arc<dyn PersonalFlow>)
                .map_err(|_| FlowError::NotConfigured)
            }
            _ => Err(FlowError::NotConfigured),
        }
    }

    /// The access token of one call from a connection's stored token. `bound_host` is the host
    /// the connection was made with: a credential whose endpoint now names another host is
    /// [`ExchangeError::Rebound`](litellm_ports::provider_connections::ExchangeError::Rebound) and
    /// nothing is sent.
    pub async fn exchange(
        &self,
        provider: &str,
        settings: PersonalSettings<'_>,
        bound_host: &str,
        token: &SecretValue,
    ) -> Result<
        litellm_ports::provider_connections::AccessGrant,
        litellm_ports::provider_connections::ExchangeError,
    > {
        use litellm_ports::provider_connections::{AccessGrant, ExchangeError};
        let (flow, host, copilot) = match provider {
            GITHUB_COPILOT => {
                let pinned = self.origins.github(settings.token_endpoint).map_err(|_| {
                    unpinned(provider);
                    ExchangeError::NotConfigured
                })?;
                (OauthFlow::GithubCopilot, pinned.host, pinned.copilot)
            }
            CHATGPT => {
                let host = self.origins.chatgpt(settings.token_endpoint).map_err(|_| {
                    unpinned(provider);
                    ExchangeError::NotConfigured
                })?;
                (OauthFlow::Standard, host, self.origins.copilot_url.clone())
            }
            _ => return Err(ExchangeError::NotConfigured),
        };
        if host != bound_host {
            return Err(ExchangeError::Rebound);
        }
        let copilot = CopilotTokenExchange::new(self.egress.clone(), copilot)
            .map_err(|_| ExchangeError::NotConfigured)?;
        let request = OauthExchangeRequest {
            flow,
            token_endpoint: settings.token_endpoint.clone(),
            client_id: settings.client_id.to_owned(),
            scopes: settings.scopes.to_vec(),
            refresh_token: token.clone(),
        };
        match OauthTokenExchange::new(self.egress.clone(), copilot)
            .exchange(&request)
            .await
        {
            Ok(granted) => Ok(AccessGrant {
                access_token: granted.access_token,
                expires_at: granted.expires_at,
                rotated: granted.rotated_refresh_token,
            }),
            Err(OauthExchangeError::InvalidGrant) => Err(ExchangeError::Revoked),
            Err(OauthExchangeError::Unavailable(reason)) => Err(ExchangeError::Unavailable(reason)),
        }
    }
}
