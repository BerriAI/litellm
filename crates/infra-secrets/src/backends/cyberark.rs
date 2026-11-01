//! CyberArk Conjur variable reads: authenticate with the login's API key, then
//! `GET /secrets/<account>/<kind>/<id>` with the base64 access token. Plain REST over
//! `infra-http` (D19).

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::{Method, StatusCode};
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use url::Url;

use super::{
    SessionCache, Transport, check_login_status, check_segment, check_status, env_credential,
    invalidate_session, malformed, sensitive_header, session, url_with_segments, utf8_secret,
};
use crate::CyberArkConfig;

pub const BACKEND: &str = "cyberark";

/// Conjur access tokens are valid for 8 minutes; with the refresh window of
/// `cache::needs_refresh` (60 s) the cached token is replaced after 7.
const TOKEN_LIFETIME: Duration = Duration::from_secs(8 * 60);

pub struct CyberArk {
    url: Url,
    account: String,
    login: String,
    api_key: SecretValue,
    token: SessionCache,
}

impl CyberArk {
    /// Resolves the API key reference (`secret://env/<VAR>` only).
    pub fn new(cfg: &CyberArkConfig) -> Result<Self, SecretError> {
        check_segment(BACKEND, &cfg.account)?;
        check_segment(BACKEND, &cfg.login)?;
        if cfg.url.cannot_be_a_base() {
            return Err(malformed(BACKEND, "endpoint cannot carry a path"));
        }
        Ok(Self {
            url: cfg.url.clone(),
            account: cfg.account.clone(),
            login: cfg.login.clone(),
            api_key: env_credential(&cfg.api_key)?,
            token: SessionCache::new(),
        })
    }

    /// Reads the variable `<kind>/<id>` of `account`, which must be the configured account (the
    /// access token is only valid for it). A 401 means the cached token was
    /// rejected: authenticate again and retry once; a second 401 is a denial.
    pub async fn read(
        &self,
        transport: &Transport,
        account: &str,
        kind: &str,
        id: &str,
    ) -> Result<SecretValue, SecretError> {
        if account != self.account {
            return Err(malformed(
                BACKEND,
                "reference account is not the configured account",
            ));
        }
        check_segment(BACKEND, kind)?;
        check_segment(BACKEND, id)?;
        let url = url_with_segments(BACKEND, &self.url, ["secrets", &self.account, kind, id])?;
        let mut token = self.access_token(transport).await?;
        let (mut status, mut body) = self.get(transport, &url, &token).await?;
        if status == StatusCode::UNAUTHORIZED {
            invalidate_session(&self.token, &token).await;
            token = self.access_token(transport).await?;
            (status, body) = self.get(transport, &url, &token).await?;
        }
        check_status(BACKEND, status)?;
        utf8_secret(BACKEND, body.to_vec())
    }

    async fn get(
        &self,
        transport: &Transport,
        url: &Url,
        token: &SecretValue,
    ) -> Result<(StatusCode, Bytes), SecretError> {
        let authorization =
            sensitive_header(BACKEND, &format!("Token token=\"{}\"", token.expose()))?;
        let req = http::Request::builder()
            .method(Method::GET)
            .uri(url.as_str())
            .header("authorization", authorization)
            .body(Bytes::new())
            .map_err(|_| malformed(BACKEND, "request"))?;
        transport.send(BACKEND, req).await
    }

    /// The cached access token (the base64 of the authenticate response), or a new one.
    async fn access_token(&self, transport: &Transport) -> Result<SecretValue, SecretError> {
        self.token
            .get_or_refresh(|| async {
                let (token, lifetime) = self.authenticate(transport).await?;
                Ok(session(token, lifetime))
            })
            .await
    }

    /// `POST /authn/<account>/<login>/authenticate`, body = API key.
    async fn authenticate(
        &self,
        transport: &Transport,
    ) -> Result<(SecretValue, Option<Duration>), SecretError> {
        let url = url_with_segments(
            BACKEND,
            &self.url,
            ["authn", &self.account, &self.login, "authenticate"],
        )?;
        let req = http::Request::builder()
            .method(Method::POST)
            .uri(url.as_str())
            .header("content-type", "text/plain")
            .body(Bytes::from(self.api_key.expose().to_owned()))
            .map_err(|_| malformed(BACKEND, "request"))?;
        let (status, body) = transport.send(BACKEND, req).await?;
        check_login_status(BACKEND, status)?;
        if body.is_empty() {
            return Err(malformed(BACKEND, "authenticate response is empty"));
        }
        Ok((
            SecretValue::new(STANDARD.encode(&body)),
            Some(TOKEN_LIFETIME),
        ))
    }
}
