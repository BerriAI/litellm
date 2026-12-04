//! HashiCorp Vault / OpenBao KV v2 reads (`GET /v1/<mount>/data/<path>`), with token, AppRole
//! or TLS-certificate authentication. Plain REST over `infra-http` (D19).

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderValue, Method, StatusCode};
use litellm_infra_http::{ClientIdentity, TlsProfile};
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use super::{
    SessionCache, Transport, check_login_status, check_segment, check_status, env_credential,
    invalidate_session, malformed, sensitive_header, session, url_with_segments,
};
use crate::{VaultAuth, VaultConfig};

pub const BACKEND: &str = "vault";

/// Resolved credentials of a Vault client.
pub enum VaultCredentials {
    /// A pre-issued token; it is sent as is and never refreshed.
    Token(SecretValue),
    /// `POST auth/<mount>/login` with `role_id` and `secret_id`.
    AppRole {
        role_id: String,
        secret_id: SecretValue,
        mount: String,
    },
    /// `POST auth/<mount>/login` over a connection presenting `identity`.
    Cert {
        identity: Arc<ClientIdentity>,
        role: Option<String>,
        mount: String,
    },
}

pub struct Vault {
    addr: Url,
    namespace: Option<HeaderValue>,
    credentials: VaultCredentials,
    session: SessionCache,
}

#[derive(Deserialize)]
struct LoginResponse {
    auth: LoginAuth,
}

#[derive(Deserialize)]
struct LoginAuth {
    client_token: SecretValue,
    #[serde(default)]
    lease_duration: u64,
}

#[derive(Deserialize)]
struct ReadResponse {
    data: ReadData,
}

#[derive(Deserialize)]
struct ReadData {
    data: Option<serde_json::Map<String, serde_json::Value>>,
}

impl Vault {
    /// Resolves the configured credential references (`secret://env/<VAR>` only) and, for
    /// certificate login, loads the client certificate chain and key.
    pub fn new(cfg: &VaultConfig) -> Result<Self, SecretError> {
        let credentials = match &cfg.auth {
            VaultAuth::Token { token } => VaultCredentials::Token(env_credential(token)?),
            VaultAuth::AppRole {
                role_id,
                secret_id,
                mount,
            } => VaultCredentials::AppRole {
                role_id: role_id.clone(),
                secret_id: env_credential(secret_id)?,
                mount: mount.clone(),
            },
            VaultAuth::Cert {
                cert_pem_path,
                key,
                role,
                mount,
            } => {
                let key = env_credential(key)?;
                let chain = std::fs::read(cert_pem_path)
                    .map_err(|_| malformed(BACKEND, "cannot read client certificate"))?;
                let identity = ClientIdentity::from_pem(&chain, &key)
                    .map_err(|_| malformed(BACKEND, "invalid client certificate or key"))?;
                VaultCredentials::Cert {
                    identity: Arc::new(identity),
                    role: role.clone(),
                    mount: mount.clone(),
                }
            }
        };
        Self::with_credentials(cfg.addr.clone(), cfg.namespace.as_deref(), credentials)
    }

    pub fn with_credentials(
        addr: Url,
        namespace: Option<&str>,
        credentials: VaultCredentials,
    ) -> Result<Self, SecretError> {
        let namespace = namespace
            .map(|ns| {
                HeaderValue::from_str(ns).map_err(|_| malformed(BACKEND, "invalid namespace"))
            })
            .transpose()?;
        if addr.cannot_be_a_base() {
            return Err(malformed(BACKEND, "endpoint cannot carry a path"));
        }
        Ok(Self {
            addr,
            namespace,
            credentials,
            session: SessionCache::new(),
        })
    }

    /// Reads `field` of the KV v2 secret at `<mount>/<path>`: a missing path or field is
    /// `NotFound`, a field that is not a string is `Malformed`.
    pub async fn read(
        &self,
        transport: &Transport,
        mount: &str,
        path: &str,
        field: &str,
    ) -> Result<SecretValue, SecretError> {
        check_segment(BACKEND, mount)?;
        let mut segments = vec!["v1", mount, "data"];
        for segment in path.split('/') {
            check_segment(BACKEND, segment)?;
            segments.push(segment);
        }
        let url = url_with_segments(BACKEND, &self.addr, segments)?;
        let token = self.session_token(transport).await?;
        let (mut status, mut body) = self.get(transport, &url, &token).await?;
        // A login session can be revoked before its lease ends: log in again and retry once.
        // A static token has nothing to renew.
        if status == StatusCode::FORBIDDEN
            && !matches!(self.credentials, VaultCredentials::Token(_))
        {
            invalidate_session(&self.session, &token).await;
            let token = self.session_token(transport).await?;
            (status, body) = self.get(transport, &url, &token).await?;
        }
        check_status(BACKEND, status)?;
        let response: ReadResponse =
            serde_json::from_slice(&body).map_err(|_| malformed(BACKEND, "read response"))?;
        match response.data.data.and_then(|mut data| data.remove(field)) {
            None => Err(SecretError::NotFound),
            Some(serde_json::Value::String(value)) => Ok(SecretValue::new(value)),
            Some(_) => Err(malformed(BACKEND, "field is not a string")),
        }
    }

    async fn get(
        &self,
        transport: &Transport,
        url: &Url,
        token: &SecretValue,
    ) -> Result<(StatusCode, Bytes), SecretError> {
        let req = self.request(Method::GET, url, Some(token), Bytes::new())?;
        transport.send(BACKEND, req).await
    }

    pub(crate) fn addr(&self) -> &Url {
        &self.addr
    }

    pub(crate) async fn session_token(
        &self,
        transport: &Transport,
    ) -> Result<SecretValue, SecretError> {
        match &self.credentials {
            VaultCredentials::Token(token) => Ok(token.clone()),
            VaultCredentials::AppRole {
                role_id,
                secret_id,
                mount,
            } => {
                self.session
                    .get_or_refresh(|| async {
                        let body = || {
                            serde_json::json!({
                                "role_id": role_id,
                                "secret_id": secret_id.expose(),
                            })
                        };
                        let (token, lifetime) = self
                            .login(transport, mount, body, TlsProfile::Default)
                            .await?;
                        Ok(session(token, lifetime))
                    })
                    .await
            }
            VaultCredentials::Cert {
                identity,
                role,
                mount,
            } => {
                self.session
                    .get_or_refresh(|| async {
                        let body = || match role {
                            Some(name) => serde_json::json!({ "name": name }),
                            None => serde_json::json!({}),
                        };
                        let tls = TlsProfile::ClientIdentity(Arc::clone(identity));
                        let (token, lifetime) = self.login(transport, mount, body, tls).await?;
                        Ok(session(token, lifetime))
                    })
                    .await
            }
        }
    }

    /// `POST /v1/auth/<mount>/login`; returns `auth.client_token` and its lease (0 means the
    /// token does not expire). `body` is built here so credentials live only for the call.
    async fn login(
        &self,
        transport: &Transport,
        mount: &str,
        body: impl FnOnce() -> serde_json::Value,
        tls: TlsProfile,
    ) -> Result<(SecretValue, Option<Duration>), SecretError> {
        check_segment(BACKEND, mount)?;
        let url = url_with_segments(BACKEND, &self.addr, ["v1", "auth", mount, "login"])?;
        let body = serde_json::to_vec(&body()).map_err(|_| malformed(BACKEND, "login body"))?;
        let req = self.request(Method::POST, &url, None, Bytes::from(body))?;
        let (status, body) = transport.send_with_tls(BACKEND, tls, req).await?;
        check_login_status(BACKEND, status)?;
        let response: LoginResponse =
            serde_json::from_slice(&body).map_err(|_| malformed(BACKEND, "login response"))?;
        if response.auth.client_token.expose().is_empty() {
            return Err(malformed(BACKEND, "login response has no token"));
        }
        let lifetime = (response.auth.lease_duration > 0)
            .then(|| Duration::from_secs(response.auth.lease_duration));
        Ok((response.auth.client_token, lifetime))
    }

    pub(crate) fn request(
        &self,
        method: Method,
        url: &Url,
        token: Option<&SecretValue>,
        body: Bytes,
    ) -> Result<http::Request<Bytes>, SecretError> {
        let mut builder = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .header("content-type", "application/json");
        if let Some(token) = token {
            builder = builder.header("x-vault-token", sensitive_header(BACKEND, token.expose())?);
        }
        if let Some(namespace) = &self.namespace {
            builder = builder.header("x-vault-namespace", namespace.clone());
        }
        builder
            .body(body)
            .map_err(|_| malformed(BACKEND, "request"))
    }
}
