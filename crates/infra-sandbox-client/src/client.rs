//! The mTLS client of the sandbox runner. Every call carries a fresh request token; a runner that
//! cannot be reached, or answers 5xx, is `Unavailable` and never replaced by in-process execution.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{InstanceId, OrgId};
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::sandbox::spec::InstanceKey;
use litellm_domain::sandbox::token::{MAX_LIFETIME_SECS, RequestClaims, instance_key_digest};
use litellm_domain::sandbox::wire::{EnsureBody, EnsureReply, InstanceReply, WireKey, WireSpec};
use litellm_infra_http::runner::{MtlsClient, MtlsMethod};
use litellm_infra_http::{ClientIdentity, HttpError};
use litellm_ports::sandbox::{
    BridgeEndpoint, BridgeResponse, BridgeTransport, EnsureRequest, EnsureResponse, EnvelopeSealer,
    InstanceInfo, RunnerError, SandboxRunner, SealedEnvelope, SpecRef,
};
use litellm_util::envelope::seal;
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use ulid::Ulid;
use url::Url;

use crate::token::sign_request_token;

const TOKEN_TTL_SECS: i64 = 30;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ClientError {
    #[error("the runner client could not be built: {0}")]
    Build(String),
}

pub struct ClientConfig {
    pub base_url: Url,
    pub runner_ca_pem: Vec<u8>,
    pub identity_cert_pem: Vec<u8>,
    pub identity_key_pem: SecretValue,
    pub signing_key: SigningKey,
    pub kid: Option<String>,
    pub envelope_public_key_pem: String,
    pub timeout: Duration,
}

/// Resolves the immutable stdio spec a `SpecRef` names. The runner holds no spec table.
pub trait SpecResolver: Send + Sync {
    fn resolve(&self, spec: SpecRef) -> BoxFuture<'_, Result<WireSpec, RunnerError>>;
}

#[derive(Debug, Clone)]
struct Known {
    key: InstanceKey,
    org: OrgId,
}

pub struct SandboxClient {
    http: MtlsClient,
    base_url: Url,
    signing_key: SigningKey,
    kid: Option<String>,
    envelope_public_key_pem: String,
    resolver: Arc<dyn SpecResolver>,
    known: Mutex<HashMap<InstanceId, Known>>,
}

fn unavailable(e: &HttpError) -> RunnerError {
    tracing::warn!(error = %e, "sandbox runner call failed");
    RunnerError::Unavailable
}

impl SandboxClient {
    pub fn new(
        config: ClientConfig,
        resolver: Arc<dyn SpecResolver>,
    ) -> Result<SandboxClient, ClientError> {
        let identity =
            ClientIdentity::from_pem(&config.identity_cert_pem, &config.identity_key_pem)
                .map_err(|_| ClientError::Build("client identity".to_owned()))?;
        let http = MtlsClient::new(&config.runner_ca_pem, &identity, config.timeout)
            .map_err(|_| ClientError::Build("http client".to_owned()))?;
        Ok(SandboxClient {
            http,
            base_url: config.base_url,
            signing_key: config.signing_key,
            kid: config.kid,
            envelope_public_key_pem: config.envelope_public_key_pem,
            resolver,
            known: Mutex::new(HashMap::new()),
        })
    }

    /// Seals `entries` for the runner, bound to `key` so the envelope opens for that instance only.
    pub fn seal(
        &self,
        key: &InstanceKey,
        entries: &[(String, SecretValue)],
    ) -> Result<SealedEnvelope, RunnerError> {
        seal(
            &self.envelope_public_key_pem,
            instance_key_digest(key).as_bytes(),
            entries,
        )
        .map(SealedEnvelope)
        .map_err(|e| RunnerError::Rejected(e.to_string()))
    }

    fn claims(&self, org: OrgId, key: &InstanceKey, purpose: &str) -> RequestClaims {
        let now = jiff::Timestamp::now().as_second();
        RequestClaims {
            org,
            server_id: key.server,
            spec_version: key.spec_version,
            instance_key: instance_key_digest(key),
            purpose: purpose.to_owned(),
            jti: Ulid::new().to_string(),
            issued_at: now,
            expires_at: now + TOKEN_TTL_SECS.min(MAX_LIFETIME_SECS),
        }
    }

    fn token(&self, claims: &RequestClaims) -> Result<SecretValue, RunnerError> {
        sign_request_token(&self.signing_key, self.kid.as_deref(), claims)
            .map_err(|_| RunnerError::Rejected("request token could not be signed".to_owned()))
    }

    fn url(&self, path: &str) -> Result<Url, RunnerError> {
        self.base_url
            .join(path)
            .map_err(|_| RunnerError::Rejected("bad runner path".to_owned()))
    }

    fn known_of(&self, id: &InstanceId) -> Result<Known, RunnerError> {
        self.known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(id)
            .cloned()
            .ok_or_else(|| RunnerError::Rejected("unknown_instance".to_owned()))
    }

    async fn send(
        &self,
        method: MtlsMethod,
        path: &str,
        token: &SecretValue,
        body: Option<Vec<u8>>,
    ) -> Result<Vec<u8>, RunnerError> {
        Ok(self
            .send_in_session(method, path, token, body, None)
            .await?
            .0)
    }

    async fn send_in_session(
        &self,
        method: MtlsMethod,
        path: &str,
        token: &SecretValue,
        body: Option<Vec<u8>>,
        session: Option<&str>,
    ) -> Result<(Vec<u8>, Option<String>), RunnerError> {
        let response = self
            .http
            .send_in_session(method, &self.url(path)?, token, body, session)
            .await
            .map_err(|e| unavailable(&e))?;
        let retry_after = response
            .retry_after_secs
            .map_or(Duration::from_secs(1), Duration::from_secs);
        let status = response.status;
        let bytes = response.body;
        let session = response.session;
        if (200..300).contains(&status) {
            return Ok((bytes.to_vec(), session));
        }
        if status == 429 {
            return Err(RunnerError::QuotaExceeded { retry_after });
        }
        if status >= 500 {
            return Err(RunnerError::Unavailable);
        }
        let code = serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_else(|| status.to_string());
        Err(RunnerError::Rejected(code))
    }
}

impl BridgeTransport for SandboxClient {
    async fn post(
        &self,
        instance: &InstanceId,
        session: Option<&str>,
        body: Vec<u8>,
    ) -> Result<BridgeResponse, RunnerError> {
        let known = self.known_of(instance)?;
        let token = self.token(&self.claims(known.org, &known.key, "tool_call"))?;
        let (body, session) = self
            .send_in_session(
                MtlsMethod::Post,
                &format!("/v1/instances/{instance}/mcp"),
                &token,
                Some(body),
                session,
            )
            .await?;
        Ok(BridgeResponse { session, body })
    }

    async fn end_session(&self, instance: &InstanceId, session: &str) -> Result<(), RunnerError> {
        let known = self.known_of(instance)?;
        let token = self.token(&self.claims(known.org, &known.key, "tool_call"))?;
        self.send_in_session(
            MtlsMethod::Delete,
            &format!("/v1/instances/{instance}/mcp"),
            &token,
            None,
            Some(session),
        )
        .await?;
        self.known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(instance);
        Ok(())
    }
}

impl SandboxRunner for SandboxClient {
    async fn ensure(&self, request: &EnsureRequest) -> Result<EnsureResponse, RunnerError> {
        let spec = self.resolver.resolve(request.spec).await?;
        let purpose = request.purpose.name();
        let body = EnsureBody {
            key: WireKey::from_key(&request.key),
            spec_id: request.spec.spec_id,
            org: request.org,
            purpose: purpose.to_owned(),
            secrets: STANDARD.encode(&request.secrets.0),
            spec,
        };
        let token = self.token(&self.claims(request.org, &request.key, purpose))?;
        let payload = serde_json::to_vec(&body)
            .map_err(|_| RunnerError::Rejected("body_invalid".to_owned()))?;
        let reply = self
            .send(
                MtlsMethod::Post,
                "/v1/instances:ensure",
                &token,
                Some(payload),
            )
            .await?;
        let reply: EnsureReply =
            serde_json::from_slice(&reply).map_err(|_| RunnerError::Unavailable)?;
        let bridge_url = self.url(&reply.bridge_path)?;
        self.known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                reply.instance_id,
                Known {
                    key: request.key.clone(),
                    org: request.org,
                },
            );
        Ok(EnsureResponse {
            instance_id: reply.instance_id,
            bridge_url,
        })
    }

    async fn delete_instance(&self, instance: &InstanceId) -> Result<(), RunnerError> {
        let known = self.known_of(instance)?;
        let token = self.token(&self.claims(known.org, &known.key, "tool_call"))?;
        self.send(
            MtlsMethod::Delete,
            &format!("/v1/instances/{instance}"),
            &token,
            None,
        )
        .await?;
        self.known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(instance);
        Ok(())
    }

    async fn list_instances(&self, org: Option<OrgId>) -> Result<Vec<InstanceInfo>, RunnerError> {
        let org = org.ok_or_else(|| RunnerError::Rejected("org_required".to_owned()))?;
        let placeholder = InstanceKey {
            server: litellm_domain::ids::McpServerId::new(Ulid::nil()),
            spec_version: 1,
            isolation_key: String::new(),
            env_fingerprint: [0; 32],
        };
        let token = self.token(&self.claims(org, &placeholder, "tool_call"))?;
        let bytes = self
            .send(MtlsMethod::Get, "/v1/instances", &token, None)
            .await?;
        let replies: Vec<InstanceReply> =
            serde_json::from_slice(&bytes).map_err(|_| RunnerError::Unavailable)?;
        let infos = replies
            .into_iter()
            .map(|reply| {
                Ok(InstanceInfo {
                    instance_id: reply.instance_id,
                    key: reply.key.into_key().map_err(|_| RunnerError::Unavailable)?,
                    org: reply.org,
                    state: InstanceState::parse(&reply.state).ok_or(RunnerError::Unavailable)?,
                })
            })
            .collect::<Result<Vec<_>, RunnerError>>()?;
        self.known
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(infos.iter().map(|info| {
                (
                    info.instance_id,
                    Known {
                        key: info.key.clone(),
                        org: info.org,
                    },
                )
            }));
        Ok(infos)
    }

    async fn bridge_client(&self, instance: &InstanceId) -> Result<BridgeEndpoint, RunnerError> {
        let known = self.known_of(instance)?;
        let token = self.token(&self.claims(known.org, &known.key, "tool_call"))?;
        Ok(BridgeEndpoint {
            url: self.url(&format!("/v1/instances/{instance}/mcp"))?,
            token,
        })
    }
}

impl EnvelopeSealer for SandboxClient {
    fn seal(
        &self,
        key: &InstanceKey,
        entries: &[(String, SecretValue)],
    ) -> Result<SealedEnvelope, RunnerError> {
        SandboxClient::seal(self, key, entries)
    }
}
