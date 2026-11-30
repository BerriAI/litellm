//! The mTLS client of the sandbox runner. Every call carries a fresh request token; a runner that
//! cannot be reached, or answers 5xx, is `Unavailable` and never replaced by in-process execution.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{InstanceId, OrgId};
use litellm_domain::sandbox::harness_wire::{
    CALLBACK_TOKEN_ENTRY, CODE_EXEC_PATH, CodeExecBody, CodeExecReply, HarnessApprovalBody,
    HarnessCreateBody, HarnessEventWire, HarnessSessionReply, HarnessTurnBody, PURPOSE_CODE_EXEC,
    PURPOSE_HARNESS, SESSION_PATH_PREFIX, session_instance_key,
};
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::sandbox::spec::InstanceKey;
use litellm_domain::sandbox::token::{MAX_LIFETIME_SECS, RequestClaims, instance_key_digest};
use litellm_domain::sandbox::wire::{EnsureBody, EnsureReply, InstanceReply, WireKey, WireSpec};
use litellm_infra_http::runner::{MtlsClient, MtlsMethod, MtlsStream};
use litellm_infra_http::{ClientIdentity, HttpError};
use litellm_ports::sandbox::{
    BridgeEndpoint, BridgeResponse, BridgeTransport, CodeExecRunner, EnsureRequest, EnsureResponse,
    EnvelopeSealer, HarnessCreate, HarnessEventStream, HarnessRunner, HarnessTurnRequest,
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
    request_timeout: Duration,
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
            request_timeout: config.timeout,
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

const TURN_MARGIN_SECS: u64 = 60;
const DEFAULT_TURN_SECS: u64 = 3600;
const MAX_EVENT_LINE: usize = 8 * 1024 * 1024;
const MAX_REPLY_BYTES: usize = 32 * 1024 * 1024;

fn failure_of(status: u16, retry_after_secs: Option<u64>, body: &[u8]) -> RunnerError {
    if status == 429 {
        return RunnerError::QuotaExceeded {
            retry_after: retry_after_secs.map_or(Duration::from_secs(1), Duration::from_secs),
        };
    }
    if status >= 500 {
        return RunnerError::Unavailable;
    }
    let code = serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| status.to_string());
    RunnerError::Rejected(code)
}

struct EventLines {
    stream: Option<MtlsStream>,
    buf: Vec<u8>,
    done: bool,
    reported: bool,
}

impl EventLines {
    fn take_line(&mut self) -> Option<Vec<u8>> {
        let pos = self.buf.iter().position(|b| *b == b'\n')?;
        let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
        line.pop();
        Some(line)
    }

    fn broken(&mut self) -> Option<Result<HarnessEventWire, RunnerError>> {
        self.stream = None;
        self.buf.clear();
        self.reported = true;
        Some(Err(RunnerError::Unavailable))
    }

    async fn next(&mut self) -> Option<Result<HarnessEventWire, RunnerError>> {
        loop {
            while let Some(line) = self.take_line() {
                if line.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                return match serde_json::from_slice::<HarnessEventWire>(&line) {
                    Ok(event) => {
                        self.done |= matches!(event, HarnessEventWire::Done { .. });
                        Some(Ok(event))
                    }
                    Err(_) => self.broken(),
                };
            }
            let Some(stream) = self.stream.as_mut() else {
                if self.done || self.reported {
                    return None;
                }
                return self.broken();
            };
            if self.buf.len() > MAX_EVENT_LINE {
                return self.broken();
            }
            match stream.chunk().await {
                Ok(Some(chunk)) => self.buf.extend_from_slice(&chunk),
                Ok(None) => {
                    self.stream = None;
                    if !self.buf.is_empty() {
                        self.buf.push(b'\n');
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "sandbox runner turn stream failed");
                    return self.broken();
                }
            }
        }
    }
}

impl SandboxClient {
    fn session_token(
        &self,
        org: OrgId,
        session: Ulid,
        purpose: &str,
    ) -> Result<SecretValue, RunnerError> {
        self.token(&self.claims(org, &session_instance_key(session), purpose))
    }

    fn session_url(&self, session: Ulid, suffix: &str) -> Result<Url, RunnerError> {
        self.url(&format!("{SESSION_PATH_PREFIX}/{session}{suffix}"))
    }

    async fn call(
        &self,
        method: MtlsMethod,
        url: &Url,
        token: &SecretValue,
        body: Option<Vec<u8>>,
        timeout: Duration,
    ) -> Result<Vec<u8>, RunnerError> {
        let stream = self
            .http
            .open_stream(method, url, token, body, timeout)
            .await
            .map_err(|e| unavailable(&e))?;
        let (status, retry_after) = (stream.status, stream.retry_after_secs);
        let bytes = stream
            .into_body(MAX_REPLY_BYTES)
            .await
            .map_err(|e| unavailable(&e))?;
        if (200..300).contains(&status) {
            Ok(bytes.to_vec())
        } else {
            Err(failure_of(status, retry_after, &bytes))
        }
    }

    async fn session_call(
        &self,
        method: MtlsMethod,
        org: OrgId,
        session: Ulid,
        suffix: &str,
        body: Option<Vec<u8>>,
    ) -> Result<Vec<u8>, RunnerError> {
        let token = self.session_token(org, session, PURPOSE_HARNESS)?;
        self.send(
            method,
            &format!("{SESSION_PATH_PREFIX}/{session}{suffix}"),
            &token,
            body,
        )
        .await
    }
}

fn reply_of<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, RunnerError> {
    serde_json::from_slice(bytes).map_err(|_| RunnerError::Unavailable)
}

impl HarnessRunner for SandboxClient {
    async fn create_session(
        &self,
        request: &HarnessCreate,
    ) -> Result<HarnessSessionReply, RunnerError> {
        let key = session_instance_key(request.session_id);
        let sealed = seal(
            &self.envelope_public_key_pem,
            instance_key_digest(&key).as_bytes(),
            &[(
                CALLBACK_TOKEN_ENTRY.to_owned(),
                request.callback_token.clone(),
            )],
        )
        .map_err(|e| RunnerError::Rejected(e.to_string()))?;
        let body = HarnessCreateBody {
            session_id: request.session_id.to_string(),
            org: request.org,
            harness: request.harness.as_str().to_owned(),
            model: request.model.clone(),
            permissions: request.permissions.as_str().to_owned(),
            instructions: request.instructions.clone(),
            disable_tools: request.disable_tools.clone(),
            max_turns: request.max_turns,
            max_turn_seconds: request.max_turn_seconds,
            resources: request.resources,
            egress: request.egress.clone(),
            callback_base_url: request.callback_base_url.as_str().to_owned(),
            resume: request.resume,
            secrets: STANDARD.encode(sealed),
        };
        let payload = serde_json::to_vec(&body)
            .map_err(|_| RunnerError::Rejected("body_invalid".to_owned()))?;
        let token = self.session_token(request.org, request.session_id, PURPOSE_HARNESS)?;
        let reply = self
            .send(MtlsMethod::Post, SESSION_PATH_PREFIX, &token, Some(payload))
            .await?;
        reply_of(&reply)
    }

    async fn get_session(
        &self,
        org: OrgId,
        session: Ulid,
    ) -> Result<HarnessSessionReply, RunnerError> {
        let reply = self
            .session_call(MtlsMethod::Get, org, session, "", None)
            .await?;
        reply_of(&reply)
    }

    async fn run_turn(
        &self,
        request: &HarnessTurnRequest,
    ) -> Result<HarnessEventStream, RunnerError> {
        let body = serde_json::to_vec(&HarnessTurnBody {
            prompt: request.prompt.clone(),
            max_turns: request.max_turns,
            timeout_secs: request.timeout_secs,
        })
        .map_err(|_| RunnerError::Rejected("body_invalid".to_owned()))?;
        let token = self.session_token(request.org, request.session_id, PURPOSE_HARNESS)?;
        let timeout = Duration::from_secs(
            request.timeout_secs.map_or(DEFAULT_TURN_SECS, u64::from) + TURN_MARGIN_SECS,
        );
        let stream = self
            .http
            .open_stream(
                MtlsMethod::Post,
                &self.session_url(request.session_id, "/turns")?,
                &token,
                Some(body),
                timeout,
            )
            .await
            .map_err(|e| unavailable(&e))?;
        if !(200..300).contains(&stream.status) {
            let (status, retry_after) = (stream.status, stream.retry_after_secs);
            let bytes = stream
                .into_body(MAX_REPLY_BYTES)
                .await
                .map_err(|e| unavailable(&e))?;
            return Err(failure_of(status, retry_after, &bytes));
        }
        let lines = EventLines {
            stream: Some(stream),
            buf: Vec::new(),
            done: false,
            reported: false,
        };
        Ok(Box::pin(futures_util::stream::unfold(
            lines,
            |mut lines| async move { lines.next().await.map(|item| (item, lines)) },
        )))
    }

    async fn answer_approval(
        &self,
        org: OrgId,
        session: Ulid,
        approval_id: &str,
        allow: bool,
        reason: Option<String>,
    ) -> Result<(), RunnerError> {
        let body = serde_json::to_vec(&HarnessApprovalBody { allow, reason })
            .map_err(|_| RunnerError::Rejected("body_invalid".to_owned()))?;
        self.session_call(
            MtlsMethod::Post,
            org,
            session,
            &format!("/approvals/{approval_id}"),
            Some(body),
        )
        .await
        .map(|_| ())
    }

    async fn interrupt(&self, org: OrgId, session: Ulid) -> Result<(), RunnerError> {
        self.session_call(MtlsMethod::Post, org, session, "/interrupt", None)
            .await
            .map(|_| ())
    }

    async fn delete_session(&self, org: OrgId, session: Ulid) -> Result<(), RunnerError> {
        self.session_call(MtlsMethod::Delete, org, session, "", None)
            .await
            .map(|_| ())
    }

    async fn read_file(
        &self,
        org: OrgId,
        session: Ulid,
        path: &str,
    ) -> Result<Vec<u8>, RunnerError> {
        let mut url = self.session_url(session, "/files")?;
        url.path_segments_mut()
            .map_err(|()| RunnerError::Rejected("bad runner path".to_owned()))?
            .extend(path.split('/'));
        let token = self.session_token(org, session, PURPOSE_HARNESS)?;
        self.call(MtlsMethod::Get, &url, &token, None, self.request_timeout)
            .await
    }
}

impl CodeExecRunner for SandboxClient {
    async fn execute(&self, request: &CodeExecBody) -> Result<CodeExecReply, RunnerError> {
        let id: Ulid = request
            .execution_id
            .parse()
            .map_err(|_| RunnerError::Rejected("execution_id".to_owned()))?;
        let token = self.session_token(request.org, id, PURPOSE_CODE_EXEC)?;
        let payload = serde_json::to_vec(request)
            .map_err(|_| RunnerError::Rejected("body_invalid".to_owned()))?;
        let timeout = Duration::from_secs(u64::from(request.timeout_secs) + TURN_MARGIN_SECS);
        let reply = self
            .call(
                MtlsMethod::Post,
                &self.url(CODE_EXEC_PATH)?,
                &token,
                Some(payload),
                timeout,
            )
            .await?;
        reply_of(&reply)
    }
}
