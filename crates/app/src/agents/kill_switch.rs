//! Firing an agent's kill switch (§8.23.7): one webhook call, through the outbound policy, ten
//! seconds at most, no redirect followed, the answer cut to 2000 characters. The agent's state is
//! not changed here.

use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::{CredentialId, OrgId, UserId};
use litellm_domain::platform::agent::kill_switch::{
    KillAuth, KillMethod, KillOutcome, KillSwitchConfig, RESPONSE_BODY_MAX_CHARS, outcome, truncate,
};
use litellm_domain::secret_ref::SecretField;
use litellm_ports::config::CredentialRow;
use litellm_ports::credentials::CredentialRepo;
use litellm_ports::platform::{
    AgentOutbound, NetworkScope, OutboundCall, OutboundFailure, OutboundReply,
};
use litellm_ports::secrets::{Envelope, SecretResolver};
use litellm_util::secret::SecretValue;
use url::Url;

use crate::config::SnapshotHandle;
use crate::secrets::CredentialService;

pub const KILL_SWITCH_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_CHARS_AS_BYTES: usize = RESPONSE_BODY_MAX_CHARS * 4;

/// Who owns a stored credential. An agent may only use a credential of its own owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialOwner {
    pub org: Option<OrgId>,
    pub user: Option<UserId>,
}

/// The credential store could not answer; callers treat it as "not usable".
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the credential store is unavailable")]
pub struct CredentialsUnavailable;

/// The credentials an agent refers to: who owns one (checked when an agent is written) and its
/// secret (opened when the kill switch fires).
pub trait AgentCredentials: Send + Sync {
    fn owner(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<Option<CredentialOwner>, CredentialsUnavailable>>;

    fn open_secret(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<SecretValue, CredentialsUnavailable>>;
}

/// What firing produced, as far as the caller and the audit log need it. The url has no query
/// and no credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fired {
    pub outcome: KillOutcome,
    pub status: Option<u16>,
    pub response_body: Option<String>,
    pub error: Option<&'static str>,
    pub url: String,
    pub method: &'static str,
}

fn method(kill: KillMethod) -> Method {
    match kill {
        KillMethod::Post => Method::POST,
        KillMethod::Put => Method::PUT,
        KillMethod::Patch => Method::PATCH,
        KillMethod::Delete => Method::DELETE,
        KillMethod::Get => Method::GET,
    }
}

fn auth_header(auth: &KillAuth, secret: &SecretValue) -> (String, SecretValue) {
    match auth {
        KillAuth::Bearer => (
            "authorization".to_owned(),
            SecretValue::new(format!("Bearer {}", secret.expose())),
        ),
        KillAuth::ApiKey { header_name } => (header_name.clone(), secret.clone()),
        KillAuth::Basic { username } => {
            let pair = format!("{username}:{}", secret.expose());
            (
                "authorization".to_owned(),
                SecretValue::new(format!("Basic {}", STANDARD.encode(pair))),
            )
        }
    }
}

fn request_url(config: &KillSwitchConfig) -> Option<Url> {
    let mut url = Url::parse(&config.url).ok()?;
    if !config.query_params.is_empty() {
        url.query_pairs_mut().extend_pairs(&config.query_params);
    }
    Some(url)
}

fn reported(config: &KillSwitchConfig) -> String {
    Url::parse(&config.url).map_or_else(
        |_| String::new(),
        |mut url| {
            url.set_query(None);
            url.set_fragment(None);
            url.to_string()
        },
    )
}

fn failed(config: &KillSwitchConfig, error: &'static str) -> Fired {
    Fired {
        outcome: outcome(true, None),
        status: None,
        response_body: None,
        error: Some(error),
        url: reported(config),
        method: config.method.as_str(),
    }
}

fn answered(config: &KillSwitchConfig, reply: &OutboundReply) -> Fired {
    let text = String::from_utf8_lossy(&reply.body);
    Fired {
        outcome: outcome(true, Some(reply.status)),
        status: Some(reply.status),
        response_body: Some(truncate(&text, RESPONSE_BODY_MAX_CHARS).to_owned()),
        error: None,
        url: reported(config),
        method: config.method.as_str(),
    }
}

fn failure_name(failure: OutboundFailure) -> &'static str {
    match failure {
        OutboundFailure::Refused => "refused",
        OutboundFailure::Unreachable => "unreachable",
        OutboundFailure::Timeout => "timeout",
    }
}

/// Calls the webhook once. A secret that cannot be opened is not guessed around: nothing is sent.
pub async fn fire<O: AgentOutbound, C: AgentCredentials>(
    outbound: &O,
    credentials: &C,
    config: &KillSwitchConfig,
    network: NetworkScope,
    timeout: Duration,
) -> Fired {
    let Some(url) = request_url(config) else {
        return failed(config, "invalid_url");
    };
    let mut headers: Vec<(String, SecretValue)> = config
        .headers
        .iter()
        .map(|(name, value)| (name.clone(), SecretValue::new(value.clone())))
        .collect();
    if let (Some(auth), Some(credential)) = (&config.auth, config.credential_id) {
        let Ok(secret) = credentials.open_secret(credential).await else {
            return failed(config, "credential_unavailable");
        };
        headers.push(auth_header(auth, &secret));
    }
    let body = match &config.body {
        Some(map) => match serde_json::to_vec(map) {
            Ok(bytes) => {
                if !config
                    .headers
                    .keys()
                    .any(|name| name.eq_ignore_ascii_case("content-type"))
                {
                    headers.push((
                        "content-type".to_owned(),
                        SecretValue::new("application/json"),
                    ));
                }
                Some(Bytes::from(bytes))
            }
            Err(_) => return failed(config, "invalid_body"),
        },
        None => None,
    };
    let call = OutboundCall {
        method: method(config.method),
        url,
        headers,
        body,
        timeout,
        max_body_bytes: MAX_CHARS_AS_BYTES,
        network,
    };
    match outbound.send(&call).await {
        Ok(reply) => answered(config, &reply),
        Err(failure) => failed(config, failure_name(failure)),
    }
}

/// The credentials of agents and prompts, read from the configuration snapshot (the global scope
/// and every organization scope) and opened through the credential service. Only an `api_key`
/// credential has a secret an agent can present; any other kind, an id the snapshot does not
/// hold or a payload that cannot be opened is no secret.
pub struct SnapshotAgentCredentials<R: CredentialRepo, E: Envelope, S: SecretResolver> {
    service: Arc<CredentialService<R, E>>,
    resolver: S,
    snapshot: SnapshotHandle,
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver> SnapshotAgentCredentials<R, E, S> {
    pub fn new(
        service: Arc<CredentialService<R, E>>,
        resolver: S,
        snapshot: SnapshotHandle,
    ) -> SnapshotAgentCredentials<R, E, S> {
        SnapshotAgentCredentials {
            service,
            resolver,
            snapshot,
        }
    }

    fn row(&self, id: CredentialId) -> Option<CredentialRow> {
        let snapshot = self.snapshot.load();
        snapshot
            .global
            .credentials
            .iter()
            .chain(snapshot.orgs.values().flat_map(|scope| &scope.credentials))
            .find(|row| row.id == id)
            .cloned()
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver> AgentCredentials
    for SnapshotAgentCredentials<R, E, S>
{
    fn owner(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<Option<CredentialOwner>, CredentialsUnavailable>> {
        Box::pin(async move {
            Ok(self.row(id).map(|row| CredentialOwner {
                org: row.owner_org,
                user: row.owner_user_id,
            }))
        })
    }

    fn open_secret(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<SecretValue, CredentialsUnavailable>> {
        Box::pin(async move {
            let row = self.row(id).ok_or(CredentialsUnavailable)?;
            let payload = self.service.open(&row).await.map_err(|error| {
                tracing::error!(credential = %id, %error, "an agent credential could not be opened");
                CredentialsUnavailable
            })?;
            let CredentialPayload::ApiKey(payload) = payload else {
                return Err(CredentialsUnavailable);
            };
            match payload.api_key {
                SecretField::Inline(value) => Ok(value),
                SecretField::Reference(reference) => {
                    self.resolver.resolve(&reference).await.map_err(|error| {
                        tracing::error!(credential = %id, %error, "an agent credential reference could not be resolved");
                        CredentialsUnavailable
                    })
                }
            }
        })
    }
}
