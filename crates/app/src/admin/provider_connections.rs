//! A user's own provider connections (design §8.11.1 `me/provider-connections`, A.3.11; plan P10
//! Task 14): list, start and poll a device flow, and delete. A user sees and changes only their
//! own connections, and only in a console session. The token is sealed under the data key of one
//! of the user's teams and is never part of a reply, a log line or an audit row; the flow
//! handle that carries the device code between `start` and `poll` is itself sealed, and bound to
//! the user, the credential, the provider host and an expiry.

use std::future::Future;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Action, AdminResource, Caller, Target};
use litellm_domain::ids::{CredentialId, EventId, TeamId, UserId};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider_connections::{
    CallConnection, ConnectionRepoError, ExchangeError, FlowError, FlowPoll, FlowResume,
    PersonalConnectionRepo, PersonalCredential, PersonalFlows, PersonalTokenCache,
    PersonalTokenExchange,
};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};

use super::failure::AdminFailure;
use super::scope::permit;
use super::tenancy::audit_entry;

const HANDLE_AAD: &str = "litellm-provider-flow-v1";
const TOKEN_AAD: &str = "litellm-provider-connection-v1";
const MAX_HANDLE_CHARS: usize = 4096;

/// One row of `GET /me/provider-connections`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionView {
    pub credential_name: String,
    pub provider: String,
    pub connected: bool,
    pub github_login: Option<String>,
    pub connected_at: Option<Timestamp>,
}

/// What `start` answers.
#[derive(Debug, Clone)]
pub struct StartReply {
    pub user_code: String,
    pub verification_uri: String,
    pub expires_in: u64,
    pub interval: u64,
    pub flow_handle: SecretValue,
}

/// What `poll` answers: the state of the flow, never a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollState {
    Pending,
    SlowDown,
    Expired,
    Denied,
    NoCopilotSeat,
    Connected,
}

impl PollState {
    pub fn name(self) -> &'static str {
        match self {
            PollState::Pending => "pending",
            PollState::SlowDown => "slow_down",
            PollState::Expired => "expired",
            PollState::Denied => "denied",
            PollState::NoCopilotSeat => "no_copilot_seat",
            PollState::Connected => "connected",
        }
    }
}

#[derive(Serialize, Deserialize)]
struct HandlePayload {
    user: String,
    credential: String,
    host: String,
    expires_at_s: i64,
    device_code: String,
    verification_uri: String,
    interval_s: u64,
    expires_in_s: u64,
}

/// A connection's sealed content: the long-lived token, the account login, and the provider and
/// provider host the connection was made with ([用户裁定 2026-12-04：ruling 28]). A connection
/// sealed without them, or whose credential has since changed provider or host, is never
/// exchanged: the user connects again.
#[derive(Serialize, Deserialize)]
struct TokenPayload {
    token: String,
    login: Option<String>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    host: Option<String>,
}

impl TokenPayload {
    fn bound(token: &SecretValue, login: Option<String>, provider: &str, host: &str) -> Self {
        TokenPayload {
            token: token.expose().to_owned(),
            login,
            provider: Some(provider.to_owned()),
            host: Some(host.to_owned()),
        }
    }
}

pub trait ProviderConnectionFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<ConnectionView>, AdminFailure>> + Send;

    fn start(
        &self,
        actor: &Actor,
        credential_name: &str,
    ) -> impl Future<Output = Result<StartReply, AdminFailure>> + Send;

    fn poll(
        &self,
        actor: &Actor,
        credential_name: &str,
        flow_handle: &SecretValue,
    ) -> impl Future<Output = Result<PollState, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        credential_name: &str,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;
}

pub struct ProviderConnections<R, F, S, K, C, G> {
    repo: R,
    flows: F,
    sealer: S,
    cache: K,
    clock: C,
    ids: G,
}

impl<R, F, S, K, C, G> ProviderConnections<R, F, S, K, C, G> {
    pub fn new(repo: R, flows: F, sealer: S, cache: K, clock: C, ids: G) -> Self {
        ProviderConnections {
            repo,
            flows,
            sealer,
            cache,
            clock,
            ids,
        }
    }
}

/// A seal that met a KEK rotation is retryable (503 `kek_rotating`); any other cause is persistence.
fn seal_failure(error: SealFailure, what: &str) -> AdminFailure {
    match error {
        SealFailure::StaleKek => AdminFailure::KekRotating,
        SealFailure::Failed => {
            tracing::error!("{what}");
            AdminFailure::Persistence
        }
    }
}

fn repo_failure(error: ConnectionRepoError) -> AdminFailure {
    tracing::error!(%error, "a provider connection read or write failed");
    AdminFailure::Persistence
}

fn flow_failure(error: FlowError) -> AdminFailure {
    match error {
        FlowError::NotConfigured => AdminFailure::InvalidRequest {
            reason: "the credential's device flow is not configured".to_owned(),
        },
        FlowError::Provider(reason) => {
            // The reason may quote the provider's answer: logged at WARN without the user's
            // data, never returned.
            tracing::warn!(%reason, "a provider device flow failed");
            AdminFailure::Persistence
        }
    }
}

fn handle_aad(user: UserId, credential: CredentialId, host: &str) -> Vec<u8> {
    format!("{HANDLE_AAD}|{user}|{credential}|{host}").into_bytes()
}

fn token_aad(user: UserId, credential: CredentialId) -> Vec<u8> {
    format!("{TOKEN_AAD}|{user}|{credential}").into_bytes()
}

fn session_user(actor: &Actor) -> Result<UserId, AdminFailure> {
    match actor.subject.caller {
        Caller::Session { user } => Ok(user),
        Caller::Key { .. } | Caller::External { .. } | Caller::MasterKey => {
            Err(AdminFailure::Forbidden)
        }
    }
}

impl<R, F, S, K, C, G> ProviderConnections<R, F, S, K, C, G>
where
    R: PersonalConnectionRepo,
    F: PersonalFlows,
    S: ChunkSealer,
    K: PersonalTokenCache,
    C: Clock,
    G: IdGen,
{
    /// The team that seals the user's token, after the actor's own-object right at it.
    async fn authorized_team(
        &self,
        actor: &Actor,
        user: UserId,
        credential: &PersonalCredential,
        action: &Action,
    ) -> Result<TeamId, AdminFailure> {
        let team = self
            .repo
            .team_of(user, credential.org)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::Forbidden)?;
        let target = Target {
            org: credential.org,
            team: Some(team),
            owner_user: Some(user),
            ..Target::default()
        };
        permit(actor, action, &target)?;
        Ok(team)
    }

    async fn credential(
        &self,
        user: UserId,
        name: &str,
    ) -> Result<PersonalCredential, AdminFailure> {
        self.repo
            .credential(user, name)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::NotFound)
    }

    pub async fn list(&self, actor: &Actor) -> Result<Vec<ConnectionView>, AdminFailure> {
        let user = session_user(actor)?;
        let rows = self.repo.list(user).await.map_err(repo_failure)?;
        let mut views = Vec::with_capacity(rows.len());
        for (credential, stored) in rows {
            let read = Action::Read(AdminResource::ProviderConnections);
            if self
                .authorized_team(actor, user, &credential, &read)
                .await
                .is_err()
            {
                continue;
            }
            let opened = match &stored {
                Some(stored) if !stored.reauth_required => {
                    self.open(stored.team, user, credential.id, &stored.ciphertext)
                        .await
                }
                _ => None,
            };
            let connected_at = stored
                .as_ref()
                .filter(|_| opened.is_some())
                .map(|stored| stored.connected_at);
            views.push(ConnectionView {
                credential_name: credential.name,
                provider: credential.provider,
                connected: opened.is_some(),
                github_login: opened.and_then(|payload| payload.login),
                connected_at,
            });
        }
        Ok(views)
    }

    async fn open(
        &self,
        team: TeamId,
        user: UserId,
        credential: CredentialId,
        ciphertext: &[u8],
    ) -> Option<TokenPayload> {
        let plain = self
            .sealer
            .open(team, &token_aad(user, credential), ciphertext)
            .await
            .ok()?;
        serde_json::from_slice(&plain).ok()
    }

    pub async fn start(
        &self,
        actor: &Actor,
        credential_name: &str,
    ) -> Result<StartReply, AdminFailure> {
        let user = session_user(actor)?;
        let credential = self.credential(user, credential_name).await?;
        let team = self
            .authorized_team(
                actor,
                user,
                &credential,
                &Action::Write(AdminResource::ProviderConnections),
            )
            .await?;
        let flow = self.flows.flow(&credential).await.map_err(flow_failure)?;
        let started = flow.start().await.map_err(flow_failure)?;
        let now = self.clock.now();
        let lifetime = SignedDuration::from_secs(i64::try_from(started.expires_in_s).unwrap_or(0));
        let payload = HandlePayload {
            user: user.to_string(),
            credential: credential.id.to_string(),
            host: started.host.clone(),
            expires_at_s: now.as_second().saturating_add(lifetime.as_secs()),
            device_code: started.device_code.expose().to_owned(),
            verification_uri: started.verification_uri.clone(),
            interval_s: started.interval_s,
            expires_in_s: started.expires_in_s,
        };
        let plain = serde_json::to_vec(&payload).map_err(|error| {
            tracing::error!(%error, "a flow handle could not be encoded");
            AdminFailure::Persistence
        })?;
        let sealed = self
            .sealer
            .seal(
                team,
                &handle_aad(user, credential.id, &started.host),
                &plain,
            )
            .await
            .map_err(|error| seal_failure(error, "a flow handle could not be sealed"))?;
        self.repo
            .record_start(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                &credential,
                team,
            )
            .await
            .map_err(repo_failure)?;
        Ok(StartReply {
            user_code: started.user_code,
            verification_uri: started.verification_uri,
            expires_in: started.expires_in_s,
            interval: started.interval_s,
            flow_handle: SecretValue::new(URL_SAFE_NO_PAD.encode(sealed)),
        })
    }

    /// The handle the caller presented, opened, or `InvalidRequest`: a handle that is malformed,
    /// sealed for another user, credential or host, or tampered with is one refusal.
    async fn open_handle(
        &self,
        team: TeamId,
        user: UserId,
        credential: &PersonalCredential,
        host: &str,
        handle: &SecretValue,
    ) -> Result<HandlePayload, AdminFailure> {
        let invalid = || AdminFailure::InvalidRequest {
            reason: "the flow handle is not valid".to_owned(),
        };
        let text = handle.expose();
        if text.is_empty() || text.len() > MAX_HANDLE_CHARS {
            return Err(invalid());
        }
        let sealed = URL_SAFE_NO_PAD.decode(text).map_err(|_| invalid())?;
        let plain = self
            .sealer
            .open(team, &handle_aad(user, credential.id, host), &sealed)
            .await
            .map_err(|_| invalid())?;
        let payload: HandlePayload = serde_json::from_slice(&plain).map_err(|_| invalid())?;
        if payload.user != user.to_string()
            || payload.credential != credential.id.to_string()
            || payload.host != host
        {
            return Err(invalid());
        }
        Ok(payload)
    }

    pub async fn poll(
        &self,
        actor: &Actor,
        credential_name: &str,
        flow_handle: &SecretValue,
    ) -> Result<PollState, AdminFailure> {
        let user = session_user(actor)?;
        let credential = self.credential(user, credential_name).await?;
        let team = self
            .authorized_team(
                actor,
                user,
                &credential,
                &Action::Write(AdminResource::ProviderConnections),
            )
            .await?;
        let flow = self.flows.flow(&credential).await.map_err(flow_failure)?;
        let payload = self
            .open_handle(team, user, &credential, flow.host(), flow_handle)
            .await?;
        let now = self.clock.now();
        if now.as_second() >= payload.expires_at_s {
            return Ok(PollState::Expired);
        }
        let resume = FlowResume {
            device_code: SecretValue::new(payload.device_code),
            verification_uri: payload.verification_uri,
            interval_s: payload.interval_s,
            expires_in_s: payload.expires_in_s,
        };
        match flow.poll(&resume).await.map_err(flow_failure)? {
            FlowPoll::Pending => Ok(PollState::Pending),
            FlowPoll::SlowDown => Ok(PollState::SlowDown),
            FlowPoll::Expired => Ok(PollState::Expired),
            FlowPoll::Denied => Ok(PollState::Denied),
            FlowPoll::NoCopilotSeat => Ok(PollState::NoCopilotSeat),
            FlowPoll::Granted { token, login } => {
                let payload =
                    TokenPayload::bound(&token, login, &credential.provider, flow.host());
                self.store(actor, user, &credential, team, &payload, now)
                    .await?;
                Ok(PollState::Connected)
            }
        }
    }

    async fn store(
        &self,
        actor: &Actor,
        user: UserId,
        credential: &PersonalCredential,
        team: TeamId,
        payload: &TokenPayload,
        at: Timestamp,
    ) -> Result<(), AdminFailure> {
        let plain = serde_json::to_vec(payload).map_err(|error| {
            tracing::error!(%error, "a connection could not be encoded");
            AdminFailure::Persistence
        })?;
        let sealed = self
            .sealer
            .seal(team, &token_aad(user, credential.id), &plain)
            .await
            .map_err(|error| seal_failure(error, "a connection could not be sealed"))?;
        self.repo
            .put(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                user,
                credential,
                team,
                &sealed,
                at,
            )
            .await
            .map_err(repo_failure)
    }

    /// Removes the user's connection: the cached token goes first, so a failure leaves the row
    /// and the user can retry; a connection that is not there is still success.
    pub async fn delete(&self, actor: &Actor, credential_name: &str) -> Result<(), AdminFailure> {
        let user = session_user(actor)?;
        let credential = self.credential(user, credential_name).await?;
        self.authorized_team(
            actor,
            user,
            &credential,
            &Action::Write(AdminResource::ProviderConnections),
        )
        .await?;
        self.cache
            .invalidate(user, credential.id)
            .await
            .map_err(repo_failure)?;
        self.repo
            .delete(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                user,
                &credential,
            )
            .await
            .map(drop)
            .map_err(repo_failure)
    }
}

impl<R, F, S, K, C, G> ProviderConnectionFlows for ProviderConnections<R, F, S, K, C, G>
where
    R: PersonalConnectionRepo + 'static,
    F: PersonalFlows + 'static,
    S: ChunkSealer + 'static,
    K: PersonalTokenCache + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
{
    async fn list(&self, actor: &Actor) -> Result<Vec<ConnectionView>, AdminFailure> {
        ProviderConnections::list(self, actor).await
    }

    async fn start(
        &self,
        actor: &Actor,
        credential_name: &str,
    ) -> Result<StartReply, AdminFailure> {
        ProviderConnections::start(self, actor, credential_name).await
    }

    async fn poll(
        &self,
        actor: &Actor,
        credential_name: &str,
        flow_handle: &SecretValue,
    ) -> Result<PollState, AdminFailure> {
        ProviderConnections::poll(self, actor, credential_name, flow_handle).await
    }

    async fn delete(&self, actor: &Actor, credential_name: &str) -> Result<(), AdminFailure> {
        ProviderConnections::delete(self, actor, credential_name).await
    }
}

const ACCESS_AAD: &str = "litellm-provider-access-v1";
/// A cached access token is dropped this long before the provider's own expiry, so a call never
/// starts with a token that runs out on the way.
const ACCESS_MARGIN: SignedDuration = SignedDuration::from_secs(60);

fn access_aad(user: UserId, credential: CredentialId, version: u64) -> Vec<u8> {
    format!("{ACCESS_AAD}|{user}|{credential}|{version}").into_bytes()
}

/// Why a call made through a personal credential has no token: each one refuses the call, none
/// falls back to another user's token or to a token of the platform.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PersonalTokenError {
    /// The caller has no connected connection to the credential, may not use it, or the credential
    /// is not a personal one.
    #[error("the caller has not connected this provider")]
    NotConnected,
    /// The provider refused the caller's token; the connection is marked for a new device flow.
    #[error("the caller's provider connection must be authorized again")]
    ReauthRequired,
    /// The provider, the store or the key ring could not be used.
    #[error("the caller's provider token is unavailable")]
    Unavailable,
}

/// The access token of a call its user makes through a deployment whose credential is a personal
/// one (design §7.3.5, user ruling 28 of 2026-12-04): only the user's own connection is read, its
/// long-lived token is exchanged for the access token the provider takes, and that token is cached
/// sealed under the same team key, bound to the user, the credential and the row version.
pub struct PersonalTokens<R, S, K, X, C> {
    repo: R,
    sealer: S,
    cache: K,
    exchange: X,
    clock: C,
}

impl<R, S, K, X, C> PersonalTokens<R, S, K, X, C>
where
    R: PersonalConnectionRepo,
    S: ChunkSealer,
    K: PersonalTokenCache,
    X: PersonalTokenExchange,
    C: Clock,
{
    pub fn new(repo: R, sealer: S, cache: K, exchange: X, clock: C) -> Self {
        PersonalTokens {
            repo,
            sealer,
            cache,
            exchange,
            clock,
        }
    }

    pub async fn token(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> Result<SecretValue, PersonalTokenError> {
        let connection = self
            .repo
            .connection(user, credential)
            .await
            .map_err(token_store_failure)?
            .ok_or(PersonalTokenError::NotConnected)?;
        let plain = self
            .sealer
            .open(
                connection.team,
                &token_aad(user, credential),
                &connection.ciphertext,
            )
            .await
            .map_err(|_| {
                tracing::error!(%credential, "a personal connection could not be opened");
                PersonalTokenError::Unavailable
            })?;
        let payload: TokenPayload = serde_json::from_slice(&plain).map_err(|_| {
            tracing::error!(%credential, "a personal connection is not readable");
            PersonalTokenError::Unavailable
        })?;
        // Bound to the provider it was made for; the host is checked against the credential's
        // current endpoint by the exchange. A cached access token only ever goes to the provider's
        // pinned API host.
        let provider = connection.credential.provider.as_str();
        let Some(host) = payload
            .host
            .clone()
            .filter(|_| payload.provider.as_deref() == Some(provider))
        else {
            tracing::warn!(%credential, "a personal connection is not bound to its credential's provider");
            return Err(self.revoked(user, &connection).await);
        };
        if let Some(token) = self.cached(user, &connection).await {
            return Ok(token);
        }
        let held = SecretValue::new(payload.token);
        let grant = match self
            .exchange
            .exchange(&connection.credential, &host, &held)
            .await
        {
            Ok(grant) => grant,
            Err(ExchangeError::Revoked) => return Err(self.revoked(user, &connection).await),
            Err(ExchangeError::Rebound) => {
                tracing::warn!(%credential, "a personal credential moved off the host its connection was made with");
                return Err(self.revoked(user, &connection).await);
            }
            Err(ExchangeError::NotConfigured) => {
                tracing::error!(%credential, "a personal credential's token exchange is not configured");
                return Err(PersonalTokenError::Unavailable);
            }
            Err(ExchangeError::Unavailable(reason)) => {
                tracing::warn!(%credential, %reason, "a personal token exchange failed");
                return Err(PersonalTokenError::Unavailable);
            }
        };
        let version = match grant.rotated {
            Some(rotated) => {
                let bound = TokenPayload::bound(
                    &rotated,
                    payload.login,
                    &connection.credential.provider,
                    &host,
                );
                self.rotate(user, &connection, &bound).await?
            }
            None => Some(connection.version),
        };
        if let (Some(version), Some(expires_at)) = (version, grant.expires_at) {
            self.remember(user, &connection, version, &grant.access_token, expires_at)
                .await;
        }
        Ok(grant.access_token)
    }

    /// The cached access token, when one is there and opens under the row as read; a cache that
    /// cannot be read is only a miss.
    async fn cached(&self, user: UserId, connection: &CallConnection) -> Option<SecretValue> {
        let credential = connection.credential.id;
        let sealed = match self.cache.load(user, credential).await {
            Ok(sealed) => sealed?,
            Err(error) => {
                tracing::warn!(%error, %credential, "the personal token cache could not be read");
                return None;
            }
        };
        let plain = self
            .sealer
            .open(
                connection.team,
                &access_aad(user, credential, connection.version),
                &sealed,
            )
            .await
            .ok()?;
        String::from_utf8(plain).ok().map(SecretValue::new)
    }

    async fn remember(
        &self,
        user: UserId,
        connection: &CallConnection,
        version: u64,
        token: &SecretValue,
        expires_at: Timestamp,
    ) {
        let credential = connection.credential.id;
        let left = expires_at.duration_since(self.clock.now()) - ACCESS_MARGIN;
        let Ok(ttl) = std::time::Duration::try_from(left) else {
            return;
        };
        if ttl.is_zero() {
            return;
        }
        let sealed = match self
            .sealer
            .seal(
                connection.team,
                &access_aad(user, credential, version),
                token.expose().as_bytes(),
            )
            .await
        {
            Ok(sealed) => sealed,
            Err(_) => {
                tracing::warn!(%credential, "a personal access token could not be sealed for the cache");
                return;
            }
        };
        if let Err(error) = self.cache.store(user, credential, &sealed, ttl).await {
            tracing::warn!(%error, %credential, "a personal access token could not be cached");
        }
    }

    /// Stores the long-lived token the provider rotated to; the version the row now has, or `None`
    /// when another write came first (the access token still serves this call, uncached).
    async fn rotate(
        &self,
        user: UserId,
        connection: &CallConnection,
        rotated: &TokenPayload,
    ) -> Result<Option<u64>, PersonalTokenError> {
        let credential = connection.credential.id;
        let plain = serde_json::to_vec(rotated).map_err(|_| PersonalTokenError::Unavailable)?;
        let sealed = self
            .sealer
            .seal(connection.team, &token_aad(user, credential), &plain)
            .await
            .map_err(|_| {
                tracing::error!(%credential, "a rotated personal token could not be sealed");
                PersonalTokenError::Unavailable
            })?;
        let stored = self
            .repo
            .rotate(user, credential, connection.version, &sealed)
            .await
            .map_err(token_store_failure)?;
        Ok(stored.then(|| connection.version.saturating_add(1)))
    }

    /// The provider refused the user's token: the connection asks for a new device flow and its
    /// cached access token goes.
    async fn revoked(&self, user: UserId, connection: &CallConnection) -> PersonalTokenError {
        let credential = connection.credential.id;
        tracing::warn!(%credential, "the provider refused a personal connection's token");
        if let Err(error) = self
            .repo
            .mark_reauth(user, credential, connection.version)
            .await
        {
            tracing::error!(%error, %credential, "a personal connection could not be marked for reauthorization");
        }
        if let Err(error) = self.cache.invalidate(user, credential).await {
            tracing::warn!(%error, %credential, "a personal access token could not be evicted");
        }
        PersonalTokenError::ReauthRequired
    }
}

fn token_store_failure(error: ConnectionRepoError) -> PersonalTokenError {
    tracing::error!(%error, "a personal connection read or write failed");
    PersonalTokenError::Unavailable
}
