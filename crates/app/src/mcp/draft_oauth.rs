//! The OAuth relay of a server draft (design §8.10.12, §8.10.15): the replacement of the legacy
//! temporary server routes `/server/oauth/{id}/{register,authorize}` and their callback.
//!
//! A draft is a server definition that is not saved. Its creator can register a client at the
//! upstream authorization server (the request goes upstream as RFC 7591 metadata), start an
//! authorization and let the upstream's callback bring the token back. The upstream redirects to
//! the console's callback page `/ui/mcp/oauth/callback` (user ruling 2026-12-05), which checks the
//! state the console stored and hands the code to the gateway's own `/callback`, where the parked
//! flow is checked (state, single use, expiry, PKCE). What the flow obtains is attached to the draft, and becomes a server only when the
//! draft is saved through the ordinary save route. The flow itself writes no server row, no
//! client row and no credential.
//!
//! The client a flow runs as is the draft's own registered client, a client id the creator
//! supplied, or an ephemeral client minted for the draft and kept for a short time. There is no
//! other source: an organization's draft never runs as a platform client. Every secret (a client
//! secret, an ephemeral client) is sealed before it is parked and never logged.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{EventId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::server::McpServerDef;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::Clock;
use litellm_ports::mcp::{CredentialUser, CredentialUsers, TokenLock};
pub use litellm_ports::mcp_server_ops::RelayFault;
use litellm_ports::mcp_server_ops::{
    DRAFT_TTL, DraftClientSecret, DraftOAuthClient, DraftUpstream, FlowClient, FlowTarget,
    UpstreamClient, UpstreamRegistration,
};
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

use super::server_ops::{DraftContents, DraftOAuthToken, ServerOpsFlows};
use super::servers::ServerAdminError;
use crate::admin::tenancy::audit_entry;
use crate::oauth::authorize::UpstreamResult;
use crate::oauth::{OAuthConfig, OAuthError, Sealer, sha256_hex};
use crate::platform::acting_user;

const CLIENT_AAD: &str = "lgw-draft-client-v1|";
const EPHEMERAL_AAD: &str = "lgw-draft-ephemeral-v1|";
const FLOW_AAD: &str = "lgw-draft-flow-v1|";
const LONGEST_RETURN: usize = 512;
const OUTCOME_PARAM: &str = "mcp_draft_oauth";
const AUTH_METHODS: [&str; 3] = ["none", "client_secret_basic", "client_secret_post"];
const APPLICATION_TYPES: [&str; 2] = ["native", "web"];

/// Bounds of the relay, from configuration.
#[derive(Debug, Clone, Copy)]
pub struct DraftOAuthConfig {
    /// How long an ephemeral client is kept for reuse.
    pub ephemeral_ttl: Duration,
    /// How long an authorization may take between the redirect and the callback.
    pub state_ttl: Duration,
    /// How long the single flight lock of a mint lives, and how long a waiter waits for it.
    pub lock_ttl: Duration,
    pub lock_poll: Duration,
}

/// The draft store the relay needs: open a draft for its creator, attach what the flow obtained.
pub trait DraftSource: Send + Sync {
    fn open(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<DraftContents, ServerAdminError>> + Send;

    fn attach(
        &self,
        actor: &Actor,
        id: &str,
        client: Option<DraftOAuthClient>,
        token: Option<DraftOAuthToken>,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;

    /// The definition of the saved server `id` when `actor` may register a client for it.
    fn server_target(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<McpServerDef, ServerAdminError>> + Send;

    /// Stores what a registration obtained as the client of the saved server `id`.
    fn store_server_client(
        &self,
        actor: &Actor,
        id: McpServerId,
        client: DraftOAuthClient,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;
}

/// [`DraftSource`] over the server operations, which decide who may read a draft.
pub struct OpsDrafts<S>(pub Arc<S>);

impl<S: ServerOpsFlows> DraftSource for OpsDrafts<S> {
    fn open(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<DraftContents, ServerAdminError>> + Send {
        self.0.open_draft(actor, id)
    }

    fn attach(
        &self,
        actor: &Actor,
        id: &str,
        client: Option<DraftOAuthClient>,
        token: Option<DraftOAuthToken>,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send {
        self.0.attach_draft_oauth(actor, id, client, token)
    }

    fn server_target(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<McpServerDef, ServerAdminError>> + Send {
        self.0.oauth_client_target(actor, id)
    }

    fn store_server_client(
        &self,
        actor: &Actor,
        id: McpServerId,
        client: DraftOAuthClient,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send {
        self.0.register_oauth_client(actor, id, client)
    }
}

/// The actor of a user as the draft store sees them, resolved again for the callback: the roles
/// the user holds now.
pub trait UserActor: Send + Sync {
    fn actor(&self, user: UserId) -> impl Future<Output = Option<Actor>> + Send;
}

/// Reads the definition out of the stored body of a draft.
pub type DefinitionReader = Arc<dyn Fn(&Value) -> Option<McpServerDef> + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DraftOAuthError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("{0}")]
    Invalid(&'static str),
    /// There is no client to run as: none registered, none supplied, and no registration endpoint
    /// to mint one.
    #[error("no client is available for this draft")]
    NoClient,
    #[error("the server already has an upstream OAuth client")]
    AlreadyRegistered,
    #[error("another request is minting the client")]
    Busy,
    #[error(transparent)]
    Upstream(RelayFault),
    #[error("the service is unavailable")]
    Unavailable,
    /// The gateway does not serve the console whose page an upstream redirects a draft's
    /// authorization to, so the flow is not started.
    #[error("the console callback page is not served")]
    NoConsoleCallback,
}

impl From<ServerAdminError> for DraftOAuthError {
    fn from(error: ServerAdminError) -> DraftOAuthError {
        match error {
            ServerAdminError::NotFound => DraftOAuthError::NotFound,
            ServerAdminError::Forbidden => DraftOAuthError::Forbidden,
            ServerAdminError::OauthClientExists => DraftOAuthError::AlreadyRegistered,
            _ => DraftOAuthError::Unavailable,
        }
    }
}

impl From<RelayFault> for DraftOAuthError {
    fn from(fault: RelayFault) -> DraftOAuthError {
        DraftOAuthError::Upstream(fault)
    }
}

/// What a creator may say about the client to register.
#[derive(Debug, Clone, Default)]
pub struct ClientRequest {
    pub client_name: Option<String>,
    pub token_endpoint_auth_method: Option<String>,
    pub application_type: Option<String>,
}

/// The registered client as the creator sees it: never the secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredView {
    pub issuer: String,
    pub client_id: String,
    pub redirect_uris: Vec<String>,
    pub token_endpoint_auth_method: Option<String>,
    pub has_secret: bool,
}

/// The parameters of an authorization of a draft. `return_to` is a path of the console the
/// browser goes back to after the callback.
#[derive(Debug, Clone)]
pub struct DraftAuthorize {
    pub client_id: Option<String>,
    pub scopes: Vec<String>,
    pub return_to: String,
}

/// What the management routes ask of the relay.
pub trait DraftOAuthFlows: Send + Sync + 'static {
    fn register(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
        request: ClientRequest,
    ) -> impl Future<Output = Result<RegisteredView, DraftOAuthError>> + Send;

    /// Registers a client at the upstream of the saved server `id` and stores it as the server's
    /// client, the way saving a draft stores the client of the draft.
    fn register_saved(
        &self,
        actor: &Actor,
        id: McpServerId,
        request: ClientRequest,
    ) -> impl Future<Output = Result<RegisteredView, DraftOAuthError>> + Send;

    /// The upstream authorization URL the creator's browser is sent to.
    fn authorize(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
        request: DraftAuthorize,
    ) -> impl Future<Output = Result<Url, DraftOAuthError>> + Send;
}

/// What `/callback` asks of the relay: whether the `state` belongs to a draft's flow, and if so
/// where to send the browser next.
pub trait DraftCallbacks: Send + Sync {
    /// `None` when the state is not one this relay parked.
    fn callback<'a>(
        &'a self,
        user: UserId,
        result: UpstreamResult<'a>,
    ) -> BoxFuture<'a, Result<Option<String>, OAuthError>>;
}

/// A client a flow runs as, parked sealed.
#[derive(Serialize, Deserialize)]
struct ParkedClient {
    issuer: String,
    client_id: String,
    secret: Option<String>,
    auth_method: Option<String>,
}

impl ParkedClient {
    fn of(client: &UpstreamClient) -> ParkedClient {
        ParkedClient {
            issuer: client.issuer.to_string(),
            client_id: client.client_id.clone(),
            secret: client
                .client_secret
                .as_ref()
                .map(|secret| secret.expose().to_owned()),
            auth_method: client.token_endpoint_auth_method.clone(),
        }
    }
}

/// The ephemeral client of a draft with the instant it stops being handed out.
#[derive(Serialize, Deserialize)]
struct Ephemeral {
    client: ParkedClient,
    expires_at: i64,
}

/// An authorization waiting for the upstream's callback, parked under the upstream `state`.
#[derive(Serialize, Deserialize)]
struct FlowRecord {
    draft: String,
    creator: String,
    client: ParkedClient,
    return_to: String,
    expires_at: i64,
}

pub struct DraftOAuth<H, Up, F, L, U, A, K> {
    drafts: H,
    upstream: Up,
    flows: F,
    lock: L,
    users: U,
    actors: A,
    sealer: Sealer<K>,
    definitions: DefinitionReader,
    clock: Arc<dyn Clock>,
    oauth: Arc<OAuthConfig>,
    cfg: DraftOAuthConfig,
    audit: Arc<dyn AuditSink>,
}

impl<H, Up, F, L, U, A, K> DraftOAuth<H, Up, F, L, U, A, K>
where
    K: SubkeySource,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        drafts: H,
        upstream: Up,
        flows: F,
        lock: L,
        users: U,
        actors: A,
        keys: K,
        definitions: DefinitionReader,
        clock: Arc<dyn Clock>,
        oauth: Arc<OAuthConfig>,
        cfg: DraftOAuthConfig,
        audit: Arc<dyn AuditSink>,
    ) -> DraftOAuth<H, Up, F, L, U, A, K> {
        DraftOAuth {
            drafts,
            upstream,
            flows,
            lock,
            users,
            actors,
            sealer: Sealer::new(keys, SubkeyPurpose::McpDraft),
            definitions,
            clock,
            oauth,
            cfg,
            audit,
        }
    }
}

fn pseudo_server(id: &str) -> Result<McpServerId, DraftOAuthError> {
    Ulid::from_string(id)
        .map(McpServerId::new)
        .map_err(|_| DraftOAuthError::NotFound)
}

fn secs(ttl: Duration) -> i64 {
    i64::try_from(ttl.as_secs()).unwrap_or(i64::MAX)
}

/// A path of the console and nothing else: the callback never redirects to a place the creator
/// named outside the gateway.
fn checked_return(raw: &str) -> Result<&str, DraftOAuthError> {
    let local = raw.starts_with('/')
        && !raw.starts_with("//")
        && raw.len() <= LONGEST_RETURN
        && !raw.contains(['\\', '#'])
        && !raw.chars().any(char::is_control);
    if local {
        Ok(raw)
    } else {
        Err(DraftOAuthError::Invalid(
            "`return_to` must be a path of this console",
        ))
    }
}

fn back_to(return_to: &str, outcome: &str) -> String {
    let separator = if return_to.contains('?') { '&' } else { '?' };
    format!("{return_to}{separator}{OUTCOME_PARAM}={outcome}")
}

fn flow_key(state: &str) -> String {
    format!("draft-flow-{}", sha256_hex(state))
}

fn nonempty(value: Option<String>) -> Option<String> {
    value.filter(|text| !text.trim().is_empty())
}

impl<H, Up, F, L, U, A, K> DraftOAuth<H, Up, F, L, U, A, K>
where
    H: DraftSource,
    Up: DraftUpstream,
    F: FlowStore,
    L: TokenLock,
    U: CredentialUsers,
    A: UserActor,
    K: SubkeySource,
{
    fn seal<T: Serialize>(&self, aad: &str, value: &T) -> Result<Vec<u8>, DraftOAuthError> {
        let plain =
            Zeroizing::new(serde_json::to_vec(value).map_err(|_| DraftOAuthError::Unavailable)?);
        self.sealer
            .seal(aad.as_bytes(), &plain)
            .map_err(|_| DraftOAuthError::Unavailable)
    }

    /// The record sealed for `aad`; a record sealed for anything else, or unreadable, is absent.
    fn open<T: DeserializeOwned>(
        &self,
        aad: &str,
        sealed: &[u8],
    ) -> Result<Option<T>, DraftOAuthError> {
        let opened = self
            .sealer
            .open(aad.as_bytes(), sealed)
            .map_err(|_| DraftOAuthError::Unavailable)?;
        Ok(opened.and_then(|plain| serde_json::from_slice(&plain).ok()))
    }

    /// The gateway's own callback: the redirect a saved server's client is registered with, which
    /// the per-user authorization of the saved server sends.
    fn callback_url(&self) -> Result<Url, DraftOAuthError> {
        Url::parse(&self.oauth.callback_url()).map_err(|_| DraftOAuthError::Unavailable)
    }

    /// The console page a draft's authorization comes back to, from configuration only; a gateway
    /// that does not serve the console refuses before anything is asked of the upstream.
    fn draft_callback_url(&self) -> Result<Url, DraftOAuthError> {
        let url = self
            .oauth
            .draft_callback_url()
            .ok_or(DraftOAuthError::NoConsoleCallback)?;
        Url::parse(&url).map_err(|_| DraftOAuthError::Unavailable)
    }

    fn now(&self) -> i64 {
        self.clock.now().as_second()
    }

    /// The audit row of a relay step of a draft that succeeded (user ruling 2026-12-04); a refused
    /// step writes none. The upstream has already acted, so a failed write is logged and the step
    /// still answers.
    async fn record_step(
        &self,
        actor: &Actor,
        action: &'static str,
        draft: &str,
        org: Option<OrgId>,
        details: Value,
    ) {
        let base = audit_entry(actor, EventId::new(Ulid::new()));
        let row = AuditEntry {
            id: base.id,
            actor_kind: base.actor_kind,
            actor_id: base.actor_id,
            action,
            target_kind: "mcp_server_draft",
            target_id: draft.to_owned(),
            org,
            details,
        };
        if self.audit.record(row).await.is_err() {
            tracing::error!(event = "mcp_draft_oauth_audit_failed", draft, action);
        }
    }

    async fn user(&self, id: UserId) -> Result<CredentialUser, DraftOAuthError> {
        self.users
            .resolve(id)
            .await
            .map_err(|_| DraftOAuthError::Unavailable)?
            .ok_or(DraftOAuthError::Forbidden)
    }

    /// The draft for its creator, and that creator. Anyone else finds nothing.
    async fn contents(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
    ) -> Result<(DraftContents, UserId), DraftOAuthError> {
        let creator = acting_user(actor).ok_or(DraftOAuthError::Forbidden)?;
        let contents = self.drafts.open(actor, id).await?;
        if contents.owner_org != def.owner_org {
            return Err(DraftOAuthError::Invalid(
                "the definition is not the draft's own",
            ));
        }
        Ok((contents, creator))
    }

    async fn parked_client(
        &self,
        draft: &str,
        creator: UserId,
    ) -> Result<Option<ParkedClient>, DraftOAuthError> {
        let key = format!("draft-client-{draft}");
        let Some(sealed) = self
            .flows
            .peek(FlowKind::McpDraft, &key)
            .await
            .map_err(|_| DraftOAuthError::Unavailable)?
        else {
            return Ok(None);
        };
        self.open(&format!("{CLIENT_AAD}{draft}|{creator}"), &sealed)
    }

    async fn park_client(
        &self,
        draft: &str,
        creator: UserId,
        client: &ParkedClient,
    ) -> Result<(), DraftOAuthError> {
        let sealed = self.seal(&format!("{CLIENT_AAD}{draft}|{creator}"), client)?;
        self.flows
            .put(
                FlowKind::McpDraft,
                &format!("draft-client-{draft}"),
                &sealed,
                DRAFT_TTL,
            )
            .await
            .map_err(|_| DraftOAuthError::Unavailable)
    }

    /// The RFC 7591 metadata of a client of `def` registered with `redirect_uris`.
    fn registration(
        def: &McpServerDef,
        request: ClientRequest,
        redirect_uris: Vec<String>,
    ) -> Result<UpstreamRegistration, DraftOAuthError> {
        let method =
            nonempty(request.token_endpoint_auth_method).unwrap_or_else(|| "none".to_owned());
        if !AUTH_METHODS.contains(&method.as_str()) {
            return Err(DraftOAuthError::Invalid(
                "`token_endpoint_auth_method` is not supported",
            ));
        }
        if let Some(kind) = &request.application_type
            && !APPLICATION_TYPES.contains(&kind.as_str())
        {
            return Err(DraftOAuthError::Invalid(
                "`application_type` must be native or web",
            ));
        }
        Ok(UpstreamRegistration {
            client_name: nonempty(request.client_name).unwrap_or_else(|| def.name.clone()),
            redirect_uris,
            grant_types: vec!["authorization_code".to_owned(), "refresh_token".to_owned()],
            response_types: vec!["code".to_owned()],
            token_endpoint_auth_method: method,
            application_type: request.application_type,
        })
    }

    /// Registers a client for `def` at its upstream authorization server and returns what was
    /// registered, as stored with a draft or a saved server, with the redirect the upstream
    /// recorded (the requested `redirect_uris` when it echoes none).
    async fn register_upstream(
        &self,
        def: &McpServerDef,
        request: ClientRequest,
        redirect_uris: Vec<String>,
    ) -> Result<(UpstreamClient, DraftOAuthClient), DraftOAuthError> {
        let registration = Self::registration(def, request, redirect_uris)?;
        let client = self.upstream.register(def, &registration).await?;
        let redirect_uris = if client.redirect_uris.is_empty() {
            registration.redirect_uris
        } else {
            client.redirect_uris.clone()
        };
        let stored = DraftOAuthClient {
            issuer: client.issuer.to_string(),
            client_id: client.client_id.clone(),
            redirect_uris,
            expires_at: client.secret_expires_at,
            token_endpoint_auth_method: client.token_endpoint_auth_method.clone(),
            client_secret: client
                .client_secret
                .clone()
                .map(|secret| DraftClientSecret {
                    secret,
                    token_endpoint: client.token_endpoint.clone(),
                }),
        };
        Ok((client, stored))
    }

    /// The registered client as the creator sees it: never the secret.
    fn registered_view(client: UpstreamClient, stored: DraftOAuthClient) -> RegisteredView {
        RegisteredView {
            issuer: stored.issuer,
            client_id: stored.client_id,
            redirect_uris: stored.redirect_uris,
            token_endpoint_auth_method: client.token_endpoint_auth_method,
            has_secret: client.client_secret.is_some(),
        }
    }

    async fn register_client(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
        request: ClientRequest,
    ) -> Result<RegisteredView, DraftOAuthError> {
        // The draft flow sends the console page; the gateway's own callback is registered too, for
        // the per-user authorization of the server the draft becomes when it is saved.
        let redirect_uris = vec![
            self.draft_callback_url()?.to_string(),
            self.callback_url()?.to_string(),
        ];
        let (_, creator) = self.contents(actor, id, def).await?;
        let (client, stored) = self.register_upstream(def, request, redirect_uris).await?;
        self.park_client(id, creator, &ParkedClient::of(&client))
            .await?;
        self.drafts
            .attach(actor, id, Some(stored.clone()), None)
            .await?;
        self.record_step(
            actor,
            "mcp_server_draft.oauth_register",
            id,
            def.owner_org,
            json!({"issuer": stored.issuer, "has_secret": client.client_secret.is_some()}),
        )
        .await;
        tracing::info!(
            event = "mcp_draft_client_registered",
            draft = id,
            user = %creator,
            has_secret = client.client_secret.is_some()
        );
        Ok(Self::registered_view(client, stored))
    }

    /// Registers a client for a saved server and stores it the way saving a draft stores its
    /// client. Only a caller who may write the server, and only while it has no client.
    async fn register_saved_server(
        &self,
        actor: &Actor,
        id: McpServerId,
        request: ClientRequest,
    ) -> Result<RegisteredView, DraftOAuthError> {
        let creator = acting_user(actor).ok_or(DraftOAuthError::Forbidden)?;
        let def = self.drafts.server_target(actor, id).await?;
        let redirect_uris = vec![self.callback_url()?.to_string()];
        let (client, stored) = self.register_upstream(&def, request, redirect_uris).await?;
        self.drafts
            .store_server_client(actor, id, stored.clone())
            .await?;
        tracing::info!(
            event = "mcp_server_client_registered",
            server = %id,
            user = %creator,
            has_secret = client.client_secret.is_some()
        );
        Ok(Self::registered_view(client, stored))
    }

    /// The ephemeral client of the draft: the one kept for reuse while it lasts, else one minted
    /// at the upstream. Concurrent mints of one draft are single flight across instances, so a
    /// reload of the authorize page or a retry never registers a second upstream client.
    async fn ephemeral(
        &self,
        id: &str,
        creator: UserId,
        def: &McpServerDef,
    ) -> Result<ParkedClient, DraftOAuthError> {
        if let Some(client) = self.kept_ephemeral(id, creator).await? {
            return Ok(client);
        }
        let name = format!("mcp-draft-ephemeral:{id}");
        let deadline = tokio::time::Instant::now() + self.cfg.lock_ttl;
        loop {
            let held = self
                .lock
                .try_acquire(&name, self.cfg.lock_ttl)
                .await
                .map_err(|_| DraftOAuthError::Unavailable)?;
            if let Some(holder) = held {
                let minted = self.mint_ephemeral(id, creator, def).await;
                if self.lock.release(&name, &holder).await.is_err() {
                    tracing::warn!(
                        event = "mcp_draft_mint_lock_not_released",
                        "the lock expires on its own"
                    );
                }
                return minted;
            }
            if let Some(client) = self.kept_ephemeral(id, creator).await? {
                return Ok(client);
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(DraftOAuthError::Busy);
            }
            tokio::time::sleep(self.cfg.lock_poll).await;
        }
    }

    async fn kept_ephemeral(
        &self,
        id: &str,
        creator: UserId,
    ) -> Result<Option<ParkedClient>, DraftOAuthError> {
        let Some(sealed) = self
            .flows
            .peek(FlowKind::McpCache, &format!("draft-ephemeral-{id}"))
            .await
            .map_err(|_| DraftOAuthError::Unavailable)?
        else {
            return Ok(None);
        };
        let kept: Option<Ephemeral> =
            self.open(&format!("{EPHEMERAL_AAD}{id}|{creator}"), &sealed)?;
        Ok(kept
            .filter(|kept| kept.expires_at > self.now())
            .map(|kept| kept.client))
    }

    async fn mint_ephemeral(
        &self,
        id: &str,
        creator: UserId,
        def: &McpServerDef,
    ) -> Result<ParkedClient, DraftOAuthError> {
        if let Some(client) = self.kept_ephemeral(id, creator).await? {
            return Ok(client);
        }
        // An ephemeral client only ever runs the draft flow, which sends the console page.
        let redirect_uris = vec![self.draft_callback_url()?.to_string()];
        let registration = Self::registration(def, ClientRequest::default(), redirect_uris)?;
        let client = match self.upstream.register(def, &registration).await {
            Ok(client) => client,
            Err(RelayFault::NoRegistration) => return Err(DraftOAuthError::NoClient),
            Err(fault) => return Err(fault.into()),
        };
        let parked = ParkedClient::of(&client);
        let kept = Ephemeral {
            client: ParkedClient::of(&client),
            expires_at: self.now().saturating_add(secs(self.cfg.ephemeral_ttl)),
        };
        let sealed = self.seal(&format!("{EPHEMERAL_AAD}{id}|{creator}"), &kept)?;
        self.flows
            .put(
                FlowKind::McpCache,
                &format!("draft-ephemeral-{id}"),
                &sealed,
                self.cfg.ephemeral_ttl,
            )
            .await
            .map_err(|_| DraftOAuthError::Unavailable)?;
        tracing::info!(event = "mcp_draft_ephemeral_client_minted", draft = id, user = %creator);
        Ok(parked)
    }

    /// The draft's own registered client, else the one the creator named, else an ephemeral one.
    async fn pick_client(
        &self,
        contents: &DraftContents,
        creator: UserId,
        def: &McpServerDef,
        supplied: Option<String>,
    ) -> Result<ParkedClient, DraftOAuthError> {
        if let Some(registered) = &contents.oauth_client {
            let parked = self.parked_client(&contents.id, creator).await?;
            return Ok(match parked {
                Some(parked) if parked.client_id == registered.client_id => parked,
                _ => ParkedClient {
                    issuer: registered.issuer.clone(),
                    client_id: registered.client_id.clone(),
                    secret: None,
                    auth_method: None,
                },
            });
        }
        if let Some(client_id) = nonempty(supplied) {
            let issuer = self.upstream.issuer(def).await?;
            return Ok(ParkedClient {
                issuer: issuer.to_string(),
                client_id,
                secret: None,
                auth_method: Some("none".to_owned()),
            });
        }
        self.ephemeral(&contents.id, creator, def).await
    }

    async fn start_flow(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
        request: DraftAuthorize,
    ) -> Result<Url, DraftOAuthError> {
        let redirect = self.draft_callback_url()?;
        let (contents, creator) = self.contents(actor, id, def).await?;
        let return_to = checked_return(&request.return_to)?.to_owned();
        let user = self.user(creator).await?;
        let client = self
            .pick_client(&contents, creator, def, request.client_id)
            .await?;
        let issuer = Url::parse(&client.issuer).map_err(|_| DraftOAuthError::Unavailable)?;
        let secret = client.secret.as_deref().map(SecretValue::new);
        let target = FlowTarget {
            draft: pseudo_server(id)?,
            user: user.id,
            org: user.org,
            email: user.email.as_deref(),
            def,
        };
        let flow_client = FlowClient {
            issuer: &issuer,
            client_id: &client.client_id,
            secret: secret.as_ref(),
            auth_method: client.auth_method.as_deref(),
        };
        let url = self
            .upstream
            .authorize(&target, &flow_client, &redirect, &request.scopes)
            .await?;
        let state = url
            .query_pairs()
            .find(|(name, _)| name == "state")
            .map(|(_, value)| value.into_owned())
            .ok_or_else(|| RelayFault::UpstreamFault("the flow has no state".to_owned()))?;
        let key = flow_key(&state);
        let record = FlowRecord {
            draft: id.to_owned(),
            creator: creator.to_string(),
            client,
            return_to,
            expires_at: self.now().saturating_add(secs(self.cfg.state_ttl)),
        };
        let sealed = self.seal(&format!("{FLOW_AAD}{key}"), &record)?;
        self.flows
            .put(FlowKind::OAuthFlow, &key, &sealed, self.cfg.state_ttl)
            .await
            .map_err(|_| DraftOAuthError::Unavailable)?;
        self.record_step(
            actor,
            "mcp_server_draft.oauth_authorize",
            id,
            def.owner_org,
            json!({"issuer": issuer.as_str(), "scopes": request.scopes}),
        )
        .await;
        tracing::info!(event = "mcp_draft_authorization_started", draft = id, user = %creator);
        Ok(url)
    }

    /// Redeems the callback's code and attaches the token to the draft the flow belongs to.
    async fn finish(
        &self,
        record: &FlowRecord,
        user: UserId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> Result<(), DraftOAuthError> {
        let actor = self
            .actors
            .actor(user)
            .await
            .ok_or(DraftOAuthError::Forbidden)?;
        let contents = self.drafts.open(&actor, &record.draft).await?;
        let def = (self.definitions)(&contents.body).ok_or(DraftOAuthError::Unavailable)?;
        let row = self.user(user).await?;
        let client_issuer =
            Url::parse(&record.client.issuer).map_err(|_| DraftOAuthError::Unavailable)?;
        let secret = record.client.secret.as_deref().map(SecretValue::new);
        let target = FlowTarget {
            draft: pseudo_server(&record.draft)?,
            user: row.id,
            org: row.org,
            email: row.email.as_deref(),
            def: &def,
        };
        let client = FlowClient {
            issuer: &client_issuer,
            client_id: &record.client.client_id,
            secret: secret.as_ref(),
            auth_method: record.client.auth_method.as_deref(),
        };
        let grant = self
            .upstream
            .redeem(&target, &client, code, state, issuer)
            .await?;
        self.drafts
            .attach(
                &actor,
                &record.draft,
                None,
                Some(DraftOAuthToken {
                    secret: grant.access,
                    expires_at: Some(grant.expires_at),
                    scopes: grant.scopes,
                    issuer: Some(record.client.issuer.clone()),
                    subject: None,
                }),
            )
            .await?;
        Ok(())
    }

    async fn continue_flow(
        &self,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> Result<Option<String>, OAuthError> {
        let state = match result {
            UpstreamResult::Code { state, .. } | UpstreamResult::Denied { state } => state,
        };
        let key = flow_key(state);
        let parked = self
            .flows
            .peek(FlowKind::OAuthFlow, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        if parked.is_none() {
            return Ok(None);
        }
        let ended = || OAuthError::access_denied("the authorization flow has ended");
        let sealed = self
            .flows
            .take(FlowKind::OAuthFlow, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(ended)?;
        let record: FlowRecord = self
            .open(&format!("{FLOW_AAD}{key}"), &sealed)
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(ended)?;
        if record.creator != user.to_string() || record.expires_at <= self.now() {
            return Err(ended());
        }
        let outcome = match result {
            UpstreamResult::Denied { .. } => "denied",
            UpstreamResult::Code {
                code,
                state,
                issuer,
            } => match self.finish(&record, user, code, state, issuer).await {
                Ok(()) => {
                    tracing::info!(event = "mcp_draft_authorization_completed", draft = %record.draft, %user);
                    "connected"
                }
                Err(error) => {
                    tracing::warn!(event = "mcp_draft_authorization_failed", draft = %record.draft, %user, %error);
                    "failed"
                }
            },
        };
        Ok(Some(back_to(&record.return_to, outcome)))
    }
}

impl<H, Up, F, L, U, A, K> DraftOAuthFlows for DraftOAuth<H, Up, F, L, U, A, K>
where
    H: DraftSource + 'static,
    Up: DraftUpstream + 'static,
    F: FlowStore + 'static,
    L: TokenLock + 'static,
    U: CredentialUsers + 'static,
    A: UserActor + 'static,
    K: SubkeySource + 'static,
{
    fn register(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
        request: ClientRequest,
    ) -> impl Future<Output = Result<RegisteredView, DraftOAuthError>> + Send {
        self.register_client(actor, id, def, request)
    }

    fn register_saved(
        &self,
        actor: &Actor,
        id: McpServerId,
        request: ClientRequest,
    ) -> impl Future<Output = Result<RegisteredView, DraftOAuthError>> + Send {
        self.register_saved_server(actor, id, request)
    }

    fn authorize(
        &self,
        actor: &Actor,
        id: &str,
        def: &McpServerDef,
        request: DraftAuthorize,
    ) -> impl Future<Output = Result<Url, DraftOAuthError>> + Send {
        self.start_flow(actor, id, def, request)
    }
}

impl<H, Up, F, L, U, A, K> DraftCallbacks for DraftOAuth<H, Up, F, L, U, A, K>
where
    H: DraftSource + 'static,
    Up: DraftUpstream + 'static,
    F: FlowStore + 'static,
    L: TokenLock + 'static,
    U: CredentialUsers + 'static,
    A: UserActor + 'static,
    K: SubkeySource + 'static,
{
    fn callback<'a>(
        &'a self,
        user: UserId,
        result: UpstreamResult<'a>,
    ) -> BoxFuture<'a, Result<Option<String>, OAuthError>> {
        Box::pin(self.continue_flow(user, result))
    }
}
