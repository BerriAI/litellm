//! The gateway as OAuth authorization server (design §8.10.12, plan P7 Tasks 25 to 28b).
//!
//! One-time state (authorization codes, upstream `state`, device codes, connection flows, BYOK
//! codes) lives in `FlowStore` and is consumed with an atomic take; refresh token families live in
//! PostgreSQL, where only hashes are stored. A secret never appears in a log, a span or a `Debug`
//! rendering: tokens are `SecretValue`, records that hold one are sealed before they are parked.

pub mod adapters;
pub mod authorize;
pub mod bridge;
pub mod byok;
pub mod device;
pub mod envelope;
pub mod error;
pub mod exchange;
pub mod grants;
pub mod registration;
pub mod token;

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use futures_util::future::BoxFuture;
use litellm_domain::oauth::grant::{AUTH_CODE_TTL, MANUAL_CODE_TTL};
use litellm_domain::oauth::redirect::RedirectPolicy;
use litellm_ports::clock::SecretRng;
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use rand::RngCore;
use rand::rngs::OsRng;
use sha2::{Digest, Sha256};
use url::Url;
use zeroize::Zeroizing;

pub use error::{OAuthError, OAuthErrorKind};

const NONCE_LEN: usize = 12;
const RANDOM_TOKEN_BYTES: usize = 32;

/// Deployment settings of the authorization server. `public_base` is the only external base: no
/// endpoint, issuer or redirect is ever derived from a request's `Host` header.
#[derive(Debug, Clone)]
pub struct OAuthConfig {
    pub public_base: Url,
    pub redirect: RedirectPolicy,
    /// How long a connection flow (the browser's `/authorize` session) lives.
    pub flow_ttl: Duration,
    /// How long an authorization code lives; the manual copy mode uses `manual_code_ttl`.
    pub code_ttl: Duration,
    pub manual_code_ttl: Duration,
    /// How long a fetched client id metadata document is trusted.
    pub cimd_ttl: Duration,
    /// The poll interval a device authorization announces.
    pub device_interval: Duration,
    /// The console that replaces the built-in connection page (plan OD-1): the one place
    /// `/authorize/flow` may redirect to. Only a configured value ever is a target; nothing a
    /// request carries is.
    console_url: Option<Url>,
    /// Whether the gateway serves its own console under `/ui` of `public_base` (`console.enabled`):
    /// the page a draft's upstream authorization comes back to lives there.
    console_served: bool,
}

impl OAuthConfig {
    pub fn new(public_base: Url, redirect: RedirectPolicy) -> OAuthConfig {
        OAuthConfig {
            public_base,
            redirect,
            flow_ttl: Duration::from_secs(600),
            code_ttl: AUTH_CODE_TTL,
            manual_code_ttl: MANUAL_CODE_TTL,
            cimd_ttl: Duration::from_secs(24 * 3_600),
            device_interval: Duration::from_secs(5),
            console_url: None,
            console_served: false,
        }
    }

    /// The configured console. A value that is not an absolute http(s) URL with a host, or that
    /// carries a user, a query or a fragment, is not kept: the built-in page then serves, and
    /// nothing redirects.
    pub fn with_console(mut self, console: Option<Url>) -> OAuthConfig {
        self.console_url = console.filter(|url| {
            matches!(url.scheme(), "http" | "https")
                && url.host().is_some()
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
        });
        self
    }

    /// Records whether the gateway serves its console under `/ui`; only configuration says so.
    pub fn with_console_served(mut self, served: bool) -> OAuthConfig {
        self.console_served = served;
        self
    }

    /// Where the connection page of the console is, when a console is configured: its base with
    /// the fixed path `authorize/flow`. Never built from a request.
    pub fn console_flow_url(&self) -> Option<Url> {
        let console = self.console_url.as_ref()?;
        let mut target = console.clone();
        let path = format!("{}/authorize/flow", console.path().trim_end_matches('/'));
        target.set_path(&path);
        Some(target)
    }

    /// The issuer: the external base without a trailing slash.
    pub fn issuer(&self) -> String {
        self.public_base.as_str().trim_end_matches('/').to_owned()
    }

    /// The absolute URL of `path` under the external base.
    pub fn url(&self, path: &str) -> String {
        format!("{}/{}", self.issuer(), path.trim_start_matches('/'))
    }

    /// The upstream redirect URI the gateway registers with upstream authorization servers.
    pub fn callback_url(&self) -> String {
        self.url("callback")
    }

    /// The console page an upstream sends a server draft's authorization back to (user ruling
    /// 2026-12-05): `ui/mcp/oauth/callback` under the external base. It is built from configuration
    /// only, never from a request's `Host` or forwarded headers; `None` when the gateway does not
    /// serve its console, and the draft flow then does not start.
    pub fn draft_callback_url(&self) -> Option<String> {
        self.console_served
            .then(|| self.url("ui/mcp/oauth/callback"))
    }
}

/// A fresh 256-bit URL-safe random value: authorization codes, refresh tokens, flow handles.
pub(crate) fn random_token(rng: &dyn SecretRng) -> String {
    let mut bytes = Zeroizing::new([0_u8; RANDOM_TOKEN_BYTES]);
    rng.fill(bytes.as_mut_slice());
    URL_SAFE_NO_PAD.encode(bytes.as_slice())
}

pub(crate) fn sha256(input: &str) -> [u8; 32] {
    Sha256::digest(input.as_bytes()).into()
}

pub(crate) fn sha256_hex(input: &str) -> String {
    hex::encode(sha256(input))
}

/// AES-256-GCM under the subkey ring of one purpose. The first key of the ring seals, every key
/// opens, and the associated data names what the record is for, so a record sealed for one use
/// does not open for another.
pub(crate) struct Sealer<K> {
    keys: K,
    purpose: SubkeyPurpose,
}

impl<K: SubkeySource> Sealer<K> {
    pub(crate) fn new(keys: K, purpose: SubkeyPurpose) -> Sealer<K> {
        Sealer { keys, purpose }
    }

    pub(crate) fn seal(&self, aad: &[u8], plain: &[u8]) -> Result<Vec<u8>, OAuthError> {
        let ring = self
            .keys
            .subkeys(self.purpose)
            .map_err(|_| OAuthError::unavailable())?;
        let active = ring.first().ok_or_else(OAuthError::unavailable)?;
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(active.as_slice()));
        let mut nonce = [0_u8; NONCE_LEN];
        OsRng.fill_bytes(&mut nonce);
        let sealed = cipher
            .encrypt(Nonce::from_slice(&nonce), Payload { msg: plain, aad })
            .map_err(|_| OAuthError::server_error())?;
        Ok([nonce.as_slice(), &sealed].concat())
    }

    /// The plaintext, or `None` for anything that was not sealed for `aad` under a key of the ring.
    pub(crate) fn open(
        &self,
        aad: &[u8],
        sealed: &[u8],
    ) -> Result<Option<Zeroizing<Vec<u8>>>, OAuthError> {
        let Some((nonce, body)) = sealed.split_at_checked(NONCE_LEN) else {
            return Ok(None);
        };
        let ring = self
            .keys
            .subkeys(self.purpose)
            .map_err(|_| OAuthError::unavailable())?;
        Ok(ring.iter().find_map(|key| {
            Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()))
                .decrypt(Nonce::from_slice(nonce), Payload { msg: body, aad })
                .ok()
                .map(Zeroizing::new)
        }))
    }
}

/// The subkey source the services share, held as a trait object.
#[derive(Clone)]
pub struct SharedKeys(pub std::sync::Arc<dyn SubkeySource>);

impl SubkeySource for SharedKeys {
    fn subkeys(
        &self,
        purpose: SubkeyPurpose,
    ) -> Result<Vec<Zeroizing<[u8; 32]>>, litellm_ports::secrets::EnvelopeError> {
        self.0.subkeys(purpose)
    }
}

use litellm_domain::ids::{McpServerId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::client::{RegisteredClient, RegistrationRequest};
use litellm_ports::oauth::{EnvelopeJws, GrantRepo, OAuthClientRepo};
use litellm_ports::sessions::FlowStore;
use litellm_util::secret::SecretValue as Secret;

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize as decide};
use litellm_domain::ids::OrgId;
use litellm_ports::media::{DocumentFetcher, FetchScope};
use litellm_ports::tenancy::Actor;

use self::authorize::{
    AuthorizeFailure, AuthorizeRequest, AuthorizeService, AuthorizeStep, FlowView, ResourceAuth,
    ResourceDirectory, UpstreamAuthorizer, UpstreamResult, UserTeams,
};

/// The answer to a grant type this deployment does not serve: no identity provider is configured.
fn unsupported_grant() -> OAuthError {
    OAuthError::new(
        OAuthErrorKind::UnsupportedGrantType,
        "the grant type is not supported",
    )
}

/// The largest protected resource document of an upstream the gateway relays.
const MAX_PASSTHROUGH_BYTES: u64 = 64 * 1024;

/// Whether `actor` may introspect the tokens of every user: the platform wide read of per-user MCP
/// credentials. Anyone else sees only their own tokens.
pub fn reads_all_grants(actor: &Actor) -> bool {
    matches!(
        decide(
            &actor.subject,
            &Action::Read(AdminResource::McpUserCredentials),
            &Target::default()
        ),
        Decision::Allow
    )
}
use crate::mcp::draft_oauth::DraftCallbacks;

use self::bridge::{BridgeService, BridgedTokens};
use self::byok::{ByokRequest, ByokServers, ByokService, ByokTarget};
use self::device::{DevicePrompt, DeviceService, DeviceStart};
use self::envelope::BridgeEnvelopes;
use self::exchange::{ClientAuth, IdentityExchange};
use self::grants::{GrantService, Introspection, IssuedTokens};
use self::registration::RegistrationService;
use self::token::{CodeExchange, TokenService};

/// Everything the HTTP layer asks of the authorization server. One trait, so that the routes are
/// generic over one service and a test can answer for the whole of it.
pub trait OAuthFlows: Send + Sync + 'static {
    fn config(&self) -> &OAuthConfig;

    /// Whether `scope` may be shown to an anonymous caller (see `ResourceDirectory::public`): a
    /// resource that is not, and a name that does not exist, get the same answer.
    fn resource_public(&self, scope: &RouteScope) -> bool;

    /// How a resource that exists authorizes: which protected resource document it serves.
    fn resource_auth(&self, scope: &RouteScope) -> ResourceAuth;

    /// The protected resource document of an upstream, fetched through the outbound URL policy.
    fn passthrough_document(
        &self,
        metadata: &Url,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<serde_json::Value, OAuthError>> + Send;

    fn register(
        &self,
        req: RegistrationRequest,
    ) -> impl Future<Output = Result<RegisteredClient, OAuthError>> + Send;

    /// Whether a downstream client may register at the relay of `scope`. Refused (an
    /// `invalid_client_metadata` error) where the server's shared upstream client is confidential:
    /// the gateway does not share confidential upstream clients, and never returns their secret.
    fn registration_allowed(
        &self,
        scope: &RouteScope,
    ) -> impl Future<Output = Result<(), OAuthError>> + Send;

    fn authorize_start(
        &self,
        req: AuthorizeRequest,
        user: Option<UserId>,
    ) -> impl Future<Output = Result<AuthorizeStep, AuthorizeFailure>> + Send;

    fn flow_page(
        &self,
        handle: &Secret,
        user: UserId,
    ) -> impl Future<Output = Result<FlowView, OAuthError>> + Send;

    fn connect(
        &self,
        handle: &Secret,
        user: UserId,
        server: McpServerId,
    ) -> impl Future<Output = Result<Url, OAuthError>> + Send;

    fn upstream_callback(
        &self,
        handle: &Secret,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> impl Future<Output = Result<(), OAuthError>> + Send;

    fn complete(
        &self,
        handle: &Secret,
        user: UserId,
        team: Option<TeamId>,
    ) -> impl Future<Output = Result<String, OAuthError>> + Send;

    fn authorization_code(
        &self,
        req: CodeExchange<'_>,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send;

    fn refresh_token(
        &self,
        client_id: &str,
        refresh: &Secret,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send;

    fn device_start(
        &self,
        client_id: &str,
        scope: Option<&str>,
    ) -> impl Future<Output = Result<DeviceStart, OAuthError>> + Send;

    fn device_prompt(
        &self,
        user: UserId,
        typed: &str,
    ) -> impl Future<Output = Result<DevicePrompt, OAuthError>> + Send;

    fn device_decide(
        &self,
        user: UserId,
        typed: &str,
        team: Option<TeamId>,
        approve: bool,
    ) -> impl Future<Output = Result<(), OAuthError>> + Send;

    fn device_poll(
        &self,
        client_id: &str,
        device_code: &Secret,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send;

    fn revoke(&self, token: &Secret) -> impl Future<Output = Result<(), OAuthError>> + Send;

    fn introspect(
        &self,
        token: &Secret,
        caller: Option<UserId>,
        reads_all: bool,
    ) -> impl Future<Output = Result<Introspection, OAuthError>> + Send;

    /// RFC 7523 for an ID-JAG: a trusted application presents an identity provider's assertion.
    fn jwt_bearer(
        &self,
        client: ClientAuth<'_>,
        assertion: &Secret,
        scope: Option<&str>,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send;

    /// RFC 8693: a subject token of the identity provider is exchanged for a gateway credential.
    fn token_exchange(
        &self,
        client: ClientAuth<'_>,
        subject_token: &Secret,
        subject_token_type: Option<&str>,
        scope: Option<&str>,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send;

    /// The BYOK page's request check: a registered loopback client, S256 PKCE and a server this
    /// user may give a key for.
    fn byok_check(
        &self,
        user: UserId,
        req: &ByokRequest,
    ) -> impl Future<Output = Result<ByokTarget, OAuthError>> + Send;

    /// Parks the key the user typed and returns the redirect back to the client.
    fn byok_submit(
        &self,
        user: UserId,
        req: &ByokRequest,
        api_key: Secret,
    ) -> impl Future<Output = Result<String, OAuthError>> + Send;

    /// Redeems a BYOK code for a session token of that one server.
    fn byok_token(
        &self,
        client_id: &str,
        code: &Secret,
        redirect_uri: Option<&str>,
        verifier: Option<&Secret>,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send;

    /// The upstream redirect back to `/callback` of a bridged authorization: where to send the
    /// browser next, the client with a bridge code or the error.
    fn bridge_callback(
        &self,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> impl Future<Output = Result<String, OAuthError>> + Send;

    /// `authorization_code` with a bridge code (see [`bridge::is_bridge_code`]): envelopes.
    fn bridge_code(
        &self,
        req: CodeExchange<'_>,
    ) -> impl Future<Output = Result<BridgedTokens, OAuthError>> + Send;

    /// `refresh_token` with a refresh envelope (see [`bridge::is_bridge_refresh`]).
    fn bridge_refresh(
        &self,
        client_id: &str,
        refresh: &Secret,
    ) -> impl Future<Output = Result<BridgedTokens, OAuthError>> + Send;

    /// The upstream redirect back to `/callback` of an authorization a server draft started: where
    /// to send the browser next, or `None` when `state` is no draft's (the callback is then another
    /// flow's). A gateway without draft authorizations answers `None`.
    fn draft_callback(
        &self,
        _user: UserId,
        _result: UpstreamResult<'_>,
    ) -> impl Future<Output = Result<Option<String>, OAuthError>> + Send {
        async { Ok(None) }
    }

    /// The public keys the gateway signs its tokens with, as a JWK Set: its own token keys and the
    /// keys of the `jwt_signer` servers it signs upstream tokens with (design §8.10.9).
    fn jwks(&self) -> impl Future<Output = serde_json::Value> + Send;

    /// The JWK Set of one MCP server's upstream signing keys, served at
    /// `GET /.well-known/mcp-servers/{server_id}/jwks.json` (design §8.10.9 E-JWT-3, user ruling
    /// 2026-12-05): its current, next and still published retired public keys. `None` unless
    /// `server` is an active `jwt_signer` server, platform or organization owned.
    fn server_jwks(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Option<serde_json::Value>> + Send;

    /// Ends every grant of `user`: the user was disabled, deleted or logged out.
    fn revoke_user_grants(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<u64, OAuthError>> + Send;
}

/// The public JWKs of the keys the gateway signs upstream MCP tokens with (design §8.10.9): the
/// platform servers' keys in the same JWK Set as the keys of its own tokens, and every active
/// signer's keys, an organization's included, in a JWK Set of its own.
pub trait UpstreamSigningKeys: Send + Sync {
    /// The keys of the platform's servers, for the shared JWK Set.
    fn keys(&self) -> BoxFuture<'_, Vec<serde_json::Value>>;

    /// The keys of the one server `server`, for its own JWK Set; `None` unless it is an active
    /// `jwt_signer` server. A server that is not one never reaches the key store.
    fn server_keys(&self, server: McpServerId) -> BoxFuture<'_, Option<Vec<serde_json::Value>>>;
}

/// `base` (a JWK Set) followed by the `extra` keys. A key whose `kid` is already in the set, or is
/// missing, is left out, so a signing server can never replace or shadow a key of the
/// authorization server.
pub fn merge_jwks(base: &serde_json::Value, extra: Vec<serde_json::Value>) -> serde_json::Value {
    let mut keys = base
        .get("keys")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    for key in extra {
        let Some(kid) = key.get("kid").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let taken = keys
            .iter()
            .any(|have| have.get("kid").and_then(serde_json::Value::as_str) == Some(kid));
        if !taken {
            keys.push(key);
        }
    }
    serde_json::json!({ "keys": keys })
}

/// The authorization server: its services behind [`OAuthFlows`].
pub struct OAuthServer<R, F, G, T, U, D, S> {
    cfg: Arc<OAuthConfig>,
    registration: Arc<RegistrationService<R, F>>,
    authorize: AuthorizeService<RegistrationService<R, F>, F, T, U, D>,
    tokens: TokenService<RegistrationService<R, F>, F, G>,
    device: DeviceService<RegistrationService<R, F>, F, G, T>,
    byok: ByokService<RegistrationService<R, F>, F, G, T, S>,
    bridge: BridgeService<RegistrationService<R, F>, F, U>,
    exchange: Option<Arc<dyn IdentityExchange>>,
    grants: Arc<GrantService<G>>,
    resources: Arc<dyn ResourceDirectory>,
    fetcher: Arc<dyn DocumentFetcher>,
    jwks: serde_json::Value,
    drafts: Option<Arc<dyn DraftCallbacks>>,
    upstream_keys: Option<Arc<dyn UpstreamSigningKeys>>,
}

impl<R, F, G, T, U, D, S> OAuthServer<R, F, G, T, U, D, S>
where
    R: OAuthClientRepo,
    F: FlowStore + Clone,
    G: GrantRepo,
    T: UserTeams + Clone,
    U: UpstreamAuthorizer + Clone,
    D: ResourceDirectory + Clone + 'static,
    S: ByokServers + 'static,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: Arc<OAuthConfig>,
        registration: Arc<RegistrationService<R, F>>,
        grants: Arc<GrantService<G>>,
        flows: F,
        teams: T,
        upstream: U,
        resources: D,
        byok_servers: S,
        exchange: Option<Arc<dyn IdentityExchange>>,
        jws: Arc<dyn EnvelopeJws>,
        keys: SharedKeys,
        rng: Arc<dyn SecretRng>,
        clock: Arc<dyn litellm_ports::clock::Clock>,
        fetcher: Arc<dyn DocumentFetcher>,
        jwks: serde_json::Value,
    ) -> OAuthServer<R, F, G, T, U, D, S> {
        let directory: Arc<dyn ResourceDirectory> = Arc::new(resources.clone());
        let bridge = BridgeService::new(
            Arc::clone(&registration),
            flows.clone(),
            upstream.clone(),
            Arc::new(BridgeEnvelopes::new(
                jws,
                keys.clone(),
                Arc::clone(&clock),
                Arc::clone(&cfg),
            )),
            keys.clone(),
            Arc::clone(&rng),
            Arc::clone(&clock),
            Arc::clone(&cfg),
        );
        OAuthServer {
            authorize: AuthorizeService::new(
                Arc::clone(&registration),
                flows.clone(),
                teams.clone(),
                upstream,
                resources,
                keys.clone(),
                Arc::clone(&rng),
                Arc::clone(&clock),
                Arc::clone(&cfg),
            ),
            tokens: TokenService::new(
                Arc::clone(&registration),
                flows.clone(),
                Arc::clone(&grants),
                keys.clone(),
                Arc::clone(&clock),
            ),
            byok: ByokService::new(
                Arc::clone(&registration),
                flows.clone(),
                Arc::clone(&grants),
                teams.clone(),
                byok_servers,
                keys.clone(),
                Arc::clone(&rng),
                Arc::clone(&clock),
                Arc::clone(&cfg),
            ),
            device: DeviceService::new(
                Arc::clone(&registration),
                flows,
                Arc::clone(&grants),
                teams,
                keys,
                rng,
                clock,
                Arc::clone(&cfg),
            ),
            bridge,
            exchange,
            cfg,
            registration,
            grants,
            resources: directory,
            fetcher,
            jwks,
            drafts: None,
            upstream_keys: None,
        }
    }

    /// Serves the callbacks of the authorizations server drafts start.
    pub fn with_draft_callbacks(mut self, drafts: Arc<dyn DraftCallbacks>) -> Self {
        self.drafts = Some(drafts);
        self
    }

    /// Publishes the public keys of the upstream signing servers in the JWK Set.
    pub fn with_upstream_signing_keys(mut self, keys: Arc<dyn UpstreamSigningKeys>) -> Self {
        self.upstream_keys = Some(keys);
        self
    }
}

impl<R, F, G, T, U, D, S> OAuthFlows for OAuthServer<R, F, G, T, U, D, S>
where
    R: OAuthClientRepo + 'static,
    F: FlowStore + Clone + 'static,
    G: GrantRepo + 'static,
    T: UserTeams + Clone + 'static,
    U: UpstreamAuthorizer + Clone + 'static,
    D: ResourceDirectory + Clone + 'static,
    S: ByokServers + 'static,
{
    fn config(&self) -> &OAuthConfig {
        &self.cfg
    }

    fn resource_public(&self, scope: &RouteScope) -> bool {
        self.resources.public(scope)
    }

    fn resource_auth(&self, scope: &RouteScope) -> ResourceAuth {
        self.resources.auth(scope)
    }

    fn passthrough_document(
        &self,
        metadata: &Url,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<serde_json::Value, OAuthError>> + Send {
        let fetcher = Arc::clone(&self.fetcher);
        let metadata = metadata.clone();
        async move {
            let scope = org.map_or(FetchScope::Platform, FetchScope::Org);
            let fetched = fetcher
                .fetch(scope, &metadata, MAX_PASSTHROUGH_BYTES)
                .await
                .map_err(|_| OAuthError::unavailable())?;
            serde_json::from_slice(&fetched.data).map_err(|_| OAuthError::unavailable())
        }
    }

    fn register(
        &self,
        req: RegistrationRequest,
    ) -> impl Future<Output = Result<RegisteredClient, OAuthError>> + Send {
        self.registration.register(req)
    }

    async fn registration_allowed(&self, scope: &RouteScope) -> Result<(), OAuthError> {
        if self.bridge.shares_confidential_client(scope).await? {
            return Err(OAuthError::new(
                OAuthErrorKind::InvalidClientMetadata,
                "the gateway does not share confidential upstream clients",
            ));
        }
        Ok(())
    }

    async fn authorize_start(
        &self,
        req: AuthorizeRequest,
        user: Option<UserId>,
    ) -> Result<AuthorizeStep, AuthorizeFailure> {
        if let Some(user) = user {
            let bridged = self
                .bridge
                .bridged(&req.route, user)
                .await
                .map_err(AuthorizeFailure::Page)?;
            if let Some(server) = bridged {
                let team = self
                    .authorize
                    .named_team(user, req.team.as_deref())
                    .await
                    .map_err(AuthorizeFailure::Page)?;
                let to = self.bridge.start(req, user, server, team).await?;
                return Ok(AuthorizeStep::Upstream { to });
            }
        }
        self.authorize.start(req, user).await
    }

    fn flow_page(
        &self,
        handle: &Secret,
        user: UserId,
    ) -> impl Future<Output = Result<FlowView, OAuthError>> + Send {
        self.authorize.flow_page(handle, user)
    }

    fn connect(
        &self,
        handle: &Secret,
        user: UserId,
        server: McpServerId,
    ) -> impl Future<Output = Result<Url, OAuthError>> + Send {
        self.authorize.connect(handle, user, server)
    }

    fn upstream_callback(
        &self,
        handle: &Secret,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> impl Future<Output = Result<(), OAuthError>> + Send {
        self.authorize.upstream_callback(handle, user, result)
    }

    fn complete(
        &self,
        handle: &Secret,
        user: UserId,
        team: Option<TeamId>,
    ) -> impl Future<Output = Result<String, OAuthError>> + Send {
        self.authorize.complete(handle, user, team)
    }

    fn authorization_code(
        &self,
        req: CodeExchange<'_>,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send {
        self.tokens.authorization_code(req)
    }

    fn refresh_token(
        &self,
        client_id: &str,
        refresh: &Secret,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send {
        self.tokens.refresh_token(client_id, refresh)
    }

    fn device_start(
        &self,
        client_id: &str,
        scope: Option<&str>,
    ) -> impl Future<Output = Result<DeviceStart, OAuthError>> + Send {
        self.device.start(client_id, scope)
    }

    fn device_prompt(
        &self,
        user: UserId,
        typed: &str,
    ) -> impl Future<Output = Result<DevicePrompt, OAuthError>> + Send {
        self.device.prompt(user, typed)
    }

    fn device_decide(
        &self,
        user: UserId,
        typed: &str,
        team: Option<TeamId>,
        approve: bool,
    ) -> impl Future<Output = Result<(), OAuthError>> + Send {
        self.device.decide(user, typed, team, approve)
    }

    fn device_poll(
        &self,
        client_id: &str,
        device_code: &Secret,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send {
        self.device.poll(client_id, device_code)
    }

    fn revoke(&self, token: &Secret) -> impl Future<Output = Result<(), OAuthError>> + Send {
        self.grants.revoke_token(token)
    }

    fn introspect(
        &self,
        token: &Secret,
        caller: Option<UserId>,
        reads_all: bool,
    ) -> impl Future<Output = Result<Introspection, OAuthError>> + Send {
        self.grants.introspect(token, caller, reads_all)
    }

    fn bridge_callback(
        &self,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> impl Future<Output = Result<String, OAuthError>> + Send {
        self.bridge.callback(user, result)
    }

    fn bridge_code(
        &self,
        req: CodeExchange<'_>,
    ) -> impl Future<Output = Result<BridgedTokens, OAuthError>> + Send {
        self.bridge.authorization_code(req)
    }

    fn bridge_refresh(
        &self,
        client_id: &str,
        refresh: &Secret,
    ) -> impl Future<Output = Result<BridgedTokens, OAuthError>> + Send {
        self.bridge.refresh_token(client_id, refresh)
    }

    async fn jwks(&self) -> serde_json::Value {
        match &self.upstream_keys {
            Some(source) => merge_jwks(&self.jwks, source.keys().await),
            None => self.jwks.clone(),
        }
    }

    async fn server_jwks(&self, server: McpServerId) -> Option<serde_json::Value> {
        let keys = self.upstream_keys.as_ref()?.server_keys(server).await?;
        Some(serde_json::json!({ "keys": keys }))
    }

    async fn draft_callback(
        &self,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> Result<Option<String>, OAuthError> {
        match &self.drafts {
            Some(drafts) => drafts.callback(user, result).await,
            None => Ok(None),
        }
    }

    async fn jwt_bearer(
        &self,
        client: ClientAuth<'_>,
        assertion: &Secret,
        scope: Option<&str>,
    ) -> Result<IssuedTokens, OAuthError> {
        match &self.exchange {
            Some(exchange) => exchange.jwt_bearer(client, assertion, scope).await,
            None => Err(unsupported_grant()),
        }
    }

    async fn token_exchange(
        &self,
        client: ClientAuth<'_>,
        subject_token: &Secret,
        subject_token_type: Option<&str>,
        scope: Option<&str>,
    ) -> Result<IssuedTokens, OAuthError> {
        match &self.exchange {
            Some(exchange) => {
                exchange
                    .token_exchange(client, subject_token, subject_token_type, scope)
                    .await
            }
            None => Err(unsupported_grant()),
        }
    }

    fn byok_check(
        &self,
        user: UserId,
        req: &ByokRequest,
    ) -> impl Future<Output = Result<ByokTarget, OAuthError>> + Send {
        self.byok.check(user, req)
    }

    fn byok_submit(
        &self,
        user: UserId,
        req: &ByokRequest,
        api_key: Secret,
    ) -> impl Future<Output = Result<String, OAuthError>> + Send {
        self.byok.submit(user, req, api_key)
    }

    fn byok_token(
        &self,
        client_id: &str,
        code: &Secret,
        redirect_uri: Option<&str>,
        verifier: Option<&Secret>,
    ) -> impl Future<Output = Result<IssuedTokens, OAuthError>> + Send {
        self.byok.token(client_id, code, redirect_uri, verifier)
    }

    fn revoke_user_grants(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<u64, OAuthError>> + Send {
        self.grants.revoke_for_user(user)
    }
}
