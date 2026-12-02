//! The single entry of API authentication (design §8.21.8, D3, R-8). Inference (P3),
//! administration (P6/P10) and MCP (P7) authenticate only through [`ApiAuthentication`], whose
//! one implementation is [`ApiAuthenticator`]; callers stay generic over the trait, so the
//! methods added later change only its type parameters (`with_external`, `with_bearer`).
//!
//! The virtual-key path is the P2 key authenticator, the failure throttle counting the request
//! context's client IP. Two methods that only *select* an existing entity sit in front of it
//! through [`ExternalAuthentication`]: the identity headers of a trusted proxy (read only when
//! `ctx.trusted_peer` holds) and the signed custom auth webhook ([`IdentityAuth`]). Neither can
//! name a role, scope or limit: the selected user, key or ServiceAccount is loaded from the
//! database and everything it may do comes from its own rows. JWT and OAuth2 introspection
//! ([`BearerAuthentication`], implemented by `bearer::TokenAuth`) sit between the virtual key and
//! the webhook: a credential in their format is theirs alone to judge.

use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use http::HeaderName;
use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::authz::{AuthMethod, Caller, KeyScope};
use litellm_domain::credential::CredentialPayload;
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::network::{
    CidrLayers, DeniedLayer, admin_route_permitted, allowed, harness_route_permitted,
    route_allowed, route_canonical,
};
use litellm_domain::identity::provider::{ProviderConfig, WebhookMode};
use litellm_domain::identity::webhook::{AuthWebhookRequest, WebhookDecision, WebhookPrincipal};
use litellm_domain::ids::{CredentialId, EventId, IdentityProviderId, OrgId, TeamId, UserId};
use litellm_domain::keys::parse_key;
use litellm_domain::secret_ref::SecretField;
use litellm_ports::auth::PrincipalRepo;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::CredentialRow;
use litellm_ports::credentials::CredentialRepo;
use litellm_ports::identity::{
    AuthWebhookClient, ClientCertificate, IdentityAlerts, IdentityRepo, IdpError, OidcCredentials,
    ProviderRow, SamlCredentials, SpKeypair, SpKeys, WebhookCredentials,
};
use litellm_ports::limits::RateLimiter;
use litellm_ports::secrets::{Envelope, SecretResolver};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use moka::future::Cache;
use sha2::{Digest, Sha256};

use super::directory::{IdentityDirectory, LoadedProvider};
use crate::auth::{
    AdminCaller, ApiCredentials, AuthError, Authenticator, Credentials, KeyNetwork, Principal,
    RequestContext, Selected, Selection,
};
use crate::config::SnapshotHandle;
use crate::secrets::CredentialService;

/// The longest an allow is cached, whatever `ttl_seconds` says (§8.21.8).
const MAX_ALLOW_CACHE: Duration = Duration::from_secs(60);
const DENY_CACHE: Duration = Duration::from_secs(10);
const CACHE_CAPACITY: u64 = 100_000;
/// Consecutive webhook failures that open the circuit breaker.
const BREAKER_THRESHOLD: u32 = 5;
const BREAKER_OPEN: Duration = Duration::from_secs(30);

pub trait ApiAuthentication: Send + Sync {
    /// The principal of an inference request; no credentials is `Unauthenticated`.
    fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Arc<Principal>, AuthError>> + Send;

    /// The actor of an administrative call, with its current roles; no credentials is
    /// `Unauthenticated`.
    fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Actor, AuthError>> + Send;

    /// The principal of an MCP request. A key needs the `mcp` scope and no other: an inference
    /// key cannot use MCP and an MCP key cannot infer. No gateway credential is
    /// `Unauthenticated`.
    fn authenticate_mcp(
        &self,
        creds: &ApiCredentials,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<McpAuthenticated, AuthError>> + Send;

    /// The principal of an MCP request whose gateway credential a grant already proved (a gateway
    /// access token or a bridge envelope): the entity is loaded again, the key or the user must
    /// still be usable, and the network controls and limits of that entity apply as they do to
    /// its own credential. An implementation that serves no such credential refuses.
    fn authenticate_granted_mcp(
        &self,
        _granted: GrantedMcp,
        _ctx: &RequestContext,
    ) -> impl Future<Output = Result<McpAuthenticated, AuthError>> + Send {
        async { Err(AuthError::Unauthenticated) }
    }

    /// `Throttled` while the source IP is marked by the failure throttle. An implementation
    /// without a failure throttle never refuses.
    fn check_ip_refused(&self, _ip: IpAddr) -> impl Future<Output = Result<(), AuthError>> + Send {
        async { Ok(()) }
    }

    /// Counts one refused credential against the source IP; the same counter a refused bearer
    /// token feeds.
    fn count_ip_failure(
        &self,
        _ip: IpAddr,
        _reason: &'static str,
    ) -> impl Future<Output = ()> + Send {
        async {}
    }
}

/// An authenticated MCP caller: who it is, the credential the caller meant for the upstream
/// (OAuth delegation only) and the header names the authentication layer consumed as gateway
/// credentials, the only source of what is never forwarded upstream. `client_id` is the OAuth
/// client of a gateway access token, the identity the client allowlist judges.
#[derive(Debug, Clone)]
pub struct McpAuthenticated {
    pub principal: Arc<Principal>,
    pub upstream_credential: Option<SecretValue>,
    pub consumed: HashSet<HeaderName>,
    pub client_id: Option<String>,
}

/// An MCP caller a grant stands for: the selection the grant decides, the OAuth client it was
/// issued to and what the request presented besides the gateway credential.
#[derive(Debug, Clone)]
pub struct GrantedMcp {
    pub selection: Selection,
    pub client_id: Option<String>,
    pub upstream_credential: Option<SecretValue>,
    pub consumed: HashSet<HeaderName>,
}

/// Authentication methods that select an existing entity instead of presenting a virtual key.
pub trait ExternalAuthentication: Send + Sync {
    /// The user the trusted proxy's identity headers name. `Ok(None)` when the peer is not a
    /// trusted proxy, no such provider is enabled, or the user header is absent; a header that
    /// is present but not an id is `Unauthenticated`.
    fn trusted_header(&self, ctx: &RequestContext) -> Result<Option<Selection>, AuthError>;

    /// The mode of the enabled custom auth webhook, if there is one.
    fn webhook_mode(&self) -> Option<WebhookMode>;

    /// The platform authentication settings (allowlist and admin-only routes); `None` when there
    /// is no identity directory, which leaves only the key's own controls.
    fn auth_settings(&self) -> Option<Arc<AuthSettings>>;

    /// The organization's IP allowlist, `None` for an unconfigured layer; an organization the
    /// directory does not know is `NotReady` (the request fails closed).
    fn org_cidrs(&self, org: OrgId) -> Result<Option<Vec<IpNet>>, AuthError>;

    /// Asks the custom auth webhook which entity `creds` stands for. A denial or an error in
    /// the entity is `Unauthenticated`; a webhook that cannot answer is `Unavailable`.
    fn webhook(
        &self,
        creds: &Credentials,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Selection, AuthError>> + Send;
}

/// JWT and OAuth2 introspection: the methods that judge a bearer token themselves.
pub trait BearerAuthentication: Send + Sync {
    /// Whether the credential is in the format of this method (a JWT of a known issuer, or any
    /// token while introspection is configured). A recognized credential is never passed on to a
    /// later method, whatever the verdict.
    fn recognizes(&self, creds: &Credentials) -> bool;

    /// The entity the credential stands for. A refusal is `Unauthenticated`, a missing license
    /// `LicenseRequired`, and a provider that cannot answer `Unavailable`.
    fn select(
        &self,
        creds: &Credentials,
    ) -> impl Future<Output = Result<Selection, AuthError>> + Send;
}

/// Gateway access tokens at the management API (design §8.21.8): a bearer the gateway's own
/// authorization server issued to the CLI login flow. Only the management routes ask it, so such a
/// token never reaches inference or MCP through this chain.
pub trait AdminTokens: Send + Sync {
    /// Whether the credential is a token of this gateway (a verified signature and issuer, even if
    /// expired or for another audience). A recognized token is never passed on, whatever the verdict.
    fn recognizes(&self, creds: &Credentials) -> bool;

    /// The entity the token stands for and the admin scopes it carries. A token that is expired,
    /// for another resource, of a revoked grant or not an admin grant is refused.
    fn select<'a>(&'a self, creds: &'a Credentials) -> BoxFuture<'a, Result<Selection, AuthError>>;
}

/// No bearer method: virtual keys and the external methods only.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoBearerAuth;

impl BearerAuthentication for NoBearerAuth {
    fn recognizes(&self, _creds: &Credentials) -> bool {
        false
    }

    async fn select(&self, _creds: &Credentials) -> Result<Selection, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

/// No external method: virtual keys only.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoExternalAuth;

impl ExternalAuthentication for NoExternalAuth {
    fn trusted_header(&self, _ctx: &RequestContext) -> Result<Option<Selection>, AuthError> {
        Ok(None)
    }

    fn webhook_mode(&self) -> Option<WebhookMode> {
        None
    }

    fn auth_settings(&self) -> Option<Arc<AuthSettings>> {
        None
    }

    fn org_cidrs(&self, _org: OrgId) -> Result<Option<Vec<IpNet>>, AuthError> {
        Ok(None)
    }

    async fn webhook(
        &self,
        _creds: &Credentials,
        _ctx: &RequestContext,
    ) -> Result<Selection, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

pub struct ApiAuthenticator<
    P: PrincipalRepo,
    L: RateLimiter,
    C: Clock,
    G: IdGen,
    X: ExternalAuthentication = NoExternalAuth,
    B: BearerAuthentication = NoBearerAuth,
> {
    keys: Arc<Authenticator<P, L, C, G>>,
    external: X,
    bearer: B,
    admin_tokens: OnceLock<Arc<dyn AdminTokens>>,
}

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> ApiAuthenticator<P, L, C, G> {
    /// Virtual keys only.
    pub fn new(keys: Arc<Authenticator<P, L, C, G>>) -> ApiAuthenticator<P, L, C, G> {
        ApiAuthenticator {
            keys,
            external: NoExternalAuth,
            bearer: NoBearerAuth,
            admin_tokens: OnceLock::new(),
        }
    }
}

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen, X: ExternalAuthentication>
    ApiAuthenticator<P, L, C, G, X>
{
    /// Virtual keys plus the external methods of `external`.
    pub fn with_external(
        keys: Arc<Authenticator<P, L, C, G>>,
        external: X,
    ) -> ApiAuthenticator<P, L, C, G, X> {
        ApiAuthenticator {
            keys,
            external,
            bearer: NoBearerAuth,
            admin_tokens: OnceLock::new(),
        }
    }
}

impl<
    P: PrincipalRepo,
    L: RateLimiter,
    C: Clock,
    G: IdGen,
    X: ExternalAuthentication,
    B: BearerAuthentication,
> ApiAuthenticator<P, L, C, G, X, B>
{
    /// The same chain with the JWT and introspection methods of `bearer` between the virtual
    /// keys and the webhook.
    pub fn with_bearer<B2: BearerAuthentication>(
        self,
        bearer: B2,
    ) -> ApiAuthenticator<P, L, C, G, X, B2> {
        ApiAuthenticator {
            keys: self.keys,
            external: self.external,
            bearer,
            admin_tokens: self.admin_tokens,
        }
    }

    /// Admits gateway access tokens at the management API (not at inference or MCP): `tokens` is
    /// asked after the key check, before a JWT, an introspected token or the webhook. Set once
    /// at startup, after the authorization server's keys are known; false when already set.
    pub fn attach_admin_tokens(&self, tokens: Arc<dyn AdminTokens>) -> bool {
        self.admin_tokens.set(tokens).is_ok()
    }

    /// The fixed order of §8.21.8: trusted proxy headers, then a virtual key, then a JWT or an
    /// introspected token, then the webhook.
    /// A credential shaped like a key (or, for an administrative call, the master key) is
    /// only ever tried as a key unless the webhook is `fallback_after_keys`; any other
    /// credential goes to the webhook alone, so webhook credentials never count as key
    /// failures.
    async fn route<'a>(
        &self,
        creds: Option<&'a Credentials>,
        ctx: &RequestContext,
        admin: bool,
    ) -> Result<Route<'a>, AuthError> {
        if let Some(selection) = self.external.trusted_header(ctx)? {
            return Ok(Route::Selected(selection));
        }
        let creds = creds.ok_or(AuthError::Unauthenticated)?;
        let token = creds.token();
        let key_shaped = parse_key(token.expose()).is_ok() || (admin && self.keys.is_master(token));
        if key_shaped {
            return Ok(Route::Keys(creds));
        }
        if admin
            && let Some(tokens) = self.admin_tokens.get()
            && tokens.recognizes(creds)
        {
            return self
                .ask_admin_tokens(tokens.as_ref(), creds, ctx)
                .await
                .map(Route::Selected);
        }
        if self.bearer.recognizes(creds) {
            return self.ask_bearer(creds, ctx).await.map(Route::Selected);
        }
        if self.external.webhook_mode().is_none() {
            return Ok(Route::Keys(creds));
        }
        self.ask_webhook(creds, ctx).await.map(Route::Selected)
    }

    /// The webhook call behind the source IP's failure throttle: a banned IP is refused before
    /// any outbound call, and a denial or refused reply counts as one failure of the IP.
    async fn ask_webhook(
        &self,
        creds: &Credentials,
        ctx: &RequestContext,
    ) -> Result<Selection, AuthError> {
        self.keys.check_ip_refused(ctx.client_ip).await?;
        let answer = self.external.webhook(creds, ctx).await;
        if matches!(answer, Err(AuthError::Unauthenticated)) {
            self.keys
                .count_ip_failure(ctx.client_ip, "webhook_denied")
                .await;
        }
        answer
    }

    /// The gateway token verdict behind the source IP's failure throttle, like the bearer's: a
    /// banned IP is refused first and a refused token counts as one failure of the IP.
    async fn ask_admin_tokens(
        &self,
        tokens: &dyn AdminTokens,
        creds: &Credentials,
        ctx: &RequestContext,
    ) -> Result<Selection, AuthError> {
        self.keys.check_ip_refused(ctx.client_ip).await?;
        let answer = tokens.select(creds).await;
        if matches!(answer, Err(AuthError::Unauthenticated)) {
            self.keys
                .count_ip_failure(ctx.client_ip, "gateway_token_denied")
                .await;
        }
        answer
    }

    /// The JWT or introspection verdict behind the source IP's failure throttle, like the
    /// webhook's: a banned IP is refused before any outbound call and a refused token counts as
    /// one failure of the IP.
    async fn ask_bearer(
        &self,
        creds: &Credentials,
        ctx: &RequestContext,
    ) -> Result<Selection, AuthError> {
        self.keys.check_ip_refused(ctx.client_ip).await?;
        let answer = self.bearer.select(creds).await;
        if matches!(answer, Err(AuthError::Unauthenticated)) {
            self.keys
                .count_ip_failure(ctx.client_ip, "bearer_denied")
                .await;
        }
        answer
    }

    fn falls_back(&self, failure: &AuthError) -> bool {
        matches!(failure, AuthError::Unauthenticated)
            && self.external.webhook_mode() == Some(WebhookMode::FallbackAfterKeys)
    }

    async fn principal_for(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
        required: KeyScope,
    ) -> Result<Arc<Principal>, AuthError> {
        match self.route(creds, ctx, false).await? {
            Route::Selected(selection) => self.keys.select_for(&selection, required).await,
            Route::Keys(creds) => {
                match self
                    .keys
                    .authenticate_key_for(creds, ctx.client_ip, required)
                    .await
                {
                    Err(failure) if self.falls_back(&failure) => {
                        let selection = self.ask_webhook(creds, ctx).await?;
                        self.keys.select_for(&selection, required).await
                    }
                    other => other,
                }
            }
        }
    }

    async fn admin_caller(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<AdminCaller, AuthError> {
        match self.route(creds, ctx, true).await? {
            Route::Selected(selection) => self.keys.select_admin(&selection).await,
            Route::Keys(creds) => {
                match self.keys.authenticate_key_admin(creds, ctx.client_ip).await {
                    Err(failure) if self.falls_back(&failure) => {
                        let selection = self.ask_webhook(creds, ctx).await?;
                        self.keys.select_admin(&selection).await
                    }
                    other => other,
                }
            }
        }
    }

    /// The network controls of an authenticated caller (§8.21.9): the platform, organization and
    /// key allowlists must all contain the client IP, then the key's route ACL and the platform's
    /// admin-only routes must allow the route. A refusal counts as one failure of the client IP.
    /// Whether a feature is licensed is not asked here: an unlicensed `deny_new_config` feature
    /// keeps enforcing what is already configured (L-3).
    async fn admit(
        &self,
        ctx: &RequestContext,
        org: Option<OrgId>,
        key: &KeyNetwork,
        caller: &Caller,
    ) -> Result<(), AuthError> {
        let settings = self.external.auth_settings();
        let layers = CidrLayers {
            platform: settings.as_ref().and_then(|s| s.ip_allowlist.clone()),
            org: match org {
                Some(org) => self.external.org_cidrs(org)?,
                None => None,
            },
            key: key.cidrs.clone(),
            scim_token: None,
        };
        if let Err(layer) = allowed(ctx.client_ip, &layers) {
            return Err(self.refuse(ctx, ip_reason(layer)).await);
        }
        if !route_allowed(&ctx.route, key.routes.as_deref()) {
            return Err(self
                .refuse(ctx, route_reason(&ctx.route, "key_route_denied"))
                .await);
        }
        if !harness_route_permitted(&ctx.route, key.session_key) {
            return Err(self
                .refuse(ctx, route_reason(&ctx.route, "harness_route_denied"))
                .await);
        }
        let admin_only = settings
            .as_ref()
            .map_or(&[][..], |s| s.admin_only_routes.as_slice());
        if !admin_route_permitted(&ctx.route, admin_only, holds_admin_scope(caller)) {
            return Err(self
                .refuse(ctx, route_reason(&ctx.route, "admin_only_route"))
                .await);
        }
        Ok(())
    }

    async fn refuse(&self, ctx: &RequestContext, reason: &'static str) -> AuthError {
        tracing::info!(event = "auth_rejected", reason, ip = %ctx.client_ip, route = ?ctx.route);
        self.keys.count_ip_failure(ctx.client_ip, reason).await;
        AuthError::Forbidden
    }
}

enum Route<'a> {
    Selected(Selection),
    Keys(&'a Credentials),
}

impl<
    P: PrincipalRepo,
    L: RateLimiter,
    C: Clock,
    G: IdGen,
    X: ExternalAuthentication,
    B: BearerAuthentication,
> ApiAuthentication for ApiAuthenticator<P, L, C, G, X, B>
{
    async fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        let principal = self.principal_for(creds, ctx, KeyScope::Inference).await?;
        self.admit(
            ctx,
            Some(principal.org),
            &principal.network,
            &principal.subject.caller,
        )
        .await?;
        Ok(principal)
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        let caller = self.admin_caller(creds, ctx).await?;
        gateway_token_scope_gate(&caller.actor.subject.caller, &ctx.method)?;
        self.admit(
            ctx,
            caller.org,
            &caller.network,
            &caller.actor.subject.caller,
        )
        .await?;
        Ok(caller.actor)
    }

    async fn authenticate_mcp(
        &self,
        creds: &ApiCredentials,
        ctx: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        let principal = self
            .principal_for(creds.gateway.as_ref(), ctx, KeyScope::Mcp)
            .await?;
        self.admit(
            ctx,
            Some(principal.org),
            &principal.network,
            &principal.subject.caller,
        )
        .await?;
        Ok(McpAuthenticated {
            principal,
            upstream_credential: creds.upstream.clone(),
            consumed: creds.consumed.clone(),
            client_id: None,
        })
    }

    async fn authenticate_granted_mcp(
        &self,
        granted: GrantedMcp,
        ctx: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        let principal = self
            .keys
            .select_for(&granted.selection, KeyScope::Mcp)
            .await?;
        self.admit(
            ctx,
            Some(principal.org),
            &principal.network,
            &principal.subject.caller,
        )
        .await?;
        Ok(McpAuthenticated {
            principal,
            upstream_credential: granted.upstream_credential,
            consumed: granted.consumed,
            client_id: granted.client_id,
        })
    }

    async fn check_ip_refused(&self, ip: IpAddr) -> Result<(), AuthError> {
        self.keys.check_ip_refused(ip).await
    }

    async fn count_ip_failure(&self, ip: IpAddr, reason: &'static str) {
        self.keys.count_ip_failure(ip, reason).await;
    }
}

/// One authenticator, shared by the inference pipeline and the management API.
impl<A: ApiAuthentication> ApiAuthentication for Arc<A> {
    fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Arc<Principal>, AuthError>> + Send {
        (**self).authenticate_inference(creds, ctx)
    }

    fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Actor, AuthError>> + Send {
        (**self).authenticate_admin(creds, ctx)
    }

    fn authenticate_mcp(
        &self,
        creds: &ApiCredentials,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<McpAuthenticated, AuthError>> + Send {
        (**self).authenticate_mcp(creds, ctx)
    }

    fn authenticate_granted_mcp(
        &self,
        granted: GrantedMcp,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<McpAuthenticated, AuthError>> + Send {
        (**self).authenticate_granted_mcp(granted, ctx)
    }

    fn check_ip_refused(&self, ip: IpAddr) -> impl Future<Output = Result<(), AuthError>> + Send {
        (**self).check_ip_refused(ip)
    }

    fn count_ip_failure(
        &self,
        ip: IpAddr,
        reason: &'static str,
    ) -> impl Future<Output = ()> + Send {
        (**self).count_ip_failure(ip, reason)
    }
}

fn ip_reason(layer: DeniedLayer) -> &'static str {
    match layer {
        DeniedLayer::Platform => "ip_not_allowed_platform",
        DeniedLayer::Org => "ip_not_allowed_org",
        DeniedLayer::Key => "ip_not_allowed_key",
        DeniedLayer::ScimToken => "ip_not_allowed_scim_token",
    }
}

fn route_reason(route: &str, denied: &'static str) -> &'static str {
    if route_canonical(route) {
        denied
    } else {
        "route_not_canonical"
    }
}

/// Whether the caller holds an admin scope: the master key does, a key or an external caller
/// only with `admin:read` or `admin:write`.
fn holds_admin_scope(caller: &Caller) -> bool {
    match caller {
        Caller::MasterKey => true,
        Caller::Key { scopes, .. } | Caller::External { scopes, .. } => {
            scopes.contains(&KeyScope::AdminRead) || scopes.contains(&KeyScope::AdminWrite)
        }
        Caller::Session { .. } => false,
    }
}

/// A gateway access token passes the scope gate before its user's roles are asked (design §8.21.8):
/// a read (`GET`, `HEAD`, `OPTIONS`) needs `admin:read`, so a token that carries only `admin:write`
/// reads no management data. Writes are judged per action by `authorize` (`admin:write`).
fn gateway_token_scope_gate(caller: &Caller, method: &str) -> Result<(), AuthError> {
    let Caller::External {
        method: AuthMethod::GatewayOAuth { grant },
        scopes,
        ..
    } = caller
    else {
        return Ok(());
    };
    let read = matches!(method, "GET" | "HEAD" | "OPTIONS");
    if read && !scopes.contains(&KeyScope::AdminRead) {
        tracing::info!(event = "admin_token_refused", reason = "no_admin_read_scope", %grant);
        return Err(AuthError::Forbidden);
    }
    Ok(())
}

/// What the webhook decided, kept per credential digest.
#[derive(Clone)]
enum Decision {
    Allow(Selected),
    Deny,
}

#[derive(Clone)]
struct Cached {
    decision: Decision,
    until: Timestamp,
}

#[derive(Default)]
struct BreakerState {
    failures: u32,
    open_until: Option<Timestamp>,
}

/// Opens after [`BREAKER_THRESHOLD`] consecutive failures for [`BREAKER_OPEN`]; the first call
/// after that is a probe whose failure opens it again at once.
#[derive(Default)]
struct Breaker {
    state: Mutex<BreakerState>,
}

impl Breaker {
    fn is_open(&self, now: Timestamp) -> bool {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.open_until.is_some_and(|until| until > now)
    }

    fn succeeded(&self) {
        *self.state.lock().unwrap_or_else(PoisonError::into_inner) = BreakerState::default();
    }

    /// The failure count when this failure opened a closed breaker.
    fn failed(&self, now: Timestamp) -> Option<u32> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.failures = state.failures.saturating_add(1);
        if state.failures < BREAKER_THRESHOLD {
            return None;
        }
        let was_open = state.open_until.is_some_and(|until| until > now);
        state.open_until = now.checked_add(BREAKER_OPEN).ok();
        (!was_open).then_some(state.failures)
    }
}

/// The trusted-header and custom-auth-webhook methods over the identity directory.
pub struct IdentityAuth<
    R: IdentityRepo,
    W: AuthWebhookClient,
    A: IdentityAlerts,
    C: Clock,
    G: IdGen,
> {
    directory: IdentityDirectory<R>,
    client: W,
    alerts: A,
    clock: C,
    ids: G,
    cache: Cache<[u8; 32], Cached>,
    breaker: Breaker,
}

impl<R: IdentityRepo, W: AuthWebhookClient, A: IdentityAlerts, C: Clock, G: IdGen>
    IdentityAuth<R, W, A, C, G>
{
    pub fn new(
        directory: IdentityDirectory<R>,
        client: W,
        alerts: A,
        clock: C,
        ids: G,
    ) -> IdentityAuth<R, W, A, C, G> {
        IdentityAuth {
            directory,
            client,
            alerts,
            clock,
            ids,
            cache: Cache::builder()
                .time_to_live(MAX_ALLOW_CACHE)
                .max_capacity(CACHE_CAPACITY)
                .build(),
            breaker: Breaker::default(),
        }
    }

    async fn cached(&self, digest: &[u8; 32], now: Timestamp) -> Option<Decision> {
        let hit = self.cache.get(digest).await?;
        (hit.until > now).then_some(hit.decision)
    }

    async fn remember(&self, digest: [u8; 32], decision: Decision, ttl: Duration, now: Timestamp) {
        if ttl.is_zero() {
            return;
        }
        if let Ok(until) = now.checked_add(ttl) {
            self.cache.insert(digest, Cached { decision, until }).await;
        }
    }

    async fn ask(
        &self,
        provider: &LoadedProvider,
        creds: &Credentials,
        ctx: &RequestContext,
        digest: [u8; 32],
    ) -> Result<Decision, AuthError> {
        let ProviderConfig::AuthWebhook(cfg) = &provider.config else {
            return Err(AuthError::Unauthenticated);
        };
        let now = self.clock.now();
        if self.breaker.is_open(now) {
            return Err(AuthError::Unavailable);
        }
        let token = creds.token();
        let request = AuthWebhookRequest {
            method: ctx.method.clone(),
            path: ctx.route.clone(),
            client_ip: ctx.client_ip,
            headers: allowed_headers(&ctx.webhook_headers, &cfg.header_allowlist),
            credential_sha256: hex::encode(digest),
        };
        let raw_credential = cfg.forward_credential.then_some(token);
        let answer = match self.client.hmac_key(&provider.row).await {
            Ok(hmac) => {
                self.client
                    .decide(&provider.row, cfg, &hmac, &request, raw_credential)
                    .await
            }
            Err(error) => Err(error),
        };
        let response = match answer {
            Ok(response) => {
                self.breaker.succeeded();
                response
            }
            Err(error) => {
                self.record_failure(provider.row.id).await;
                tracing::warn!(event = "auth_webhook_failed", provider = %provider.row.id, %error);
                return Err(match error {
                    IdpError::Token => AuthError::Unauthenticated,
                    _ => AuthError::Unavailable,
                });
            }
        };
        let (decision, ttl) = match (response.decision, response.principal) {
            (WebhookDecision::Allow, Some(principal)) => (
                Decision::Allow(selected(principal)),
                Duration::from_secs(u64::from(response.ttl_seconds)).min(MAX_ALLOW_CACHE),
            ),
            _ => (Decision::Deny, DENY_CACHE),
        };
        self.remember(digest, decision.clone(), ttl, now).await;
        Ok(decision)
    }

    async fn record_failure(&self, provider: IdentityProviderId) {
        let Some(failures) = self.breaker.failed(self.clock.now()) else {
            return;
        };
        tracing::error!(event = "auth_webhook_circuit_open", provider = %provider, failures);
        let event = EventId::new(self.ids.ulid());
        if let Err(error) = self
            .alerts
            .auth_webhook_circuit_opened(event, provider, failures)
            .await
        {
            tracing::error!(%error, "the auth webhook circuit alert could not be queued");
        }
    }
}

/// The request headers the provider's allowlist names, whatever the HTTP edge collected.
fn allowed_headers(
    headers: &BTreeMap<String, String>,
    allowlist: &[String],
) -> BTreeMap<String, String> {
    headers
        .iter()
        .filter(|(name, _)| allowlist.iter().any(|a| a.eq_ignore_ascii_case(name)))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

fn selected(principal: WebhookPrincipal) -> Selected {
    match principal {
        WebhookPrincipal::Key(key) => Selected::Key(key),
        WebhookPrincipal::UserTeam(user, team) => Selected::User {
            user,
            team: Some(team),
            email: None,
        },
        WebhookPrincipal::ServiceAccount(sa) => Selected::ServiceAccount(sa),
    }
}

impl<R: IdentityRepo, W: AuthWebhookClient, A: IdentityAlerts, C: Clock, G: IdGen>
    ExternalAuthentication for IdentityAuth<R, W, A, C, G>
{
    fn trusted_header(&self, ctx: &RequestContext) -> Result<Option<Selection>, AuthError> {
        if !ctx.trusted_peer {
            return Ok(None);
        }
        let Some(provider) = self.directory.trusted_header() else {
            return Ok(None);
        };
        let ProviderConfig::Oauth2Proxy(cfg) = &provider.config else {
            return Ok(None);
        };
        let header = |name: &str| ctx.identity_headers.get(&name.to_ascii_lowercase());
        let Some(user) = header(&cfg.user_id_header) else {
            return Ok(None);
        };
        let user: UserId = user
            .trim()
            .parse()
            .map_err(|_| AuthError::Unauthenticated)?;
        let team: Option<TeamId> = cfg
            .team_header
            .as_deref()
            .and_then(header)
            .map(|team| team.trim().parse().map_err(|_| AuthError::Unauthenticated))
            .transpose()?;
        let email = match cfg.email_header.as_deref() {
            None => None,
            Some(name) => Some(header(name).cloned().ok_or(AuthError::Unauthenticated)?),
        };
        Ok(Some(Selection::inference(
            AuthMethod::TrustedHeader {
                provider: provider.row.id,
            },
            Selected::User { user, team, email },
        )))
    }

    fn webhook_mode(&self) -> Option<WebhookMode> {
        let provider = self.directory.webhook()?;
        match &provider.config {
            ProviderConfig::AuthWebhook(cfg) => Some(cfg.mode),
            _ => None,
        }
    }

    fn auth_settings(&self) -> Option<Arc<AuthSettings>> {
        Some(self.directory.auth_settings())
    }

    fn org_cidrs(&self, org: OrgId) -> Result<Option<Vec<IpNet>>, AuthError> {
        self.directory.org_cidrs(org).ok_or(AuthError::NotReady)
    }

    async fn webhook(
        &self,
        creds: &Credentials,
        ctx: &RequestContext,
    ) -> Result<Selection, AuthError> {
        let provider = self.directory.webhook().ok_or(AuthError::Unauthenticated)?;
        let digest: [u8; 32] = Sha256::digest(creds.token().expose().as_bytes()).into();
        let decision = match self.cached(&digest, self.clock.now()).await {
            Some(decision) => decision,
            None => self.ask(&provider, creds, ctx, digest).await?,
        };
        match decision {
            Decision::Allow(entity) => Ok(Selection::inference(
                AuthMethod::Webhook {
                    provider: provider.row.id,
                },
                entity,
            )),
            Decision::Deny => Err(AuthError::Unauthenticated),
        }
    }
}

/// The secrets of an identity provider, opened through the credential service from the
/// configuration snapshot (the provider's own organization scope, or the global one): the
/// signing secret of a webhook, the client secret of an OIDC or introspection provider (all in
/// `credential_id`), the optional mTLS identity of a webhook and the SP keypairs of a SAML
/// provider (`credential_id` signs, `aux_credential_id` is published ahead of a rotation).
pub struct ProviderSecrets<R: CredentialRepo, E: Envelope, S: SecretResolver> {
    service: Arc<CredentialService<R, E>>,
    resolver: S,
    snapshot: SnapshotHandle,
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver> ProviderSecrets<R, E, S> {
    pub fn new(
        service: Arc<CredentialService<R, E>>,
        resolver: S,
        snapshot: SnapshotHandle,
    ) -> ProviderSecrets<R, E, S> {
        ProviderSecrets {
            service,
            resolver,
            snapshot,
        }
    }

    async fn open(
        &self,
        p: &ProviderRow,
        id: Option<CredentialId>,
    ) -> Result<Option<CredentialPayload>, IdpError> {
        let Some(id) = id else {
            return Ok(None);
        };
        let snap = self.snapshot.load();
        let rows: &[CredentialRow] = match p.owner_org {
            None => &snap.global.credentials,
            Some(org) => match snap.orgs.get(&org) {
                Some(scope) => &scope.credentials,
                None => &[],
            },
        };
        let row = rows.iter().find(|c| c.id == id).ok_or_else(|| {
            tracing::error!(provider = %p.id, credential = %id, "a provider credential is not in the configuration snapshot");
            IdpError::Unavailable
        })?;
        let payload = self.service.open(row).await.map_err(|error| {
            tracing::error!(provider = %p.id, credential = %id, %error, "a provider credential could not be opened");
            IdpError::Unavailable
        })?;
        Ok(Some(payload))
    }

    async fn plain(&self, field: &SecretField) -> Result<SecretValue, IdpError> {
        match field {
            SecretField::Inline(value) => Ok(value.clone()),
            SecretField::Reference(reference) => {
                self.resolver.resolve(reference).await.map_err(|error| {
                    tracing::error!(%error, "a provider secret reference could not be resolved");
                    IdpError::Unavailable
                })
            }
        }
    }

    async fn identity_secret(
        &self,
        p: &ProviderRow,
        id: Option<CredentialId>,
    ) -> Result<Option<SecretValue>, IdpError> {
        match self.open(p, id).await? {
            None => Ok(None),
            Some(CredentialPayload::IdentitySecret(payload)) => {
                self.plain(&payload.secret).await.map(Some)
            }
            Some(_) => Err(IdpError::Unavailable),
        }
    }

    async fn keypair(
        &self,
        p: &ProviderRow,
        id: Option<CredentialId>,
    ) -> Result<Option<SpKeypair>, IdpError> {
        match self.open(p, id).await? {
            None => Ok(None),
            Some(CredentialPayload::SamlSpKeypair(payload)) => {
                let key = self.plain(&payload.private_key_pem).await?;
                SpKeypair::validated(key, payload.certificate_chain_pem)
                    .map(Some)
                    .map_err(|error| {
                        tracing::error!(provider = %p.id, %error, "a stored SAML SP keypair is unusable");
                        IdpError::Unavailable
                    })
            }
            Some(_) => Err(IdpError::Unavailable),
        }
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver> WebhookCredentials
    for ProviderSecrets<R, E, S>
{
    async fn hmac_key(&self, p: &ProviderRow) -> Result<SecretValue, IdpError> {
        self.identity_secret(p, p.credential_id)
            .await?
            .ok_or(IdpError::Unavailable)
    }

    async fn client_certificate(
        &self,
        p: &ProviderRow,
    ) -> Result<Option<ClientCertificate>, IdpError> {
        match self.open(p, p.aux_credential_id).await? {
            None => Ok(None),
            Some(CredentialPayload::TlsClient(payload)) => Ok(Some(ClientCertificate {
                chain_pem: payload.certificate_pem,
                key_pem: self.plain(&payload.private_key_pem).await?,
            })),
            Some(_) => Err(IdpError::Unavailable),
        }
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver> OidcCredentials
    for ProviderSecrets<R, E, S>
{
    async fn client_secret(&self, p: &ProviderRow) -> Result<Option<SecretValue>, IdpError> {
        self.identity_secret(p, p.credential_id).await
    }
}

impl<R: CredentialRepo, E: Envelope, S: SecretResolver> SamlCredentials
    for ProviderSecrets<R, E, S>
{
    async fn sp_keys(&self, p: &ProviderRow) -> Result<Option<SpKeys>, IdpError> {
        let Some(current) = self.keypair(p, p.credential_id).await? else {
            return Ok(None);
        };
        let next = self.keypair(p, p.aux_credential_id).await?;
        Ok(Some(SpKeys { current, next }))
    }
}
