//! Authentication of virtual keys into principals (design §8.1; plan Task 19, D17, D18, D29,
//! D35).
//!
//! [`Authenticator::authenticate_key`] (inference) runs a fixed order: the source IP's throttle
//! mark (429) → format (`sk-<prefix8>-<secret32>`, else 401 without touching PostgreSQL) →
//! snapshot freshness (503) → negative cache → principal cache → the key prefix's throttle mark
//! (429, only on the path that reaches PostgreSQL) → one indexed lookup by hash, re-compared in
//! constant time → state checks → the `inference` scope (403) → assembly from the key row and
//! the snapshot's organization, team and project rows. It never compares against the master
//! key: a master key presented for inference is an unknown credential like any other (401).
//! [`Authenticator::authenticate_key_admin`] checks the IP mark first, then the master key
//! (break-glass), and otherwise always reads the key and its owner's current roles from the
//! database (§8.1 "管理操作按当前角色授权，不依赖过期的 Principal 角色").
//!
//! Secrets: the plaintext key is never logged, cached or counted; caches are keyed by its
//! sha256 and failures log only the 8-character prefix and the source IP. Timing: the lookup is
//! by the full hash through a unique index, so a response reveals only whether a row with
//! exactly that hash exists, which requires knowing the whole key; there is no lookup by prefix
//! and no separate "wrong secret" path whose timing could differ from "unknown key".

pub mod bootstrap;
mod cache;
pub use cache::{FailureThrottle, LOCAL_SCOPES_CAP};

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use http::HeaderName;
use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::admission::models::{
    ModelCandidate, ModelGroupKind, Resolution, WildcardCandidate, WildcardPolicy,
    resolve_model_group, strip_agent_model_prefix,
};
use litellm_domain::admission::scopes::{AllowedModels, EntityFacts, PrincipalFacts};
use litellm_domain::authz::{
    AuthMethod, Caller, KeyScope, Role, RoleGrant, RoleScope, Subject, membership_coverage,
};
use litellm_domain::identity::login::normalize_login_name;
use litellm_domain::ids::{
    AgentId, ApiKeyId, EventId, MembershipId, ModelGroupId, OrgId, ProjectId, ServiceAccountId,
    TeamId, UserId,
};
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::keys::{KeyHash, KeyPrefix, ParsedKey, hash_matches, hash_token, parse_key};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::limits::{LimitPolicy, LimitScope, ScopeKind};
use litellm_domain::platform::agent::record::ModelGroupRef;
use litellm_domain::platform::prompt::allowance::PromptAllowance;
use litellm_domain::platform::search::SearchToolAllowance;
use litellm_domain::ratelimit::{LimitCheck, RetryAfter};
use litellm_domain::state::api_key::ApiKeyState;
use litellm_ports::auth::{
    AuthRepoError, BootstrapState, ExternalUser, KeyRecord, MembershipRecord, OwnerRecord,
    PrincipalRecord, PrincipalRepo,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::{Grantee, OrgConfig, ProjectRow, TeamRow};
use litellm_ports::limits::{AuthFailureScope, RateLimiter};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;
use moka::future::Cache;
use tokio_util::sync::CancellationToken;

use crate::config::{Snapshot, SnapshotHandle};
use cache::PrincipalCache;

/// D35: capacity of the negative cache of unknown key hashes.
const NEGATIVE_CAPACITY: u64 = 100_000;
/// D35: the failure counters' sliding window; a throttle mark never outlives it.
const FAILURE_WINDOW: Duration = Duration::from_secs(60);
/// The `audit_log.actor_id` and idempotency principal of the master key.
const MASTER_KEY_ACTOR: &str = "master_key";
/// The shortest master key accepted (enforced again when the configuration is loaded).
pub const MASTER_KEY_MIN_CHARS: usize = 32;

/// The authenticated caller of an inference request.
///
/// A caller without a virtual key (JWT, introspection, webhook, trusted header; D2, R-7) has
/// `key = None`, `facts.key = None` (no key-level limits or budgets), the default
/// `key_admission` (the team's settings apply), `scopes = {Inference}` until the method maps
/// its own, `subject.caller = Caller::External`, and the membership covering its user (`None`
/// for a ServiceAccount). Such principals are cached by their method, not in the key cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Principal {
    pub key: Option<ApiKeyId>,
    /// The agent the key acts as (§8.23.7): the actor of the calls it makes; `None` for every
    /// other caller. The agent attribution of settlement reads it.
    pub agent: Option<AgentId>,
    /// The stored agent definition (§8.23.7.1) whose model call this is: the target of the agent
    /// attribution of its usage events. Authentication never sets it; only the pipeline's
    /// [`run_for_agent`](crate::inference::CallPipeline::run_for_agent) and the definition's tool
    /// loop do, on their own copy. The caller still pays.
    pub agent_target: Option<AgentId>,
    pub via: AuthMethod,
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    /// The owner user; `None` for a ServiceAccount key.
    pub user: Option<UserId>,
    /// The owner ServiceAccount; `None` for a user's key and for a user caller without a key.
    pub service_account: Option<ServiceAccountId>,
    /// The owner's most specific membership covering the key (its limits are the membership
    /// scope); `None` for a ServiceAccount key.
    pub membership: Option<MembershipId>,
    pub scopes: BTreeSet<KeyScope>,
    /// The key's own admission settings (tags, end-user sources, priority class).
    pub key_admission: KeyAdmission,
    /// The key's own network controls; none for a caller without a key.
    pub network: KeyNetwork,
    pub facts: PrincipalFacts,
    pub subject: Subject,
    /// The prompts the principal may reference: a prompt must be listed by its key, its project and
    /// its team, and a layer that lists none allows none (§8.23.1).
    pub prompts: PromptAllowance,
    /// The search tools the principal may use: its key, project, team and user each narrow the
    /// set, and the organization may require every layer to list a tool (§8.23.9).
    pub search_tools: SearchToolAllowance,
    /// The policies attached directly to the principal's key, project, team and user (§8.23.2).
    pub policies: Vec<String>,
    /// The key's alias, which a policy attachment may match (§8.23.2); none without a key.
    pub key_alias: Option<String>,
    /// The configuration snapshot the facts were taken from.
    pub snapshot_generation: u64,
}

impl Principal {
    /// The agent attribution of the usage events of this principal's calls (§8.23.7): the agent
    /// its key acts as and the definition the call runs for; none when neither is set.
    pub fn agent_attribution(&self) -> Option<litellm_domain::usage::event::AgentAttribution> {
        (self.agent.is_some() || self.agent_target.is_some()).then_some(
            litellm_domain::usage::event::AgentAttribution {
                actor: self.agent,
                target: self.agent_target,
            },
        )
    }
}

/// A key's own network controls (§8.21.9, §8.17.4): `None` is an unconfigured layer. A harness
/// session key is confined to the harness inference routes whatever its route ACL says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyNetwork {
    pub cidrs: Option<Vec<IpNet>>,
    pub routes: Option<Vec<String>>,
    pub session_key: bool,
}

/// The caller of an administrative call, with what the network controls judge it by: its
/// organization (`None` for the master key) and its key's own controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminCaller {
    pub actor: Actor,
    pub org: Option<OrgId>,
    pub network: KeyNetwork,
}

/// What a routing test is made from: the principal it acts as and the configuration that
/// principal was assembled from, taken together so the two agree.
#[derive(Debug, Clone)]
pub struct DryRunSeat {
    pub snapshot: Arc<Snapshot>,
    pub principal: Arc<Principal>,
}

/// Where a routing test takes its seat (`test-routing`): the caller acting in a named team.
pub trait DryRunSeats: Send + Sync + 'static {
    fn seat<'a>(
        &'a self,
        actor: &'a Actor,
        team: TeamId,
    ) -> futures_util::future::BoxFuture<'a, Result<DryRunSeat, AuthError>>;
}

impl<P, L, C, G> DryRunSeats for Authenticator<P, L, C, G>
where
    P: PrincipalRepo + 'static,
    L: RateLimiter + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
{
    fn seat<'a>(
        &'a self,
        actor: &'a Actor,
        team: TeamId,
    ) -> futures_util::future::BoxFuture<'a, Result<DryRunSeat, AuthError>> {
        Box::pin(self.dry_run_seat(actor, team))
    }
}

impl<T: DryRunSeats> DryRunSeats for Arc<T> {
    fn seat<'a>(
        &'a self,
        actor: &'a Actor,
        team: TeamId,
    ) -> futures_util::future::BoxFuture<'a, Result<DryRunSeat, AuthError>> {
        (**self).seat(actor, team)
    }
}

/// Whose seat a management call takes when it spends for the owner of a stored resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeatOwner {
    /// A user acting in `team`.
    User {
        user: UserId,
        team: TeamId,
    },
    ServiceAccount(ServiceAccountId),
}

/// Where a management call takes the seat of a resource's owner (vector store ingest and search
/// run as the owner, so the owner's budgets and limits pay and bound them).
pub trait OwnerSeats: Send + Sync + 'static {
    fn owner_seat<'a>(
        &'a self,
        owner: SeatOwner,
    ) -> futures_util::future::BoxFuture<'a, Result<Arc<Principal>, AuthError>>;
}

impl<P, L, C, G> OwnerSeats for Authenticator<P, L, C, G>
where
    P: PrincipalRepo + 'static,
    L: RateLimiter + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
{
    fn owner_seat<'a>(
        &'a self,
        owner: SeatOwner,
    ) -> futures_util::future::BoxFuture<'a, Result<Arc<Principal>, AuthError>> {
        Box::pin(self.owner_seat_of(owner))
    }
}

impl<T: OwnerSeats> OwnerSeats for Arc<T> {
    fn owner_seat<'a>(
        &'a self,
        owner: SeatOwner,
    ) -> futures_util::future::BoxFuture<'a, Result<Arc<Principal>, AuthError>> {
        (**self).owner_seat(owner)
    }
}

/// An entity an external authentication method (auth webhook, trusted proxy headers) chose
/// to act as. The method names an entity only; every role, scope, limit and model comes from
/// the entity's own rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub method: AuthMethod,
    pub entity: Selected,
    /// The scopes of a caller that names no key; a selected key keeps its own.
    pub scopes: BTreeSet<KeyScope>,
    /// The organization a provider-owned method is confined to: a team it falls back to, the
    /// user's only team or a configured default, must lie in it. `None` for a platform method.
    pub scope_org: Option<OrgId>,
}

impl Selection {
    /// A selection that holds only the `inference` scope.
    pub fn inference(method: AuthMethod, entity: Selected) -> Selection {
        Selection {
            method,
            entity,
            scopes: BTreeSet::from([KeyScope::Inference]),
            scope_org: None,
        }
    }

    /// The same selection confined to `org` (`None` leaves it unconfined).
    pub fn scoped_to(self, org: Option<OrgId>) -> Selection {
        Selection {
            scope_org: org,
            ..self
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selected {
    Key(ApiKeyId),
    /// `team = None`: the single team the user's memberships name. `email`, when the method
    /// carried one, must equal the user's stored e-mail.
    User {
        user: UserId,
        team: Option<TeamId>,
        email: Option<String>,
    },
    ServiceAccount(ServiceAccountId),
    /// A user acting in the provider's default team without a membership there.
    DefaultTeam {
        user: UserId,
        team: TeamId,
    },
}

/// What a [`Selection`] resolved to now.
enum Resolved {
    Key(Box<PrincipalRecord>),
    Keyless {
        org: OrgId,
        team: TeamId,
        owner: OwnerRecord,
    },
}

/// A key's admission settings, read with the key (design §6.1 tag trust and end-user sources,
/// D14 priority class) and cached and invalidated with the principal. The default (no key)
/// leaves every setting to the team.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyAdmission {
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    /// Empty: the team's sources apply.
    pub end_user_sources: Vec<EndUserSource>,
    pub priority_class: Option<String>,
    /// The key lineage's own logging policy (§8.19.8).
    pub logging_policy: Option<LoggingPolicy>,
    /// The key opts out of every `default_on` global guardrail (license `guardrail_opt_out`).
    pub disable_global_guardrails: bool,
    /// The cache controls a request through the key may set (`cache_control_check`); `None`: no
    /// list, every cache control is allowed. An empty set allows none.
    pub cache_controls: Option<BTreeSet<String>>,
}

/// `[auth]` of the bootstrap configuration (plan Task 23).
#[derive(Debug, Clone)]
pub struct AuthConfig {
    pub cache_ttl: Duration,
    pub cache_capacity: u64,
    pub negative_ttl: Duration,
    /// Failures per minute and per source IP or key prefix before 429 (D35).
    pub fail_threshold: u64,
    /// Whether the master key may administer after bootstrap (D29).
    pub break_glass: bool,
    /// Equal to the reloader's `deadline` (P1 `config_sync.deadline`).
    pub config_deadline: Duration,
    /// The master key; `None` disables bootstrap and break-glass.
    pub master_key: Option<SecretValue>,
}

impl Default for AuthConfig {
    fn default() -> AuthConfig {
        AuthConfig {
            cache_ttl: Duration::from_secs(60),
            cache_capacity: 100_000,
            negative_ttl: Duration::from_secs(10),
            fail_threshold: 20,
            break_glass: false,
            config_deadline: Duration::from_secs(120),
            master_key: None,
        }
    }
}

/// A presented token by the header it came in (`SecretValue`: redacted in `Debug`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Credentials {
    /// `Authorization: Bearer <token>`, the token only.
    Bearer(SecretValue),
    XApiKey(SecretValue),
    XLitellmApiKey(SecretValue),
    /// `x-goog-api-key`, the header Gemini clients send.
    XGoogApiKey(SecretValue),
}

impl Credentials {
    pub fn token(&self) -> &SecretValue {
        match self {
            Credentials::Bearer(t)
            | Credentials::XApiKey(t)
            | Credentials::XLitellmApiKey(t)
            | Credentials::XGoogApiKey(t) => t,
        }
    }
}

/// How the gateway reads the credential headers of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialMode {
    Standard,
    /// `x-litellm-api-key` is the gateway credential and `Authorization` belongs to the upstream.
    OAuthDelegate,
}

/// What the credential headers of a request carry: the gateway credential, the credential meant
/// for the upstream (only in [`CredentialMode::OAuthDelegate`]), and every header name the
/// authentication layer consumed as a gateway credential, which must never be forwarded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiCredentials {
    pub gateway: Option<Credentials>,
    pub upstream: Option<SecretValue>,
    pub consumed: HashSet<HeaderName>,
}

/// Where a request came from, resolved once at the HTTP edge (D4, R-5).
#[derive(Clone, PartialEq, Eq)]
pub struct RequestContext {
    /// The TCP peer.
    pub peer: IpAddr,
    /// The client behind the trusted proxies (`domain::net::client_ip`); the peer otherwise.
    pub client_ip: IpAddr,
    /// The HTTP method.
    pub method: String,
    /// The matched route template.
    pub route: String,
    /// Whether the peer is a configured trusted proxy.
    pub trusted_peer: bool,
    /// The configured identity headers, lowercase names; empty unless `trusted_peer`.
    pub identity_headers: BTreeMap<String, String>,
    /// The request headers the auth webhook's `header_allowlist` names, lowercase names; any
    /// peer may have set them, so the webhook only ever sees them as claims to check.
    pub webhook_headers: BTreeMap<String, String>,
}

/// Header values may carry tokens, so only their names are shown.
impl fmt::Debug for RequestContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestContext")
            .field("peer", &self.peer)
            .field("client_ip", &self.client_ip)
            .field("method", &self.method)
            .field("route", &self.route)
            .field("trusted_peer", &self.trusted_peer)
            .field("identity_headers", &self.identity_headers.keys())
            .field("webhook_headers", &self.webhook_headers.keys())
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthError {
    /// 401: no usable key.
    #[error("unauthenticated")]
    Unauthenticated,
    /// 429: too many failures from this source IP or for this key prefix (D35).
    #[error("too many authentication failures")]
    Throttled { retry_after: RetryAfter },
    /// 403: a valid credential that may not do this (no `inference` scope, blocked team,
    /// break-glass disabled).
    #[error("forbidden")]
    Forbidden,
    /// 503: the configuration snapshot is not confirmed current.
    #[error("configuration not ready")]
    NotReady,
    /// 409: already bootstrapped.
    #[error("already initialized")]
    Conflict,
    #[error("invalid input: {0}")]
    Validation(String),
    #[error("persistence failed: {0}")]
    Persistence(String),
    /// 403 `license_required`: the authentication method needs an unlicensed feature.
    #[error("license required")]
    LicenseRequired { feature: FeatureId },
    /// 503: an external authentication dependency failed; the request is refused (fail closed).
    #[error("authentication unavailable")]
    Unavailable,
    /// 403 `csrf_failed`: a cookie-authenticated unsafe request without a matching CSRF token.
    #[error("csrf check failed")]
    CsrfFailed,
}

impl From<AuthRepoError> for AuthError {
    fn from(e: AuthRepoError) -> AuthError {
        match e {
            AuthRepoError::Conflict => AuthError::Conflict,
            AuthRepoError::Validation(why) => AuthError::Validation(why),
            AuthRepoError::Persistence(why) => AuthError::Persistence(why),
        }
    }
}

/// Virtual-key and master-key authentication with its caches.
pub struct Authenticator<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> {
    repo: P,
    limiter: L,
    snapshot: SnapshotHandle,
    clock: C,
    ids: G,
    cfg: AuthConfig,
    master: Option<KeyHash>,
    cache: PrincipalCache,
    /// Hashes that matched no key (D35).
    negative: Cache<[u8; 32], ()>,
    throttle: FailureThrottle,
}

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> Authenticator<P, L, C, G> {
    /// `Validation` when a master key is configured that is shorter than
    /// [`MASTER_KEY_MIN_CHARS`].
    pub fn new(
        repo: P,
        limiter: L,
        snapshot: SnapshotHandle,
        clock: C,
        ids: G,
        cfg: AuthConfig,
    ) -> Result<Authenticator<P, L, C, G>, AuthError> {
        if cfg
            .master_key
            .as_ref()
            .is_some_and(|m| m.expose().chars().count() < MASTER_KEY_MIN_CHARS)
        {
            return Err(AuthError::Validation(format!(
                "the master key must be at least {MASTER_KEY_MIN_CHARS} characters"
            )));
        }
        let master = cfg.master_key.as_ref().map(|m| hash_token(m.expose()));
        Ok(Authenticator {
            repo,
            limiter,
            snapshot,
            clock,
            ids,
            master,
            cache: PrincipalCache::new(cfg.cache_ttl, cfg.cache_capacity),
            negative: Cache::builder()
                .time_to_live(cfg.negative_ttl)
                .max_capacity(NEGATIVE_CAPACITY)
                .build(),
            throttle: FailureThrottle::new(FAILURE_WINDOW),
            cfg,
        })
    }

    /// The principal of an inference request; a key without the `inference` scope is
    /// `Forbidden` and never cached.
    pub async fn authenticate_key(
        &self,
        creds: &Credentials,
        source_ip: IpAddr,
    ) -> Result<Arc<Principal>, AuthError> {
        self.authenticate_key_for(creds, source_ip, KeyScope::Inference)
            .await
    }

    /// The principal of a request that needs `required`; a key without that scope is
    /// `Forbidden` and never cached. The cache holds the principal itself, so the scope is
    /// judged after the lookup, on a hit as on a miss.
    pub async fn authenticate_key_for(
        &self,
        creds: &Credentials,
        source_ip: IpAddr,
        required: KeyScope,
    ) -> Result<Arc<Principal>, AuthError> {
        self.check_refused(AuthFailureScope::Ip(source_ip)).await?;
        let parsed = self.parse(creds.token(), source_ip).await?;
        let now = self.clock.now();
        if !self.snapshot.is_admissible(now, self.cfg.config_deadline) {
            return Err(AuthError::NotReady);
        }
        self.check_negative(&parsed, source_ip).await?;
        if let Some(principal) = self.cache.get(&parsed.hash, now).await {
            return scope_allowed(principal, &parsed, source_ip, required);
        }
        self.check_refused(AuthFailureScope::KeyPrefix(parsed.prefix))
            .await?;
        let epoch = self.cache.epoch();
        let record = self.lookup(&parsed, source_ip).await?;
        self.check_usable(&record, now, &parsed, source_ip).await?;
        if !record.key.scopes.contains(&required) {
            tracing::info!(event = "auth_rejected", reason = "missing_scope", scope = ?required, prefix = %parsed.prefix, ip = %source_ip);
            return Err(AuthError::Forbidden);
        }
        let snap = self.snapshot.load();
        let principal = Arc::new(assemble(&record, &snap)?);
        let valid_until = valid_until(&record);
        self.cache
            .insert(&parsed.hash, Arc::clone(&principal), valid_until, epoch)
            .await;
        Ok(principal)
    }

    /// The actor of an administrative call, with the key owner's current roles read now; the
    /// master key only in break-glass use after bootstrap (D29).
    pub async fn authenticate_key_admin(
        &self,
        creds: &Credentials,
        source_ip: IpAddr,
    ) -> Result<AdminCaller, AuthError> {
        self.check_refused(AuthFailureScope::Ip(source_ip)).await?;
        let token = creds.token();
        if self.is_master(token) {
            return self.break_glass(source_ip).await;
        }
        // Not the master key: the token must be a usable virtual key, and every way it is not
        // counts as one failure of this source.
        let parsed = self.parse(token, source_ip).await?;
        self.check_refused(AuthFailureScope::KeyPrefix(parsed.prefix))
            .await?;
        self.check_negative(&parsed, source_ip).await?;
        let record = self.lookup(&parsed, source_ip).await?;
        self.check_usable(&record, self.clock.now(), &parsed, source_ip)
            .await?;
        Ok(key_caller(&record))
    }

    /// The principal of a request that needs `required`, whose entity an external method
    /// selected. An entity that is gone, inactive, expired, blocked or without a membership
    /// covering its team is `Unauthenticated`: the method named it, but it cannot act. A selected
    /// key needs `required` among its own scopes. A caller without a key gets the scopes its
    /// method granted, and only an inference request may rely on the method's default.
    pub(crate) async fn select_for(
        &self,
        selection: &Selection,
        required: KeyScope,
    ) -> Result<Arc<Principal>, AuthError> {
        let now = self.clock.now();
        if !self.snapshot.is_admissible(now, self.cfg.config_deadline) {
            return Err(AuthError::NotReady);
        }
        let snap = self.snapshot.load();
        let principal = match self.resolve(selection, &snap, now).await? {
            Resolved::Key(record) => {
                if !record.key.scopes.contains(&required) {
                    tracing::info!(event = "auth_rejected", reason = "missing_scope", scope = ?required, method = ?selection.method);
                    return Err(AuthError::Forbidden);
                }
                Principal {
                    via: selection.method,
                    ..assemble(&record, &snap)?
                }
            }
            Resolved::Keyless { org, team, owner } => {
                if required != KeyScope::Inference && !selection.scopes.contains(&required) {
                    tracing::info!(event = "auth_rejected", reason = "missing_scope", scope = ?required, method = ?selection.method);
                    return Err(AuthError::Forbidden);
                }
                assemble_keyless(selection, org, team, &owner, &snap)?
            }
        };
        Ok(Arc::new(principal))
    }

    /// The actor of an administrative call whose entity an external method selected, with the
    /// entity's current roles.
    pub(crate) async fn select_admin(
        &self,
        selection: &Selection,
    ) -> Result<AdminCaller, AuthError> {
        let now = self.clock.now();
        if !self.snapshot.is_admissible(now, self.cfg.config_deadline) {
            return Err(AuthError::NotReady);
        }
        let snap = self.snapshot.load();
        Ok(match self.resolve(selection, &snap, now).await? {
            Resolved::Key(record) => key_caller(&record),
            Resolved::Keyless { org, team, owner } => AdminCaller {
                actor: Actor {
                    subject: keyless_subject(
                        selection.method,
                        org,
                        team,
                        &owner,
                        &selection.scopes,
                    ),
                    audit_id: owner_audit_id(&owner),
                },
                org: Some(org),
                network: KeyNetwork::default(),
            },
        })
    }

    /// The seat a routing test is made from: the user behind `actor` acting in `team` without a
    /// key, holding only the `inference` scope, with the configuration it was assembled from.
    /// Unlike a selected member it needs no membership in the team (an administrator tests for
    /// teams it does not belong to); the caller decides whether `actor` may act for `team`, this
    /// only refuses what no one may act as: an actor without a user, an inactive user, an
    /// unknown, blocked or system team.
    async fn dry_run_seat(&self, actor: &Actor, team: TeamId) -> Result<DryRunSeat, AuthError> {
        let now = self.clock.now();
        if !self.snapshot.is_admissible(now, self.cfg.config_deadline) {
            return Err(AuthError::NotReady);
        }
        let user = crate::platform::acting_user(actor).ok_or(AuthError::Forbidden)?;
        let found = self
            .repo
            .external_user(user)
            .await?
            .filter(|u| u.active)
            .ok_or(AuthError::Unauthenticated)?;
        let snap = self.snapshot.load();
        let (org, row) = find_team(&snap, team).ok_or(AuthError::Forbidden)?;
        if row.blocked || row.is_system {
            return Err(AuthError::Forbidden);
        }
        let memberships: Vec<MembershipRecord> = found
            .memberships
            .into_iter()
            .filter(|(member_org, _)| *member_org == org.org.id)
            .map(|(_, m)| m)
            .collect();
        let owner = OwnerRecord::User {
            id: found.id,
            active: true,
            platform_role: found.platform_role,
            memberships,
            policies: found.policies,
            allowed_search_tools: found.allowed_search_tools,
        };
        let selection = Selection::inference(
            AuthMethod::System,
            Selected::User {
                user,
                team: Some(team),
                email: None,
            },
        );
        let principal = Arc::new(assemble_keyless(
            &selection, org.org.id, team, &owner, &snap,
        )?);
        Ok(DryRunSeat {
            snapshot: Arc::clone(&snap),
            principal,
        })
    }

    /// The seat of the owner of a stored resource: the user in `team`, or the ServiceAccount,
    /// without a key, holding only the `inference` scope, with the limits and grants the owner's
    /// rows give now. The owner must still be able to act as itself (an inactive owner, a user
    /// without a membership covering the team and a blocked team are `Unauthenticated`), so a call
    /// run on this seat never reaches more than the owner's own request would. The caller has
    /// already authorized the administrator against the resource's owner.
    async fn owner_seat_of(&self, owner: SeatOwner) -> Result<Arc<Principal>, AuthError> {
        let now = self.clock.now();
        if !self.snapshot.is_admissible(now, self.cfg.config_deadline) {
            return Err(AuthError::NotReady);
        }
        let snap = self.snapshot.load();
        let entity = match owner {
            SeatOwner::User { user, team } => Selected::User {
                user,
                team: Some(team),
                email: None,
            },
            SeatOwner::ServiceAccount(id) => Selected::ServiceAccount(id),
        };
        let selection = Selection::inference(AuthMethod::System, entity);
        let Resolved::Keyless { org, team, owner } =
            self.resolve_entity(&selection, &snap, now).await?
        else {
            return Err(AuthError::Unauthenticated);
        };
        Ok(Arc::new(assemble_keyless(
            &selection, org, team, &owner, &snap,
        )?))
    }

    async fn resolve(
        &self,
        selection: &Selection,
        snap: &Snapshot,
        now: Timestamp,
    ) -> Result<Resolved, AuthError> {
        if selection.method == AuthMethod::System {
            tracing::warn!(
                event = "auth_rejected",
                reason = "system_method_from_outside"
            );
            return Err(AuthError::Unauthenticated);
        }
        self.resolve_entity(selection, snap, now).await
    }

    /// What the entity a selection names is now, whoever chose the method.
    async fn resolve_entity(
        &self,
        selection: &Selection,
        snap: &Snapshot,
        now: Timestamp,
    ) -> Result<Resolved, AuthError> {
        match &selection.entity {
            Selected::Key(id) => {
                let record = self
                    .repo
                    .by_key_id(*id)
                    .await?
                    .ok_or(AuthError::Unauthenticated)?;
                match unusable(&record, now) {
                    None => Ok(Resolved::Key(Box::new(record))),
                    Some((reason, _)) => {
                        tracing::info!(event = "auth_rejected", reason, method = ?selection.method);
                        Err(AuthError::Unauthenticated)
                    }
                }
            }
            Selected::User { user, team, email } => {
                let found = self
                    .repo
                    .external_user(*user)
                    .await?
                    .filter(|u| u.active)
                    .ok_or(AuthError::Unauthenticated)?;
                let email_matches = email.as_deref().is_none_or(|presented| {
                    normalize_login_name(presented) == normalize_login_name(&found.email)
                });
                if !email_matches {
                    tracing::info!(event = "auth_rejected", reason = "email_mismatch", method = ?selection.method);
                    return Err(AuthError::Unauthenticated);
                }
                let team = team
                    .or_else(|| sole_team(&found.memberships, selection.scope_org))
                    .ok_or(AuthError::Unauthenticated)?;
                member_of(found, team, snap, selection)
            }
            Selected::ServiceAccount(id) => {
                let found = self
                    .repo
                    .external_service_account(*id)
                    .await?
                    .filter(|sa| sa.active)
                    .ok_or(AuthError::Unauthenticated)?;
                let (org, row) = find_team(snap, found.team).ok_or(AuthError::Unauthenticated)?;
                if row.blocked || org.org.id != found.org {
                    return Err(AuthError::Unauthenticated);
                }
                Ok(Resolved::Keyless {
                    org: found.org,
                    team: found.team,
                    owner: OwnerRecord::ServiceAccount {
                        id: found.id,
                        active: true,
                        role: found.role,
                    },
                })
            }
            Selected::DefaultTeam { user, team } => {
                let found = self
                    .repo
                    .external_user(*user)
                    .await?
                    .filter(|u| u.active)
                    .ok_or(AuthError::Unauthenticated)?;
                if let Some(own) = sole_team(&found.memberships, selection.scope_org) {
                    return member_of(found, own, snap, selection);
                }
                let (org, row) = find_team(snap, *team).ok_or(AuthError::Unauthenticated)?;
                if row.blocked || outside_scope(selection, org) {
                    return Err(AuthError::Unauthenticated);
                }
                Ok(Resolved::Keyless {
                    org: org.org.id,
                    team: *team,
                    owner: OwnerRecord::User {
                        id: found.id,
                        active: true,
                        platform_role: found.platform_role,
                        memberships: Vec::new(),
                        policies: found.policies,
                        allowed_search_tools: found.allowed_search_tools,
                    },
                })
            }
        }
    }

    /// Applies the snapshot's invalidations to the principal cache until `shutdown` (D17).
    /// Anything cached before this starts may have missed an invalidation, so it starts empty.
    pub async fn run_invalidation(&self, shutdown: CancellationToken) {
        let mut rx = self.snapshot.subscribe_invalidations();
        let mut last = rx.borrow_and_update().generation;
        self.cache.clear();
        loop {
            let changed = tokio::select! {
                biased;
                () = shutdown.cancelled() => return,
                r = rx.changed() => r,
            };
            if changed.is_err() {
                tracing::warn!("configuration invalidation feed closed; clearing principals");
                self.cache.clear();
                return;
            }
            let inv = rx.borrow_and_update().clone();
            self.cache.apply(&inv, last);
            last = inv.generation;
        }
    }

    /// `Throttled` while the source IP is marked by the failure throttle.
    pub(crate) async fn check_ip_refused(&self, ip: IpAddr) -> Result<(), AuthError> {
        self.check_refused(AuthFailureScope::Ip(ip)).await
    }

    /// Counts one failed authentication against the source IP.
    pub(crate) async fn count_ip_failure(&self, ip: IpAddr, reason: &'static str) {
        self.fail(ip, None, reason).await;
    }

    pub(crate) fn is_master(&self, token: &SecretValue) -> bool {
        self.master
            .as_ref()
            .is_some_and(|master| hash_matches(master, &hash_token(token.expose())))
    }

    async fn parse(&self, token: &SecretValue, ip: IpAddr) -> Result<ParsedKey, AuthError> {
        match parse_key(token.expose()) {
            Ok(parsed) => Ok(parsed),
            Err(_) => {
                self.fail(ip, None, "malformed").await;
                Err(AuthError::Unauthenticated)
            }
        }
    }

    /// `Throttled` while `scope` is marked (D35).
    async fn check_refused(&self, scope: AuthFailureScope) -> Result<(), AuthError> {
        match self.throttle.refused(&scope).await {
            Some(retry_after) => Err(AuthError::Throttled { retry_after }),
            None => Ok(()),
        }
    }

    async fn check_negative(&self, parsed: &ParsedKey, ip: IpAddr) -> Result<(), AuthError> {
        if self.negative.contains_key(&parsed.hash.0) {
            self.fail(ip, Some(parsed.prefix), "unknown_key").await;
            return Err(AuthError::Unauthenticated);
        }
        Ok(())
    }

    /// The one database read: by hash, then the stored hash compared in constant time.
    async fn lookup(&self, parsed: &ParsedKey, ip: IpAddr) -> Result<PrincipalRecord, AuthError> {
        let found = self.repo.by_hash(&parsed.hash).await.map_err(|e| {
            tracing::error!(error = %e, prefix = %parsed.prefix, "key lookup failed");
            AuthError::from(e)
        })?;
        match found {
            Some(record) if hash_matches(&record.key.hash, &parsed.hash) => Ok(record),
            Some(_) => {
                self.fail(ip, Some(parsed.prefix), "hash_mismatch").await;
                Err(AuthError::Unauthenticated)
            }
            None => {
                self.negative.insert(parsed.hash.0, ()).await;
                self.fail(ip, Some(parsed.prefix), "unknown_key").await;
                Err(AuthError::Unauthenticated)
            }
        }
    }

    async fn check_usable(
        &self,
        record: &PrincipalRecord,
        now: Timestamp,
        parsed: &ParsedKey,
        ip: IpAddr,
    ) -> Result<(), AuthError> {
        match unusable(record, now) {
            None => Ok(()),
            Some((reason, AuthError::Unauthenticated)) => {
                self.fail(ip, Some(parsed.prefix), reason).await;
                Err(AuthError::Unauthenticated)
            }
            Some((reason, e)) => {
                tracing::info!(event = "auth_rejected", reason, prefix = %parsed.prefix, ip = %ip);
                Err(e)
            }
        }
    }

    /// Logs the failure (prefix and IP only) and counts it against the source IP and the key
    /// prefix. Each counter allows `fail_threshold - 1` hits, so the failure that reaches the
    /// threshold is refused by Redis and marks its scope: from then on requests are refused
    /// before PostgreSQL until the window has room again. While the shared counter errors, this
    /// instance counts with the same threshold instead (never fail-open).
    async fn fail(&self, ip: IpAddr, prefix: Option<KeyPrefix>, reason: &'static str) {
        match &prefix {
            Some(p) => tracing::info!(event = "auth_failed", reason, prefix = %p, ip = %ip),
            None => tracing::info!(event = "auth_failed", reason, ip = %ip),
        }
        let limit = self.cfg.fail_threshold.saturating_sub(1);
        let scopes = std::iter::once(AuthFailureScope::Ip(ip))
            .chain(prefix.map(AuthFailureScope::KeyPrefix));
        for scope in scopes {
            let check = match self.limiter.hit_counter(&scope, limit).await {
                Ok(check) => check,
                Err(e) => {
                    tracing::warn!(error = %e, "authentication failure counter unavailable; counting in this instance");
                    self.throttle.hit_local(scope, limit)
                }
            };
            let refused_for = match check {
                LimitCheck::Admit => continue,
                LimitCheck::Rejected {
                    retry_after_ms: Some(ms),
                } => Duration::from_millis(ms).min(FAILURE_WINDOW),
                LimitCheck::Rejected {
                    retry_after_ms: None,
                }
                | LimitCheck::LimitIsZero => FAILURE_WINDOW,
            };
            tracing::warn!(event = "auth_throttled", scope = ?scope, seconds = refused_for.as_secs());
            self.throttle.mark(scope, refused_for).await;
        }
    }

    async fn break_glass(&self, ip: IpAddr) -> Result<AdminCaller, AuthError> {
        if !self.cfg.break_glass {
            tracing::warn!(event = "master_key_refused", reason = "break_glass_disabled", ip = %ip);
            return Err(AuthError::Forbidden);
        }
        let audit = self.master_audit();
        match self.repo.record_break_glass(&audit).await? {
            BootstrapState::Uninitialized => {
                tracing::warn!(event = "master_key_refused", reason = "uninitialized", ip = %ip);
                Err(AuthError::Forbidden)
            }
            BootstrapState::Initialized => {
                tracing::warn!(event = "master_key_break_glass", audit = %audit.id, ip = %ip);
                Ok(AdminCaller {
                    actor: Actor {
                        subject: Subject {
                            caller: Caller::MasterKey,
                            grants: vec![RoleGrant {
                                role: Role::PlatformAdmin,
                                scope: RoleScope::Platform,
                            }],
                        },
                        audit_id: MASTER_KEY_ACTOR.to_owned(),
                    },
                    org: None,
                    network: KeyNetwork::default(),
                })
            }
        }
    }

    fn master_audit(&self) -> AuditEntry {
        AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::MasterKey,
            actor_id: MASTER_KEY_ACTOR.to_owned(),
        }
    }
}

/// Why `record` cannot authenticate at `now`, if it cannot, and the error: a key that is not
/// usable is `Unauthenticated` (a counted failure); a usable key of a blocked team is `Forbidden`.
fn unusable(record: &PrincipalRecord, now: Timestamp) -> Option<(&'static str, AuthError)> {
    let key = &record.key;
    let passed = |at: Option<Timestamp>| at.is_some_and(|at| at <= now);
    let owner_active = match &record.owner {
        OwnerRecord::User {
            active,
            memberships,
            ..
        } => *active && covering(memberships, key.team, key.project).is_some(),
        OwnerRecord::ServiceAccount { active, .. } => *active,
    };
    let rotating = matches!(key.state, ApiKeyState::Rotating);
    let reason = if !record.scope_live {
        "scope_deleted"
    } else if !key.state.can_authenticate() {
        "key_state"
    } else if passed(key.expires_at) {
        "expired"
    } else if rotating && key.grace_until.is_none_or(|g| g <= now) {
        "grace_elapsed"
    } else if !owner_active {
        "owner_unavailable"
    } else if record.team_blocked {
        return Some(("team_blocked", AuthError::Forbidden));
    } else {
        return None;
    };
    Some((reason, AuthError::Unauthenticated))
}

/// A cached principal, judged for the scope the request needs: it was cached by a request
/// that needed another scope, so this is a reachable case.
fn scope_allowed(
    principal: Arc<Principal>,
    parsed: &ParsedKey,
    ip: IpAddr,
    required: KeyScope,
) -> Result<Arc<Principal>, AuthError> {
    if principal.scopes.contains(&required) {
        Ok(principal)
    } else {
        tracing::info!(event = "auth_rejected", reason = "missing_scope", scope = ?required, prefix = %parsed.prefix, ip = %ip);
        Err(AuthError::Forbidden)
    }
}

/// When a usable key stops being usable without any write: `expires_at`, and while rotating
/// also `grace_until`.
fn valid_until(record: &PrincipalRecord) -> Option<Timestamp> {
    let grace = matches!(record.key.state, ApiKeyState::Rotating)
        .then_some(record.key.grace_until)
        .flatten();
    match (record.key.expires_at, grace) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// The most specific membership covering a key of `team` (and `project`): project, then team,
/// then organization level (domain `membership_coverage`, the one definition, E-FR-1 ⑧).
fn covering(
    memberships: &[MembershipRecord],
    team: TeamId,
    project: Option<ProjectId>,
) -> Option<&MembershipRecord> {
    memberships
        .iter()
        .filter_map(|m| membership_coverage(m.team, m.project, team, project).map(|c| (c, m)))
        .max_by_key(|(coverage, _)| *coverage)
        .map(|(_, m)| m)
}

/// The administrative caller a usable key stands for.
fn key_caller(record: &PrincipalRecord) -> AdminCaller {
    AdminCaller {
        actor: Actor {
            subject: admin_subject(record),
            audit_id: record.key.id.to_string(),
        },
        org: Some(record.key.org),
        network: key_network(&record.key),
    }
}

fn key_network(key: &KeyRecord) -> KeyNetwork {
    KeyNetwork {
        cidrs: key.allowed_cidrs.clone(),
        routes: key.allowed_routes.clone(),
        session_key: key.session_key,
    }
}

/// The authorization subject of a key (§8.1 管理调用的角色来源): a user-owned key acts with its
/// owner's current platform role and memberships in the key's organization; a ServiceAccount
/// key with the role bound at issue, at the key's team (a `project_admin` binding at the key's
/// project, none without one, ruling D27-a).
pub fn admin_subject(record: &PrincipalRecord) -> Subject {
    let key = &record.key;
    let (owner_user, grants) = owner_grants(&record.owner, key.org, key.team, key.project);
    Subject {
        caller: Caller::Key {
            key: key.id,
            owner_user,
            scopes: key.scopes.clone(),
        },
        grants,
    }
}

/// The owner user, if any, and the role grants the owner's rows give at `org`, `team` and
/// `project` (the one rule for keys and for callers that name no key).
fn owner_grants(
    owner: &OwnerRecord,
    org: OrgId,
    team: TeamId,
    project: Option<ProjectId>,
) -> (Option<UserId>, Vec<RoleGrant>) {
    match owner {
        OwnerRecord::User {
            id,
            platform_role,
            memberships,
            ..
        } => {
            let platform = platform_role.map(|role| RoleGrant {
                role,
                scope: RoleScope::Platform,
            });
            let held = memberships.iter().map(|m| RoleGrant {
                role: m.role,
                scope: match (m.project, m.team) {
                    (Some(p), _) => RoleScope::Project(p),
                    (None, Some(t)) => RoleScope::Team(t),
                    (None, None) => RoleScope::Org(org),
                },
            });
            (Some(*id), platform.into_iter().chain(held).collect())
        }
        OwnerRecord::ServiceAccount { role, .. } => {
            let scope = match role {
                Role::ProjectAdmin => project.map(RoleScope::Project),
                _ => Some(RoleScope::Team(team)),
            };
            let grants = scope
                .map(|scope| RoleGrant { role: *role, scope })
                .into_iter()
                .collect();
            (None, grants)
        }
    }
}

/// The subject of a caller that names no key (§8.21.8, D2): it holds the scopes its method
/// selected (`inference` unless a JWT maps more), and its grants are its owner's rows.
fn keyless_subject(
    method: AuthMethod,
    org: OrgId,
    team: TeamId,
    owner: &OwnerRecord,
    scopes: &BTreeSet<KeyScope>,
) -> Subject {
    let (user, grants) = owner_grants(owner, org, team, None);
    Subject {
        caller: Caller::External {
            user,
            method,
            scopes: scopes.clone(),
        },
        grants,
    }
}

/// The audit identity of a keyless caller: its owner user or ServiceAccount.
fn owner_audit_id(owner: &OwnerRecord) -> String {
    match owner {
        OwnerRecord::User { id, .. } => id.to_string(),
        OwnerRecord::ServiceAccount { id, .. } => id.to_string(),
    }
}

/// The owner user.s search tool layer; a ServiceAccount has no user layer to narrow with.
fn owner_user_search_tools(owner: &OwnerRecord) -> Option<Vec<String>> {
    match owner {
        OwnerRecord::User {
            allowed_search_tools,
            ..
        } => Some(allowed_search_tools.clone()),
        OwnerRecord::ServiceAccount { .. } => None,
    }
}

/// The policy names attached to the owner user; a ServiceAccount has none.
fn owner_policies(owner: &OwnerRecord) -> &[String] {
    match owner {
        OwnerRecord::User { policies, .. } => policies,
        OwnerRecord::ServiceAccount { .. } => &[],
    }
}

/// The policy names of every layer, each once, in the order of the layers.
fn direct_policies<'a>(layers: impl IntoIterator<Item = &'a [String]>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    layers
        .into_iter()
        .flatten()
        .filter(|name| seen.insert(name.as_str()))
        .cloned()
        .collect()
}

/// The principal of a usable `record`, with the limits of its organization, team and project
/// from `snap`. An entity the database has but the snapshot does not yet is `NotReady`: the
/// snapshot is behind (a reload is on its way).
fn assemble(record: &PrincipalRecord, snap: &Snapshot) -> Result<Principal, AuthError> {
    let key = &record.key;
    let org = snap.orgs.get(&key.org).ok_or(AuthError::NotReady)?;
    let team = org
        .teams
        .iter()
        .find(|t| t.id == key.team)
        .ok_or(AuthError::NotReady)?;
    let project = key
        .project
        .map(|id| org.projects.iter().find(|p| p.id == id))
        .map(|found| found.ok_or(AuthError::NotReady))
        .transpose()?;
    let models = ModelNames::new(snap, org, key.team, key.project);
    let (user, service_account, membership) = match &record.owner {
        OwnerRecord::User {
            id, memberships, ..
        } => (
            Some(*id),
            None,
            covering(memberships, key.team, key.project),
        ),
        OwnerRecord::ServiceAccount { id, .. } => (None, Some(*id), None),
    };
    // The key-level budget accounts and rate-limit counters belong to the key's lineage, so a
    // rotation never starts them afresh (E-FR-1 ②).
    let key_facts = entity(
        ScopeKind::Key,
        key.lineage_root.to_string(),
        &key.limit_policy,
        key.limit_version,
        false,
        models.resolve(&key.allowed_models),
    );
    let facts = principal_facts(
        Some(key_facts),
        &PrincipalScope {
            org,
            team,
            project,
            membership,
        },
        &models,
    );
    Ok(Principal {
        key: Some(key.id),
        agent: key.agent,
        agent_target: None,
        via: AuthMethod::VirtualKey,
        org: key.org,
        team: key.team,
        project: key.project,
        user,
        service_account,
        membership: membership.map(|m| m.id),
        scopes: key.scopes.clone(),
        key_admission: KeyAdmission {
            allowed_tags: key.allowed_tags.clone(),
            default_tags: key.default_tags.clone(),
            end_user_sources: key.end_user_sources.clone(),
            priority_class: key.priority_class.clone(),
            logging_policy: key.logging_policy.clone(),
            disable_global_guardrails: key.disable_global_guardrails,
            cache_controls: key
                .allowed_cache_controls
                .as_ref()
                .map(|names| names.iter().cloned().collect()),
        },
        network: key_network(key),
        facts,
        subject: admin_subject(record),
        prompts: PromptAllowance::from_layers(
            std::iter::once(key.allowed_prompts.clone())
                .chain(project.map(|p| p.allowed_prompts.clone()))
                .chain(std::iter::once(team.allowed_prompts.clone())),
        ),
        search_tools: SearchToolAllowance::from_layers(
            std::iter::once(key.allowed_search_tools.clone())
                .chain(project.map(|p| p.allowed_search_tools.clone()))
                .chain(std::iter::once(team.allowed_search_tools.clone()))
                .chain(owner_user_search_tools(&record.owner)),
            org.org.search_tool_deny_by_default,
        ),
        policies: direct_policies([
            key.policies.as_slice(),
            project.map_or(&[][..], |p| p.policies.as_slice()),
            team.policies.as_slice(),
            owner_policies(&record.owner),
        ]),
        key_alias: key.name.clone(),
        snapshot_generation: snap.generation,
    })
}

/// The principal of a caller that names no key (D2, R-7): no key-level limits, the team's
/// admission settings, the selection's scopes, and the owner's rows as its grants.
fn assemble_keyless(
    selection: &Selection,
    org_id: OrgId,
    team_id: TeamId,
    owner: &OwnerRecord,
    snap: &Snapshot,
) -> Result<Principal, AuthError> {
    let (org, team) = find_team(snap, team_id).ok_or(AuthError::NotReady)?;
    let models = ModelNames::new(snap, org, team_id, None);
    let membership = match owner {
        OwnerRecord::User { memberships, .. } => covering(memberships, team_id, None),
        OwnerRecord::ServiceAccount { .. } => None,
    };
    let facts = principal_facts(
        None,
        &PrincipalScope {
            org,
            team,
            project: None,
            membership,
        },
        &models,
    );
    let subject = keyless_subject(selection.method, org_id, team_id, owner, &selection.scopes);
    Ok(Principal {
        agent: None,
        agent_target: None,
        key: None,
        via: selection.method,
        org: org_id,
        team: team_id,
        project: None,
        user: match owner {
            OwnerRecord::User { id, .. } => Some(*id),
            OwnerRecord::ServiceAccount { .. } => None,
        },
        service_account: match owner {
            OwnerRecord::ServiceAccount { id, .. } => Some(*id),
            OwnerRecord::User { .. } => None,
        },
        membership: membership.map(|m| m.id),
        scopes: selection.scopes.clone(),
        key_admission: KeyAdmission::default(),
        network: KeyNetwork::default(),
        facts,
        subject,
        prompts: PromptAllowance::from_layers([team.allowed_prompts.clone()]),
        search_tools: SearchToolAllowance::from_layers(
            std::iter::once(team.allowed_search_tools.clone())
                .chain(owner_user_search_tools(owner)),
            org.org.search_tool_deny_by_default,
        ),
        policies: direct_policies([team.policies.as_slice(), owner_policies(owner)]),
        key_alias: None,
        snapshot_generation: snap.generation,
    })
}

/// The principal of the gateway acting for itself (§8.23): the system team of `org`, or, with no
/// organization, of the platform system organization. It holds the `inference` scope only, no roles
/// and no key; its budgets, rate limits and audit are those of that team. Only gateway code
/// builds it: `AuthMethod::System` is refused wherever a method is chosen from outside.
pub fn system_principal(snap: &Snapshot, org: Option<OrgId>) -> Result<Principal, AuthError> {
    let config = match org {
        Some(id) => snap.orgs.get(&id),
        None => snap.orgs.values().find(|config| config.org.is_system),
    }
    .ok_or(AuthError::NotReady)?;
    let team = config
        .teams
        .iter()
        .find(|team| team.is_system)
        .ok_or(AuthError::NotReady)?;
    if team.blocked {
        return Err(AuthError::Forbidden);
    }
    let models = ModelNames::new(snap, config, team.id, None);
    let facts = principal_facts(
        None,
        &PrincipalScope {
            org: config,
            team,
            project: None,
            membership: None,
        },
        &models,
    );
    let scopes = BTreeSet::from([KeyScope::Inference]);
    Ok(Principal {
        agent: None,
        agent_target: None,
        key: None,
        via: AuthMethod::System,
        org: config.org.id,
        team: team.id,
        project: None,
        user: None,
        service_account: None,
        membership: None,
        scopes: scopes.clone(),
        key_admission: KeyAdmission::default(),
        prompts: PromptAllowance::from_layers([team.allowed_prompts.clone()]),
        search_tools: SearchToolAllowance::from_layers(
            [team.allowed_search_tools.clone()],
            config.org.search_tool_deny_by_default,
        ),
        policies: direct_policies([team.policies.as_slice()]),
        key_alias: None,
        network: KeyNetwork::default(),
        facts,
        subject: Subject {
            caller: Caller::External {
                user: None,
                method: AuthMethod::System,
                scopes,
            },
            grants: Vec::new(),
        },
        snapshot_generation: snap.generation,
    })
}

/// The principal of a managed agent identity the gateway has verified: the system principal of
/// the agent's owner organization, naming the agent and holding only `scope`.
pub fn agent_system_principal(
    snap: &Snapshot,
    owner: OrgId,
    agent: AgentId,
    scope: KeyScope,
) -> Result<Principal, AuthError> {
    let mut principal = system_principal(snap, Some(owner))?;
    principal.agent = Some(agent);
    principal.scopes = BTreeSet::from([scope]);
    principal.subject.caller = Caller::External {
        user: None,
        method: AuthMethod::System,
        scopes: principal.scopes.clone(),
    };
    Ok(principal)
}

/// The principal of a request that has already run, built from the billing scope its main
/// operation recorded (§8.20.5): the organization, team and project limits come from `snap`, and
/// the operation is attributed to the recorded key and user, with the limits of the key's lineage
/// root the ledger scope carries (assembled by the same `entity` and `principal_facts` as
/// `assemble`, so the key's budgets and rate limits apply). Nothing is authenticated and no secret
/// is involved. It holds the `inference` scope only, no roles. Only gateway code builds
/// it, like [`system_principal`], and it is refused wherever a method is chosen from outside.
pub fn billed_principal(
    snap: &Snapshot,
    scope: &litellm_ports::billing::BillingScope,
) -> Result<Principal, AuthError> {
    let org = snap.orgs.get(&scope.org).ok_or(AuthError::NotReady)?;
    let team = org
        .teams
        .iter()
        .find(|team| team.id == scope.team)
        .ok_or(AuthError::NotReady)?;
    let project = scope
        .project
        .map(|id| org.projects.iter().find(|project| project.id == id))
        .map(|found| found.ok_or(AuthError::NotReady))
        .transpose()?;
    let models = ModelNames::new(snap, org, scope.team, scope.project);
    // The key-level accounts and counters belong to the key's lineage, as in `assemble`.
    let key_facts = match (&scope.key, &scope.key_limits) {
        (None, None) => None,
        (Some(_), Some(limits)) => Some(entity(
            ScopeKind::Key,
            limits.lineage_root.to_string(),
            &limits.policy,
            limits.version,
            false,
            AllowedModels::Inherit,
        )),
        (Some(_), None) | (None, Some(_)) => return Err(AuthError::NotReady),
    };
    let facts = principal_facts(
        key_facts,
        &PrincipalScope {
            org,
            team,
            project,
            membership: None,
        },
        &models,
    );
    let scopes = BTreeSet::from([KeyScope::Inference]);
    Ok(Principal {
        key: scope.key,
        via: AuthMethod::System,
        org: scope.org,
        team: scope.team,
        project: scope.project,
        user: scope.user,
        service_account: None,
        agent: None,
        agent_target: None,
        membership: None,
        scopes: scopes.clone(),
        key_admission: KeyAdmission::default(),
        network: KeyNetwork::default(),
        facts,
        subject: Subject {
            caller: Caller::External {
                user: scope.user,
                method: AuthMethod::System,
                scopes,
            },
            grants: Vec::new(),
        },
        prompts: PromptAllowance::from_layers([team.allowed_prompts.clone()]),
        search_tools: SearchToolAllowance::from_layers(
            [team.allowed_search_tools.clone()],
            org.org.search_tool_deny_by_default,
        ),
        policies: direct_policies([team.policies.as_slice()]),
        key_alias: None,
        snapshot_generation: snap.generation,
    })
}

/// `found` acting in `team`, which must exist, not be blocked, and be covered by one of the
/// user's memberships in the team's organization.
fn member_of(
    found: ExternalUser,
    team: TeamId,
    snap: &Snapshot,
    selection: &Selection,
) -> Result<Resolved, AuthError> {
    let (org, row) = find_team(snap, team).ok_or(AuthError::Unauthenticated)?;
    if row.blocked || outside_scope(selection, org) {
        return Err(AuthError::Unauthenticated);
    }
    let memberships: Vec<MembershipRecord> = found
        .memberships
        .into_iter()
        .filter(|(member_org, _)| *member_org == org.org.id)
        .map(|(_, m)| m)
        .collect();
    if covering(&memberships, team, None).is_none() {
        tracing::info!(event = "auth_rejected", reason = "owner_unavailable", method = ?selection.method);
        return Err(AuthError::Unauthenticated);
    }
    Ok(Resolved::Keyless {
        org: org.org.id,
        team,
        owner: OwnerRecord::User {
            id: found.id,
            active: true,
            platform_role: found.platform_role,
            memberships,
            policies: found.policies,
            allowed_search_tools: found.allowed_search_tools,
        },
    })
}

/// Whether `org` lies outside the organization the selection is confined to.
fn outside_scope(selection: &Selection, org: &OrgConfig) -> bool {
    let outside = selection.scope_org.is_some_and(|scope| scope != org.org.id);
    if outside {
        tracing::warn!(event = "auth_rejected", reason = "team_outside_provider_scope", method = ?selection.method);
    }
    outside
}

/// The organization and team rows of `team`, if the snapshot has them.
fn find_team(snap: &Snapshot, team: TeamId) -> Option<(&OrgConfig, &TeamRow)> {
    snap.orgs
        .values()
        .find_map(|org| org.teams.iter().find(|t| t.id == team).map(|t| (&**org, t)))
}

/// The rows a principal's limits come from, other than its key.
struct PrincipalScope<'a> {
    org: &'a OrgConfig,
    team: &'a TeamRow,
    project: Option<&'a ProjectRow>,
    membership: Option<&'a MembershipRecord>,
}

fn principal_facts(
    key: Option<EntityFacts>,
    scope: &PrincipalScope<'_>,
    models: &ModelNames,
) -> PrincipalFacts {
    let PrincipalScope {
        org,
        team,
        project,
        membership,
    } = scope;
    PrincipalFacts {
        key,
        project: project.map(|p| {
            entity(
                ScopeKind::Project,
                p.id.to_string(),
                &p.limit_policy,
                p.version,
                false,
                models.resolve(&p.allowed_models),
            )
        }),
        team: entity(
            ScopeKind::Team,
            team.id.to_string(),
            &team.limit_policy,
            team.version,
            team.blocked,
            models.resolve(&team.allowed_models),
        ),
        membership: membership.map(|m| {
            entity(
                ScopeKind::Membership,
                m.id.to_string(),
                &m.limit_policy,
                m.version,
                false,
                AllowedModels::Inherit,
            )
        }),
        org: entity(
            ScopeKind::Org,
            org.org.id.to_string(),
            &org.org.limit_policy,
            org.org.version,
            false,
            models.resolve(&org.org.allowed_models),
        ),
        end_user: None,
        tags: Vec::new(),
    }
}

fn entity(
    kind: ScopeKind,
    id: String,
    policy: &Option<LimitPolicy>,
    version: u64,
    blocked: bool,
    allowed_models: AllowedModels,
) -> EntityFacts {
    EntityFacts {
        scope: LimitScope::owner(kind, id),
        policy: policy.clone(),
        policy_version: version,
        blocked,
        expired: false,
        allowed_models,
    }
}

/// Model group names of `allowed_models` lists resolved to ids (D20 steps ②③: the
/// organization's private groups, then global groups granted to the organization, the key's
/// team or its project).
struct ModelNames {
    org: OrgId,
    candidates: Vec<ModelCandidate>,
    wildcards: Vec<WildcardCandidate>,
}

impl ModelNames {
    fn new(snap: &Snapshot, org: &OrgConfig, team: TeamId, project: Option<ProjectId>) -> Self {
        ModelNames::scoped(snap, org, Some(team), project)
    }

    /// As [`ModelNames::new`] for a scope that may have no team (an organization-wide owner).
    fn scoped(
        snap: &Snapshot,
        org: &OrgConfig,
        team: Option<TeamId>,
        project: Option<ProjectId>,
    ) -> Self {
        let grantees = [
            Some(Grantee::Org(org.org.id)),
            team.map(Grantee::Team),
            project.map(Grantee::Project),
        ];
        let granted = |id: ModelGroupId| {
            org.grants
                .iter()
                .any(|g| g.model_group_id == id && grantees.contains(&Some(g.grantee)))
        };
        let candidates = snap
            .global
            .model_groups
            .iter()
            .chain(&org.model_groups)
            .map(|g| ModelCandidate {
                id: g.id,
                owner_org: g.owner_org,
                name: g.name.clone(),
                aliases: g.aliases.clone(),
                granted: granted(g.id),
                available: g.settings.is_some(),
            })
            .collect();
        let wildcards = snap
            .global
            .model_groups
            .iter()
            .chain(&org.model_groups)
            .filter(|g| g.kind == ModelGroupKind::Wildcard)
            .map(|g| WildcardCandidate {
                id: g.id,
                owner_org: g.owner_org,
                pattern: g.name.clone(),
                granted: granted(g.id),
                available: g.settings.is_some(),
                policy: g
                    .settings
                    .as_ref()
                    .and_then(|s| s.wildcard.clone())
                    .unwrap_or_else(WildcardPolicy::default),
            })
            .collect();
        ModelNames {
            org: org.org.id,
            candidates,
            wildcards,
        }
    }

    /// `Inherit` for an empty list; otherwise exactly the names that still resolve, so a list
    /// none of whose names resolve any more allows no model.
    fn resolve(&self, names: &[String]) -> AllowedModels {
        if names.is_empty() {
            return AllowedModels::Inherit;
        }
        AllowedModels::Only(
            names
                .iter()
                .filter_map(|name| {
                    resolve_model_group(name, &BTreeMap::new(), self.org, &self.candidates, &[])
                        .group()
                })
                .collect(),
        )
    }
}

/// The one team the user's team- or project-level memberships name; none when there are none
/// or several (the caller must then name the team). Under a `scope_org` only the memberships of
/// that organization count.
fn sole_team(
    memberships: &[(OrgId, MembershipRecord)],
    scope_org: Option<OrgId>,
) -> Option<TeamId> {
    let teams: BTreeSet<TeamId> = memberships
        .iter()
        .filter(|(org, _)| scope_org.is_none_or(|scope| scope == *org))
        .filter_map(|(_, m)| m.team)
        .collect();
    let mut all = teams.into_iter();
    match (all.next(), all.next()) {
        (Some(team), None) => Some(team),
        _ => None,
    }
}

impl ModelNames {
    /// The group a request's `model` names (design §6.3, §8.4.2.2 ①–⑤): team aliases, then the
    /// organization's private and the granted global exact groups, then the wildcard groups. A
    /// wildcard group's own name is a pattern, never an exact name.
    fn resolve_request(&self, aliases: &BTreeMap<String, String>, requested: &str) -> Resolution {
        let exact: Vec<ModelCandidate> = self
            .candidates
            .iter()
            .filter(|c| !self.wildcards.iter().any(|w| w.id == c.id))
            .cloned()
            .collect();
        let team_aliases: BTreeMap<String, ModelGroupId> = aliases
            .iter()
            .filter_map(|(name, target)| {
                resolve_model_group(target, &BTreeMap::new(), self.org, &exact, &[])
                    .group()
                    .map(|id| (name.clone(), id))
            })
            .collect();
        resolve_model_group(requested, &team_aliases, self.org, &exact, &self.wildcards)
    }

    /// The exact group `name` names without team aliases or wildcards: the organization's private
    /// groups, then the granted global ones. A group whose settings do not load is none.
    fn exact_group(&self, name: &str) -> Option<ModelGroupId> {
        let exact: Vec<ModelCandidate> = self
            .candidates
            .iter()
            .filter(|c| !self.wildcards.iter().any(|w| w.id == c.id))
            .cloned()
            .collect();
        match resolve_model_group(name, &BTreeMap::new(), self.org, &exact, &[]) {
            Resolution::Resolved(resolved) => Some(resolved.group),
            Resolution::Unavailable(_) | Resolution::NotFound => None,
        }
    }
}

/// Resolves the `model` of a request for `p` against `snap`.
pub fn resolve_requested_model(snap: &Snapshot, p: &Principal, requested: &str) -> Resolution {
    let Some(org) = snap.orgs.get(&p.org) else {
        return Resolution::NotFound;
    };
    let aliases = org
        .teams
        .iter()
        .find(|t| t.id == p.team)
        .map(|t| t.model_aliases.clone())
        .unwrap_or_default();
    ModelNames::new(snap, org, p.team, p.project)
        .resolve_request(&aliases, strip_agent_model_prefix(requested))
}

/// Whether the key's own `allowed_models` list (names, as stored) lets `p` call the group
/// `requested` names. An empty list inherits the layers above, which the principal already
/// carries; a non-empty list allows exactly the groups its names still resolve to, so a name
/// that no longer resolves allows nothing.
pub fn key_allows_model(
    snap: &Snapshot,
    p: &Principal,
    key_models: &[String],
    requested: &str,
) -> bool {
    let Some(org) = snap.orgs.get(&p.org) else {
        return false;
    };
    match ModelNames::new(snap, org, p.team, p.project).resolve(key_models) {
        AllowedModels::Inherit => true,
        AllowedModels::Only(groups) => resolve_requested_model(snap, p, requested)
            .group()
            .is_some_and(|group| groups.contains(&group)),
    }
}

/// The exact model group a stored reference reaches for an owner or a caller in `org` (and in
/// `team`), with its current name (§8.23.7.1). It is the predicate of name resolution
/// (`resolve_model_group` without team aliases or wildcards), not a second one: a group reaches
/// when resolving its own name lands on it, so the organization's own groups and the gateway-wide
/// groups granted to the organization or the team reach, a gateway-wide group that a private group
/// of the same name hides does not, and a wildcard group, a group whose settings do not load and a
/// deleted group never do.
pub fn reachable_exact_group(
    snap: &Snapshot,
    org: OrgId,
    team: Option<TeamId>,
    group: &ModelGroupRef,
) -> Option<(ModelGroupId, String)> {
    let config = snap.orgs.get(&org)?;
    let names = ModelNames::scoped(snap, config, team, None);
    let id = match group {
        ModelGroupRef::Named(name) => names.exact_group(name)?,
        ModelGroupRef::Pinned(id) => *id,
    };
    let row = snap
        .global
        .model_groups
        .iter()
        .chain(&config.model_groups)
        .find(|g| g.id == id)?;
    (names.exact_group(&row.name) == Some(id)).then(|| (id, row.name.clone()))
}

/// [`reachable_exact_group`] for a gateway-wide owner: a gateway-wide exact group whose settings
/// load, by name or id. Whether a caller reaches it is judged again, under the caller, at the call.
pub fn reachable_global_group(
    snap: &Snapshot,
    group: &ModelGroupRef,
) -> Option<(ModelGroupId, String)> {
    snap.global
        .model_groups
        .iter()
        .find(|g| {
            g.owner_org.is_none()
                && g.kind != ModelGroupKind::Wildcard
                && g.settings.is_some()
                && match group {
                    ModelGroupRef::Named(name) => g.name == *name,
                    ModelGroupRef::Pinned(id) => g.id == *id,
                }
        })
        .map(|g| (g.id, g.name.clone()))
}
