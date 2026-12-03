//! Server-side login sessions (design §8.1, §8.21.10; plan D12, D13): issuing, authenticating
//! cookie requests with the CSRF double submit, logout and session administration.
//!
//! A session id and a CSRF token are 256 random bits from the operating system; only their sha256
//! is stored. Every call to `issue` draws a fresh id, so a session id presented before a login is
//! never carried over (session fixation). Every store failure refuses the request.

use std::future::Future;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, RoleScope, Subject, Target, authorize,
    owner_reach,
};
use litellm_domain::identity::login::UserStatus;
use litellm_domain::identity::session::{session_alive, ttl_for};
use litellm_domain::ids::{EventId, IdentityProviderId, OrgId, UserId};
use litellm_domain::keys::{KeyHash, hash_matches, hash_token};
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::{Clock, SecretRng};
use litellm_ports::identity::{IdentityRepo, LoginRepo};
use litellm_ports::sessions::{SessionHash, SessionRecord, SessionStore, SessionStoreError};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use url::Url;
use zeroize::Zeroize;

use super::directory::IdentityDirectory;
use super::local::LoginError;
use crate::OsSecretRng;
use crate::admin::tenancy::audit_entry;
use crate::auth::{AuthError, RequestContext};
use litellm_domain::identity::provider::ProviderConfig;

const TOKEN_BYTES: usize = 32;
/// Length of a 32-byte token in unpadded base64url.
const TOKEN_CHARS: usize = 43;
/// `last_seen_at` is rewritten at most this often (D13).
const TOUCH_EVERY: SignedDuration = SignedDuration::from_secs(60);

/// A session just created: the two secrets go to the browser in cookies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssuedSession {
    pub session_id: SecretValue,
    pub csrf: SecretValue,
    pub absolute_expires_at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error("not permitted")]
    Forbidden,
    #[error("session not found")]
    NotFound,
    #[error("session store unavailable")]
    Unavailable,
}

/// One live session of a user, addressed by the sha256 of its id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    pub hash: SessionHash,
    pub provider_id: Option<IdentityProviderId>,
    pub created_at: Timestamp,
    pub last_seen_at: Timestamp,
    pub absolute_expires_at: Timestamp,
    pub client_ip: IpAddr,
}

/// What happens to a user whose session ended by logout: the authorization server revokes the
/// grants of that user (design §8.10.12). A failure is logged by the hook; logout is not undone.
pub trait LogoutHook: Send + Sync {
    fn logged_out(&self, user: UserId) -> futures_util::future::BoxFuture<'_, ()>;
}

pub struct Sessions<L, S, C, I> {
    repo: Arc<L>,
    store: S,
    directory: IdentityDirectory<I>,
    clock: C,
    on_logout: Option<Arc<dyn LogoutHook>>,
    audit: Option<Arc<dyn AuditSink>>,
}

pub(crate) fn random_token() -> SecretValue {
    let mut bytes = [0_u8; TOKEN_BYTES];
    OsSecretRng.fill(&mut bytes);
    let token = URL_SAFE_NO_PAD.encode(bytes);
    bytes.zeroize();
    SecretValue::new(token)
}

pub(crate) fn token_hash(token: &SecretValue) -> KeyHash {
    hash_token(token.expose())
}

pub(crate) fn well_formed(token: &SecretValue) -> bool {
    let text = token.expose();
    text.len() == TOKEN_CHARS
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn store_failed(error: SessionStoreError) -> SessionStoreError {
    tracing::error!(%error, "session store call failed");
    error
}

fn until(deadline: Timestamp, now: Timestamp) -> Duration {
    deadline
        .duration_since(now)
        .try_into()
        .unwrap_or(Duration::ZERO)
}

fn csrf_matches(
    rec: &SessionRecord,
    header: Option<&SecretValue>,
    cookie: Option<&SecretValue>,
) -> bool {
    let (Some(header), Some(cookie)) = (header, cookie) else {
        return false;
    };
    let same_as_cookie = header == cookie;
    let same_as_session = hash_matches(&KeyHash(rec.csrf_sha256), &token_hash(header));
    same_as_cookie & same_as_session
}

fn permit(actor: &Actor, action: Action, user: UserId) -> Result<(), SessionError> {
    let target = Target {
        owner_user: Some(user),
        ..Target::default()
    };
    match authorize(&actor.subject, &action, &target) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(SessionError::Forbidden),
    }
}

/// The organizations `actor` holds an organization-admin role in.
fn administered_orgs(actor: &Actor) -> Vec<OrgId> {
    let mut orgs: Vec<OrgId> = actor
        .subject
        .grants
        .iter()
        .filter(|grant| grant.role == Role::OrgAdmin)
        .filter_map(|grant| match grant.scope {
            RoleScope::Org(org) => Some(org),
            RoleScope::Platform | RoleScope::Team(_) | RoleScope::Project(_) => None,
        })
        .collect();
    orgs.sort();
    orgs.dedup();
    orgs
}

impl<L, S, C, I> Sessions<L, S, C, I>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
{
    pub fn new(
        repo: Arc<L>,
        store: S,
        directory: IdentityDirectory<I>,
        clock: C,
    ) -> Sessions<L, S, C, I> {
        Sessions {
            repo,
            store,
            directory,
            clock,
            on_logout: None,
            audit: None,
        }
    }

    /// Runs `hook` for the user of every session that ends by logout.
    pub fn with_logout_hook(mut self, hook: Arc<dyn LogoutHook>) -> Sessions<L, S, C, I> {
        self.on_logout = Some(hook);
        self
    }

    /// Records every administrator revocation of a session in `audit_log` through `sink`.
    pub fn with_audit(mut self, sink: Arc<dyn AuditSink>) -> Sessions<L, S, C, I> {
        self.audit = Some(sink);
        self
    }

    pub(crate) fn repo(&self) -> &L {
        &self.repo
    }

    pub(crate) fn directory(&self) -> &IdentityDirectory<I> {
        &self.directory
    }

    pub(crate) fn now(&self) -> jiff::Timestamp {
        self.clock.now()
    }

    /// Creates a session for `user`, who must still be active, bound to the user's current
    /// `session_epoch`.
    pub async fn issue(
        &self,
        user: UserId,
        provider: Option<IdentityProviderId>,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, LoginError> {
        self.issue_asserting(user, provider, None, ctx).await
    }

    /// [`Sessions::issue`] for a single sign-on login: `sso_verified_email` is the address the
    /// provider asserted as verified, kept on the session record.
    pub async fn issue_asserting(
        &self,
        user: UserId,
        provider: Option<IdentityProviderId>,
        sso_verified_email: Option<String>,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, LoginError> {
        let subject = self
            .repo
            .session_subject(user)
            .await
            .map_err(|error| {
                tracing::error!(%error, "session subject read failed");
                LoginError::Unavailable
            })?
            .ok_or(LoginError::InvalidCredentials)?;
        if subject.status != UserStatus::Active {
            return Err(LoginError::Disabled);
        }
        let now = self.clock.now();
        let policy = self.directory.auth_settings().session;
        let absolute_expires_at = now
            .checked_add(SignedDuration::from_secs(i64::from(policy.absolute_s)))
            .map_err(|_| LoginError::Unavailable)?;
        let session_id = random_token();
        let csrf = random_token();
        let record = SessionRecord {
            user_id: user,
            provider_id: provider,
            session_epoch: subject.session_epoch,
            created_at: now,
            last_seen_at: now,
            absolute_expires_at,
            csrf_sha256: token_hash(&csrf).0,
            client_ip: ctx.client_ip,
            sso_verified_email,
        };
        let hash = SessionHash(token_hash(&session_id).0);
        self.store
            .create(&hash, &record, ttl_for(now, now, now, &policy))
            .await
            .map_err(|error| {
                store_failed(error);
                LoginError::Unavailable
            })?;
        tracing::info!(event = "session_issued", user = %user, provider = ?provider);
        Ok(IssuedSession {
            session_id,
            csrf,
            absolute_expires_at,
        })
    }

    /// The address the live session `session_id` was asserted verified for by its single sign-on
    /// provider; `None` for a password session, an unknown, expired or malformed session.
    pub async fn verified_email(&self, session_id: &SecretValue) -> Option<String> {
        if !well_formed(session_id) {
            return None;
        }
        let hash = SessionHash(token_hash(session_id).0);
        let rec = self.store.get(&hash).await.map_err(store_failed).ok()??;
        let now = self.clock.now();
        let policy = self.directory.auth_settings().session;
        if now >= rec.absolute_expires_at
            || !session_alive(rec.created_at, rec.last_seen_at, now, &policy)
        {
            return None;
        }
        rec.sso_verified_email
    }

    /// The actor behind a session cookie. `Unauthenticated` for an unknown, expired or stale
    /// session (its epoch no longer equals the user's, or the user is not active); `CsrfFailed`
    /// for an unsafe method whose CSRF header and cookie are not both present, equal and the
    /// token the session was issued with; `Unavailable` when a store cannot answer.
    pub async fn authenticate(
        &self,
        session_id: &SecretValue,
        csrf_header: Option<&SecretValue>,
        csrf_cookie: Option<&SecretValue>,
        unsafe_method: bool,
        ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        if !well_formed(session_id) {
            return Err(AuthError::Unauthenticated);
        }
        let hash = SessionHash(token_hash(session_id).0);
        let rec = self
            .store
            .get(&hash)
            .await
            .map_err(|error| {
                store_failed(error);
                AuthError::Unavailable
            })?
            .ok_or(AuthError::Unauthenticated)?;
        let now = self.clock.now();
        let policy = self.directory.auth_settings().session;
        if now >= rec.absolute_expires_at
            || !session_alive(rec.created_at, rec.last_seen_at, now, &policy)
        {
            return Err(AuthError::Unauthenticated);
        }
        let subject = self
            .repo
            .session_subject(rec.user_id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "session subject read failed");
                AuthError::Unavailable
            })?
            .ok_or(AuthError::Unauthenticated)?;
        if subject.status != UserStatus::Active || subject.session_epoch != rec.session_epoch {
            return Err(AuthError::Unauthenticated);
        }
        if unsafe_method && !csrf_matches(&rec, csrf_header, csrf_cookie) {
            tracing::warn!(event = "csrf_failed", user = %rec.user_id, route = %ctx.route, ip = %ctx.client_ip);
            return Err(AuthError::CsrfFailed);
        }
        self.renew(&hash, &rec, now).await?;
        Ok(Actor {
            subject: Subject {
                caller: Caller::Session { user: rec.user_id },
                grants: subject.grants,
            },
            audit_id: rec.user_id.to_string(),
        })
    }

    async fn renew(
        &self,
        hash: &SessionHash,
        rec: &SessionRecord,
        now: Timestamp,
    ) -> Result<(), AuthError> {
        if now.duration_since(rec.last_seen_at) < TOUCH_EVERY {
            return Ok(());
        }
        let policy = self.directory.auth_settings().session;
        let ttl =
            ttl_for(rec.created_at, now, now, &policy).min(until(rec.absolute_expires_at, now));
        match self.store.touch(hash, now, ttl).await {
            Ok(true) => Ok(()),
            Ok(false) => Err(AuthError::Unauthenticated),
            Err(error) => {
                tracing::warn!(%error, "session renewal failed; the session keeps its earlier deadline");
                Ok(())
            }
        }
    }

    /// Deletes the session and returns where to send the browser next: the OIDC provider's
    /// `end_session_endpoint` when the session was created by a provider that has one.
    pub async fn logout(&self, session_id: &SecretValue) -> Result<Option<Url>, SessionError> {
        if !well_formed(session_id) {
            return Ok(None);
        }
        let hash = SessionHash(token_hash(session_id).0);
        let rec = self.store.get(&hash).await.map_err(|error| {
            store_failed(error);
            SessionError::Unavailable
        })?;
        self.store.delete(&hash).await.map_err(|error| {
            store_failed(error);
            SessionError::Unavailable
        })?;
        if let (Some(hook), Some(rec)) = (&self.on_logout, &rec) {
            hook.logged_out(rec.user_id).await;
        }
        let Some(provider) = rec.and_then(|r| r.provider_id) else {
            return Ok(None);
        };
        Ok(self
            .directory
            .provider(provider)
            .and_then(|p| match &p.config {
                ProviderConfig::Oidc(oidc) => oidc.end_session_endpoint.clone(),
                _ => None,
            }))
    }

    /// The live sessions of `user`; a user sees their own, a platform admin everyone's, an
    /// organization admin those of users whose roles lie in their organization (design §8.21.12).
    pub async fn list(
        &self,
        actor: &Actor,
        user: UserId,
    ) -> Result<Vec<SessionInfo>, SessionError> {
        self.permit_user(actor, Action::Read(AdminResource::Sessions), user)
            .await?;
        let live = self.store.list_for_user(user).await.map_err(|error| {
            store_failed(error);
            SessionError::Unavailable
        })?;
        Ok(live
            .into_iter()
            .map(|(hash, rec)| SessionInfo {
                hash,
                provider_id: rec.provider_id,
                created_at: rec.created_at,
                last_seen_at: rec.last_seen_at,
                absolute_expires_at: rec.absolute_expires_at,
                client_ip: rec.client_ip,
            })
            .collect())
    }

    /// Whether `actor` may do `action` to the sessions of `user`: the user themselves and a
    /// platform admin are decided from the actor alone. Otherwise each organization the actor
    /// administers is tried with the roles `user` holds now, read from the database, so the
    /// domain rule (`owner_reach`) decides whether `user` lies inside it. An unknown or deleted
    /// user is refused the same way, so nothing says which users exist.
    async fn permit_user(
        &self,
        actor: &Actor,
        action: Action,
        user: UserId,
    ) -> Result<(), SessionError> {
        if permit(actor, action, user).is_ok() {
            return Ok(());
        }
        let orgs = administered_orgs(actor);
        if orgs.is_empty() {
            return Err(SessionError::Forbidden);
        }
        let held = self
            .repo
            .held_roles(user)
            .await
            .map_err(|error| {
                tracing::error!(%error, "session owner roles read failed");
                SessionError::Unavailable
            })?
            .ok_or(SessionError::Forbidden)?;
        let allowed = orgs.into_iter().any(|org| {
            let target = Target {
                org: Some(org),
                owner_user: Some(user),
                owner_reach: Some(owner_reach(&held, org)),
                ..Target::default()
            };
            matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
        });
        if allowed {
            Ok(())
        } else {
            Err(SessionError::Forbidden)
        }
    }

    /// Ends one session of a user the actor may administer.
    pub async fn revoke(&self, actor: &Actor, session: &SessionHash) -> Result<(), SessionError> {
        let rec = self
            .store
            .get(session)
            .await
            .map_err(|error| {
                store_failed(error);
                SessionError::Unavailable
            })?
            .ok_or(SessionError::NotFound)?;
        self.permit_user(actor, Action::Write(AdminResource::Sessions), rec.user_id)
            .await?;
        self.store.delete(session).await.map_err(|error| {
            store_failed(error);
            SessionError::Unavailable
        })?;
        self.record_revocation(actor, session, rec.user_id).await;
        Ok(())
    }

    /// The `audit_log` row of an administrator ending a session. A failed write is logged: the
    /// session is already gone.
    async fn record_revocation(&self, actor: &Actor, session: &SessionHash, user: UserId) {
        let Some(sink) = &self.audit else {
            return;
        };
        let base = audit_entry(actor, EventId::new(ulid::Ulid::new()));
        let hash: String = session.0.iter().map(|byte| format!("{byte:02x}")).collect();
        let entry = AuditEntry {
            id: base.id,
            actor_kind: base.actor_kind,
            actor_id: base.actor_id,
            action: "session.revoke",
            target_kind: "session",
            target_id: hash,
            org: None,
            details: serde_json::json!({"user": user.to_string()}),
        };
        if sink.record(entry).await.is_err() {
            tracing::error!(event = "session_revoke_audit_failed", user = %user);
        }
    }
}

/// What the HTTP layer needs from the session store.
pub trait SessionFlows: Send + Sync + 'static {
    fn authenticate(
        &self,
        session_id: &SecretValue,
        csrf_header: Option<&SecretValue>,
        csrf_cookie: Option<&SecretValue>,
        unsafe_method: bool,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Actor, AuthError>> + Send;

    fn logout(
        &self,
        session_id: &SecretValue,
    ) -> impl Future<Output = Result<Option<Url>, SessionError>> + Send;
}

impl<L, S, C, I> SessionFlows for Sessions<L, S, C, I>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    Sessions<L, S, C, I>: Send + Sync + 'static,
{
    fn authenticate(
        &self,
        session_id: &SecretValue,
        csrf_header: Option<&SecretValue>,
        csrf_cookie: Option<&SecretValue>,
        unsafe_method: bool,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<Actor, AuthError>> + Send {
        Sessions::authenticate(
            self,
            session_id,
            csrf_header,
            csrf_cookie,
            unsafe_method,
            ctx,
        )
    }

    fn logout(
        &self,
        session_id: &SecretValue,
    ) -> impl Future<Output = Result<Option<Url>, SessionError>> + Send {
        Sessions::logout(self, session_id)
    }
}

impl SessionInfo {
    /// The id the administration API addresses the session by: the lowercase hex of the sha256
    /// of the session token.
    pub fn id(&self) -> String {
        self.hash
            .0
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

fn parse_session_id(id: &str) -> Option<SessionHash> {
    if id.len() != 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    let mut bytes = [0_u8; 32];
    hex::decode_to_slice(id, &mut bytes).ok()?;
    Some(SessionHash(bytes))
}

/// What the HTTP layer needs from session administration.
pub trait SessionAdminFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        user: UserId,
    ) -> impl Future<Output = Result<Vec<SessionInfo>, SessionError>> + Send;

    /// Ends the session addressed by `id` (see [`SessionInfo::id`]); an id that is not one is
    /// `NotFound`.
    fn revoke(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<(), SessionError>> + Send;
}

impl<L, S, C, I> SessionAdminFlows for Sessions<L, S, C, I>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    Sessions<L, S, C, I>: Send + Sync + 'static,
{
    fn list(
        &self,
        actor: &Actor,
        user: UserId,
    ) -> impl Future<Output = Result<Vec<SessionInfo>, SessionError>> + Send {
        Sessions::list(self, actor, user)
    }

    async fn revoke(&self, actor: &Actor, id: &str) -> Result<(), SessionError> {
        let hash = parse_session_id(id).ok_or(SessionError::NotFound)?;
        Sessions::revoke(self, actor, &hash).await
    }
}
