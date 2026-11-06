//! Local-account login, one-time login codes and password change (design §8.1, §8.21.10; plan
//! D11, D14, D30, E-T17-1).
//!
//! A login attempt runs: client-IP allowlist, throttle check (a banned source is refused before
//! any credential work), credential read, one argon2id verification whether or not the account
//! exists (an unknown or password-less account is verified against [`DUMMY_PHC`]), and only after
//! a match the account and organization-policy gates. Every failed password answers
//! `InvalidCredentials` after the delay the throttle asks for. The throttle and the session store
//! live in Redis; when either cannot answer the attempt is refused with `Unavailable` before any
//! password is checked, so an outage never opens the login and never tells a right password from
//! a wrong one.

use std::collections::BTreeMap;
use std::future::Future;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::authz::Caller;
use litellm_domain::identity::login::{
    LinkedUser, LoginDenied, LoginFacts, LoginMethod, decide_login, normalize_login_name,
};
use litellm_domain::identity::password::{
    DUMMY_PHC, MAX_PASSWORD_CHARS, PasswordRejection, check_password,
};
use litellm_domain::identity::throttle::{ThrottleParams, ThrottleSource};
use litellm_domain::ids::{EventId, UserId};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::identity::{
    BreachedPasswords, IdentityRepo, IdentityRepoError, LocalCredential, LoginRepo, PasswordCheck,
    PasswordHasher,
};
use litellm_ports::sessions::{
    FailureOutcome, FlowKind, FlowStore, LoginThrottle, SessionStore, ThrottleState,
};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;

use super::directory::IdentityDirectory;
use super::sessions::{IssuedSession, Sessions, random_token, token_hash, well_formed};
use crate::auth::RequestContext;

/// How long a login code (D30) can be exchanged.
const CODE_TTL: Duration = Duration::from_secs(60);
/// Longest UTF-8 form of a password the policy allows: 128 characters of up to 4 bytes.
const MAX_PASSWORD_BYTES: usize = MAX_PASSWORD_CHARS * 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoginResult {
    Session(IssuedSession),
    /// A one-time code to be exchanged for a session (D30).
    Code(SecretValue),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LoginError {
    /// Unknown account and wrong password are not told apart.
    #[error("invalid credentials")]
    InvalidCredentials,
    #[error("too many failed logins; retry in {retry_after:?}")]
    Throttled { retry_after: Duration },
    #[error("account is disabled")]
    Disabled,
    #[error("the organization requires single sign-on")]
    PolicyRequiresSso,
    #[error(transparent)]
    PasswordRejected(#[from] PasswordRejection),
    #[error("password appears in a known breach")]
    Breached,
    #[error("login is not allowed from this address")]
    IpNotAllowed,
    #[error("login is unavailable")]
    Unavailable,
}

fn unavailable(error: impl std::fmt::Display) -> LoginError {
    tracing::error!(%error, "login dependency failed");
    LoginError::Unavailable
}

fn denied(reason: LoginDenied) -> LoginError {
    match reason {
        LoginDenied::Disabled => LoginError::Disabled,
        LoginDenied::LocalLoginDisabledByPolicy => LoginError::PolicyRequiresSso,
        LoginDenied::PolicyUnavailable => LoginError::Unavailable,
        LoginDenied::NotProvisioned
        | LoginDenied::EmailUntrusted
        | LoginDenied::DomainNotAllowed
        | LoginDenied::MissingRequiredGroup
        | LoginDenied::PolicyRequiresOtherProvider => LoginError::InvalidCredentials,
    }
}

fn code_id(code: &SecretValue) -> String {
    hex::encode(token_hash(code).0)
}

pub struct LocalLogin<L, H, B, T, F, S, C, I, G> {
    hasher: H,
    breached: B,
    throttle: T,
    flows: F,
    sessions: Arc<Sessions<L, S, C, I>>,
    ids: G,
}

impl<L, H, B, T, F, S, C, I, G> LocalLogin<L, H, B, T, F, S, C, I, G>
where
    L: LoginRepo,
    H: PasswordHasher,
    B: BreachedPasswords,
    T: LoginThrottle,
    F: FlowStore,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
{
    pub fn new(
        hasher: H,
        breached: B,
        throttle: T,
        flows: F,
        sessions: Arc<Sessions<L, S, C, I>>,
        ids: G,
    ) -> Self {
        Self {
            hasher,
            breached,
            throttle,
            flows,
            sessions,
            ids,
        }
    }

    /// Signs `email` in with `pw`. With `want_code` the result is a one-time code instead of a
    /// session (D30).
    pub async fn login(
        &self,
        email: &str,
        pw: SecretValue,
        ctx: &RequestContext,
        want_code: bool,
    ) -> Result<LoginResult, LoginError> {
        let settings = self.sessions.directory().auth_settings();
        let src = ThrottleSource::of(ctx.client_ip);
        if !settings.login_permitted(ctx.client_ip) {
            return Err(self
                .refuse_address(&src, &settings.login_throttle, ctx)
                .await);
        }
        let name = normalize_login_name(email);
        self.refuse_if_banned(&src, &name).await?;
        let credential = self
            .sessions
            .repo()
            .local_credentials(&name)
            .await
            .map_err(unavailable)?;
        let stored = credential.as_ref().and_then(|c| c.phc.as_deref());
        let matched = self.matches(&pw, stored).await?;
        let (Some(credential), Some(needs_rehash)) = (credential, matched) else {
            return Err(self
                .reject(&src, &name, &settings.login_throttle, ctx)
                .await);
        };
        self.admit(&credential)?;
        if needs_rehash {
            self.upgrade_hash(&credential, &pw).await;
        }
        if let Err(error) = self.throttle.record_success(&src, &name).await {
            tracing::warn!(%error, "clearing the login failure counters failed");
        }
        if want_code {
            return self.park_code(credential.user).await.map(LoginResult::Code);
        }
        self.sessions
            .issue(credential.user, None, ctx)
            .await
            .map(LoginResult::Session)
    }

    /// Trades a one-time login code for a session. A code works once, whoever races for it.
    pub async fn exchange(
        &self,
        code: SecretValue,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, LoginError> {
        if !well_formed(&code) {
            return Err(LoginError::InvalidCredentials);
        }
        let parked = self
            .flows
            .take(FlowKind::LoginCode, &code_id(&code))
            .await
            .map_err(unavailable)?
            .ok_or(LoginError::InvalidCredentials)?;
        let user = std::str::from_utf8(&parked)
            .ok()
            .and_then(|text| UserId::from_str(text).ok())
            .ok_or_else(|| unavailable("a parked login code does not decode"))?;
        self.sessions.issue(user, None, ctx).await
    }

    /// Changes the password of the session's user: `current` must match, `new` must satisfy the
    /// password policy (and, when enabled, not be breached). Every existing session of the user
    /// stops being valid and the caller gets a new one. A caller that is not a session has no
    /// password to change and is answered `InvalidCredentials`.
    pub async fn change_password(
        &self,
        actor: &Actor,
        current: SecretValue,
        new: SecretValue,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, LoginError> {
        let Caller::Session { user } = actor.subject.caller else {
            return Err(LoginError::InvalidCredentials);
        };
        let settings = self.sessions.directory().auth_settings();
        check_password(&settings.password_policy, new.expose())?;
        let src = ThrottleSource::of(ctx.client_ip);
        let name = format!("password-change:{user}");
        self.refuse_if_banned(&src, &name).await?;
        let stored = self
            .sessions
            .repo()
            .password_hash(user)
            .await
            .map_err(unavailable)?;
        if self.matches(&current, stored.as_deref()).await?.is_none() {
            return Err(self
                .reject(&src, &name, &settings.login_throttle, ctx)
                .await);
        }
        if settings.password_policy.hibp {
            self.reject_breached(&new).await?;
        }
        let phc = self.hasher.hash(&new).await.map_err(unavailable)?;
        let audit = AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::User,
            actor_id: actor.audit_id.clone(),
        };
        self.sessions
            .repo()
            .set_password(&audit, user, &phc)
            .await
            .map_err(|error| match error {
                IdentityRepoError::NotFound => LoginError::InvalidCredentials,
                other => unavailable(other),
            })?;
        if let Err(error) = self.throttle.record_success(&src, &name).await {
            tracing::warn!(%error, "clearing the password-change failure counters failed");
        }
        tracing::info!(event = "password_changed", user = %user);
        self.sessions.issue(user, None, ctx).await
    }

    /// A login from outside `login_ip_allowlist` counts as a failure of its source (§8.21.9), under
    /// a name of its own so it never adds to a username's cross-source slow-down; a source that
    /// reaches the limit is banned like any other.
    async fn refuse_address(
        &self,
        src: &ThrottleSource,
        params: &ThrottleParams,
        ctx: &RequestContext,
    ) -> LoginError {
        tracing::warn!(event = "login_refused", reason = "ip_not_allowed", ip = %ctx.client_ip);
        let name = format!("ip-not-allowed:{}", src.as_str());
        match self.throttle.record_failure(src, &name, params).await {
            Ok(FailureOutcome {
                state: ThrottleState::Banned { retry_after },
                ..
            }) => LoginError::Throttled { retry_after },
            Ok(_) => LoginError::IpNotAllowed,
            Err(error) => {
                tracing::error!(%error, "counting a refused login address failed");
                LoginError::IpNotAllowed
            }
        }
    }

    async fn refuse_if_banned(&self, src: &ThrottleSource, name: &str) -> Result<(), LoginError> {
        match self.throttle.check(src, name).await.map_err(unavailable)? {
            ThrottleState::Allowed { .. } => Ok(()),
            ThrottleState::Banned { retry_after } => {
                tracing::warn!(
                    event = "login_refused",
                    reason = "banned",
                    source = src.as_str()
                );
                Err(LoginError::Throttled { retry_after })
            }
        }
    }

    /// One argon2id verification, against `DUMMY_PHC` when there is no stored hash. `Some` carries
    /// `needs_rehash` of a real match; a password longer than the policy allows cannot match and
    /// is not hashed.
    async fn matches(
        &self,
        pw: &SecretValue,
        stored: Option<&str>,
    ) -> Result<Option<bool>, LoginError> {
        if pw.expose().len() > MAX_PASSWORD_BYTES {
            return Ok(None);
        }
        let check = self
            .hasher
            .verify(pw, stored.unwrap_or(DUMMY_PHC))
            .await
            .map_err(unavailable)?;
        Ok(match (stored, check) {
            (Some(_), PasswordCheck::Match { needs_rehash }) => Some(needs_rehash),
            (_, PasswordCheck::Match { .. } | PasswordCheck::Mismatch) => None,
        })
    }

    /// Counts a failed attempt and answers it: banned once the limit is reached, else
    /// `InvalidCredentials` after the slow-down the throttle asks for.
    async fn reject(
        &self,
        src: &ThrottleSource,
        name: &str,
        params: &ThrottleParams,
        ctx: &RequestContext,
    ) -> LoginError {
        let outcome = match self.throttle.record_failure(src, name, params).await {
            Ok(outcome) => outcome,
            Err(error) => return unavailable(error),
        };
        tracing::info!(event = "login_failed", ip = %ctx.client_ip);
        if outcome.slow_alert {
            tracing::warn!(event = "login_slow_alert", source = src.as_str());
        }
        match outcome.state {
            ThrottleState::Banned { retry_after } => LoginError::Throttled { retry_after },
            ThrottleState::Allowed { delay } => {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                LoginError::InvalidCredentials
            }
        }
    }

    /// The account and organization-policy gates; run only after the password matched.
    fn admit(&self, credential: &LocalCredential) -> Result<(), LoginError> {
        let directory = self.sessions.directory();
        let policies: BTreeMap<_, _> = credential
            .home_org
            .and_then(|org| directory.org_policy(org).map(|policy| (org, policy)))
            .into_iter()
            .collect();
        let facts = LoginFacts {
            method: LoginMethod::LocalPassword,
            linked_user: Some(LinkedUser {
                id: credential.user,
                status: credential.status,
                home_org: credential.home_org,
            }),
            jit_enabled: false,
            email: None,
            email_trusted: false,
            verified_domain_org: None,
            invitations: &[],
            invitable_email: false,
            allowed_email_domains: &[],
            required_groups: &[],
            groups: &[],
            org_policies: &policies,
            user_is_platform_admin: credential.is_platform_admin,
        };
        decide_login(&facts).map(drop).map_err(denied)
    }

    async fn upgrade_hash(&self, credential: &LocalCredential, pw: &SecretValue) {
        let Some(current) = credential.phc.as_deref() else {
            return;
        };
        let upgraded = match self.hasher.hash(pw).await {
            Ok(phc) => self
                .sessions
                .repo()
                .upgrade_password_hash(credential.user, current, &phc)
                .await
                .map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        };
        if let Err(error) = upgraded {
            tracing::warn!(user = %credential.user, %error, "upgrading the password hash failed");
        }
    }

    async fn park_code(&self, user: UserId) -> Result<SecretValue, LoginError> {
        let code = random_token();
        self.flows
            .put(
                FlowKind::LoginCode,
                &code_id(&code),
                user.to_string().as_bytes(),
                CODE_TTL,
            )
            .await
            .map_err(unavailable)?;
        Ok(code)
    }

    /// The HIBP check is an extra, not part of authentication (D14): a lookup that fails counts
    /// as "not breached" and is logged.
    async fn reject_breached(&self, pw: &SecretValue) -> Result<(), LoginError> {
        match self.breached.is_breached(pw).await {
            Ok(true) => Err(LoginError::Breached),
            Ok(false) => Ok(()),
            Err(error) => {
                tracing::warn!(%error, "breached-password lookup failed; the password is accepted");
                Ok(())
            }
        }
    }
}

/// What the HTTP layer needs from the local-account login.
pub trait LocalFlows: Send + Sync + 'static {
    fn login(
        &self,
        email: &str,
        password: SecretValue,
        ctx: &RequestContext,
        want_code: bool,
    ) -> impl Future<Output = Result<LoginResult, LoginError>> + Send;

    fn exchange(
        &self,
        code: SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<IssuedSession, LoginError>> + Send;

    fn change_password(
        &self,
        actor: &Actor,
        current: SecretValue,
        new: SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<IssuedSession, LoginError>> + Send;
}

impl<L, H, B, T, F, S, C, I, G> LocalFlows for LocalLogin<L, H, B, T, F, S, C, I, G>
where
    L: LoginRepo,
    H: PasswordHasher,
    B: BreachedPasswords,
    T: LoginThrottle,
    F: FlowStore,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    LocalLogin<L, H, B, T, F, S, C, I, G>: Send + Sync + 'static,
{
    fn login(
        &self,
        email: &str,
        password: SecretValue,
        ctx: &RequestContext,
        want_code: bool,
    ) -> impl Future<Output = Result<LoginResult, LoginError>> + Send {
        LocalLogin::login(self, email, password, ctx, want_code)
    }

    fn exchange(
        &self,
        code: SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<IssuedSession, LoginError>> + Send {
        LocalLogin::exchange(self, code, ctx)
    }

    fn change_password(
        &self,
        actor: &Actor,
        current: SecretValue,
        new: SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<IssuedSession, LoginError>> + Send {
        LocalLogin::change_password(self, actor, current, new, ctx)
    }
}

/// Why a source may not present a credential now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blocked {
    Banned { retry_after: Duration },
    Unavailable,
}

/// The failure count of a source on a route that has no account to count under (SCIM tokens,
/// onboarding tokens): the same source throttle as a password login, keyed by the client address
/// and a name of the route's choosing. A store that cannot answer refuses the source (fail
/// closed); a store that cannot count is logged, since the request already failed.
pub trait FailureGate: Send + Sync + 'static {
    fn admit(
        &self,
        ctx: &RequestContext,
        name: &str,
    ) -> impl Future<Output = Result<(), Blocked>> + Send;

    fn count_failure(&self, ctx: &RequestContext, name: &str) -> impl Future<Output = ()> + Send;
}

/// The source throttle of a route without accounts, counting with the platform's configured
/// `login_throttle`, the same parameters the password login uses.
pub struct ConfiguredThrottle<T, I> {
    throttle: T,
    directory: IdentityDirectory<I>,
}

impl<T, I> ConfiguredThrottle<T, I> {
    pub fn new(throttle: T, directory: IdentityDirectory<I>) -> Self {
        Self {
            throttle,
            directory,
        }
    }
}

impl<T, I> FailureGate for ConfiguredThrottle<T, I>
where
    T: LoginThrottle + 'static,
    I: IdentityRepo + 'static,
{
    async fn admit(&self, ctx: &RequestContext, name: &str) -> Result<(), Blocked> {
        match self
            .throttle
            .check(&ThrottleSource::of(ctx.client_ip), name)
            .await
        {
            Ok(ThrottleState::Allowed { .. }) => Ok(()),
            Ok(ThrottleState::Banned { retry_after }) => Err(Blocked::Banned { retry_after }),
            Err(error) => {
                tracing::error!(%error, route = %ctx.route, "the failure throttle cannot answer");
                Err(Blocked::Unavailable)
            }
        }
    }

    async fn count_failure(&self, ctx: &RequestContext, name: &str) {
        let src = ThrottleSource::of(ctx.client_ip);
        let params = self.directory.auth_settings().login_throttle;
        match self.throttle.record_failure(&src, name, &params).await {
            Ok(outcome) if outcome.slow_alert => {
                tracing::warn!(route = %ctx.route, name, "credential failures from many sources");
            }
            Ok(_) => {}
            Err(error) => {
                tracing::error!(%error, route = %ctx.route, "counting a failed credential failed");
            }
        }
    }
}
