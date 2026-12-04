//! SSO login after the protocol check (design §8.21.4 post-callback steps, §8.21.5, §8.21.6,
//! §8.17.9; plan Task 19, D38).
//!
//! `complete` reads the facts about an assertion, lets `decide_login` choose between the linked
//! user, an invited user and just-in-time creation, optionally asks the `custom_sso_webhook` for
//! more groups, turns the groups into grants with `effective_grants` and `sync_diff`, writes the
//! outcome in one repository transaction and issues the session. A user is never matched by
//! e-mail: only an existing link or a valid invitation names one. Messages and logs carry enum
//! names and ids, never assertion content.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use litellm_domain::identity::login::{
    IdentityChannel, JIT_PLACEHOLDER_DOMAIN, LoginDenied, LoginFacts, LoginMethod, LoginPlan,
    OrgAuthPolicy, VerifiedAssertion, decide_login, email_trusted, normalize_login_name,
    sanitize_display_name,
};
use litellm_domain::identity::mapping::{MappingMatch, effective_grants, sync_diff};
use litellm_domain::identity::provider::{
    EmailTrust, ProviderConfig, ProviderScope, SsoWebhookConfig,
};
use litellm_domain::identity::webhook::SsoWebhookResponse;
use litellm_domain::ids::{EventId, MembershipId, OrgId, UserId, UserIdentityId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_domain::license::limits::LimitPoint;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::identity::{
    AppliedPlan, IdentityRepo, IdpError, LoginIds, LoginLookup, LoginRepo, LoginRepoError,
    ProviderRow, SsoWebhookClient,
};
use litellm_ports::license::LimitContext;
use litellm_ports::sessions::SessionStore;
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;

use super::directory::LoadedProvider;
use super::local::LoginError;
use super::sessions::{IssuedSession, Sessions};
use crate::auth::RequestContext;
use crate::license::LicenseHandle;

/// A decided login is re-decided once when a concurrent login moved the facts under it.
const ATTEMPTS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LoginFailure {
    #[error("login denied: {0}")]
    Denied(LoginDenied),
    /// The e-mail belongs to another user and is never linked automatically (D38).
    #[error("e-mail already in use")]
    EmailInUse,
    #[error("license limit reached")]
    LicenseLimit,
    /// The role sync would have removed the last platform_admin that can still sign in locally.
    #[error("the last platform admin cannot be removed by a role sync")]
    LastPlatformAdmin,
    #[error("sso webhook failed")]
    WebhookFailed,
    #[error("login is unavailable")]
    Unavailable,
}

/// The `custom_sso_webhook` client while no implementation is registered: every call fails, so a
/// deployment that configures the webhook refuses logins instead of skipping it.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoSsoWebhook;

impl SsoWebhookClient for NoSsoWebhook {
    async fn hmac_key(&self, _p: &ProviderRow) -> Result<SecretValue, IdpError> {
        Err(IdpError::Unavailable)
    }

    async fn enrich(
        &self,
        _p: &ProviderRow,
        _cfg: &SsoWebhookConfig,
        _hmac: &SecretValue,
        _assertion: &VerifiedAssertion,
    ) -> Result<SsoWebhookResponse, IdpError> {
        Err(IdpError::Unavailable)
    }
}

enum Step {
    Retry,
    Fail(LoginFailure),
}

impl From<LoginFailure> for Step {
    fn from(f: LoginFailure) -> Step {
        Step::Fail(f)
    }
}

/// What a login provider's config says about trusting and admitting the assertion.
struct SsoSettings<'a> {
    jit: bool,
    trust: EmailTrust,
    pinned_tenant: Option<&'a str>,
    allowed_email_domains: &'a [String],
    required_groups: &'a [String],
    channel: IdentityChannel,
}

fn sso_settings(p: &LoadedProvider) -> Option<SsoSettings<'_>> {
    match &p.config {
        ProviderConfig::Oidc(c) => Some(SsoSettings {
            jit: p.row.jit_enabled,
            trust: c.email_trust,
            pinned_tenant: c.pinned_tenant(),
            allowed_email_domains: &c.allowed_email_domains,
            required_groups: &c.required_groups,
            channel: match p.row.scope() {
                ProviderScope::Platform => IdentityChannel::PlatformOidc,
                ProviderScope::Org(_) => IdentityChannel::OrgIdp,
            },
        }),
        ProviderConfig::Saml(c) => Some(SsoSettings {
            jit: p.row.jit_enabled,
            trust: EmailTrust::VerifiedClaim,
            pinned_tenant: None,
            allowed_email_domains: &c.allowed_email_domains,
            required_groups: &c.required_groups,
            channel: IdentityChannel::Saml,
        }),
        ProviderConfig::Jwt(c) => Some(SsoSettings {
            jit: c.user_id_upsert,
            trust: EmailTrust::VerifiedClaim,
            pinned_tenant: None,
            allowed_email_domains: &[],
            required_groups: &[],
            channel: IdentityChannel::Jwt,
        }),
        ProviderConfig::Scim(_)
        | ProviderConfig::Introspection(_)
        | ProviderConfig::Oauth2Proxy(_)
        | ProviderConfig::AuthWebhook(_)
        | ProviderConfig::SsoWebhook(_) => None,
    }
}

/// The e-mail a login stores. An untrusted e-mail never reaches `users.email`, which is unique and
/// keys invitations: a just-in-time user then gets a placeholder nobody can be invited under.
fn stored_email(
    creates: bool,
    trusted: bool,
    assertion: &VerifiedAssertion,
    new_user: UserId,
) -> Option<String> {
    let asserted = assertion
        .email
        .clone()
        .filter(|e| trusted && usable_email(e));
    match (creates, asserted) {
        (true, None) => Some(format!(
            "{}@{JIT_PLACEHOLDER_DOMAIN}",
            new_user.ulid().to_string().to_lowercase()
        )),
        (_, asserted) => asserted,
    }
}

fn usable_email(email: &str) -> bool {
    email
        .rsplit_once('@')
        .is_some_and(|(local, domain)| !local.is_empty() && !domain.is_empty())
}

fn normalized(a: VerifiedAssertion) -> VerifiedAssertion {
    let email = a
        .email
        .as_deref()
        .map(normalize_login_name)
        .filter(|e| !e.is_empty());
    VerifiedAssertion { email, ..a }
}

fn limit_point(plan: &LoginPlan, channel: IdentityChannel) -> Option<LimitPoint> {
    match (plan, channel.controlled()) {
        (LoginPlan::Existing(_), _) => None,
        _ if channel == IdentityChannel::Jwt => Some(LimitPoint::JwtUpsert),
        (LoginPlan::InvitedJit { .. }, false) => Some(LimitPoint::InviteUser),
        (LoginPlan::InvitedJit { .. } | LoginPlan::JitPlatform | LoginPlan::JitOrg(_), true) => {
            Some(LimitPoint::ControlledJit)
        }
        (LoginPlan::JitPlatform | LoginPlan::JitOrg(_), false) => Some(LimitPoint::PlatformOidcJit),
    }
}

fn repo_failure(error: LoginRepoError) -> Step {
    match error {
        LoginRepoError::Raced => Step::Retry,
        LoginRepoError::EmailInUse => LoginFailure::EmailInUse.into(),
        LoginRepoError::LicenseLimit(rejected) => {
            tracing::warn!(counter = %rejected.counter, "login refused by a license limit");
            LoginFailure::LicenseLimit.into()
        }
        LoginRepoError::LastPlatformAdmin => {
            tracing::error!(
                event = "last_platform_admin_protected",
                "a role sync would remove the last platform admin; the login was refused"
            );
            LoginFailure::LastPlatformAdmin.into()
        }
        LoginRepoError::Persistence(error) => {
            tracing::error!(%error, "login write failed");
            LoginFailure::Unavailable.into()
        }
    }
}

pub struct LoginOrchestrator<L, S, C, I, G, W> {
    sessions: Arc<Sessions<L, S, C, I>>,
    license: LicenseHandle,
    ids: G,
    webhook: W,
}

impl<L, S, C, I, G, W> LoginOrchestrator<L, S, C, I, G, W>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    W: SsoWebhookClient,
{
    pub fn new(
        sessions: Arc<Sessions<L, S, C, I>>,
        license: LicenseHandle,
        ids: G,
        webhook: W,
    ) -> Self {
        Self {
            sessions,
            license,
            ids,
            webhook,
        }
    }

    /// Completes a login the protocol layer verified: the session of the user the assertion
    /// belongs to, created or linked as the provider and its organization allow.
    pub async fn complete(
        &self,
        assertion: VerifiedAssertion,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, LoginFailure> {
        self.complete_with_user(assertion, ctx)
            .await
            .map(|(_, session)| session)
    }

    /// `complete`, also naming the user the session belongs to.
    pub async fn complete_with_user(
        &self,
        assertion: VerifiedAssertion,
        ctx: &RequestContext,
    ) -> Result<(UserId, IssuedSession), LoginFailure> {
        let verified_email = self.asserted_verified_email(&assertion);
        let (user, provider) = self.resolve(assertion).await?;
        let session = self.issue(user, &provider, verified_email, ctx).await?;
        Ok((user, session))
    }

    /// The normalized address of `assertion` when its provider is trusted for it and the
    /// assertion says `email_verified = true`; the session keeps it as proof of the address.
    fn asserted_verified_email(&self, assertion: &VerifiedAssertion) -> Option<String> {
        let provider = self
            .sessions
            .directory()
            .active_provider(assertion.provider)?;
        let settings = sso_settings(&provider)?;
        (assertion.email_verified == Some(true)
            && email_trusted(settings.trust, assertion, settings.pinned_tenant))
        .then(|| {
            assertion
                .email
                .as_deref()
                .map(normalize_login_name)
                .filter(|email| !email.is_empty())
        })
        .flatten()
    }

    /// The user the assertion belongs to, created or linked as `complete` would, without a
    /// session.
    async fn resolve(
        &self,
        assertion: VerifiedAssertion,
    ) -> Result<(UserId, Arc<LoadedProvider>), LoginFailure> {
        let provider = self
            .sessions
            .directory()
            .active_provider(assertion.provider)
            .ok_or(LoginFailure::Denied(LoginDenied::NotProvisioned))?;
        let ascii_email = assertion.email.as_deref().is_some_and(str::is_ascii);
        let assertion = normalized(assertion);
        for _ in 0..ATTEMPTS {
            match self.attempt(&provider, &assertion, ascii_email).await {
                Ok(user) => return Ok((user, provider)),
                Err(Step::Fail(failure)) => return Err(failure),
                Err(Step::Retry) => {}
            }
        }
        tracing::warn!(provider = %provider.row.id, "login facts kept changing; the login was refused");
        Err(LoginFailure::Unavailable)
    }

    async fn issue(
        &self,
        user: UserId,
        provider: &LoadedProvider,
        verified_email: Option<String>,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, LoginFailure> {
        self.sessions
            .issue_asserting(user, Some(provider.row.id), verified_email, ctx)
            .await
            .map_err(|error| match error {
                LoginError::Disabled => LoginFailure::Denied(LoginDenied::Disabled),
                _ => LoginFailure::Unavailable,
            })
    }

    async fn attempt(
        &self,
        p: &LoadedProvider,
        assertion: &VerifiedAssertion,
        ascii_email: bool,
    ) -> Result<UserId, Step> {
        let settings = sso_settings(p).ok_or(LoginFailure::Denied(LoginDenied::NotProvisioned))?;
        let lookup = self
            .sessions
            .repo()
            .login_facts(p.row.id, &assertion.subject, assertion.email.as_deref())
            .await
            .map_err(|error| {
                tracing::error!(%error, "login facts read failed");
                LoginFailure::Unavailable
            })?;
        let org_policies = self.org_policies(p, &lookup);
        let scope = p.row.scope();
        let trusted = email_trusted(settings.trust, assertion, settings.pinned_tenant);
        let facts = LoginFacts {
            method: LoginMethod::Sso {
                provider: p.row.id,
                scope,
            },
            linked_user: lookup.linked,
            jit_enabled: settings.jit,
            email: assertion.email.as_deref(),
            email_trusted: trusted,
            verified_domain_org: lookup.verified_domain_org,
            invitations: &lookup.invitations,
            invitable_email: ascii_email
                && assertion.email_verified == Some(true)
                && settings.channel != IdentityChannel::Jwt,
            allowed_email_domains: settings.allowed_email_domains,
            required_groups: settings.required_groups,
            groups: &assertion.groups,
            org_policies: &org_policies,
            user_is_platform_admin: lookup.user_is_platform_admin,
        };
        let plan = decide_login(&facts).map_err(|denied| {
            tracing::info!(provider = %p.row.id, reason = ?denied, "login denied");
            LoginFailure::Denied(denied)
        })?;
        let creates = !matches!(plan, LoginPlan::Existing(_));
        let enriched = match settings.channel {
            IdentityChannel::Jwt => assertion.clone(),
            _ => self.enrich(p, assertion).await?,
        };
        let desired = effective_grants(&p.mappings, &enriched, scope, p.row.max_role);
        for (mapping, reason) in &desired.dropped {
            tracing::warn!(provider = %p.row.id, mapping = %mapping, %reason, "a role mapping no longer fits its provider and was ignored");
        }
        let first_login = !matches!(plan, LoginPlan::Existing(_));
        let diff = sync_diff(
            &lookup.current_provider_grants,
            &desired.grants,
            p.row.role_sync,
            first_login,
        );
        if settings.channel == IdentityChannel::Jwt
            && let LoginPlan::Existing(user) = plan
            && diff.add.is_empty()
            && diff.remove.is_empty()
        {
            return Ok(user);
        }
        let ids = self.login_ids(diff.add.len());
        let stored_email = stored_email(creates, trusted, assertion, ids.user);
        let applied = AppliedPlan {
            limit: limit_point(&plan, settings.channel).map(|point| self.limit_context(point)),
            ids,
            plan,
            provider: p.row.id,
            subject: assertion.subject.clone(),
            channel: settings.channel,
            email: stored_email,
            display_name: enriched
                .display_name
                .as_deref()
                .and_then(sanitize_display_name),
            diff,
        };
        let audit = AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::User,
            actor_id: match plan {
                LoginPlan::Existing(u) => u.to_string(),
                LoginPlan::InvitedJit { .. } | LoginPlan::JitPlatform | LoginPlan::JitOrg(_) => {
                    applied.ids.user.to_string()
                }
            },
        };
        let done = self
            .sessions
            .repo()
            .apply_login(&audit, &applied)
            .await
            .map_err(repo_failure)?;
        tracing::info!(event = "sso_login", provider = %p.row.id, user = %done.user, created = done.created);
        Ok(done.user)
    }

    /// The policies `decide_login` may need: the linked user's home organization, the
    /// provider's organization and the organizations of the pending invitations.
    fn org_policies(
        &self,
        p: &LoadedProvider,
        lookup: &LoginLookup,
    ) -> BTreeMap<OrgId, OrgAuthPolicy> {
        let provider_org = match p.row.scope() {
            ProviderScope::Platform => None,
            ProviderScope::Org(org) => Some(org),
        };
        lookup
            .linked
            .and_then(|u| u.home_org)
            .into_iter()
            .chain(provider_org)
            .chain(lookup.invitations.iter().map(|i| i.org))
            .collect::<BTreeSet<OrgId>>()
            .into_iter()
            .filter_map(|org| {
                self.sessions
                    .directory()
                    .org_policy(org)
                    .map(|policy| (org, policy))
            })
            .collect()
    }

    /// Step 3: takes the `display_name` and adds the groups the platform `custom_sso_webhook`
    /// returns, but only those the provider's mapping table names, so the webhook can select
    /// among configured mappings and never grant anything of its own. A configured webhook that
    /// is unlicensed, unregistered or failing refuses the login (`block_request`, §8.17.4).
    async fn enrich(
        &self,
        p: &LoadedProvider,
        assertion: &VerifiedAssertion,
    ) -> Result<VerifiedAssertion, LoginFailure> {
        let Some(hook) = self.sessions.directory().sso_webhook() else {
            return Ok(assertion.clone());
        };
        let ProviderConfig::SsoWebhook(cfg) = &hook.config else {
            return Ok(assertion.clone());
        };
        let failed = |error: IdpError| {
            tracing::error!(%error, provider = %hook.row.id, "sso webhook failed; the login was refused");
            LoginFailure::WebhookFailed
        };
        if !matches!(
            entitled(&self.license.load(), FeatureId::CustomSsoWebhook),
            Entitlement::Entitled
        ) {
            tracing::error!(provider = %hook.row.id, "sso webhook is configured but not licensed; the login was refused");
            return Err(LoginFailure::WebhookFailed);
        }
        let key = self.webhook.hmac_key(&hook.row).await.map_err(failed)?;
        let response = self
            .webhook
            .enrich(&hook.row, cfg, &key, assertion)
            .await
            .map_err(failed)?;
        let mapped: BTreeSet<&str> = p
            .mappings
            .iter()
            .filter_map(|m| match &m.match_ {
                MappingMatch::Group(g) | MappingMatch::ScimGroup(g) => Some(g.as_str()),
                MappingMatch::ClaimValue { .. } => None,
            })
            .collect();
        let extra = response
            .groups
            .into_iter()
            .filter(|g| mapped.contains(g.as_str()) && !assertion.groups.contains(g));
        Ok(VerifiedAssertion {
            groups: assertion.groups.iter().cloned().chain(extra).collect(),
            display_name: response
                .display_name
                .as_deref()
                .and_then(sanitize_display_name)
                .or_else(|| assertion.display_name.clone()),
            ..assertion.clone()
        })
    }

    fn limit_context(&self, point: LimitPoint) -> LimitContext {
        let evaluation = self.license.load();
        LimitContext {
            point,
            limits: evaluation.effective_license.map(|_| evaluation.limits),
            auto_router_entitled: false,
            audit_id: EventId::new(self.ids.ulid()),
            alert_id: EventId::new(self.ids.ulid()),
        }
    }

    /// Ids for the rows a login may write: the invitation's membership and one per added grant.
    fn login_ids(&self, grants: usize) -> LoginIds {
        LoginIds {
            user: UserId::new(self.ids.ulid()),
            identity: UserIdentityId::new(self.ids.ulid()),
            invitation_membership: MembershipId::new(self.ids.ulid()),
            memberships: (0..grants)
                .map(|_| MembershipId::new(self.ids.ulid()))
                .collect(),
            sync_audit: EventId::new(self.ids.ulid()),
            alert: EventId::new(self.ids.ulid()),
        }
    }
}

/// Resolves a verified assertion to its user without opening a session: the API JWT path, which
/// authenticates every request instead of logging in once.
pub trait UserResolver: Send + Sync {
    fn resolve_user(
        &self,
        assertion: VerifiedAssertion,
    ) -> impl Future<Output = Result<UserId, LoginFailure>> + Send;
}

impl<L, S, C, I, G, W> UserResolver for LoginOrchestrator<L, S, C, I, G, W>
where
    L: LoginRepo,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    W: SsoWebhookClient,
{
    async fn resolve_user(&self, assertion: VerifiedAssertion) -> Result<UserId, LoginFailure> {
        self.resolve(assertion).await.map(|(user, _)| user)
    }
}
