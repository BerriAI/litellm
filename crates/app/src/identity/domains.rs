//! Organization e-mail domain claims, their DNS verification task, and identity link
//! administration (design §8.21.5, §8.21.12, §8.21.14; plan Task 22, E-T4-1, E-T4-2).
//!
//! Every action is authorized against a [`Target`] built from database rows: the organization of
//! a claim, the provider and owner of a link, the home organization and roles of a merge party.
//! A request names only ids and the domain to claim.

use std::future::Future;
use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::authz::{
    Action, AdminResource, Decision, Target, authorize, authorize_merge, owner_reach,
};
use litellm_domain::identity::login::{
    ClaimStatus, UserStatus, domain_challenge_met, domain_challenge_name, domain_challenge_value,
    normalize_domain,
};
use litellm_domain::ids::{EmailDomainClaimId, EventId, OrgId, UserId, UserIdentityId};
use litellm_ports::clock::IdGen;
pub use litellm_ports::identity::{ClaimRow, MergeReport, UserIdentityRow};
use litellm_ports::identity::{
    DnsTxtResolver, DomainError, DomainRepo, IdentityRepoError, MergeError, MergeParty,
    MergeRequest, NewClaim, PendingClaim, UserIdentityRepo, VerifyActor, scope_of,
};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::tenancy::{Actor, AuditEntry};
use litellm_util::secret::SecretValue;

use super::providers::actor_user;
use super::sessions::random_token;
use crate::admin::tenancy::audit_entry;
use crate::jobs::{Job, RunFailure, Schedule};
use crate::license::LicenseHandle;

const VERIFY_JOB: JobName = JobName("domain_claim_verify");
const VERIFY_PERIOD: Duration = Duration::from_secs(600);
/// The longest one TXT lookup of the task may take; the resolver adapter enforces the same bound.
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(5);
const VERIFY_BATCH: u32 = 200;
const VERIFY_CONCURRENCY: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DomainsError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("domain is already claimed")]
    AlreadyClaimed,
    #[error("the organization has too many pending claims")]
    TooManyPending,
    #[error("the claim was checked a moment ago")]
    TooSoon,
    #[error("invalid domain")]
    InvalidDomain,
    #[error(transparent)]
    Merge(MergeError),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

impl From<DomainError> for DomainsError {
    fn from(e: DomainError) -> DomainsError {
        match e {
            DomainError::AlreadyClaimed => DomainsError::AlreadyClaimed,
            DomainError::Invalid => DomainsError::InvalidDomain,
            DomainError::TooManyPending => DomainsError::TooManyPending,
            DomainError::NotFound => DomainsError::NotFound,
            DomainError::StatusChanged => DomainsError::Forbidden,
            DomainError::Fenced(fenced) => DomainsError::Persistence(fenced.to_string()),
            DomainError::Persistence(reason) => DomainsError::Persistence(reason),
        }
    }
}

impl From<IdentityRepoError> for DomainsError {
    fn from(e: IdentityRepoError) -> DomainsError {
        match e {
            IdentityRepoError::NotFound => DomainsError::NotFound,
            other => DomainsError::Persistence(other.to_string()),
        }
    }
}

impl From<MergeError> for DomainsError {
    fn from(e: MergeError) -> DomainsError {
        match e {
            MergeError::NotFound => DomainsError::NotFound,
            other => DomainsError::Merge(other),
        }
    }
}

/// What the owner of a claim publishes to prove control of the domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimInfo {
    pub id: EmailDomainClaimId,
    pub txt_name: String,
    pub txt_value: SecretValue,
}

/// A claim as listed; `challenge` is present while the claim is pending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimView {
    pub claim: ClaimRow,
    pub challenge: Option<ClaimInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyOutcome {
    Verified,
    /// The TXT record is missing, differs, or could not be read.
    Unverified,
}

fn permit(actor: &Actor, action: Action, target: &Target) -> Result<(), DomainsError> {
    match authorize(&actor.subject, &action, target) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(DomainsError::Forbidden),
    }
}

fn org_target(org: OrgId) -> Target {
    Target {
        org: Some(org),
        ..Target::default()
    }
}

/// A missing row is `NotFound` only for an actor who could act on the resource anywhere; to
/// anyone else it is `Forbidden`, so lookups never reveal whether another tenant's id exists.
fn hide_missing(actor: &Actor, action: Action, e: DomainsError) -> DomainsError {
    match e {
        DomainsError::NotFound if permit(actor, action, &Target::default()).is_err() => {
            DomainsError::Forbidden
        }
        other => other,
    }
}

fn challenge_info(id: EmailDomainClaimId, domain: &str, token: &SecretValue) -> ClaimInfo {
    ClaimInfo {
        id,
        txt_name: domain_challenge_name(domain),
        txt_value: SecretValue::new(domain_challenge_value(token.expose())),
    }
}

/// Organization e-mail domain claims. A domain belongs to one organization at a time (a pending
/// or verified claim holds it), so an organization can only open JIT for domains it proved.
pub struct EmailDomains<R, D, G> {
    repo: R,
    resolver: D,
    ids: G,
}

impl<R, D, G> EmailDomains<R, D, G>
where
    R: DomainRepo,
    D: DnsTxtResolver,
    G: IdGen,
{
    pub fn new(repo: R, resolver: D, ids: G) -> Self {
        Self {
            repo,
            resolver,
            ids,
        }
    }

    /// Opens a pending claim of `domain` for `org` and returns the TXT record to publish.
    pub async fn claim(
        &self,
        actor: &Actor,
        org: OrgId,
        domain: &str,
    ) -> Result<ClaimInfo, DomainsError> {
        permit(
            actor,
            Action::Write(AdminResource::EmailDomains),
            &org_target(org),
        )?;
        let domain = normalize_domain(domain).ok_or(DomainsError::InvalidDomain)?;
        let token = random_token();
        let id = EmailDomainClaimId::new(self.ids.ulid());
        let new = NewClaim {
            id,
            org,
            domain,
            challenge_token: token,
            requested_by: actor_user(actor),
        };
        self.repo.claim(&self.audit(actor), &new).await?;
        Ok(challenge_info(id, &new.domain, &new.challenge_token))
    }

    /// Checks the DNS record of a pending claim now. An unreadable or non-matching record
    /// leaves the claim pending.
    pub async fn verify_now(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> Result<VerifyOutcome, DomainsError> {
        let write = Action::Write(AdminResource::EmailDomains);
        let row = self.row(actor, write, id).await?;
        permit(actor, write, &org_target(row.org))?;
        let token = match (row.status, &row.challenge_token) {
            (ClaimStatus::Verified, _) => return Ok(VerifyOutcome::Verified),
            (ClaimStatus::Pending, Some(token)) => token,
            (ClaimStatus::Pending | ClaimStatus::Revoked, _) => return Err(DomainsError::NotFound),
        };
        let pending = PendingClaim {
            id,
            org: row.org,
            domain: row.domain.clone(),
            challenge_token: token.clone(),
        };
        if !self.repo.reserve_check(id).await? {
            return Err(DomainsError::TooSoon);
        }
        if !challenge_met(&self.resolver, &pending).await {
            return Ok(VerifyOutcome::Unverified);
        }
        match self
            .repo
            .mark_verified(VerifyActor::Dns(&self.audit(actor)), id)
            .await
        {
            Ok(()) => Ok(VerifyOutcome::Verified),
            Err(DomainError::NotFound) => Ok(match self.repo.get(id).await?.status {
                ClaimStatus::Verified => VerifyOutcome::Verified,
                ClaimStatus::Pending | ClaimStatus::Revoked => VerifyOutcome::Unverified,
            }),
            Err(other) => Err(other.into()),
        }
    }

    /// Verifies a pending claim without DNS (offline deployments); platform administrators only.
    pub async fn approve(&self, actor: &Actor, id: EmailDomainClaimId) -> Result<(), DomainsError> {
        let row = self.row(actor, Action::ApproveEmailDomain, id).await?;
        permit(actor, Action::ApproveEmailDomain, &org_target(row.org))?;
        Ok(self
            .repo
            .mark_verified(VerifyActor::Manual(&self.audit(actor)), id)
            .await?)
    }

    /// Frees the domain. A pending claim is withdrawn by whoever may open claims for its
    /// organization (the organization's own admin, or a platform administrator); a verified claim
    /// is a proof the platform stands behind, so only platform administrators revoke it. The
    /// revoke binds the status the right was judged on, so a claim verified in between is refused.
    pub async fn revoke(&self, actor: &Actor, id: EmailDomainClaimId) -> Result<(), DomainsError> {
        let write = Action::Write(AdminResource::EmailDomains);
        let row = self.row(actor, write, id).await?;
        let action = match row.status {
            ClaimStatus::Pending => write,
            ClaimStatus::Verified | ClaimStatus::Revoked => Action::ApproveEmailDomain,
        };
        permit(actor, action, &org_target(row.org))?;
        if row.status == ClaimStatus::Revoked {
            return Err(DomainsError::NotFound);
        }
        Ok(self.repo.revoke(&self.audit(actor), id, row.status).await?)
    }

    /// The claims of `org`, or all claims for `None` (platform roles only).
    pub async fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<Vec<ClaimView>, DomainsError> {
        let target = Target {
            org,
            ..Target::default()
        };
        permit(actor, Action::Read(AdminResource::EmailDomains), &target)?;
        Ok(self
            .repo
            .list(org)
            .await?
            .into_iter()
            .map(|claim| {
                let challenge = claim
                    .challenge_token
                    .as_ref()
                    .map(|token| challenge_info(claim.id, &claim.domain, token));
                ClaimView { claim, challenge }
            })
            .collect())
    }

    async fn row(
        &self,
        actor: &Actor,
        action: Action,
        id: EmailDomainClaimId,
    ) -> Result<ClaimRow, DomainsError> {
        self.repo
            .get(id)
            .await
            .map_err(|e| hide_missing(actor, action, e.into()))
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }
}

/// Whether the TXT records of the claim's challenge name carry exactly its challenge value. A
/// lookup that fails or takes longer than [`RESOLVE_TIMEOUT`] is not a match.
async fn challenge_met<D: DnsTxtResolver>(resolver: &D, claim: &PendingClaim) -> bool {
    let name = domain_challenge_name(&claim.domain);
    match tokio::time::timeout(RESOLVE_TIMEOUT, resolver.txt(&name)).await {
        Ok(Ok(values)) => domain_challenge_met(&values, claim.challenge_token.expose()),
        Ok(Err(error)) => {
            tracing::warn!(event = "domain_claim_dns_failed", domain = %claim.domain, %error);
            false
        }
        Err(_) => {
            tracing::warn!(event = "domain_claim_dns_timeout", domain = %claim.domain);
            false
        }
    }
}

/// Every 10 minutes (leader-elected, every role) checks the DNS challenge of each pending claim:
/// a match verifies it, anything else only stamps `last_checked_at`.
pub struct DomainClaimVerify<R, D> {
    pub repo: R,
    pub resolver: D,
}

impl<R, D> Job for DomainClaimVerify<R, D>
where
    R: DomainRepo,
    D: DnsTxtResolver,
{
    fn name(&self) -> JobName {
        VERIFY_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(VERIFY_PERIOD)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let fail = |e: DomainError| match e {
            DomainError::Fenced(fenced) => fenced,
            other => RunFailure::failed(other).into_job_error("domain_claim_verify_failed"),
        };
        let expired = self.repo.expire_pending(lease).await.map_err(fail)?;
        if expired > 0 {
            tracing::info!(event = "domain_claims_expired", expired);
        }
        let pending = self.repo.pending(VERIFY_BATCH).await.map_err(fail)?;
        let verdicts: Vec<(PendingClaim, bool)> = futures_util::stream::iter(pending)
            .map(|claim| async move {
                let met = challenge_met(&self.resolver, &claim).await;
                (claim, met)
            })
            .buffer_unordered(VERIFY_CONCURRENCY)
            .collect()
            .await;
        let mut failures = 0_usize;
        for (claim, met) in verdicts {
            let written = if met {
                self.repo
                    .mark_verified(VerifyActor::Lease(lease), claim.id)
                    .await
            } else {
                self.repo.mark_checked(lease, claim.id).await
            };
            match written {
                Ok(()) | Err(DomainError::NotFound) => {}
                Err(fenced @ DomainError::Fenced(_)) => return Err(fail(fenced)),
                Err(error) => {
                    failures += 1;
                    tracing::error!(event = "domain_claim_write_failed", domain = %claim.domain, %error);
                }
            }
        }
        if failures > 0 {
            return Err(fail(DomainError::Persistence(format!(
                "{failures} claims could not be updated"
            ))));
        }
        Ok(())
    }
}

/// The Target of an identity link: the linking provider's organization, the linked user and
/// where that user holds roles, all from database rows.
fn identity_target(row: &UserIdentityRow) -> Target {
    Target {
        org: row.provider_owner_org,
        owner_user: Some(row.user),
        provider_scope: Some(scope_of(row.provider_owner_org)),
        owner_reach: row
            .provider_owner_org
            .map(|org| owner_reach(&row.owner_grants, org)),
        ..Target::default()
    }
}

/// The Target of one merge party: its home organization and where it holds roles.
fn merge_target(party: &MergeParty) -> Target {
    Target {
        org: party.home_org,
        owner_user: Some(party.id),
        owner_reach: party.home_org.map(|org| owner_reach(&party.held, org)),
        ..Target::default()
    }
}

/// Identity link listing, unlinking and account merging.
pub struct IdentityLinks<R, G> {
    repo: R,
    ids: G,
    license: LicenseHandle,
}

impl<R, G> IdentityLinks<R, G>
where
    R: UserIdentityRepo,
    G: IdGen,
{
    pub fn new(repo: R, ids: G, license: LicenseHandle) -> Self {
        Self { repo, ids, license }
    }

    /// The links of `user` and/or of the providers owned by `org`, each judged on its own
    /// Target; links the actor may not read are left out. Listing everything needs a role that
    /// reads every link.
    pub async fn list(
        &self,
        actor: &Actor,
        user: Option<UserId>,
        org: Option<OrgId>,
    ) -> Result<Vec<UserIdentityRow>, DomainsError> {
        let read = Action::Read(AdminResource::UserIdentities);
        if user.is_none() && org.is_none() {
            permit(actor, read, &Target::default())?;
        }
        let allowed = |row: &UserIdentityRow| {
            authorize(&actor.subject, &read, &identity_target(row)) == Decision::Allow
        };
        Ok(self
            .repo
            .list(user, org)
            .await?
            .into_iter()
            .filter(allowed)
            .collect())
    }

    /// Removes one link and ends the user's sessions. Removing a user's only login method leaves
    /// the account active without links; the next SSO login of that person is refused because
    /// the account still holds the e-mail (`EmailInUse`), so an administrator has to relink or
    /// disable it.
    pub async fn unlink(&self, actor: &Actor, id: UserIdentityId) -> Result<(), DomainsError> {
        let write = Action::Write(AdminResource::UserIdentities);
        let row = self
            .repo
            .get(id)
            .await
            .map_err(|e| hide_missing(actor, write, e.into()))?;
        permit(actor, write, &identity_target(&row))?;
        let evaluation = self.license.load();
        let limits = evaluation.effective_license.map(|_| evaluation.limits);
        Ok(self
            .repo
            .unlink(&self.audit(actor), id, row.user, limits.as_ref())
            .await?)
    }

    /// Moves the links, memberships and keys of `from` to `into` and deactivates `from`. Both
    /// users must be active, share a home organization and hold no platform role, and the actor
    /// must be allowed to merge exactly these two users.
    pub async fn merge(
        &self,
        actor: &Actor,
        from: UserId,
        into: UserId,
    ) -> Result<MergeReport, DomainsError> {
        if from == into {
            return Err(DomainsError::Merge(MergeError::SameUser));
        }
        let source = self.party(actor, from, into).await?;
        let target = self.party(actor, into, from).await?;
        if authorize_merge(
            &actor.subject,
            &merge_target(&source),
            &merge_target(&target),
        ) != Decision::Allow
        {
            return Err(DomainsError::Forbidden);
        }
        if source.has_platform_role || target.has_platform_role {
            return Err(DomainsError::Merge(MergeError::PlatformRole));
        }
        if source.home_org != target.home_org {
            return Err(DomainsError::Merge(MergeError::CrossOrg));
        }
        if source.status != UserStatus::Active || target.status != UserStatus::Active {
            return Err(DomainsError::Merge(MergeError::Inactive));
        }
        let foreign_links_allowed = authorize(
            &actor.subject,
            &Action::Write(AdminResource::UserIdentities),
            &Target::default(),
        ) == Decision::Allow;
        if !foreign_links_allowed {
            let own = |row: &UserIdentityRow| {
                row.provider_owner_org.is_some() && row.provider_owner_org == source.home_org
            };
            if !self.repo.list(Some(from), None).await?.iter().all(own) {
                return Err(DomainsError::Forbidden);
            }
        }
        let evaluation = self.license.load();
        let req = MergeRequest {
            from,
            into,
            org: source.home_org,
            limits: evaluation.effective_license.map(|_| evaluation.limits),
            source_audit: EventId::new(self.ids.ulid()),
            foreign_links_allowed,
        };
        Ok(self.repo.merge(&self.audit(actor), &req).await?)
    }

    /// Loads one merge party; a missing user is `Forbidden` to an actor who could not merge
    /// these two users anywhere.
    async fn party(
        &self,
        actor: &Actor,
        user: UserId,
        other: UserId,
    ) -> Result<MergeParty, DomainsError> {
        match self.repo.merge_party(user).await {
            Ok(party) => Ok(party),
            Err(MergeError::NotFound) => {
                let anywhere = |id| Target {
                    owner_user: Some(id),
                    ..Target::default()
                };
                let decision = authorize_merge(&actor.subject, &anywhere(user), &anywhere(other));
                Err(if decision == Decision::Allow {
                    DomainsError::NotFound
                } else {
                    DomainsError::Forbidden
                })
            }
            Err(e) => Err(e.into()),
        }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }
}

/// What the HTTP layer needs from organization e-mail domain claims.
pub trait EmailDomainFlows: Send + Sync + 'static {
    fn claim(
        &self,
        actor: &Actor,
        org: OrgId,
        domain: &str,
    ) -> impl Future<Output = Result<ClaimInfo, DomainsError>> + Send;

    fn verify_now(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<VerifyOutcome, DomainsError>> + Send;

    fn approve(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<(), DomainsError>> + Send;

    fn revoke(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<(), DomainsError>> + Send;

    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<ClaimView>, DomainsError>> + Send;
}

impl<R, D, G> EmailDomainFlows for EmailDomains<R, D, G>
where
    R: DomainRepo,
    D: DnsTxtResolver,
    G: IdGen,
    EmailDomains<R, D, G>: Send + Sync + 'static,
{
    fn claim(
        &self,
        actor: &Actor,
        org: OrgId,
        domain: &str,
    ) -> impl Future<Output = Result<ClaimInfo, DomainsError>> + Send {
        EmailDomains::claim(self, actor, org, domain)
    }

    fn verify_now(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<VerifyOutcome, DomainsError>> + Send {
        EmailDomains::verify_now(self, actor, id)
    }

    fn approve(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<(), DomainsError>> + Send {
        EmailDomains::approve(self, actor, id)
    }

    fn revoke(
        &self,
        actor: &Actor,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<(), DomainsError>> + Send {
        EmailDomains::revoke(self, actor, id)
    }

    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<ClaimView>, DomainsError>> + Send {
        EmailDomains::list(self, actor, org)
    }
}

/// What the HTTP layer needs from identity link administration.
pub trait IdentityLinkFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        user: Option<UserId>,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<UserIdentityRow>, DomainsError>> + Send;

    fn unlink(
        &self,
        actor: &Actor,
        id: UserIdentityId,
    ) -> impl Future<Output = Result<(), DomainsError>> + Send;

    fn merge(
        &self,
        actor: &Actor,
        from: UserId,
        into: UserId,
    ) -> impl Future<Output = Result<MergeReport, DomainsError>> + Send;
}

impl<R, G> IdentityLinkFlows for IdentityLinks<R, G>
where
    R: UserIdentityRepo,
    G: IdGen,
    IdentityLinks<R, G>: Send + Sync + 'static,
{
    fn list(
        &self,
        actor: &Actor,
        user: Option<UserId>,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<UserIdentityRow>, DomainsError>> + Send {
        IdentityLinks::list(self, actor, user, org)
    }

    fn unlink(
        &self,
        actor: &Actor,
        id: UserIdentityId,
    ) -> impl Future<Output = Result<(), DomainsError>> + Send {
        IdentityLinks::unlink(self, actor, id)
    }

    fn merge(
        &self,
        actor: &Actor,
        from: UserId,
        into: UserId,
    ) -> impl Future<Output = Result<MergeReport, DomainsError>> + Send {
        IdentityLinks::merge(self, actor, from, into)
    }
}
