//! Repositories whose calls fail on demand, in front of the real PostgreSQL ones: every other
//! call goes through unchanged, so a case can break exactly one step of a flow.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use litellm_domain::authz::RoleGrant;
use litellm_domain::identity::login::ClaimStatus;
use litellm_domain::ids::{EmailDomainClaimId, IdentityProviderId, OrgId, UserId};
use litellm_ports::identity::{
    AppliedPlan, ClaimRow, DomainError, DomainRepo, IdentityRepoError, LocalCredential,
    LoginApplied, LoginLookup, LoginRepo, LoginRepoError, NewClaim, PendingClaim, SessionSubject,
    VerifyActor,
};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::tenancy::AuditEntry;

#[derive(Default)]
pub(super) struct LoginSwitches {
    pub(super) password_hash: AtomicBool,
    pub(super) local_credentials: AtomicBool,
    pub(super) set_password: AtomicBool,
    pub(super) upgrade_password_hash: AtomicBool,
    pub(super) session_subject: AtomicBool,
    pub(super) login_facts: AtomicBool,
    pub(super) apply_login: AtomicBool,
    pub(super) apply_raced: AtomicBool,
}

impl LoginSwitches {
    fn broken(flag: &AtomicBool) -> bool {
        flag.load(Ordering::SeqCst)
    }

    pub(super) fn set(flag: &AtomicBool, down: bool) {
        flag.store(down, Ordering::SeqCst);
    }
}

fn injected() -> IdentityRepoError {
    IdentityRepoError::Persistence("injected".to_owned())
}

pub(super) struct FlakyLogin<R> {
    inner: R,
    switches: Arc<LoginSwitches>,
}

impl<R> FlakyLogin<R> {
    pub(super) fn new(inner: R, switches: Arc<LoginSwitches>) -> FlakyLogin<R> {
        FlakyLogin { inner, switches }
    }
}

impl<R: LoginRepo> LoginRepo for FlakyLogin<R> {
    async fn password_hash(&self, user: UserId) -> Result<Option<String>, IdentityRepoError> {
        if LoginSwitches::broken(&self.switches.password_hash) {
            return Err(injected());
        }
        self.inner.password_hash(user).await
    }

    async fn local_credentials(
        &self,
        login_name: &str,
    ) -> Result<Option<LocalCredential>, IdentityRepoError> {
        if LoginSwitches::broken(&self.switches.local_credentials) {
            return Err(injected());
        }
        self.inner.local_credentials(login_name).await
    }

    async fn set_password(
        &self,
        audit: &AuditEntry,
        user: UserId,
        phc: &str,
    ) -> Result<(), IdentityRepoError> {
        if LoginSwitches::broken(&self.switches.set_password) {
            return Err(injected());
        }
        self.inner.set_password(audit, user, phc).await
    }

    async fn upgrade_password_hash(
        &self,
        user: UserId,
        current_phc: &str,
        new_phc: &str,
    ) -> Result<bool, IdentityRepoError> {
        if LoginSwitches::broken(&self.switches.upgrade_password_hash) {
            return Err(injected());
        }
        self.inner
            .upgrade_password_hash(user, current_phc, new_phc)
            .await
    }

    async fn session_subject(
        &self,
        user: UserId,
    ) -> Result<Option<SessionSubject>, IdentityRepoError> {
        if LoginSwitches::broken(&self.switches.session_subject) {
            return Err(injected());
        }
        self.inner.session_subject(user).await
    }

    async fn held_roles(
        &self,
        user: UserId,
    ) -> Result<Option<Vec<(RoleGrant, Option<OrgId>)>>, IdentityRepoError> {
        self.inner.held_roles(user).await
    }

    async fn login_facts(
        &self,
        provider: IdentityProviderId,
        subject: &str,
        email: Option<&str>,
    ) -> Result<LoginLookup, IdentityRepoError> {
        if LoginSwitches::broken(&self.switches.login_facts) {
            return Err(injected());
        }
        self.inner.login_facts(provider, subject, email).await
    }

    async fn apply_login(
        &self,
        audit: &AuditEntry,
        plan: &AppliedPlan,
    ) -> Result<LoginApplied, LoginRepoError> {
        if LoginSwitches::broken(&self.switches.apply_raced) {
            return Err(LoginRepoError::Raced);
        }
        if LoginSwitches::broken(&self.switches.apply_login) {
            return Err(LoginRepoError::Persistence("injected".to_owned()));
        }
        self.inner.apply_login(audit, plan).await
    }
}

#[derive(Default)]
pub(super) struct DomainSwitches {
    pub(super) claim_invalid: AtomicBool,
    pub(super) pending: AtomicBool,
    pub(super) mark_verified: AtomicBool,
    pub(super) mark_verified_vanished: AtomicBool,
    pub(super) mark_checked: AtomicBool,
    pub(super) expire_pending: AtomicBool,
    pub(super) reserve_check: AtomicBool,
    pub(super) get: AtomicBool,
    /// The claim is verified between the authorization read and the revoke.
    pub(super) verify_before_revoke: AtomicBool,
}

fn domain_injected() -> DomainError {
    DomainError::Persistence("injected".to_owned())
}

pub(super) struct FlakyDomain<R> {
    inner: R,
    switches: Arc<DomainSwitches>,
}

impl<R> FlakyDomain<R> {
    pub(super) fn new(inner: R, switches: Arc<DomainSwitches>) -> FlakyDomain<R> {
        FlakyDomain { inner, switches }
    }
}

impl<R: DomainRepo> DomainRepo for FlakyDomain<R> {
    async fn claim(
        &self,
        audit: &AuditEntry,
        claim: &NewClaim,
    ) -> Result<EmailDomainClaimId, DomainError> {
        if self.switches.claim_invalid.load(Ordering::SeqCst) {
            return Err(DomainError::Invalid);
        }
        self.inner.claim(audit, claim).await
    }

    async fn get(&self, id: EmailDomainClaimId) -> Result<ClaimRow, DomainError> {
        if self.switches.get.load(Ordering::SeqCst) {
            return Err(domain_injected());
        }
        self.inner.get(id).await
    }

    async fn list(&self, org: Option<OrgId>) -> Result<Vec<ClaimRow>, DomainError> {
        self.inner.list(org).await
    }

    async fn pending(&self, limit: u32) -> Result<Vec<PendingClaim>, DomainError> {
        if self.switches.pending.load(Ordering::SeqCst) {
            return Err(domain_injected());
        }
        self.inner.pending(limit).await
    }

    async fn mark_verified(
        &self,
        actor: VerifyActor<'_>,
        id: EmailDomainClaimId,
    ) -> Result<(), DomainError> {
        if self.switches.mark_verified.load(Ordering::SeqCst) {
            return Err(domain_injected());
        }
        if self.switches.mark_verified_vanished.load(Ordering::SeqCst) {
            return Err(DomainError::NotFound);
        }
        self.inner.mark_verified(actor, id).await
    }

    async fn mark_checked(
        &self,
        lease: &LeaderLease,
        id: EmailDomainClaimId,
    ) -> Result<(), DomainError> {
        if self.switches.mark_checked.load(Ordering::SeqCst) {
            return Err(domain_injected());
        }
        self.inner.mark_checked(lease, id).await
    }

    async fn expire_pending(&self, lease: &LeaderLease) -> Result<u64, DomainError> {
        if self.switches.expire_pending.load(Ordering::SeqCst) {
            return Err(domain_injected());
        }
        self.inner.expire_pending(lease).await
    }

    async fn reserve_check(&self, id: EmailDomainClaimId) -> Result<bool, DomainError> {
        if self.switches.reserve_check.load(Ordering::SeqCst) {
            return Err(domain_injected());
        }
        self.inner.reserve_check(id).await
    }

    async fn revoke(
        &self,
        audit: &AuditEntry,
        id: EmailDomainClaimId,
        judged: ClaimStatus,
    ) -> Result<(), DomainError> {
        if self.switches.verify_before_revoke.load(Ordering::SeqCst) {
            self.inner
                .mark_verified(VerifyActor::Manual(audit), id)
                .await?;
        }
        self.inner.revoke(audit, id, judged).await
    }
}
