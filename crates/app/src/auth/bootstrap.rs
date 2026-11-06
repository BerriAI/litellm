//! The management bootstrap state machine (design §8.1; plan D29, D30): `uninitialized` → (the
//! master key creates the first `platform_admin`) → `initialized`, after which the master key is
//! break-glass only ([`Authenticator::authenticate_key_admin`](super::Authenticator)).

use std::future::Future;
use std::net::IpAddr;
use std::sync::Arc;

use litellm_domain::identity::password::{PasswordPolicy, check_password};
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_ports::auth::PrincipalRepo;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::identity::PasswordHasher;
use litellm_ports::limits::{AuthFailureScope, RateLimiter};
use litellm_util::secret::SecretValue;

pub use litellm_ports::auth::BootstrapState;

use super::{AuthError, Authenticator};

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen> Authenticator<P, L, C, G> {
    /// Whether the gateway has been bootstrapped (the `bootstrap_state` row exists).
    pub async fn bootstrap_state(&self) -> Result<BootstrapState, AuthError> {
        Ok(self.repo.bootstrap_state().await?)
    }

    /// `POST /admin/v1/bootstrap`: with the configured master key, creates the first
    /// `platform_admin` (`email`, signing in with `password`), the `platform-system` organization
    /// and team, and the `bootstrap_state` row in one transaction; `Conflict` once initialized.
    /// The password must satisfy the default password policy (D40) and is stored only as an
    /// argon2id hash. No master key configured is `Forbidden`, a different one `Unauthenticated`
    /// and a counted failure of `source_ip`, whose throttle mark is checked first (D35).
    pub async fn bootstrap<H: PasswordHasher>(
        &self,
        master_key: &SecretValue,
        email: &str,
        password: &SecretValue,
        hasher: &H,
        source_ip: IpAddr,
    ) -> Result<UserId, AuthError> {
        self.check_refused(AuthFailureScope::Ip(source_ip)).await?;
        if self.master.is_none() {
            tracing::warn!(event = "bootstrap_refused", reason = "no_master_key");
            return Err(AuthError::Forbidden);
        }
        if !self.is_master(master_key) {
            self.fail(source_ip, None, "wrong_master_key").await;
            return Err(AuthError::Unauthenticated);
        }
        if !email.contains('@') {
            return Err(AuthError::Validation("email must contain `@`".to_owned()));
        }
        check_password(&PasswordPolicy::default(), password.expose())
            .map_err(|rejection| AuthError::Validation(format!("password: {rejection}")))?;
        let password_hash = hasher.hash(password).await.map_err(|error| {
            tracing::error!(%error, "bootstrap password hashing failed");
            AuthError::Unavailable
        })?;
        let user = UserId::new(self.ids.ulid());
        let org = OrgId::new(self.ids.ulid());
        let team = TeamId::new(self.ids.ulid());
        let audit = self.master_audit();
        self.repo
            .bootstrap(&audit, user, email, &password_hash, org, team)
            .await?;
        tracing::warn!(event = "platform_bootstrapped", user = %user, org = %org, audit = %audit.id);
        Ok(user)
    }
}

/// What the HTTP layer needs from the bootstrap: the master-key check, the first administrator's
/// password hash and the throttle of the caller's source address in one call.
pub trait BootstrapFlows: Send + Sync + 'static {
    fn bootstrap(
        &self,
        master_key: &SecretValue,
        email: &str,
        password: &SecretValue,
        source_ip: IpAddr,
    ) -> impl Future<Output = Result<UserId, AuthError>> + Send;
}

/// The authenticator together with the password hasher the first administrator's password goes
/// through.
pub struct Bootstrapper<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen, H> {
    auth: Arc<Authenticator<P, L, C, G>>,
    hasher: H,
}

impl<P: PrincipalRepo, L: RateLimiter, C: Clock, G: IdGen, H> Bootstrapper<P, L, C, G, H> {
    pub fn new(auth: Arc<Authenticator<P, L, C, G>>, hasher: H) -> Self {
        Self { auth, hasher }
    }
}

impl<P, L, C, G, H> BootstrapFlows for Bootstrapper<P, L, C, G, H>
where
    P: PrincipalRepo,
    L: RateLimiter,
    C: Clock,
    G: IdGen,
    H: PasswordHasher,
    Bootstrapper<P, L, C, G, H>: Send + Sync + 'static,
{
    fn bootstrap(
        &self,
        master_key: &SecretValue,
        email: &str,
        password: &SecretValue,
        source_ip: IpAddr,
    ) -> impl Future<Output = Result<UserId, AuthError>> + Send {
        self.auth
            .bootstrap(master_key, email, password, &self.hasher, source_ip)
    }
}
