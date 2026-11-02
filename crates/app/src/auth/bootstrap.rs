//! The management bootstrap state machine (design §8.1; plan D29, D30): `uninitialized` → (the
//! master key creates the first `platform_admin`) → `initialized`, after which the master key is
//! break-glass only ([`Authenticator::authenticate_key_admin`](super::Authenticator)).

use std::net::IpAddr;

use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_ports::auth::PrincipalRepo;
use litellm_ports::clock::{Clock, IdGen};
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
    /// `platform_admin` (`email`), the `platform-system` organization and team, and the
    /// `bootstrap_state` row in one transaction; `Conflict` once initialized. No master key
    /// configured is `Forbidden`, a different one `Unauthenticated` and a counted failure of
    /// `source_ip`, whose throttle mark is checked first (D35).
    pub async fn bootstrap(
        &self,
        master_key: &SecretValue,
        email: &str,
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
        let user = UserId::new(self.ids.ulid());
        let org = OrgId::new(self.ids.ulid());
        let team = TeamId::new(self.ids.ulid());
        let audit = self.master_audit();
        self.repo.bootstrap(&audit, user, email, org, team).await?;
        tracing::warn!(event = "platform_bootstrapped", user = %user, org = %org, audit = %audit.id);
        Ok(user)
    }
}
