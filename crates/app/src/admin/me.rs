//! What the console asks of the current user's own resources (design §8.11.1, §8.25.1; plan Task
//! 13b): their short-lived playground key.

use std::future::Future;

use litellm_domain::ids::TeamId;
use litellm_ports::clock::{Clock, IdGen, SecretRng};
use litellm_ports::idempotency::IdempotencyRepo;
use litellm_ports::license::LicenseRepo;
use litellm_ports::tenancy::{Actor, TenancyRepo};

pub use litellm_ports::keys::KeyError;
use litellm_ports::keys::KeyRepo;

use super::keys::{Keys, PlaygroundKey};

/// What the HTTP layer needs from playground key issuing.
pub trait PlaygroundFlows: Send + Sync + 'static {
    /// Mints the actor's playground key for `team`, revoking their previous one for it.
    fn issue_playground_key(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> impl Future<Output = Result<PlaygroundKey, KeyError>> + Send;
}

impl<R, I, T, S, C, G, L> PlaygroundFlows for Keys<R, I, T, S, C, G, L>
where
    R: KeyRepo + 'static,
    I: IdempotencyRepo + 'static,
    T: TenancyRepo + 'static,
    S: SecretRng + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    async fn issue_playground_key(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> Result<PlaygroundKey, KeyError> {
        self.issue_playground(actor, team).await
    }
}
