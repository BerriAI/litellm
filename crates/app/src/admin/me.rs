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

use super::keys::{CliLoginKey, Keys, PlaygroundKey};

/// What the HTTP layer needs from playground key issuing.
pub trait PlaygroundFlows: Send + Sync + 'static {
    /// Mints the actor's playground key for `team`, revoking their previous one for it.
    fn issue_playground_key(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> impl Future<Output = Result<PlaygroundKey, KeyError>> + Send;

    /// Mints the actor's CLI login key for `team` under `name`, revoking their earlier key of
    /// that name.
    fn issue_cli_login_key(
        &self,
        actor: &Actor,
        team: TeamId,
        name: &str,
        admin_read: bool,
    ) -> impl Future<Output = Result<CliLoginKey, KeyError>> + Send;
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

    async fn issue_cli_login_key(
        &self,
        actor: &Actor,
        team: TeamId,
        name: &str,
        admin_read: bool,
    ) -> Result<CliLoginKey, KeyError> {
        self.issue_cli_login(actor, team, name, admin_read).await
    }
}

/// What `GET /admin/v1/me` reports besides the caller and its grants (design §8.25.1; plan P10
/// Task 14): the permission names the console may show, the licensed features and where the
/// caller holds roles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeProfile {
    pub permissions: std::collections::BTreeSet<&'static str>,
    pub features: std::collections::BTreeMap<&'static str, bool>,
    pub orgs: Vec<litellm_domain::ids::OrgId>,
    pub teams: Vec<TeamId>,
    pub roles: Vec<litellm_domain::authz::RoleGrant>,
}

/// What the HTTP layer needs to describe the caller to itself.
pub trait MeFlows: Send + Sync + 'static {
    fn profile(&self, actor: &Actor) -> impl Future<Output = MeProfile> + Send;
}

/// The profile of a caller built from its grants and the rows they point at.
pub struct MeService<T, L> {
    tenancy: T,
    license: std::sync::Arc<L>,
}

impl<T, L> MeService<T, L> {
    pub fn new(tenancy: T, license: std::sync::Arc<L>) -> MeService<T, L> {
        MeService { tenancy, license }
    }
}

impl<T, L> MeService<T, L>
where
    T: TenancyRepo,
    L: crate::license::LicenseAdminFlows,
{
    /// The target each grant reaches, read from the database: a grant whose target cannot be
    /// loaded (deleted, or the read failed) contributes nothing, so a failure never widens what
    /// the console shows. `owner_user` is the caller, so a member's own-object permissions show.
    async fn grant_targets(
        &self,
        actor: &Actor,
        me: Option<litellm_domain::ids::UserId>,
    ) -> Vec<litellm_domain::authz::Target> {
        use litellm_domain::authz::{RoleScope, Target};
        use litellm_ports::tenancy::LimitTarget;
        let mut targets = vec![Target {
            owner_user: me,
            ..Target::default()
        }];
        for grant in &actor.subject.grants {
            let loaded = match grant.scope {
                RoleScope::Platform => continue,
                RoleScope::Org(org) => self.tenancy.load_target(LimitTarget::Org(org)).await,
                RoleScope::Team(team) => self.tenancy.load_target(LimitTarget::Team(team)).await,
                RoleScope::Project(project) => {
                    self.tenancy
                        .load_target(LimitTarget::Project(project))
                        .await
                }
            };
            match loaded {
                Ok(target) => targets.push(Target {
                    owner_user: me,
                    ..target
                }),
                Err(error) => {
                    tracing::warn!(%error, role = grant.role.name(), "a grant's target could not be loaded; it adds no permission");
                }
            }
        }
        targets
    }
}

impl<T, L> MeFlows for MeService<T, L>
where
    T: TenancyRepo + 'static,
    L: crate::license::LicenseAdminFlows,
{
    async fn profile(&self, actor: &Actor) -> MeProfile {
        use litellm_domain::authz::{Caller, RoleScope};
        let me = match &actor.subject.caller {
            Caller::Session { user } => Some(*user),
            Caller::Key { owner_user, .. } => *owner_user,
            Caller::External { user, .. } => *user,
            Caller::MasterKey => None,
        };
        let targets = self.grant_targets(actor, me).await;
        let mut permissions = std::collections::BTreeSet::new();
        let mut orgs = Vec::new();
        let mut teams = Vec::new();
        for target in &targets {
            permissions.extend(litellm_domain::permissions::permissions_of(
                &actor.subject,
                target,
            ));
            if let Some(org) = target.org.filter(|org| !orgs.contains(org)) {
                orgs.push(org);
            }
            if let Some(team) = target.team.filter(|team| !teams.contains(team)) {
                teams.push(team);
            }
        }
        for grant in &actor.subject.grants {
            match grant.scope {
                RoleScope::Org(org) if !orgs.contains(&org) => orgs.push(org),
                RoleScope::Team(team) if !teams.contains(&team) => teams.push(team),
                _ => {}
            }
        }
        let features = self.license.entitlements(actor).unwrap_or_else(|error| {
            tracing::warn!(%error, "the entitlements could not be read; no feature is reported");
            std::collections::BTreeMap::new()
        });
        MeProfile {
            permissions,
            features,
            orgs,
            teams,
            roles: actor.subject.grants.clone(),
        }
    }
}
