//! Lifecycle cascade matrix (design §6.1; plan Task 15, D26, ruling C1).
//!
//! Each use case authorizes against the target built from database rows before anything else
//! is revealed (a missing or foreign id is `Forbidden` to anyone but a platform-wide writer),
//! then runs the whole cascade as one repository transaction and lists the follow-ups that
//! later phases perform ([`DeferredEffect`]).

use std::collections::BTreeSet;

use litellm_domain::authz::{AdminResource, Target};
use litellm_domain::ids::{
    CredentialId, MembershipId, ModelGroupId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_ports::clock::IdGen;
use litellm_ports::tenancy::{
    Actor, CascadeEffects, CascadeMode, DeferredEffect, LimitTarget, TenancyError, TenancyRepo,
};

use super::tenancy::{Tenancy, hide_missing, permit};

/// Follow-ups of deleting a team (and of an organization, whose system team goes with it).
const TEAM_DELETION_DEFERRED: [DeferredEffect; 3] = [
    DeferredEffect::ResponsesInaccessible,
    DeferredEffect::L2NamespaceRetired,
    DeferredEffect::DekCryptoShred,
];

impl<R: TenancyRepo, G: IdGen> Tenancy<R, G> {
    /// Deletes a team (`teams:write` at it): `Reject` refuses while it has live keys,
    /// `Revoke` revokes them and its ServiceAccounts in the same transaction.
    pub async fn delete_team(
        &self,
        actor: &Actor,
        team: TeamId,
        mode: CascadeMode,
    ) -> Result<CascadeEffects, TenancyError> {
        self.authorized_target(actor, AdminResource::Teams, LimitTarget::Team(team))
            .await?;
        let effects = self
            .repo
            .delete_team(&self.audit(actor), team, mode, self.limits().as_ref())
            .await?;
        Ok(with_deferred(effects, &TEAM_DELETION_DEFERRED))
    }

    /// Deletes a project (`projects:write` at it) with the same reach as creating a team: the
    /// platform and the organization's administrators, so a caller that cannot write teams at the
    /// project's team is refused even when it may edit projects. Live keys refuse the delete
    /// (`ActiveKeys`); the project's grants and memberships go with it.
    pub async fn delete_project(
        &self,
        actor: &Actor,
        project: ProjectId,
    ) -> Result<CascadeEffects, TenancyError> {
        let at = self
            .authorized_target(
                actor,
                AdminResource::Projects,
                LimitTarget::Project(project),
            )
            .await?;
        permit(actor, AdminResource::Teams, &at)?;
        self.repo.delete_project(&self.audit(actor), project).await
    }

    /// Deletes an organization; platform only, like its creation.
    pub async fn delete_org(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> Result<CascadeEffects, TenancyError> {
        permit(actor, AdminResource::Organizations, &Target::default())?;
        let effects = self
            .repo
            .delete_org(&self.audit(actor), org, self.limits().as_ref())
            .await?;
        Ok(with_deferred(effects, &TEAM_DELETION_DEFERRED))
    }

    /// Removes a membership (`memberships:write` at it, and the actor must outrank every role
    /// the member holds there) and revokes the member's keys in its scope that no other of
    /// their memberships still covers (ruling S1).
    pub async fn remove_member(
        &self,
        actor: &Actor,
        membership: MembershipId,
    ) -> Result<CascadeEffects, TenancyError> {
        let resource = AdminResource::Memberships;
        let at = self
            .authorized_target(actor, resource, LimitTarget::Membership(membership))
            .await?;
        let user = self.repo.membership_user(membership).await?;
        self.check_member(actor, resource, user, &at).await?;
        self.repo
            .remove_member(&self.audit(actor), membership)
            .await
    }

    /// Disables a user (ruling C1): a platform-wide `users:write` actor, or one with
    /// `users:write` in every organization of the user that outranks the user's roles in each.
    /// A user in no organization is the platform's alone. The repository re-checks the
    /// organization set under the user's row lock; disabling a disabled user changes nothing
    /// and returns empty effects.
    pub async fn disable_user(
        &self,
        actor: &Actor,
        user: UserId,
    ) -> Result<CascadeEffects, TenancyError> {
        let authorized = self.authorize_user_write(actor, user).await?;
        let effects = self
            .repo
            .disable_user(
                &self.audit(actor),
                user,
                authorized.as_ref(),
                self.limits().as_ref(),
            )
            .await?;
        Ok(effects.map_or_else(CascadeEffects::default, |e| {
            with_deferred(e, &[DeferredEffect::OauthGrantsRevoked])
        }))
    }

    /// The organizations a write to `user` was authorized against: `None` for a platform-wide
    /// `users:write` actor, else every organization of the user, each with `users:write` and an
    /// actor that outranks the user's roles there (ruling C1). A user in no organization is the
    /// platform's alone.
    pub(super) async fn authorize_user_write(
        &self,
        actor: &Actor,
        user: UserId,
    ) -> Result<Option<BTreeSet<OrgId>>, TenancyError> {
        let resource = AdminResource::Users;
        if permit(actor, resource, &Target::default()).is_ok() {
            return Ok(None);
        }
        let orgs = self
            .repo
            .user_orgs(user)
            .await
            .map_err(|e| hide_missing(actor, resource, e))?;
        if orgs.is_empty() {
            return Err(TenancyError::Forbidden);
        }
        for org in &orgs {
            let at = Target {
                org: Some(*org),
                ..Target::default()
            };
            permit(actor, resource, &at)?;
            self.check_member(actor, resource, user, &at).await?;
        }
        Ok(Some(orgs))
    }

    /// Deletes a model group: a global one is the platform's, a private one its organization's
    /// (`model_groups:write`).
    pub async fn delete_model_group(
        &self,
        actor: &Actor,
        id: ModelGroupId,
    ) -> Result<CascadeEffects, TenancyError> {
        let resource = AdminResource::ModelGroups;
        let owner = self
            .repo
            .model_group_owner(id)
            .await
            .map_err(|e| hide_missing(actor, resource, e))?;
        permit(actor, resource, &owner_target(owner))?;
        self.repo.delete_model_group(&self.audit(actor), id).await
    }

    /// Deletes a credential: a global one is the platform's, a private one its organization's
    /// (`credentials:write`).
    pub async fn delete_credential(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> Result<CascadeEffects, TenancyError> {
        let resource = AdminResource::Credentials;
        let owner = self
            .repo
            .credential_owner(id)
            .await
            .map_err(|e| hide_missing(actor, resource, e))?;
        permit(actor, resource, &owner_target(owner))?;
        self.repo.delete_credential(&self.audit(actor), id).await
    }
}

/// The authorization target of an organization-owned resource (`None` = global).
fn owner_target(owner: Option<OrgId>) -> Target {
    Target {
        org: owner,
        ..Target::default()
    }
}

fn with_deferred(effects: CascadeEffects, deferred: &[DeferredEffect]) -> CascadeEffects {
    CascadeEffects {
        deferred: deferred.to_vec(),
        ..effects
    }
}
