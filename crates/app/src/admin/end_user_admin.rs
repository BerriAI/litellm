//! End users for the management API (design §6.1, §8.11.2; plan P10 Task 9, P2 E-T20-5): list,
//! create, change the policy, block, unblock and delete. A delete gives the place back to the
//! organization's end-user quota in the same transaction; a block or unblock that changes nothing
//! writes nothing.

use litellm_domain::admin::visible_scope;
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EndUserId, EndUserRef, OrgId};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::clock::IdGen;
use litellm_ports::end_users::{EndUserError, EndUserRepo};
use litellm_ports::tenancy::{
    Actor, EndUserAdminRepo, EndUserAdminRow, LimitTarget, TenancyError, TenancyRepo,
};

use super::tenancy::{Tenancy, hide_missing, permit};

/// The longest external id the `end_users` table takes.
const EXTERNAL_ID_MAX: usize = 512;

pub struct EndUserAdmin<R: TenancyRepo, A, B, G: IdGen> {
    tenancy: Tenancy<R, G>,
    admin: A,
    block: B,
}

impl<R, A, B, G> EndUserAdmin<R, A, B, G>
where
    R: TenancyRepo,
    A: EndUserAdminRepo,
    B: EndUserRepo,
    G: IdGen,
{
    pub fn new(tenancy: Tenancy<R, G>, admin: A, block: B) -> Self {
        EndUserAdmin {
            tenancy,
            admin,
            block,
        }
    }

    pub async fn get_end_user(
        &self,
        actor: &Actor,
        id: EndUserId,
    ) -> Result<EndUserAdminRow, TenancyError> {
        let row = self.admin.get_end_user(id).await?;
        let target = Target {
            org: Some(row.org),
            ..Target::default()
        };
        match authorize(
            &actor.subject,
            &Action::Read(AdminResource::EndUsers),
            &target,
        ) {
            Decision::Allow => Ok(row),
            Decision::Deny(_) => Err(TenancyError::NotFound),
        }
    }

    pub async fn list_end_users(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        after: Option<EndUserId>,
        limit: u32,
    ) -> Result<Vec<EndUserAdminRow>, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::EndUsers);
        self.admin.list_end_users(&scope, org, after, limit).await
    }

    pub async fn create_end_user(
        &self,
        actor: &Actor,
        org: OrgId,
        external_id: String,
    ) -> Result<EndUserId, TenancyError> {
        if external_id.is_empty() || external_id.len() > EXTERNAL_ID_MAX {
            return Err(TenancyError::Validation(format!(
                "external_id is 1 to {EXTERNAL_ID_MAX} bytes"
            )));
        }
        self.tenancy
            .authorized_target(actor, AdminResource::EndUsers, LimitTarget::Org(org))
            .await?;
        let id = EndUserId::new(self.tenancy.next_ulid());
        self.admin
            .create_end_user(&self.tenancy.audit(actor), id, org, &external_id)
            .await?;
        Ok(id)
    }

    /// The row of an end user the actor may write (`end_users:write` in its organization).
    async fn row_for_write(
        &self,
        actor: &Actor,
        id: EndUserId,
    ) -> Result<EndUserAdminRow, TenancyError> {
        let row = self
            .admin
            .get_end_user(id)
            .await
            .map_err(|e| hide_missing(actor, AdminResource::EndUsers, e))?;
        let target = Target {
            org: Some(row.org),
            ..Target::default()
        };
        permit(actor, AdminResource::EndUsers, &target)?;
        Ok(row)
    }

    /// Replaces the end user's own policy (`None` returns it to the organization default).
    pub async fn update_policy(
        &self,
        actor: &Actor,
        id: EndUserId,
        expected_version: u64,
        policy: Option<LimitPolicy>,
    ) -> Result<u64, TenancyError> {
        self.tenancy
            .set_limit_policy(actor, LimitTarget::EndUser(id), policy, expected_version)
            .await
    }

    /// Blocks or unblocks; setting the value it already has changes, audits and notifies nothing.
    pub async fn set_blocked(
        &self,
        actor: &Actor,
        id: EndUserId,
        blocked: bool,
    ) -> Result<(), TenancyError> {
        let row = self.row_for_write(actor, id).await?;
        let external = EndUserRef::new(row.external_id)
            .map_err(|e| TenancyError::Persistence(e.to_string()))?;
        self.block
            .block(&self.tenancy.audit(actor), row.org, &external, blocked)
            .await
            .map_err(|error| match error {
                EndUserError::NotFound => TenancyError::NotFound,
                other => TenancyError::Persistence(other.to_string()),
            })
    }

    pub async fn delete_end_user(&self, actor: &Actor, id: EndUserId) -> Result<(), TenancyError> {
        self.row_for_write(actor, id).await?;
        self.admin
            .delete_end_user(&self.tenancy.audit(actor), id)
            .await
    }
}

flows! {
    /// What the HTTP layer needs from end users.
    EndUserFlows for EndUserAdmin<R, A, B, G>,
    impl [R: TenancyRepo + 'static, A: EndUserAdminRepo + 'static, B: EndUserRepo + 'static, G: IdGen + 'static]
    where [] {
        fn get_end_user(&self, actor: &Actor, id: EndUserId) -> Result<EndUserAdminRow, TenancyError>;
        fn list_end_users(&self, actor: &Actor, org: Option<OrgId>, after: Option<EndUserId>, limit: u32) -> Result<Vec<EndUserAdminRow>, TenancyError>;
        fn create_end_user(&self, actor: &Actor, org: OrgId, external_id: String) -> Result<EndUserId, TenancyError>;
        fn update_policy(&self, actor: &Actor, id: EndUserId, expected_version: u64, policy: Option<LimitPolicy>) -> Result<u64, TenancyError>;
        fn set_blocked(&self, actor: &Actor, id: EndUserId, blocked: bool) -> Result<(), TenancyError>;
        fn delete_end_user(&self, actor: &Actor, id: EndUserId) -> Result<(), TenancyError>;
    }
}
