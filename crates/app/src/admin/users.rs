//! Users, ServiceAccounts and tags for the management API (design §6.1, §8.11.2; plan P10 Task 9).
//!
//! Every use case authorizes against a [`Target`] read from rows before it reveals or changes
//! anything. A user is gateway-wide: its writes need `users:write` platform-wide, or in every
//! organization the user is in with an actor that outranks the user's roles there (ruling C1).
//! Disabling, deleting or demoting the only active platform administrator is refused.

use litellm_domain::admin::visible_scope;
use litellm_domain::admission::tags::validate_tag_name;
use litellm_domain::authz::{
    Action, AdminResource, Decision, Role, Target, authorize, authorize_service_account_write,
};
use litellm_domain::ids::{ServiceAccountId, TagId, UserId};
use litellm_domain::license::limits::LimitPoint;
use litellm_ports::clock::IdGen;
use litellm_ports::tenancy::{
    Actor, BulkFailure, BulkNewUser, BulkUserUpdate, CascadeEffects, NewServiceAccount, NewTag,
    NewUser, ServiceAccountPatch, ServiceAccountRow, ServiceAccountTagRepo, TagCleanup, TagRow,
    TenancyError, TenancyRepo, UserAdminRepo, UserFilter, UserPatch, UserRow,
};

use super::tenancy::{
    Tenancy, check_new_user, check_platform_role, hide_missing, permit, require_name,
};

/// The longest display name the `users` table takes.
const DISPLAY_NAME_MAX: usize = 128;

/// Users, ServiceAccounts and tags beyond creation. `bulk_max_items` is `[admin.limits]`.
pub struct UserAdmin<R: TenancyRepo, U, S, G: IdGen> {
    tenancy: Tenancy<R, G>,
    users: U,
    sa_tags: S,
    bulk_max_items: usize,
}

impl<R, U, S, G> UserAdmin<R, U, S, G>
where
    R: TenancyRepo,
    U: UserAdminRepo,
    S: ServiceAccountTagRepo,
    G: IdGen,
{
    pub fn new(tenancy: Tenancy<R, G>, users: U, sa_tags: S, bulk_max_items: usize) -> Self {
        UserAdmin {
            tenancy,
            users,
            sa_tags,
            bulk_max_items,
        }
    }

    /// One user the caller may read; one it may not is `NotFound`.
    pub async fn get_user(&self, actor: &Actor, id: UserId) -> Result<UserRow, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::Users);
        self.users.get_user(&scope, id).await
    }

    /// The users the caller may list; the visibility is part of the query.
    pub async fn list_users(
        &self,
        actor: &Actor,
        filter: UserFilter,
        after: Option<UserId>,
        limit: u32,
    ) -> Result<Vec<UserRow>, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::Users);
        self.users.list_users(&scope, &filter, after, limit).await
    }

    /// What a patch of a user needs: well-formed fields, and for the platform role a
    /// platform-wide writer within the role ceiling.
    fn check_patch(&self, actor: &Actor, patch: &UserPatch) -> Result<(), TenancyError> {
        if patch.email.as_ref().is_some_and(|e| !e.contains('@')) {
            return Err(TenancyError::Validation(
                "email must contain `@`".to_owned(),
            ));
        }
        if let Some(Some(name)) = &patch.display_name
            && !(1..=DISPLAY_NAME_MAX).contains(&name.chars().count())
        {
            return Err(TenancyError::Validation(format!(
                "display_name is 1 to {DISPLAY_NAME_MAX} characters"
            )));
        }
        if let Some(new) = patch.platform_role {
            permit(actor, AdminResource::Users, &Target::default())?;
            if let Some(role) = new {
                check_platform_role(actor, role)?;
            }
        }
        Ok(())
    }

    /// Creates a user (platform administrators only; a platform role must fit the ceiling).
    pub async fn create_user(&self, actor: &Actor, user: NewUser) -> Result<UserId, TenancyError> {
        self.tenancy.create_user(actor, user).await
    }

    /// Disables a user by the cascade matrix (its keys are blocked, its sessions end).
    pub async fn block_user(
        &self,
        actor: &Actor,
        id: UserId,
    ) -> Result<CascadeEffects, TenancyError> {
        self.tenancy.disable_user(actor, id).await
    }

    /// Creates a ServiceAccount in a team, with a role no higher than the creator's.
    pub async fn create_service_account(
        &self,
        actor: &Actor,
        account: NewServiceAccount,
    ) -> Result<ServiceAccountId, TenancyError> {
        self.tenancy.create_service_account(actor, account).await
    }

    /// Creates a tag in an organization.
    pub async fn create_tag(&self, actor: &Actor, tag: NewTag) -> Result<TagId, TenancyError> {
        self.tenancy.create_tag(actor, tag).await
    }

    /// Changes a user at `expected_version`.
    pub async fn update_user(
        &self,
        actor: &Actor,
        id: UserId,
        expected_version: u64,
        patch: UserPatch,
    ) -> Result<u64, TenancyError> {
        self.check_patch(actor, &patch)?;
        let authorized = self.tenancy.authorize_user_write(actor, id).await?;
        self.users
            .update_user(
                &self.tenancy.audit(actor),
                id,
                expected_version,
                &patch,
                authorized.as_ref(),
            )
            .await
    }

    /// Disables the user by the cascade matrix, then soft-deletes it.
    pub async fn delete_user(
        &self,
        actor: &Actor,
        id: UserId,
    ) -> Result<CascadeEffects, TenancyError> {
        let authorized = self.tenancy.authorize_user_write(actor, id).await?;
        let effects = self.tenancy.disable_user(actor, id).await?;
        self.users
            .soft_delete_user(&self.tenancy.audit(actor), id, authorized.as_ref())
            .await?;
        Ok(effects)
    }

    /// Re-enables a disabled user; `false` when it was not disabled.
    pub async fn unblock_user(&self, actor: &Actor, id: UserId) -> Result<bool, TenancyError> {
        let authorized = self.tenancy.authorize_user_write(actor, id).await?;
        self.users
            .unblock_user(
                &self.tenancy.audit(actor),
                id,
                authorized.as_ref(),
                &self.tenancy.limit_context(LimitPoint::AdminCreateUser),
            )
            .await
    }

    fn check_bulk_size(&self, len: usize) -> Result<(), BulkFailure> {
        if len == 0 || len > self.bulk_max_items {
            return Err(BulkFailure {
                index: 0,
                error: TenancyError::Validation(format!(
                    "a bulk request holds 1 to {} items",
                    self.bulk_max_items
                )),
            });
        }
        Ok(())
    }

    /// Creates the users in one transaction; the ids come back in item order.
    pub async fn bulk_create_users(
        &self,
        actor: &Actor,
        items: Vec<NewUser>,
    ) -> Result<Vec<UserId>, BulkFailure> {
        self.check_bulk_size(items.len())?;
        let default_role = self
            .tenancy
            .default_platform_role()
            .await
            .map_err(|error| BulkFailure { index: 0, error })?;
        let mut batch = Vec::with_capacity(items.len());
        for (index, mut user) in items.into_iter().enumerate() {
            user.platform_role = user.platform_role.or(default_role);
            check_new_user(actor, &user).map_err(|error| BulkFailure { index, error })?;
            batch.push(BulkNewUser {
                audit: self.tenancy.audit(actor),
                user,
                id: UserId::new(self.tenancy.next_ulid()),
                limit: self.tenancy.limit_context(LimitPoint::AdminCreateUser),
            });
        }
        self.users.create_users_bulk(&batch).await?;
        Ok(batch.iter().map(|item| item.id).collect())
    }

    /// Updates the users in one transaction; the new versions come back in item order.
    pub async fn bulk_update_users(
        &self,
        actor: &Actor,
        items: Vec<(UserId, u64, UserPatch)>,
    ) -> Result<Vec<u64>, BulkFailure> {
        self.check_bulk_size(items.len())?;
        let mut batch = Vec::with_capacity(items.len());
        for (index, (id, expected_version, patch)) in items.into_iter().enumerate() {
            let fail = |error| BulkFailure { index, error };
            self.check_patch(actor, &patch).map_err(fail)?;
            let authorized = self
                .tenancy
                .authorize_user_write(actor, id)
                .await
                .map_err(fail)?;
            batch.push(BulkUserUpdate {
                audit: self.tenancy.audit(actor),
                id,
                expected_version,
                patch,
                authorized_orgs: authorized,
            });
        }
        self.users.update_users_bulk(&batch).await
    }

    /// The row and the authorization target of a ServiceAccount; a missing one is `Forbidden`
    /// unless the caller may write ServiceAccounts everywhere.
    async fn service_account_for_write(
        &self,
        actor: &Actor,
        id: ServiceAccountId,
    ) -> Result<(ServiceAccountRow, Target), TenancyError> {
        let row = self
            .sa_tags
            .get_service_account(id)
            .await
            .map_err(|e| hide_missing(actor, AdminResource::ServiceAccounts, e))?;
        let target = Target {
            org: Some(row.org),
            team: Some(row.team),
            ..Target::default()
        };
        Ok((row, target))
    }

    fn allow_service_account_write(
        actor: &Actor,
        role: Role,
        target: &Target,
    ) -> Result<(), TenancyError> {
        match authorize_service_account_write(&actor.subject, role, target) {
            Decision::Allow => Ok(()),
            Decision::Deny(_) => Err(TenancyError::Forbidden),
        }
    }

    pub async fn get_service_account(
        &self,
        actor: &Actor,
        id: ServiceAccountId,
    ) -> Result<ServiceAccountRow, TenancyError> {
        let row = self.sa_tags.get_service_account(id).await?;
        let target = Target {
            org: Some(row.org),
            team: Some(row.team),
            ..Target::default()
        };
        match authorize(
            &actor.subject,
            &Action::Read(AdminResource::ServiceAccounts),
            &target,
        ) {
            Decision::Allow => Ok(row),
            Decision::Deny(_) => Err(TenancyError::NotFound),
        }
    }

    pub async fn list_service_accounts(
        &self,
        actor: &Actor,
        after: Option<ServiceAccountId>,
        limit: u32,
    ) -> Result<Vec<ServiceAccountRow>, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::ServiceAccounts);
        self.sa_tags
            .list_service_accounts(&scope, after, limit)
            .await
    }

    /// Changes a ServiceAccount; both its current role and the one it is given must be within the
    /// actor's ceiling, and a team admin only reaches ServiceAccounts of its own team.
    pub async fn update_service_account(
        &self,
        actor: &Actor,
        id: ServiceAccountId,
        expected_version: u64,
        patch: ServiceAccountPatch,
    ) -> Result<u64, TenancyError> {
        if let Some(name) = &patch.name {
            require_name("service account name", name)?;
        }
        if let Some(role) = patch.role
            && matches!(
                role,
                Role::PlatformAdmin | Role::PlatformViewer | Role::OrgAdmin | Role::BillingAdmin
            )
        {
            return Err(TenancyError::Validation(format!(
                "`{}` is not a role of a service account",
                role.name()
            )));
        }
        let (row, target) = self.service_account_for_write(actor, id).await?;
        Self::allow_service_account_write(actor, row.role, &target)?;
        if let Some(role) = patch.role {
            Self::allow_service_account_write(actor, role, &target)?;
        }
        self.sa_tags
            .update_service_account(&self.tenancy.audit(actor), id, expected_version, &patch)
            .await
    }

    /// Deletes a ServiceAccount and revokes its keys.
    pub async fn delete_service_account(
        &self,
        actor: &Actor,
        id: ServiceAccountId,
    ) -> Result<CascadeEffects, TenancyError> {
        let (row, target) = self.service_account_for_write(actor, id).await?;
        Self::allow_service_account_write(actor, row.role, &target)?;
        self.sa_tags
            .delete_service_account(&self.tenancy.audit(actor), id)
            .await
    }

    pub async fn get_tag(&self, actor: &Actor, id: TagId) -> Result<TagRow, TenancyError> {
        let row = self.sa_tags.get_tag(id).await?;
        let target = Target {
            org: Some(row.org),
            ..Target::default()
        };
        match authorize(&actor.subject, &Action::Read(AdminResource::Tags), &target) {
            Decision::Allow => Ok(row),
            Decision::Deny(_) => Err(TenancyError::NotFound),
        }
    }

    pub async fn list_tags(
        &self,
        actor: &Actor,
        after: Option<TagId>,
        limit: u32,
    ) -> Result<Vec<TagRow>, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::Tags);
        self.sa_tags.list_tags(&scope, after, limit).await
    }

    /// The row of a tag the actor may write (`tags:write` in its organization).
    async fn tag_for_write(&self, actor: &Actor, id: TagId) -> Result<TagRow, TenancyError> {
        let row = self
            .sa_tags
            .get_tag(id)
            .await
            .map_err(|e| hide_missing(actor, AdminResource::Tags, e))?;
        let target = Target {
            org: Some(row.org),
            ..Target::default()
        };
        permit(actor, AdminResource::Tags, &target)?;
        Ok(row)
    }

    /// Renames a tag; the keys and teams that carry the name follow it.
    pub async fn update_tag(
        &self,
        actor: &Actor,
        id: TagId,
        expected_version: u64,
        name: String,
    ) -> Result<u64, TenancyError> {
        validate_tag_name(&name).map_err(|e| TenancyError::Validation(e.to_string()))?;
        self.tag_for_write(actor, id).await?;
        self.sa_tags
            .rename_tag(&self.tenancy.audit(actor), id, expected_version, &name)
            .await
    }

    /// Deletes a tag and removes its name from the keys and teams that carry it, so no key keeps
    /// a default tag that no longer exists.
    pub async fn delete_tag(&self, actor: &Actor, id: TagId) -> Result<TagCleanup, TenancyError> {
        self.tag_for_write(actor, id).await?;
        self.sa_tags
            .delete_tag(&self.tenancy.audit(actor), id)
            .await
    }
}

flows! {
    /// What the HTTP layer needs from users, ServiceAccounts and tags.
    UserFlows for UserAdmin<R, U, S, G>,
    impl [R: TenancyRepo + 'static, U: UserAdminRepo + 'static, S: ServiceAccountTagRepo + 'static, G: IdGen + 'static]
    where [] {
        fn create_user(&self, actor: &Actor, user: NewUser) -> Result<UserId, TenancyError>;
        fn block_user(&self, actor: &Actor, id: UserId) -> Result<CascadeEffects, TenancyError>;
        fn create_service_account(&self, actor: &Actor, account: NewServiceAccount) -> Result<ServiceAccountId, TenancyError>;
        fn create_tag(&self, actor: &Actor, tag: NewTag) -> Result<TagId, TenancyError>;
        fn get_user(&self, actor: &Actor, id: UserId) -> Result<UserRow, TenancyError>;
        fn list_users(&self, actor: &Actor, filter: UserFilter, after: Option<UserId>, limit: u32) -> Result<Vec<UserRow>, TenancyError>;
        fn update_user(&self, actor: &Actor, id: UserId, expected_version: u64, patch: UserPatch) -> Result<u64, TenancyError>;
        fn delete_user(&self, actor: &Actor, id: UserId) -> Result<CascadeEffects, TenancyError>;
        fn unblock_user(&self, actor: &Actor, id: UserId) -> Result<bool, TenancyError>;
        fn bulk_create_users(&self, actor: &Actor, items: Vec<NewUser>) -> Result<Vec<UserId>, BulkFailure>;
        fn bulk_update_users(&self, actor: &Actor, items: Vec<(UserId, u64, UserPatch)>) -> Result<Vec<u64>, BulkFailure>;
        fn get_service_account(&self, actor: &Actor, id: ServiceAccountId) -> Result<ServiceAccountRow, TenancyError>;
        fn list_service_accounts(&self, actor: &Actor, after: Option<ServiceAccountId>, limit: u32) -> Result<Vec<ServiceAccountRow>, TenancyError>;
        fn update_service_account(&self, actor: &Actor, id: ServiceAccountId, expected_version: u64, patch: ServiceAccountPatch) -> Result<u64, TenancyError>;
        fn delete_service_account(&self, actor: &Actor, id: ServiceAccountId) -> Result<CascadeEffects, TenancyError>;
        fn get_tag(&self, actor: &Actor, id: TagId) -> Result<TagRow, TenancyError>;
        fn list_tags(&self, actor: &Actor, after: Option<TagId>, limit: u32) -> Result<Vec<TagRow>, TenancyError>;
        fn update_tag(&self, actor: &Actor, id: TagId, expected_version: u64, name: String) -> Result<u64, TenancyError>;
        fn delete_tag(&self, actor: &Actor, id: TagId) -> Result<TagCleanup, TenancyError>;
    }
}
