//! Grants and access groups for the management API (design §8.11.2 `grants`, `access-groups`,
//! §6.3; plan P10 Task 10). Creating and revoking a grant reuse [`Tenancy::grant`] and
//! [`Tenancy::revoke_grant`], which read the group and the grantee from rows and never trust the
//! request. An access group is global (platform-owned, global model groups only) or an
//! organization's (its own private model groups and the global ones granted to it).

use std::collections::BTreeSet;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{
    AccessGroupId, ClaudeCodePluginId, GrantId, McpServerId, ModelGroupId, OrgId,
};
use litellm_ports::clock::IdGen;
use litellm_ports::tenancy::{
    AccessGroupMember, AccessGroupRow, Actor, GrantAdminRepo, GrantFilter, GrantRow, LimitTarget,
    MemberSet, NewGrant, TenancyError, TenancyRepo,
};

use super::tenancy::{Tenancy, hide_missing, permit, require_name};

/// The longest access group name.
const NAME_MAX: usize = 128;

/// How many grants of one organization are read to decide which global model groups it holds.
const GRANT_LOOKUP_LIMIT: u32 = 1000;

pub struct GrantAdmin<R: TenancyRepo, G: IdGen, A> {
    tenancy: Tenancy<R, G>,
    admin: A,
}

impl<R, G, A> GrantAdmin<R, G, A>
where
    R: TenancyRepo,
    G: IdGen,
    A: GrantAdminRepo,
{
    pub fn new(tenancy: Tenancy<R, G>, admin: A) -> Self {
        GrantAdmin { tenancy, admin }
    }

    pub async fn list_grants(
        &self,
        actor: &Actor,
        filter: GrantFilter,
        after: Option<GrantId>,
        limit: u32,
    ) -> Result<Vec<GrantRow>, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::Grants);
        self.admin.list_grants(&scope, &filter, after, limit).await
    }

    /// A grant whose grantee the caller may read; anything else is `NotFound`.
    pub async fn get_grant(&self, actor: &Actor, id: GrantId) -> Result<GrantRow, TenancyError> {
        let row = self.admin.get_grant(id).await?;
        let target = self
            .tenancy
            .repo
            .load_target(LimitTarget::from(row.grantee))
            .await
            .map_err(|_| TenancyError::NotFound)?;
        match authorize(
            &actor.subject,
            &Action::Read(AdminResource::Grants),
            &target,
        ) {
            Decision::Allow => Ok(row),
            Decision::Deny(_) => Err(TenancyError::NotFound),
        }
    }

    pub async fn create_grant(
        &self,
        actor: &Actor,
        grant: NewGrant,
    ) -> Result<GrantId, TenancyError> {
        self.tenancy.grant(actor, grant).await
    }

    pub async fn revoke_grant(&self, actor: &Actor, id: GrantId) -> Result<(), TenancyError> {
        self.tenancy.revoke_grant(actor, id).await
    }

    fn owner_target(owner: Option<OrgId>) -> Target {
        Target {
            org: owner,
            ..Target::default()
        }
    }

    fn check_name(name: &str) -> Result<(), TenancyError> {
        require_name("access group name", name)?;
        if name.chars().count() > NAME_MAX {
            return Err(TenancyError::Validation(format!(
                "access group name is at most {NAME_MAX} characters"
            )));
        }
        Ok(())
    }

    pub async fn create_access_group(
        &self,
        actor: &Actor,
        owner_org: Option<OrgId>,
        name: String,
        description: Option<String>,
    ) -> Result<AccessGroupId, TenancyError> {
        Self::check_name(&name)?;
        match owner_org {
            Some(org) => {
                self.tenancy
                    .authorized_target(actor, AdminResource::AccessGroups, LimitTarget::Org(org))
                    .await?;
            }
            None => permit(actor, AdminResource::AccessGroups, &Target::default())?,
        }
        let id = AccessGroupId::new(self.tenancy.next_ulid());
        self.admin
            .create_access_group(
                &self.tenancy.audit(actor),
                id,
                owner_org,
                &name,
                description.as_deref(),
            )
            .await?;
        Ok(id)
    }

    /// A group the caller may read: global ones by any reader of access groups, an organization's
    /// own by that organization's readers; anything else is `NotFound`.
    pub async fn get_access_group(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> Result<AccessGroupRow, TenancyError> {
        let row = self.admin.get_access_group(id).await?;
        let readable = match row.owner_org {
            Some(_) => {
                authorize(
                    &actor.subject,
                    &Action::Read(AdminResource::AccessGroups),
                    &Self::owner_target(row.owner_org),
                ) == Decision::Allow
            }
            None => {
                visible_scope(&actor.subject, AdminResource::AccessGroups) != VisibleScope::Nothing
            }
        };
        if readable {
            Ok(row)
        } else {
            Err(TenancyError::NotFound)
        }
    }

    pub async fn list_access_groups(
        &self,
        actor: &Actor,
        after: Option<AccessGroupId>,
        limit: u32,
    ) -> Result<Vec<AccessGroupRow>, TenancyError> {
        let scope = visible_scope(&actor.subject, AdminResource::AccessGroups);
        self.admin.list_access_groups(&scope, after, limit).await
    }

    async fn group_for_write(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> Result<AccessGroupRow, TenancyError> {
        let row = self
            .admin
            .get_access_group(id)
            .await
            .map_err(|e| hide_missing(actor, AdminResource::AccessGroups, e))?;
        permit(
            actor,
            AdminResource::AccessGroups,
            &Self::owner_target(row.owner_org),
        )?;
        Ok(row)
    }

    pub async fn update_access_group(
        &self,
        actor: &Actor,
        id: AccessGroupId,
        expected_version: u64,
        name: Option<String>,
        description: Option<Option<String>>,
    ) -> Result<u64, TenancyError> {
        if let Some(name) = &name {
            Self::check_name(name)?;
        }
        self.group_for_write(actor, id).await?;
        self.admin
            .update_access_group(
                &self.tenancy.audit(actor),
                id,
                expected_version,
                name.as_deref(),
                description.as_ref().map(Option::as_deref),
            )
            .await
    }

    /// Refused while a grant references the group.
    pub async fn delete_access_group(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> Result<(), TenancyError> {
        self.group_for_write(actor, id).await?;
        self.admin
            .delete_access_group(&self.tenancy.audit(actor), id)
            .await
    }

    pub async fn access_group_members(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> Result<Vec<AccessGroupMember>, TenancyError> {
        self.get_access_group(actor, id).await?;
        self.admin.access_group_members(id).await
    }

    /// Replaces the members of each kind named in `members` (a kind left `None` stays as it is).
    /// A global group holds global model groups only; an organization's holds its own private
    /// ones and the global ones granted to the organization. A global group holds global MCP
    /// servers only; an organization's holds global ones and its own. A server must be live and
    /// approved. Plugins follow the same
    /// rule as MCP servers.
    pub async fn set_members(
        &self,
        actor: &Actor,
        id: AccessGroupId,
        expected_version: u64,
        members: MemberSet,
    ) -> Result<u64, TenancyError> {
        let group = self.group_for_write(actor, id).await?;
        let MemberSet {
            model_groups,
            mcp_servers,
            claude_code_plugins,
        } = members;
        let model_groups = match model_groups {
            Some(list) => Some(self.checked_model_groups(&group, list).await?),
            None => None,
        };
        let mcp_servers = match mcp_servers {
            Some(list) => Some(self.checked_mcp_servers(&group, list).await?),
            None => None,
        };
        let claude_code_plugins = match claude_code_plugins {
            Some(list) => Some(self.checked_claude_code_plugins(&group, list).await?),
            None => None,
        };
        self.admin
            .set_members(
                &self.tenancy.audit(actor),
                id,
                expected_version,
                &MemberSet {
                    model_groups,
                    mcp_servers,
                    claude_code_plugins,
                },
            )
            .await
    }

    async fn checked_model_groups(
        &self,
        group: &AccessGroupRow,
        members: Vec<ModelGroupId>,
    ) -> Result<Vec<ModelGroupId>, TenancyError> {
        let members: Vec<ModelGroupId> = members
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let owners = self.admin.model_group_owners(&members).await?;
        let granted: BTreeSet<String> = match group.owner_org {
            Some(org) => self
                .admin
                .list_grants(
                    &VisibleScope::Platform,
                    &GrantFilter {
                        grantee_org: Some(org),
                        resource_kind: Some("model_group".to_owned()),
                        ..GrantFilter::default()
                    },
                    None,
                    GRANT_LOOKUP_LIMIT,
                )
                .await?
                .into_iter()
                .map(|grant| grant.resource_id)
                .collect(),
            None => BTreeSet::new(),
        };
        for (member, owner) in owners {
            let allowed = match (group.owner_org, owner) {
                (None, None) => true,
                (None, Some(_)) => false,
                (Some(org), Some(owner)) => owner == org,
                (Some(_), None) => granted.contains(&member.ulid().to_string()),
            };
            if !allowed {
                return Err(TenancyError::Validation(
                    "a model group is not one this access group may hold".to_owned(),
                ));
            }
        }
        Ok(members)
    }

    async fn checked_mcp_servers(
        &self,
        group: &AccessGroupRow,
        servers: Vec<McpServerId>,
    ) -> Result<Vec<McpServerId>, TenancyError> {
        let servers: Vec<McpServerId> = servers
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let owners = self.admin.mcp_server_owners(&servers).await?;
        let reachable = |server: &McpServerId| {
            owners.iter().any(|(found, owner)| {
                found == server && (owner.is_none() || *owner == group.owner_org)
            })
        };
        if !servers.iter().all(reachable) {
            return Err(TenancyError::Validation(
                "an MCP server is not one this access group may hold".to_owned(),
            ));
        }
        Ok(servers)
    }

    /// A global group holds global plugins only; an organization's holds global plugins and its
    /// own. A plugin must be live.
    async fn checked_claude_code_plugins(
        &self,
        group: &AccessGroupRow,
        plugins: Vec<ClaudeCodePluginId>,
    ) -> Result<Vec<ClaudeCodePluginId>, TenancyError> {
        let plugins: Vec<ClaudeCodePluginId> = plugins
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let owners = self.admin.claude_code_plugin_owners(&plugins).await?;
        let reachable = |plugin: &ClaudeCodePluginId| {
            owners.iter().any(|(found, owner)| {
                found == plugin && (owner.is_none() || *owner == group.owner_org)
            })
        };
        if !plugins.iter().all(reachable) {
            return Err(TenancyError::Validation(
                "a plugin is not one this access group may hold".to_owned(),
            ));
        }
        Ok(plugins)
    }
}

flows! {
    /// What the HTTP layer needs from grants and access groups.
    GrantFlows for GrantAdmin<R, G, A>,
    impl [R: TenancyRepo + 'static, G: IdGen + 'static, A: GrantAdminRepo + 'static]
    where [] {
        fn list_grants(&self, actor: &Actor, filter: GrantFilter, after: Option<GrantId>, limit: u32) -> Result<Vec<GrantRow>, TenancyError>;
        fn get_grant(&self, actor: &Actor, id: GrantId) -> Result<GrantRow, TenancyError>;
        fn create_grant(&self, actor: &Actor, grant: NewGrant) -> Result<GrantId, TenancyError>;
        fn revoke_grant(&self, actor: &Actor, id: GrantId) -> Result<(), TenancyError>;
        fn create_access_group(&self, actor: &Actor, owner_org: Option<OrgId>, name: String, description: Option<String>) -> Result<AccessGroupId, TenancyError>;
        fn get_access_group(&self, actor: &Actor, id: AccessGroupId) -> Result<AccessGroupRow, TenancyError>;
        fn list_access_groups(&self, actor: &Actor, after: Option<AccessGroupId>, limit: u32) -> Result<Vec<AccessGroupRow>, TenancyError>;
        fn update_access_group(&self, actor: &Actor, id: AccessGroupId, expected_version: u64, name: Option<String>, description: Option<Option<String>>) -> Result<u64, TenancyError>;
        fn delete_access_group(&self, actor: &Actor, id: AccessGroupId) -> Result<(), TenancyError>;
        fn access_group_members(&self, actor: &Actor, id: AccessGroupId) -> Result<Vec<AccessGroupMember>, TenancyError>;
        fn set_members(&self, actor: &Actor, id: AccessGroupId, expected_version: u64, members: MemberSet) -> Result<u64, TenancyError>;
    }
}
