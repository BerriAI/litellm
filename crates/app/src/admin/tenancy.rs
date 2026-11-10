//! Tenancy use cases (design §6.1, §6.3, §8.11.2 P2 subset; plan Task 14, D17, D30).
//!
//! Every use case builds the authorization [`Target`] from database rows
//! ([`TenancyRepo::load_target`], roadmap P10 carry (1)), authorizes the actor against it, and
//! for writes that grant or touch a role also checks the role ceiling against the same
//! `Target` (roadmap P10 carry (2)). Input is validated before anything is stored.

use litellm_domain::admission::tags::validate_tag_name;
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, Target, authorize, may_manage_member,
    role_ceiling_allows,
};
use litellm_domain::ids::{
    EventId, GrantId, MembershipId, OrgId, ProjectId, ServiceAccountId, TagId, TeamId, UserId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_domain::license::limits::{LimitPoint, Limits};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::clock::IdGen;
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{
    Actor, AuditActorKind, AuditEntry, LimitTarget, NewGrant, NewMembership, NewOrg, NewProject,
    NewServiceAccount, NewTag, NewTeam, NewUser, TenancyError, TenancyRepo,
};

use crate::license::LicenseHandle;

/// Organization, team, project, user, membership, ServiceAccount, tag, grant and limit
/// writes.
pub struct Tenancy<R: TenancyRepo, G: IdGen> {
    pub(super) repo: R,
    ids: G,
    license: LicenseHandle,
}

impl<R: TenancyRepo, G: IdGen> Tenancy<R, G> {
    pub fn new(repo: R, ids: G, license: LicenseHandle) -> Self {
        Self { repo, ids, license }
    }

    /// The limits of the effective license; `None` in community, which has none (§8.17.9).
    pub(super) fn limits(&self) -> Option<Limits> {
        let evaluation = self.license.load();
        evaluation.effective_license.map(|_| evaluation.limits)
    }

    fn limit_context(&self, point: LimitPoint) -> LimitContext {
        let evaluation = self.license.load();
        LimitContext {
            point,
            limits: evaluation.effective_license.map(|_| evaluation.limits),
            auto_router_entitled: matches!(
                entitled(&evaluation, FeatureId::AutoRouter),
                Entitlement::Entitled
            ),
            audit_id: EventId::new(self.ids.ulid()),
            alert_id: EventId::new(self.ids.ulid()),
        }
    }

    /// Platform only; the organization gets its `org-system` team in the same transaction.
    pub async fn create_org(&self, actor: &Actor, o: NewOrg) -> Result<OrgId, TenancyError> {
        require_name("organization name", &o.name)?;
        permit(actor, AdminResource::Organizations, &Target::default())?;
        let id = OrgId::new(self.ids.ulid());
        let system_team = TeamId::new(self.ids.ulid());
        self.repo
            .create_org(
                &self.audit(actor),
                &o,
                id,
                system_team,
                &self.limit_context(LimitPoint::CreateOrg),
            )
            .await?;
        Ok(id)
    }

    pub async fn create_team(&self, actor: &Actor, t: NewTeam) -> Result<TeamId, TenancyError> {
        require_name("team name", &t.name)?;
        self.authorized_target(actor, AdminResource::Teams, LimitTarget::Org(t.org))
            .await?;
        let id = TeamId::new(self.ids.ulid());
        self.repo
            .create_team(
                &self.audit(actor),
                &t,
                id,
                &self.limit_context(LimitPoint::CreateTeamAdmin),
            )
            .await?;
        Ok(id)
    }

    /// Projects are managed with the team (`teams:write`; the static RBAC table has no
    /// separate project resource in P2).
    pub async fn create_project(
        &self,
        actor: &Actor,
        p: NewProject,
    ) -> Result<ProjectId, TenancyError> {
        require_name("project name", &p.name)?;
        self.authorized_target(actor, AdminResource::Teams, LimitTarget::Team(p.team))
            .await?;
        let id = ProjectId::new(self.ids.ulid());
        self.repo.create_project(&self.audit(actor), &p, id).await?;
        Ok(id)
    }

    /// Users are gateway-wide: creating one is platform-admin-only in P2 (organization-level
    /// provisioning arrives with SSO/SCIM in P6), and a platform role must be within the
    /// actor's ceiling.
    pub async fn create_user(&self, actor: &Actor, u: NewUser) -> Result<UserId, TenancyError> {
        if !u.email.contains('@') {
            return Err(TenancyError::Validation(
                "email must contain `@`".to_owned(),
            ));
        }
        let target = Target::default();
        permit(actor, AdminResource::Users, &target)?;
        if let Some(role) = u.platform_role {
            if !matches!(
                role,
                Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin
            ) {
                return Err(TenancyError::Validation(format!(
                    "`{}` is not a platform role",
                    role.name()
                )));
            }
            ceiling(actor, role, &target)?;
        }
        let id = UserId::new(self.ids.ulid());
        self.repo
            .create_user(
                &self.audit(actor),
                &u,
                id,
                &self.limit_context(LimitPoint::AdminCreateUser),
            )
            .await?;
        Ok(id)
    }

    /// The granted role must fit and stay within the actor's ceiling at the membership's
    /// scope, and the actor must outrank every role the user already holds there (an OrgAdmin
    /// cannot touch a platform admin).
    pub async fn add_membership(
        &self,
        actor: &Actor,
        m: NewMembership,
    ) -> Result<MembershipId, TenancyError> {
        let scope = match (m.project, m.team) {
            (Some(p), _) => LimitTarget::Project(p),
            (None, Some(t)) => LimitTarget::Team(t),
            (None, None) => LimitTarget::Org(m.org),
        };
        let target = self
            .authorized_target(actor, AdminResource::Memberships, scope)
            .await?;
        // The stated organization and team must be the ones the rows say (checked after
        // authorization, so a mismatch reveals nothing about another tenant).
        if target.org != Some(m.org) || target.team != m.team {
            return Err(TenancyError::Forbidden);
        }
        ceiling(actor, m.role, &target)?;
        self.check_member(actor, AdminResource::Memberships, m.user, &target)
            .await?;
        let id = MembershipId::new(self.ids.ulid());
        self.repo.add_membership(&self.audit(actor), &m, id).await?;
        Ok(id)
    }

    /// A ServiceAccount is the creator's automation identity in the team: the creator needs
    /// `keys:write` on keys they own there, and its role is not above the creator's (§6.1).
    pub async fn create_service_account(
        &self,
        actor: &Actor,
        s: NewServiceAccount,
    ) -> Result<ServiceAccountId, TenancyError> {
        require_name("service account name", &s.name)?;
        let creator = acting_user(actor)?;
        let team = self
            .repo
            .load_target(LimitTarget::Team(s.team))
            .await
            .map_err(|e| hide_missing(actor, AdminResource::Keys, e))?;
        let target = Target {
            owner_user: Some(creator),
            ..team
        };
        permit(actor, AdminResource::Keys, &target)?;
        ceiling(actor, s.role, &target)?;
        let id = ServiceAccountId::new(self.ids.ulid());
        self.repo
            .create_service_account(&self.audit(actor), &s, id, creator)
            .await?;
        Ok(id)
    }

    pub async fn create_tag(&self, actor: &Actor, t: NewTag) -> Result<TagId, TenancyError> {
        validate_tag_name(&t.name).map_err(|e| TenancyError::Validation(e.to_string()))?;
        validate_policy(t.policy.as_ref())?;
        self.authorized_target(actor, AdminResource::Tags, LimitTarget::Org(t.org))
            .await?;
        let id = TagId::new(self.ids.ulid());
        self.repo.create_tag(&self.audit(actor), &t, id).await?;
        Ok(id)
    }

    /// Grants a global model group (platform only) or a group owned by the grantee's own
    /// organization (that organization's admins); another organization's private group is
    /// never grantable.
    pub async fn grant(&self, actor: &Actor, g: NewGrant) -> Result<GrantId, TenancyError> {
        let creator = acting_user(actor)?;
        let grantee = self
            .authorized_target(actor, AdminResource::ModelGroups, g.grantee.into())
            .await?;
        let owner = self
            .repo
            .model_group_owner(g.model_group)
            .await
            .map_err(|e| hide_missing(actor, AdminResource::ModelGroups, e))?;
        permit_group(actor, owner, &grantee)?;
        let id = GrantId::new(self.ids.ulid());
        self.repo.grant(&self.audit(actor), &g, id, creator).await?;
        Ok(id)
    }

    pub async fn revoke_grant(&self, actor: &Actor, id: GrantId) -> Result<(), TenancyError> {
        let grant = self
            .repo
            .load_grant(id)
            .await
            .map_err(|e| hide_missing(actor, AdminResource::ModelGroups, e))?;
        let grantee = self
            .authorized_target(actor, AdminResource::ModelGroups, grant.grantee.into())
            .await?;
        permit_group(actor, grant.group_owner, &grantee)?;
        self.repo.revoke_grant(&self.audit(actor), id).await
    }

    /// Replaces an entity's policy at `expected_version` and returns the new version. An
    /// organization's own policy is platform-managed (`organizations:write`); every other
    /// entity's needs `limits:write` at its scope. A membership's limits also need the actor to
    /// outrank its user (`may_manage_member`).
    pub async fn set_limit_policy(
        &self,
        actor: &Actor,
        target: LimitTarget,
        policy: Option<LimitPolicy>,
        expected_version: u64,
    ) -> Result<u64, TenancyError> {
        validate_policy(policy.as_ref())?;
        let resource = match target {
            LimitTarget::Org(_) => AdminResource::Organizations,
            LimitTarget::Team(_)
            | LimitTarget::Project(_)
            | LimitTarget::Key(_)
            | LimitTarget::Membership(_)
            | LimitTarget::Tag(_)
            | LimitTarget::EndUser(_) => AdminResource::Limits,
        };
        let at = self.authorized_target(actor, resource, target).await?;
        if let LimitTarget::Membership(id) = target {
            let user = self.repo.membership_user(id).await?;
            self.check_member(actor, resource, user, &at).await?;
        }
        self.repo
            .set_limit_policy(
                &self.audit(actor),
                target,
                policy.as_ref(),
                expected_version,
            )
            .await
    }

    /// The DB-loaded target of `r`, after `actor` is allowed to write `resource` there.
    pub(super) async fn authorized_target(
        &self,
        actor: &Actor,
        resource: AdminResource,
        r: LimitTarget,
    ) -> Result<Target, TenancyError> {
        let target = self
            .repo
            .load_target(r)
            .await
            .map_err(|e| hide_missing(actor, resource, e))?;
        permit(actor, resource, &target)?;
        Ok(target)
    }

    /// The actor must outrank every role `user` holds that reaches `at` (an OrgAdmin cannot
    /// touch a platform admin).
    pub(super) async fn check_member(
        &self,
        actor: &Actor,
        resource: AdminResource,
        user: UserId,
        at: &Target,
    ) -> Result<(), TenancyError> {
        let org = at.org.ok_or(TenancyError::Forbidden)?;
        let member = self
            .repo
            .member_grants(user, org)
            .await
            .map_err(|e| hide_missing(actor, resource, e))?;
        if may_manage_member(&actor.subject.grants, &member, at) {
            Ok(())
        } else {
            Err(TenancyError::RoleAboveActor)
        }
    }

    pub(super) fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }
}

/// The audit record `id` of a write by `actor`.
pub(crate) fn audit_entry(actor: &Actor, id: EventId) -> AuditEntry {
    AuditEntry {
        id,
        actor_kind: match actor.subject.caller {
            Caller::Session { .. } => AuditActorKind::User,
            Caller::Key { .. } => AuditActorKind::Key,
            Caller::External { user: Some(_), .. } => AuditActorKind::User,
            Caller::External { user: None, .. } => AuditActorKind::System,
            Caller::MasterKey => AuditActorKind::MasterKey,
        },
        actor_id: actor.audit_id.clone(),
    }
}

pub(super) fn permit(
    actor: &Actor,
    resource: AdminResource,
    target: &Target,
) -> Result<(), TenancyError> {
    match authorize(&actor.subject, &Action::Write(resource), target) {
        Decision::Allow => Ok(()),
        Decision::Deny(_) => Err(TenancyError::Forbidden),
    }
}

/// A missing row is `NotFound` only for an actor allowed to write `resource` everywhere; to
/// anyone else it is `Forbidden`, so lookups never reveal whether another tenant's id exists.
pub(super) fn hide_missing(
    actor: &Actor,
    resource: AdminResource,
    e: TenancyError,
) -> TenancyError {
    match e {
        TenancyError::NotFound if permit(actor, resource, &Target::default()).is_err() => {
            TenancyError::Forbidden
        }
        other => other,
    }
}

/// A global group is granted by the platform; a private group only by and to its own
/// organization (`grantee` is already authorized); any other owner is never grantable.
fn permit_group(
    actor: &Actor,
    group_owner: Option<OrgId>,
    grantee: &Target,
) -> Result<(), TenancyError> {
    match group_owner {
        None => permit(actor, AdminResource::ModelGroups, &Target::default()),
        Some(owner) if grantee.org == Some(owner) => Ok(()),
        Some(_) => Err(TenancyError::Forbidden),
    }
}

fn ceiling(actor: &Actor, role: Role, target: &Target) -> Result<(), TenancyError> {
    if role_ceiling_allows(&actor.subject.grants, role, target) {
        Ok(())
    } else {
        Err(TenancyError::RoleAboveActor)
    }
}

/// The user behind the actor (`created_by_user_id` columns); a key without an owner user
/// cannot create user-attributed rows.
fn acting_user(actor: &Actor) -> Result<UserId, TenancyError> {
    match actor.subject.caller {
        Caller::Session { user }
        | Caller::Key {
            owner_user: Some(user),
            ..
        }
        | Caller::External {
            user: Some(user), ..
        } => Ok(user),
        Caller::Key {
            owner_user: None, ..
        }
        | Caller::External { user: None, .. }
        | Caller::MasterKey => Err(TenancyError::Forbidden),
    }
}

fn require_name(what: &str, name: &str) -> Result<(), TenancyError> {
    if name.trim().is_empty() {
        Err(TenancyError::Validation(format!("{what} is empty")))
    } else {
        Ok(())
    }
}

fn validate_policy(policy: Option<&LimitPolicy>) -> Result<(), TenancyError> {
    policy
        .map(LimitPolicy::validate)
        .transpose()
        .map(|_| ())
        .map_err(|e| TenancyError::Validation(e.to_string()))
}
