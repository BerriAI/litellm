//! Tenancy use cases (design §6.1, §6.3, §8.11.2 P2 subset; plan Task 14, D17, D30).
//!
//! Every use case builds the authorization [`Target`] from database rows
//! ([`TenancyRepo::load_target`], roadmap P10 carry (1)), authorizes the actor against it, and
//! for writes that grant or touch a role also checks the role ceiling against the same
//! `Target` (roadmap P10 carry (2)). Input is validated before anything is stored.

use std::collections::BTreeSet;

use litellm_domain::admin::settings::{
    TenantDefaultsTeam, TenantDefaultsUser, check_within_org, validate_models,
};
use litellm_domain::admission::tags::validate_tag_name;
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, RoleGrant, RoleScope, Subject, Target,
    authorize, may_manage_member, role_ceiling_allows,
};
use litellm_domain::ids::{
    EventId, GrantId, MembershipId, OrgId, ProjectId, ServiceAccountId, TagId, TeamId, UserId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_domain::license::limits::{LimitPoint, Limits};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdempotencyKey, RequiredPolicy};
use litellm_ports::license::LicenseRepo;
use litellm_ports::license::LimitContext;
pub use litellm_ports::tenancy::TeamRow as ListedTeam;
use litellm_ports::tenancy::{
    Actor, AuditActorKind, AuditEntry, BulkMembersOutcome, BulkNewMember, CascadeEffects,
    CascadeMode, LimitTarget, MemberRow, NewGrant, NewMembership, NewOrg, NewProject,
    NewServiceAccount, NewTag, NewTeam, NewUser, OrgPatch, OrgRow, ProjectPatch, ProjectRow,
    TeamDetail, TeamJoinRepo, TeamPatch, TeamRow, TenancyAdminRepo, TenancyError, TenancyReadRepo,
    TenancyRepo,
};

use super::failure::AdminFailure;
use super::idempotent::{principal_id, request_digest, resolve};
use super::scope::failure;
use super::settings::Namespace;
use crate::license::{Gate, GatedObject, LicenseError};

use crate::license::LicenseHandle;

/// The most members one bulk addition may hold.
pub const MEMBER_BULK_MAX: usize = 100;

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

    pub(super) fn limit_context(&self, point: LimitPoint) -> LimitContext {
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

    /// What the creator states wins; what it leaves unset takes the tenant default (the
    /// organization's own, else the platform's). Either way the team stays inside the
    /// organization's limit policy and model allowlist: a start that exceeds them is refused.
    pub async fn create_team(&self, actor: &Actor, t: NewTeam) -> Result<TeamId, TenancyError> {
        require_name("team name", &t.name)?;
        self.authorized_target(actor, AdminResource::Teams, LimitTarget::Org(t.org))
            .await?;
        let t = self.team_with_defaults(t).await?;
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

    /// Projects have their own resource (`projects:write`, design §8.11.2: P, O, T).
    pub async fn create_project(
        &self,
        actor: &Actor,
        p: NewProject,
    ) -> Result<ProjectId, TenancyError> {
        require_name("project name", &p.name)?;
        self.authorized_target(actor, AdminResource::Projects, LimitTarget::Team(p.team))
            .await?;
        let id = ProjectId::new(self.ids.ulid());
        self.repo.create_project(&self.audit(actor), &p, id).await?;
        Ok(id)
    }

    /// Users are gateway-wide: creating one is platform-admin-only in P2 (organization-level
    /// provisioning arrives with SSO/SCIM in P6), and a platform role must be within the
    /// actor's ceiling. A user created without a platform role takes the platform default
    /// (`tenant-defaults.user`), which is checked against the same ceiling.
    pub async fn create_user(&self, actor: &Actor, mut u: NewUser) -> Result<UserId, TenancyError> {
        u.platform_role = u.platform_role.or(self.default_platform_role().await?);
        check_new_user(actor, &u)?;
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

    /// The stored `tenant-defaults.*` value, parsed; an unreadable row fails closed.
    async fn stored_defaults<T: serde::de::DeserializeOwned>(
        &self,
        ns: Namespace,
        org: Option<OrgId>,
    ) -> Result<Option<T>, TenancyError> {
        let Some(value) = self.repo.tenant_defaults(ns.name(), org).await? else {
            return Ok(None);
        };
        serde_json::from_value(value).map(Some).map_err(|e| {
            tracing::error!(namespace = ns.name(), error = %e, "stored tenant defaults are unreadable");
            TenancyError::Persistence(format!("stored `{}` is unreadable", ns.name()))
        })
    }

    /// Fills what the creator left unset from the team defaults and holds the result inside the
    /// organization's limit policy and model allowlist (refused, never clamped).
    async fn team_with_defaults(&self, t: NewTeam) -> Result<NewTeam, TenancyError> {
        let defaults = match self
            .stored_defaults::<TenantDefaultsTeam>(Namespace::TenantDefaultsTeam, Some(t.org))
            .await?
        {
            Some(own) => own,
            None => self
                .stored_defaults(Namespace::TenantDefaultsTeam, None)
                .await?
                .unwrap_or_default(),
        };
        let limit_policy = t.limit_policy.or(defaults.limit_policy);
        let allowed_models = t.allowed_models.unwrap_or(defaults.allowed_models);
        validate_policy(limit_policy.as_ref())?;
        validate_models(&allowed_models).map_err(|e| TenancyError::Validation(e.to_string()))?;
        let bounds = self.repo.org_bounds(t.org).await?;
        check_within_org(limit_policy.as_ref(), &allowed_models, &bounds)
            .map_err(|e| TenancyError::Validation(e.to_string()))?;
        Ok(NewTeam {
            limit_policy,
            allowed_models: Some(allowed_models),
            ..t
        })
    }

    /// The platform role a new user gets when its creator states none. Users are gateway-wide,
    /// so only the platform default exists.
    pub(super) async fn default_platform_role(&self) -> Result<Option<Role>, TenancyError> {
        self.stored_defaults::<TenantDefaultsUser>(Namespace::TenantDefaultsUser, None)
            .await?
            .map_or(Ok(None), |d| {
                d.role()
                    .map_err(|e| TenancyError::Validation(e.to_string()))
            })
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
        validate_tag_policy(t.policy.as_ref())?;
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
        if matches!(target, LimitTarget::Tag(_)) {
            validate_tag_policy(policy.as_ref())?;
        } else {
            validate_policy(policy.as_ref())?;
        }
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

    pub(super) fn next_ulid(&self) -> ulid::Ulid {
        self.ids.ulid()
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

/// What creating `u` needs of `actor`: a well-formed email, platform-wide `users:write`, and a
/// platform role within the actor's ceiling.
pub(super) fn check_new_user(actor: &Actor, u: &NewUser) -> Result<(), TenancyError> {
    if !u.email.contains('@') {
        return Err(TenancyError::Validation(
            "email must contain `@`".to_owned(),
        ));
    }
    let target = Target::default();
    permit(actor, AdminResource::Users, &target)?;
    if let Some(role) = u.platform_role {
        check_platform_role(actor, role)?;
    }
    Ok(())
}

/// `role` is a platform role and within the actor's ceiling.
pub(super) fn check_platform_role(actor: &Actor, role: Role) -> Result<(), TenancyError> {
    if !matches!(
        role,
        Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin
    ) {
        return Err(TenancyError::Validation(format!(
            "`{}` is not a platform role",
            role.name()
        )));
    }
    ceiling(actor, role, &Target::default())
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

pub(super) fn ceiling(actor: &Actor, role: Role, target: &Target) -> Result<(), TenancyError> {
    if role_ceiling_allows(&actor.subject.grants, role, target) {
        Ok(())
    } else {
        Err(TenancyError::RoleAboveActor)
    }
}

/// The user behind the actor (`created_by_user_id` columns); a key without an owner user
/// cannot create user-attributed rows.
pub(super) fn acting_user(actor: &Actor) -> Result<UserId, TenancyError> {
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

/// The user of a console session; keys, external principals and the master key do not join teams.
fn session_user(actor: &Actor) -> Result<UserId, TenancyError> {
    match actor.subject.caller {
        Caller::Session { user } => Ok(user),
        Caller::Key { .. } | Caller::External { .. } | Caller::MasterKey => {
            Err(TenancyError::Forbidden)
        }
    }
}

pub(super) fn require_name(what: &str, name: &str) -> Result<(), TenancyError> {
    if name.trim().is_empty() {
        Err(TenancyError::Validation(format!("{what} is empty")))
    } else {
        Ok(())
    }
}

/// The object-permission lists of a team or project: names well formed and not too many.
/// The most external end-user ids one organization may block, and the longest such id.
const MAX_BLOCKED_END_USERS: usize = 5_000;
const MAX_END_USER_ID_CHARS: usize = 256;

fn validate_blocked_end_users(ids: &[String]) -> Result<(), TenancyError> {
    if ids.len() > MAX_BLOCKED_END_USERS
        || ids
            .iter()
            .any(|id| id.is_empty() || id.chars().count() > MAX_END_USER_ID_CHARS)
    {
        return Err(TenancyError::Validation(format!(
            "`blocked_end_users` holds more than {MAX_BLOCKED_END_USERS} ids or an empty or over-long id"
        )));
    }
    Ok(())
}

/// The most global guardrails one team may opt out of by id.
const MAX_OPTED_OUT_GUARDRAILS: usize = 256;

fn validate_object_lists(
    policies: Option<&Vec<String>>,
    prompts: Option<&Vec<String>>,
    search_tools: Option<&Vec<String>>,
) -> Result<(), TenancyError> {
    use litellm_domain::platform::limits::{
        MAX_ALLOWED_SEARCH_TOOLS, MAX_BOUND_POLICIES, MAX_BOUND_PROMPTS,
    };
    let bad = |what: &str| {
        Err(TenancyError::Validation(format!(
            "`{what}` holds too many or invalid names"
        )))
    };
    if policies.is_some_and(|p| {
        p.len() > MAX_BOUND_POLICIES
            || p.iter()
                .any(|n| !litellm_domain::platform::policy::wire::valid_policy_name(n))
    }) {
        return bad("policies");
    }
    if prompts.is_some_and(|p| {
        p.len() > MAX_BOUND_PROMPTS
            || p.iter()
                .any(|n| !litellm_domain::platform::prompt::template::valid_name(n))
    }) {
        return bad("allowed_prompts");
    }
    if search_tools.is_some_and(|p| {
        p.len() > MAX_ALLOWED_SEARCH_TOOLS
            || p.iter()
                .any(|n| !litellm_domain::platform::search::valid_name(n))
    }) {
        return bad("allowed_search_tools");
    }
    Ok(())
}

pub(super) fn validate_policy(policy: Option<&LimitPolicy>) -> Result<(), TenancyError> {
    policy
        .map(LimitPolicy::validate)
        .transpose()
        .map(|_| ())
        .map_err(|e| TenancyError::Validation(e.to_string()))
}

/// [`validate_policy`] for the policy of a tag, the one place a routing budget may be set.
pub(super) fn validate_tag_policy(policy: Option<&LimitPolicy>) -> Result<(), TenancyError> {
    policy
        .map(LimitPolicy::validate_for_tag)
        .transpose()
        .map(|_| ())
        .map_err(|e| TenancyError::Validation(e.to_string()))
}

/// Updates and scoped lists of organizations, teams, projects and memberships for the management
/// API (plan P10 Task 8). Authorization comes first and uses a [`Target`] read from the rows; the
/// version in `If-Match` is the `expected_version` of every update.
pub struct TenancyAdmin<R: TenancyRepo, A, G: IdGen, L> {
    tenancy: Tenancy<R, G>,
    admin: A,
    gate: Gate<L, G>,
}

impl<R, A, G, L> TenancyAdmin<R, A, G, L>
where
    R: TenancyRepo,
    A: TenancyAdminRepo + TenancyReadRepo + TeamJoinRepo,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    /// The teams a console user could join: marked joinable, in an organization where the user
    /// already holds a membership. Only a session lists them, and never another organization's.
    pub async fn list_joinable_teams(
        &self,
        actor: &Actor,
        after: Option<(String, TeamId)>,
        limit: u32,
    ) -> Result<Vec<TeamRow>, TenancyError> {
        let user = session_user(actor)?;
        self.admin.list_joinable_teams(user, after, limit).await
    }

    /// The caller joins a joinable team of an organization it already belongs to, as a plain
    /// member. A team that does not exist, is not joinable, or belongs to another organization is
    /// `Forbidden`, all alike.
    pub async fn join_team(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> Result<MembershipId, TenancyError> {
        let user = session_user(actor)?;
        let id = MembershipId::new(self.tenancy.next_ulid());
        self.admin
            .join_team(&self.tenancy.audit(actor), team, user, id)
            .await
    }

    /// Adds users to a team in one request, all or nothing, under the caller's `Idempotency-Key`:
    /// every member is held to the same checks as a single addition (the role within the caller's
    /// ceiling, the caller outranking what the user already holds there), and one refused member
    /// refuses the request with nothing written. A retry of the same request answers with the
    /// stored reply; the same key with another request is a mismatch. `request` is the body as
    /// received, for the digest.
    pub async fn add_team_members_bulk(
        &self,
        actor: &Actor,
        team: TeamId,
        members: Vec<(UserId, Role)>,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<serde_json::Value, AdminFailure> {
        let key = resolve(RequiredPolicy::Required, Some(idem_key))?
            .ok_or(AdminFailure::IdempotencyKeyRequired)?;
        if members.is_empty() || members.len() > MEMBER_BULK_MAX {
            return Err(AdminFailure::InvalidRequest {
                reason: format!("`members` holds 1 to {MEMBER_BULK_MAX} entries"),
            });
        }
        let target = self
            .tenancy
            .authorized_target(actor, AdminResource::Memberships, LimitTarget::Team(team))
            .await
            .map_err(failure)?;
        let org = target.org.ok_or(AdminFailure::Forbidden)?;
        let mut seen = BTreeSet::new();
        let mut items = Vec::with_capacity(members.len());
        for (user, role) in members {
            if !seen.insert(user) {
                return Err(AdminFailure::InvalidRequest {
                    reason: "a user appears more than once in `members`".to_owned(),
                });
            }
            ceiling(actor, role, &target).map_err(failure)?;
            self.tenancy
                .check_member(actor, AdminResource::Memberships, user, &target)
                .await
                .map_err(failure)?;
            items.push(BulkNewMember {
                audit: self.tenancy.audit(actor),
                membership: NewMembership {
                    user,
                    org,
                    team: Some(team),
                    project: None,
                    role,
                },
                id: MembershipId::new(self.tenancy.next_ulid()),
            });
        }
        let reply = serde_json::json!({
            "ids": items.iter().map(|item| item.id.to_string()).collect::<Vec<_>>(),
        });
        let idem = IdempotencyKey {
            principal_id: principal_id(actor),
            key,
            request_sha256: request_digest("team-members-bulk", Some(&team.to_string()), request),
        };
        match self.admin.add_members_bulk(&idem, &items, &reply).await {
            Ok(BulkMembersOutcome::Applied) => Ok(reply),
            Ok(BulkMembersOutcome::Replayed(original)) => Ok(original),
            Ok(BulkMembersOutcome::Mismatch) => Err(AdminFailure::IdempotencyMismatch),
            Err(refused) => Err(failure(refused.error)),
        }
    }

    pub fn new(tenancy: Tenancy<R, G>, admin: A, gate: Gate<L, G>) -> Self {
        Self {
            tenancy,
            admin,
            gate,
        }
    }

    /// Putting a policy or a prompt on a team or project is the licensed `scoped_*` feature; the
    /// same names with no change, or none at all, pass.
    async fn gate_names(
        &self,
        actor: &Actor,
        object: GatedObject,
        policies: Option<&Vec<String>>,
        prompts: Option<&Vec<String>>,
    ) -> Result<(), TenancyError> {
        for (feature, names) in [
            (FeatureId::ScopedPolicies, policies),
            (FeatureId::ScopedPrompts, prompts),
        ] {
            let Some(names) = names.filter(|n| !n.is_empty()) else {
                continue;
            };
            let after = GatedConfig::Names(names.iter().cloned().collect());
            self.gate
                .check_write(actor, feature, None, Some(&after), &object)
                .await
                .map_err(|error| match error {
                    LicenseError::LicenseRequired { feature } => {
                        TenancyError::LicenseRequired { feature }
                    }
                    other => TenancyError::Persistence(other.to_string()),
                })?;
        }
        Ok(())
    }

    /// Changes an organization: its name by `organizations:update_profile` in that organization, any
    /// other field by `organizations:write` (platform).
    pub async fn update_org(
        &self,
        actor: &Actor,
        id: OrgId,
        expected_version: u64,
        patch: OrgPatch,
    ) -> Result<u64, TenancyError> {
        if let Some(name) = &patch.name {
            require_name("organization name", name)?;
        }
        if let Some(Some(policy)) = &patch.end_user_default_policy {
            validate_policy(Some(policy))?;
        }
        if patch.end_user_cap.is_some_and(|cap| cap < 0) {
            return Err(TenancyError::Validation(
                "end_user_cap must not be negative".to_owned(),
            ));
        }
        if let Some(blocked) = &patch.blocked_end_users {
            validate_blocked_end_users(blocked)?;
        }
        // The name is the one profile field an organization administrator edits (design §8.11.2);
        // the model allowlist and the end-user switches and limits stay platform settings.
        let profile_only = patch.allowed_models.is_none()
            && patch.end_user_auto_create.is_none()
            && patch.end_user_cap.is_none()
            && patch.end_user_default_policy.is_none()
            && patch.blocked_end_users.is_none();
        let action = if profile_only {
            Action::UpdateOrgProfile
        } else {
            Action::Write(AdminResource::Organizations)
        };
        let target = self
            .tenancy
            .repo
            .load_target(LimitTarget::Org(id))
            .await
            .map_err(|e| hide_missing(actor, AdminResource::Organizations, e))?;
        if authorize(&actor.subject, &action, &target) != Decision::Allow {
            return Err(TenancyError::Forbidden);
        }
        self.admin
            .update_org(&self.tenancy.audit(actor), id, expected_version, &patch)
            .await
    }

    /// Changes a team (`teams:write` in its organization). Tags must be well formed, and every
    /// alias must name a model group the team's organization can see.
    pub async fn update_team(
        &self,
        actor: &Actor,
        id: TeamId,
        expected_version: u64,
        patch: TeamPatch,
    ) -> Result<u64, TenancyError> {
        if let Some(name) = &patch.name {
            require_name("team name", name)?;
        }
        for tag in patch
            .allowed_tags
            .iter()
            .flatten()
            .chain(patch.default_tags.iter().flatten())
        {
            validate_tag_name(tag).map_err(|e| TenancyError::Validation(e.to_string()))?;
        }
        let target = self
            .tenancy
            .authorized_target(actor, AdminResource::Teams, LimitTarget::Team(id))
            .await?;
        if let Some(aliases) = &patch.model_aliases {
            let org = target.org.ok_or(TenancyError::Forbidden)?;
            self.validate_aliases(org, aliases).await?;
        }
        if patch
            .allowed_agents
            .iter()
            .flatten()
            .flatten()
            .any(|agents| agents.len() > litellm_domain::platform::limits::MAX_ALLOWED_AGENTS)
        {
            return Err(TenancyError::Validation(
                "`allowed_agents` holds too many agents".to_owned(),
            ));
        }
        validate_object_lists(
            patch.policies.as_ref(),
            patch.allowed_prompts.as_ref(),
            patch.allowed_search_tools.as_ref(),
        )?;
        if patch
            .opted_out_global_guardrails
            .as_ref()
            .is_some_and(|ids| ids.len() > MAX_OPTED_OUT_GUARDRAILS)
        {
            return Err(TenancyError::Validation(format!(
                "`opted_out_global_guardrails` holds more than {MAX_OPTED_OUT_GUARDRAILS} guardrails"
            )));
        }
        if let Some(Some(share)) = patch.ptu_share
            && (share <= rust_decimal::Decimal::ZERO || share > rust_decimal::Decimal::ONE)
        {
            return Err(TenancyError::Validation(
                "ptu_share must be above 0 and at most 1".to_owned(),
            ));
        }
        let object = GatedObject {
            kind: "team",
            id: id.to_string(),
            org: target.org,
        };
        self.gate_names(
            actor,
            object,
            patch.policies.as_ref(),
            patch.allowed_prompts.as_ref(),
        )
        .await?;
        self.admin
            .update_team(&self.tenancy.audit(actor), id, expected_version, &patch)
            .await
    }

    /// Every alias target must be a model group the organization can see (a bad alias would
    /// make the whole configuration snapshot fail to load, P3 E-T9-1 6).
    pub async fn validate_aliases(
        &self,
        org: OrgId,
        aliases: &std::collections::BTreeMap<String, String>,
    ) -> Result<(), TenancyError> {
        let visible = self.admin.visible_model_group_names(org).await?;
        for (alias, target) in aliases {
            if alias.trim().is_empty() || !visible.contains(target) {
                return Err(TenancyError::Validation(format!(
                    "model_aliases.{alias}: names no model group this organization can use"
                )));
            }
        }
        Ok(())
    }

    /// Changes a project (`projects:write` at its team).
    pub async fn update_project(
        &self,
        actor: &Actor,
        id: ProjectId,
        expected_version: u64,
        patch: ProjectPatch,
    ) -> Result<u64, TenancyError> {
        if let Some(name) = &patch.name {
            require_name("project name", name)?;
        }
        validate_object_lists(
            patch.policies.as_ref(),
            patch.allowed_prompts.as_ref(),
            patch.allowed_search_tools.as_ref(),
        )?;
        let target = self
            .tenancy
            .authorized_target(actor, AdminResource::Projects, LimitTarget::Project(id))
            .await?;
        let object = GatedObject {
            kind: "project",
            id: id.to_string(),
            org: target.org,
        };
        self.gate_names(
            actor,
            object,
            patch.policies.as_ref(),
            patch.allowed_prompts.as_ref(),
        )
        .await?;
        self.admin
            .update_project(&self.tenancy.audit(actor), id, expected_version, &patch)
            .await
    }

    /// Changes the role of a membership: the new role must fit the membership's scope and stay
    /// within the actor's ceiling, and the actor must outrank every role the user already holds
    /// there.
    pub async fn update_member_role(
        &self,
        actor: &Actor,
        id: MembershipId,
        expected_version: u64,
        role: Role,
    ) -> Result<u64, TenancyError> {
        let target = self
            .tenancy
            .authorized_target(
                actor,
                AdminResource::Memberships,
                LimitTarget::Membership(id),
            )
            .await?;
        ceiling(actor, role, &target)?;
        let user = self.tenancy.repo.membership_user(id).await?;
        self.tenancy
            .check_member(actor, AdminResource::Memberships, user, &target)
            .await?;
        self.admin
            .update_membership_role(&self.tenancy.audit(actor), id, expected_version, role)
            .await
    }

    /// One organization (`organizations:read` in it); a missing one and one the caller cannot see
    /// are the same `NotFound` (D3).
    pub async fn get_org(&self, actor: &Actor, id: OrgId) -> Result<OrgRow, TenancyError> {
        self.readable(actor, AdminResource::Organizations, LimitTarget::Org(id))
            .await?;
        self.admin.get_org(id).await
    }

    pub async fn get_team(&self, actor: &Actor, id: TeamId) -> Result<TeamDetail, TenancyError> {
        self.readable(actor, AdminResource::Teams, LimitTarget::Team(id))
            .await?;
        self.admin.get_team(id).await
    }

    pub async fn get_project(
        &self,
        actor: &Actor,
        id: ProjectId,
    ) -> Result<ProjectRow, TenancyError> {
        self.readable(actor, AdminResource::Projects, LimitTarget::Project(id))
            .await?;
        self.admin.get_project(id).await
    }

    /// The projects the caller may list, by id after `after`.
    pub async fn list_projects(
        &self,
        actor: &Actor,
        after: Option<ProjectId>,
        limit: u32,
    ) -> Result<Vec<ProjectRow>, TenancyError> {
        let scope = litellm_domain::admin::visible_scope(&actor.subject, AdminResource::Projects);
        self.admin.list_projects(&scope, after, limit).await
    }

    /// The memberships the caller may list (`memberships:read`), optionally of one organization
    /// or team.
    pub async fn list_members(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
        team: Option<TeamId>,
        after: Option<MembershipId>,
        limit: u32,
    ) -> Result<Vec<MemberRow>, TenancyError> {
        let scope =
            litellm_domain::admin::visible_scope(&actor.subject, AdminResource::Memberships);
        self.admin
            .list_members(&scope, org, team, after, limit)
            .await
    }

    /// The target of `r` from its rows when the caller may read `resource` there; anything else,
    /// a missing row included, is `NotFound`.
    async fn readable(
        &self,
        actor: &Actor,
        resource: AdminResource,
        r: LimitTarget,
    ) -> Result<(), TenancyError> {
        let target = self
            .tenancy
            .repo
            .load_target(r)
            .await
            .map_err(|_| TenancyError::NotFound)?;
        match authorize(&actor.subject, &Action::Read(resource), &target) {
            Decision::Allow => Ok(()),
            Decision::Deny(_) => Err(TenancyError::NotFound),
        }
    }

    /// The teams the caller may list, in `(name, id)` order after `after`. `deleted` shows the
    /// soft-deleted ones only. The visible scope is applied in SQL.
    pub async fn list_teams(
        &self,
        actor: &Actor,
        deleted: bool,
        q: Option<String>,
        org: Option<OrgId>,
        after: Option<(String, TeamId)>,
        limit: u32,
    ) -> Result<Vec<TeamRow>, TenancyError> {
        let scope = litellm_domain::admin::visible_scope(&actor.subject, AdminResource::Teams);
        self.admin
            .list_teams(&scope, deleted, q.as_deref(), org, after, limit)
            .await
    }

    pub async fn create_org(&self, actor: &Actor, name: String) -> Result<OrgId, TenancyError> {
        self.tenancy.create_org(actor, NewOrg { name }).await
    }

    pub async fn create_team(&self, actor: &Actor, team: NewTeam) -> Result<TeamId, TenancyError> {
        self.tenancy.create_team(actor, team).await
    }

    pub async fn create_project(
        &self,
        actor: &Actor,
        team: TeamId,
        name: String,
    ) -> Result<ProjectId, TenancyError> {
        self.tenancy
            .create_project(actor, NewProject { team, name })
            .await
    }

    pub async fn delete_org(
        &self,
        actor: &Actor,
        id: OrgId,
    ) -> Result<CascadeEffects, TenancyError> {
        self.tenancy.delete_org(actor, id).await
    }

    pub async fn delete_team(
        &self,
        actor: &Actor,
        id: TeamId,
        mode: CascadeMode,
    ) -> Result<CascadeEffects, TenancyError> {
        self.tenancy.delete_team(actor, id, mode).await
    }

    pub async fn delete_project(
        &self,
        actor: &Actor,
        id: ProjectId,
    ) -> Result<CascadeEffects, TenancyError> {
        self.tenancy.delete_project(actor, id).await
    }

    pub async fn add_membership(
        &self,
        actor: &Actor,
        membership: NewMembership,
    ) -> Result<MembershipId, TenancyError> {
        self.tenancy.add_membership(actor, membership).await
    }

    pub async fn remove_member(
        &self,
        actor: &Actor,
        id: MembershipId,
    ) -> Result<CascadeEffects, TenancyError> {
        self.tenancy.remove_member(actor, id).await
    }

    pub async fn set_limit_policy(
        &self,
        actor: &Actor,
        target: LimitTarget,
        policy: Option<LimitPolicy>,
        expected_version: u64,
    ) -> Result<u64, TenancyError> {
        self.tenancy
            .set_limit_policy(actor, target, policy, expected_version)
            .await
    }

    /// The organizations the caller may list.
    pub async fn list_orgs(
        &self,
        actor: &Actor,
        after: Option<OrgId>,
        limit: u32,
    ) -> Result<Vec<OrgRow>, TenancyError> {
        let scope =
            litellm_domain::admin::visible_scope(&actor.subject, AdminResource::Organizations);
        self.admin.list_orgs(&scope, after, limit).await
    }

    /// What a plain member of the team may do with its own objects there, as permission names
    /// (design §8.11.2, OD-19: a read-only, static set). The caller must be able to read the team.
    pub async fn member_permissions(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> Result<BTreeSet<&'static str>, TenancyError> {
        self.readable(actor, AdminResource::Teams, LimitTarget::Team(team))
            .await?;
        let at = self
            .tenancy
            .repo
            .load_target(LimitTarget::Team(team))
            .await
            .map_err(|_| TenancyError::NotFound)?;
        // A placeholder member: only the shape of the role matters, not a person.
        let member = UserId::new(ulid::Ulid::nil());
        let subject = Subject {
            caller: Caller::Session { user: member },
            grants: vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(team),
            }],
        };
        let own = Target {
            owner_user: Some(member),
            ..at
        };
        Ok(litellm_domain::permissions::permissions_of(&subject, &own))
    }
}

flows! {
    /// What the HTTP layer needs from organizations, teams, projects and memberships.
    TenancyFlows for TenancyAdmin<R, A, G, L>,
    impl [R: TenancyRepo + 'static, A: TenancyAdminRepo + TenancyReadRepo + TeamJoinRepo + 'static, G: IdGen + 'static, L: LicenseRepo + 'static]
    where [] {
        fn create_org(&self, actor: &Actor, name: String) -> Result<OrgId, TenancyError>;
        fn create_team(&self, actor: &Actor, team: NewTeam) -> Result<TeamId, TenancyError>;
        fn create_project(&self, actor: &Actor, team: TeamId, name: String) -> Result<ProjectId, TenancyError>;
        fn get_org(&self, actor: &Actor, id: OrgId) -> Result<OrgRow, TenancyError>;
        fn get_team(&self, actor: &Actor, id: TeamId) -> Result<TeamDetail, TenancyError>;
        fn get_project(&self, actor: &Actor, id: ProjectId) -> Result<ProjectRow, TenancyError>;
        fn list_orgs(&self, actor: &Actor, after: Option<OrgId>, limit: u32) -> Result<Vec<OrgRow>, TenancyError>;
        fn list_teams(&self, actor: &Actor, deleted: bool, q: Option<String>, org: Option<OrgId>, after: Option<(String, TeamId)>, limit: u32) -> Result<Vec<TeamRow>, TenancyError>;
        fn list_projects(&self, actor: &Actor, after: Option<ProjectId>, limit: u32) -> Result<Vec<ProjectRow>, TenancyError>;
        fn list_members(&self, actor: &Actor, org: Option<OrgId>, team: Option<TeamId>, after: Option<MembershipId>, limit: u32) -> Result<Vec<MemberRow>, TenancyError>;
        fn list_joinable_teams(&self, actor: &Actor, after: Option<(String, TeamId)>, limit: u32) -> Result<Vec<TeamRow>, TenancyError>;
        fn join_team(&self, actor: &Actor, team: TeamId) -> Result<MembershipId, TenancyError>;
        fn add_team_members_bulk(&self, actor: &Actor, team: TeamId, members: Vec<(UserId, Role)>, idem_key: &str, request: &serde_json::Value) -> Result<serde_json::Value, AdminFailure>;
        fn update_org(&self, actor: &Actor, id: OrgId, expected_version: u64, patch: OrgPatch) -> Result<u64, TenancyError>;
        fn update_team(&self, actor: &Actor, id: TeamId, expected_version: u64, patch: TeamPatch) -> Result<u64, TenancyError>;
        fn update_project(&self, actor: &Actor, id: ProjectId, expected_version: u64, patch: ProjectPatch) -> Result<u64, TenancyError>;
        fn update_member_role(&self, actor: &Actor, id: MembershipId, expected_version: u64, role: Role) -> Result<u64, TenancyError>;
        fn delete_org(&self, actor: &Actor, id: OrgId) -> Result<CascadeEffects, TenancyError>;
        fn delete_team(&self, actor: &Actor, id: TeamId, mode: CascadeMode) -> Result<CascadeEffects, TenancyError>;
        fn delete_project(&self, actor: &Actor, id: ProjectId) -> Result<CascadeEffects, TenancyError>;
        fn add_membership(&self, actor: &Actor, membership: NewMembership) -> Result<MembershipId, TenancyError>;
        fn remove_member(&self, actor: &Actor, id: MembershipId) -> Result<CascadeEffects, TenancyError>;
        fn set_limit_policy(&self, actor: &Actor, target: LimitTarget, policy: Option<LimitPolicy>, expected_version: u64) -> Result<u64, TenancyError>;
        fn member_permissions(&self, actor: &Actor, team: TeamId) -> Result<BTreeSet<&'static str>, TenancyError>;
    }
}
