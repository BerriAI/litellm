//! IdP role mapping and its ceiling chain `mapping.role ≤ provider.max_role ≤ creator`
//! (§8.21.6). Every role comparison goes through `authz::role_ceiling_allows`.

use std::collections::BTreeSet;

use crate::{
    authz::{Role, RoleGrant, RoleScope, Target, role_ceiling_allows},
    identity::{login::VerifiedAssertion, provider::ProviderScope},
    ids::{OrgId, RoleMappingId, TeamId},
    license::gate::IdpGate,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MappingMatch {
    Group(String),
    ClaimValue { claim: String, value: String },
    ScimGroup(String),
}

impl MappingMatch {
    /// Group and SCIM-group mappings match the assertion's groups (IdP groups for SSO, the
    /// user's SCIM groups for a SCIM push); exact, case-sensitive.
    fn matches(&self, a: &VerifiedAssertion) -> bool {
        match self {
            MappingMatch::Group(g) | MappingMatch::ScimGroup(g) => a.groups.contains(g),
            MappingMatch::ClaimValue { claim, value } => {
                a.claims.get(claim).is_some_and(|vs| vs.contains(value))
            }
        }
    }
}

/// What a mapping grants. The `OrgId` of `Team` must be the `teams.org_id` the repository loaded by
/// that team id (E-T5-1 ①), never an org from the request or the stored mapping: requests and
/// `idp_role_mappings` carry only the team id, and every org comparison here trusts this value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MappingTarget {
    Platform(Role),
    Org(OrgId, Role),
    Team(OrgId, TeamId, Role),
}

pub type GrantTarget = MappingTarget;

impl MappingTarget {
    pub fn role(&self) -> Role {
        match self {
            MappingTarget::Platform(r)
            | MappingTarget::Org(_, r)
            | MappingTarget::Team(_, _, r) => *r,
        }
    }

    pub fn org(&self) -> Option<OrgId> {
        match self {
            MappingTarget::Platform(_) => None,
            MappingTarget::Org(o, _) | MappingTarget::Team(o, _, _) => Some(*o),
        }
    }

    fn team(&self) -> Option<TeamId> {
        match self {
            MappingTarget::Team(_, t, _) => Some(*t),
            MappingTarget::Platform(_) | MappingTarget::Org(_, _) => None,
        }
    }

    /// The authz location the role is granted at.
    fn at(&self) -> Target {
        Target {
            org: self.org(),
            team: self.team(),
            ..Target::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleMapping {
    pub id: RoleMappingId,
    pub match_: MappingMatch,
    pub target: MappingTarget,
    pub confirm_platform_role: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum MappingError {
    #[error("the mapped role is above the provider's max_role")]
    AboveProviderMax,
    #[error("the role is above what the creator may grant")]
    AboveCreator,
    #[error("an organization provider cannot map platform roles")]
    OrgProviderPlatformRole,
    #[error("an organization provider can only map into its own organization")]
    OrgProviderOtherOrg,
    #[error("billing_admin cannot be granted through an identity provider")]
    BillingAdminNotMappable,
    #[error("a platform role mapping needs confirm_platform_role")]
    PlatformRoleNeedsConfirmation,
    #[error("an organization provider's max_role cannot exceed org_admin")]
    OrgMaxAboveOrgAdmin,
    #[error("the role cannot be held at the mapping target's level")]
    RoleDoesNotFitTarget,
}

const PLATFORM_ADMIN: RoleGrant = RoleGrant {
    role: Role::PlatformAdmin,
    scope: RoleScope::Platform,
};

/// Provider write check (`provider.max_role ≤ creator`): the creator must hold the top role of
/// the provider's scope — platform_admin for a platform provider, org_admin of that organization
/// for an organization provider, whose `max_role` is capped at org_admin.
pub fn max_role_allowed(
    provider_scope: ProviderScope,
    provider_max_role: Role,
    creator_grants: &[RoleGrant],
) -> Result<(), MappingError> {
    if provider_max_role == Role::BillingAdmin {
        return Err(MappingError::BillingAdminNotMappable);
    }
    let (top, at) = match provider_scope {
        ProviderScope::Platform => (Role::PlatformAdmin, Target::default()),
        ProviderScope::Org(org) => {
            if matches!(
                provider_max_role,
                Role::PlatformAdmin | Role::PlatformViewer
            ) {
                return Err(MappingError::OrgMaxAboveOrgAdmin);
            }
            let at = Target {
                org: Some(org),
                ..Target::default()
            };
            (Role::OrgAdmin, at)
        }
    };
    if role_ceiling_allows(creator_grants, top, &at) {
        Ok(())
    } else {
        Err(MappingError::AboveCreator)
    }
}

/// Mapping write check: the full chain with the creator's current grants (from the DB). `target`
/// is DB-loaded like `authz::role_ceiling_allows`'s `at`: a team target's org comes from
/// `teams.org_id`, so an organization provider cannot reach another organization's team.
pub fn mapping_write_allowed(
    target: &MappingTarget,
    provider_scope: ProviderScope,
    provider_max_role: Role,
    creator_grants: &[RoleGrant],
    confirm: bool,
) -> Result<(), MappingError> {
    within_provider(target, provider_scope, provider_max_role, confirm)?;
    max_role_allowed(provider_scope, provider_max_role, creator_grants)?;
    if role_ceiling_allows(creator_grants, target.role(), &target.at()) {
        Ok(())
    } else {
        Err(MappingError::AboveCreator)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EffectiveGrants {
    pub grants: BTreeSet<GrantTarget>,
    /// Matching mappings the provider no longer allows (e.g. its `max_role` was lowered after
    /// the write), in mapping order.
    pub dropped: Vec<(RoleMappingId, MappingError)>,
}

/// The grants an assertion earns. Each matching mapping is re-checked against the provider's
/// current scope and `max_role`, including the organization of its target (loaded from
/// `teams.org_id` at evaluation time); an unmapped user gets no grant, only a login (§8.1).
pub fn effective_grants(
    mappings: &[RoleMapping],
    assertion: &VerifiedAssertion,
    provider_scope: ProviderScope,
    provider_max_role: Role,
) -> EffectiveGrants {
    mappings
        .iter()
        .filter(|m| m.match_.matches(assertion))
        .fold(EffectiveGrants::default(), |mut acc, m| {
            match within_provider(
                &m.target,
                provider_scope,
                provider_max_role,
                m.confirm_platform_role,
            ) {
                Ok(()) => {
                    acc.grants.insert(m.target);
                }
                Err(e) => acc.dropped.push((m.id, e)),
            }
            acc
        })
}

/// Every link of the chain that does not involve the creator; run at write and at evaluation.
fn within_provider(
    target: &MappingTarget,
    provider_scope: ProviderScope,
    provider_max_role: Role,
    confirm: bool,
) -> Result<(), MappingError> {
    if target.role() == Role::BillingAdmin || provider_max_role == Role::BillingAdmin {
        return Err(MappingError::BillingAdminNotMappable);
    }
    // platform_admin outranks every role, so its ceiling refuses only a role that does not fit
    // the target's level.
    if !role_ceiling_allows(&[PLATFORM_ADMIN], target.role(), &target.at()) {
        return Err(MappingError::RoleDoesNotFitTarget);
    }
    if let ProviderScope::Org(own) = provider_scope {
        if matches!(
            provider_max_role,
            Role::PlatformAdmin | Role::PlatformViewer
        ) {
            return Err(MappingError::OrgMaxAboveOrgAdmin);
        }
        match target.org() {
            None => return Err(MappingError::OrgProviderPlatformRole),
            Some(org) if org != own => return Err(MappingError::OrgProviderOtherOrg),
            Some(_) => {}
        }
    }
    if matches!(target, MappingTarget::Platform(_)) && !confirm {
        return Err(MappingError::PlatformRoleNeedsConfirmation);
    }
    if within_max(target, provider_max_role) {
        Ok(())
    } else {
        Err(MappingError::AboveProviderMax)
    }
}

/// `target.role ≤ max_role`, judged as if the provider held `max_role` at the target's own
/// level: a team-level ceiling never reaches an organization target, and a project-level one
/// reaches no mapping target.
fn within_max(target: &MappingTarget, max_role: Role) -> bool {
    let scope = match max_role {
        Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin => {
            Some(RoleScope::Platform)
        }
        Role::OrgAdmin => target.org().map(RoleScope::Org),
        Role::TeamAdmin | Role::Member | Role::Viewer => target.team().map(RoleScope::Team),
        Role::ProjectAdmin => None,
    };
    target.role() == max_role
        || scope.is_some_and(|scope| {
            role_ceiling_allows(
                &[RoleGrant {
                    role: max_role,
                    scope,
                }],
                target.role(),
                &target.at(),
            )
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoleSync {
    Sync,
    JitOnly,
}

persisted_names!(RoleSync, name, {
    Sync => "sync",
    JitOnly => "jit_only",
});

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RoleDiff {
    pub add: Vec<GrantTarget>,
    pub remove: Vec<GrantTarget>,
}

/// Changes to the grants this provider made (`granted_by_provider_id`); manual grants are never
/// in `current_from_provider`. `jit_only` grants once, at the first login, and never removes.
pub fn sync_diff(
    current_from_provider: &BTreeSet<GrantTarget>,
    desired: &BTreeSet<GrantTarget>,
    mode: RoleSync,
    first_login: bool,
) -> RoleDiff {
    let add = || desired.difference(current_from_provider).copied().collect();
    match (mode, first_login) {
        (RoleSync::Sync, _) => RoleDiff {
            add: add(),
            remove: current_from_provider.difference(desired).copied().collect(),
        },
        (RoleSync::JitOnly, true) => RoleDiff {
            add: add(),
            remove: Vec::new(),
        },
        (RoleSync::JitOnly, false) => RoleDiff::default(),
    }
}

/// The license view of a provider's role reach (§8.17.5): rank 0 is the highest role, so a
/// higher `max_role` or one more mapping widens the configuration.
pub fn idp_gate(enabled: bool, mappings: BTreeSet<String>, max_role: Role) -> IdpGate {
    let max_role_rank = match max_role {
        Role::PlatformAdmin => 0,
        Role::PlatformViewer => 1,
        Role::OrgAdmin => 2,
        Role::TeamAdmin => 3,
        Role::ProjectAdmin => 4,
        Role::Member => 5,
        Role::Viewer => 6,
        Role::BillingAdmin => 7,
    };
    IdpGate {
        enabled,
        mappings,
        max_role_rank,
    }
}
