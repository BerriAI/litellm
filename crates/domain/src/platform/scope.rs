//! Ownership of platform resources (§8.23, common conventions): a resource is global
//! (`owner_org = None`) or private to one organization.

use crate::authz::Role;
use crate::ids::OrgId;

/// Who a resource belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Visibility {
    Global,
    Org(OrgId),
}

impl Visibility {
    pub fn of(owner: Option<OrgId>) -> Visibility {
        owner.map_or(Visibility::Global, Visibility::Org)
    }
}

/// Whether a caller of `caller_org` can see a resource: an organization's private resource only
/// to that organization, a global resource only when it was granted to the caller.
pub fn visible_to(owner: Option<OrgId>, caller_org: OrgId, granted: bool) -> bool {
    match Visibility::of(owner) {
        Visibility::Global => granted,
        Visibility::Org(org) => org == caller_org,
    }
}

/// Whether a caller holding `role` (scoped to `caller_org` when it is an org role) can write a
/// resource: a global one only a platform_admin, a private one only its own organization's
/// org_admin.
pub fn writable_by(owner: Option<OrgId>, role: &Role, caller_org: OrgId) -> bool {
    match Visibility::of(owner) {
        Visibility::Global => matches!(role, Role::PlatformAdmin),
        Visibility::Org(org) => matches!(role, Role::OrgAdmin) && org == caller_org,
    }
}
