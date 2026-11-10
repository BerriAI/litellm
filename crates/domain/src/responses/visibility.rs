//! Two-layer visibility of a stored Response (design §8.15): same team, and the creator (the same
//! service account for service-account-owned keys, so rotation keeps access) or an admin of that
//! team, its organization or the platform. Every other case is one indistinguishable `NotFound`.

use jiff::Timestamp;

use crate::authz::{Role, RoleGrant, RoleScope};
use crate::ids::{OrgId, ServiceAccountId, TeamId, UserId};
use crate::state::response::ResponseState;

/// The caller behind a request: the key's team and principal plus the roles granted to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Viewer {
    pub org: OrgId,
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
    pub grants: Vec<RoleGrant>,
}

/// Who created a stored Response: exactly one of `user` and `service_account` is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Owner {
    pub org: OrgId,
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
}

/// The only two answers a visibility check gives; no variant says why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Granted,
    NotFound,
}

/// The state a reader sees. A deletion wins over an expiry. Generation in flight is exempt from
/// expiry: retention only governs stored terminal resources.
pub fn effective_state(
    stored: ResponseState,
    deleted_at: Option<Timestamp>,
    expires_at: Timestamp,
    now: Timestamp,
) -> ResponseState {
    if deleted_at.is_some() || stored == ResponseState::Deleted {
        return ResponseState::Deleted;
    }
    let generating = matches!(stored, ResponseState::Queued | ResponseState::InProgress);
    if !generating && expires_at <= now {
        return ResponseState::Expired;
    }
    stored
}

/// Whether `viewer` may address a resource owned by `owner` in `state` (an [`effective_state`]).
/// An authorized viewer of a resource still generating is `Granted`: the caller answers with the
/// partial output or the "not finished" error.
pub fn can_access(viewer: &Viewer, owner: &Owner, state: ResponseState) -> Access {
    if matches!(state, ResponseState::Deleted | ResponseState::Expired) {
        return Access::NotFound;
    }
    owns_or_administers(viewer, owner)
}

/// The ownership rule alone, shared by every stored resource: same team, and the creator or an
/// admin of that team, its organization or the platform.
pub fn owns_or_administers(viewer: &Viewer, owner: &Owner) -> Access {
    if viewer.team != owner.team || viewer.org != owner.org {
        return Access::NotFound;
    }
    if is_creator(viewer, owner) || is_admin(viewer, owner) {
        Access::Granted
    } else {
        Access::NotFound
    }
}

fn is_creator(viewer: &Viewer, owner: &Owner) -> bool {
    let same_user = owner.user.is_some() && viewer.user == owner.user;
    let same_service_account =
        owner.service_account.is_some() && viewer.service_account == owner.service_account;
    same_user || same_service_account
}

fn is_admin(viewer: &Viewer, owner: &Owner) -> bool {
    viewer
        .grants
        .iter()
        .any(|grant| match (grant.role, grant.scope) {
            (Role::TeamAdmin, RoleScope::Team(team)) => team == owner.team,
            (Role::OrgAdmin, RoleScope::Org(org)) => org == owner.org,
            (Role::PlatformAdmin, RoleScope::Platform) => true,
            _ => false,
        })
}
