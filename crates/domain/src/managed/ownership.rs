//! Who may address a managed resource (design §8.18.7.4): the rule of stored Responses (§8.15)
//! applied to resources, with every refusal one `NotFound`.

use crate::responses::{Access, Owner, Viewer, owns_or_administers};
use crate::state::managed_resource::ResourceState;

/// Whether `viewer` may address a resource owned by `owner`. A deleted, orphaned or expired
/// resource does not exist for anyone. A resource that is `deleting` is still addressable here,
/// so that a reference to it can say it is not ready; what a client sees of it is
/// [`client_visible`].
pub fn visible(viewer: &Viewer, owner: &Owner, state: ResourceState, expired: bool) -> Access {
    if expired || matches!(state, ResourceState::Deleted | ResourceState::Orphaned) {
        return Access::NotFound;
    }
    owns_or_administers(viewer, owner)
}

/// Whether a resource in `state` shows in a client's GET and list: deleting resources are hidden
/// the moment the delete is accepted.
pub fn client_visible(state: ResourceState) -> bool {
    matches!(state, ResourceState::Creating | ResourceState::Active)
}

/// What a reference to an addressable resource finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Usable,
    /// `creating` or `deleting`: the request is answered 409 `resource_not_ready`.
    NotReady,
    Gone,
}

pub fn reference_reach(state: ResourceState) -> Reach {
    match state {
        ResourceState::Active => Reach::Usable,
        ResourceState::Creating | ResourceState::Deleting => Reach::NotReady,
        ResourceState::Deleted | ResourceState::Orphaned => Reach::Gone,
    }
}
