use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::ids::{OrgId, ServiceAccountId, TeamId, UserId};
use litellm_domain::managed::ownership::{Reach, client_visible, reference_reach, visible};
use litellm_domain::responses::{Access, Owner, Viewer, can_access};
use litellm_domain::state::managed_resource::ResourceState;
use litellm_domain::state::response::ResponseState;
use ulid::Ulid;

struct Scene {
    org: OrgId,
    team: TeamId,
    creator: UserId,
}

impl Scene {
    fn new() -> Scene {
        Scene {
            org: OrgId::new(Ulid::new()),
            team: TeamId::new(Ulid::new()),
            creator: UserId::new(Ulid::new()),
        }
    }

    fn owner(&self) -> Owner {
        Owner {
            org: self.org,
            team: self.team,
            user: Some(self.creator),
            service_account: None,
        }
    }

    fn viewer(&self, user: UserId, grants: Vec<RoleGrant>) -> Viewer {
        Viewer {
            org: self.org,
            team: self.team,
            user: Some(user),
            service_account: None,
            grants,
        }
    }
}

#[test]
fn ownership_matches_response_rule_and_is_one_function() {
    let s = Scene::new();
    let peer = UserId::new(Ulid::new());
    let admin = vec![RoleGrant {
        role: Role::TeamAdmin,
        scope: RoleScope::Team(s.team),
    }];
    let foreign_admin = vec![RoleGrant {
        role: Role::TeamAdmin,
        scope: RoleScope::Team(TeamId::new(Ulid::new())),
    }];
    let other_team = Viewer {
        team: TeamId::new(Ulid::new()),
        ..s.viewer(s.creator, vec![])
    };
    let cases = [
        (s.viewer(s.creator, vec![]), Access::Granted),
        (s.viewer(peer, vec![]), Access::NotFound),
        (s.viewer(peer, admin), Access::Granted),
        (s.viewer(peer, foreign_admin), Access::NotFound),
        (other_team, Access::NotFound),
    ];
    for (viewer, want) in cases {
        assert_eq!(
            visible(&viewer, &s.owner(), ResourceState::Active, false),
            want
        );
        assert_eq!(
            can_access(&viewer, &s.owner(), ResponseState::Completed),
            want
        );
    }
}

#[test]
fn a_service_account_keeps_its_resources_across_key_rotation() {
    let s = Scene::new();
    let account = ServiceAccountId::new(Ulid::new());
    let owner = Owner {
        user: None,
        service_account: Some(account),
        ..s.owner()
    };
    let rotated = Viewer {
        user: None,
        service_account: Some(account),
        ..s.viewer(s.creator, vec![])
    };
    assert_eq!(
        visible(&rotated, &owner, ResourceState::Active, false),
        Access::Granted
    );
    let other = Viewer {
        service_account: Some(ServiceAccountId::new(Ulid::new())),
        ..rotated
    };
    assert_eq!(
        visible(&other, &owner, ResourceState::Active, false),
        Access::NotFound
    );
}

#[test]
fn gone_expired_and_orphaned_resources_do_not_exist_for_their_owner() {
    let s = Scene::new();
    let owner_view = s.viewer(s.creator, vec![]);
    for (state, expired, want) in [
        (ResourceState::Creating, false, Access::Granted),
        (ResourceState::Active, false, Access::Granted),
        (ResourceState::Deleting, false, Access::Granted),
        (ResourceState::Deleted, false, Access::NotFound),
        (ResourceState::Orphaned, false, Access::NotFound),
        (ResourceState::Active, true, Access::NotFound),
    ] {
        assert_eq!(
            visible(&owner_view, &s.owner(), state, expired),
            want,
            "{state:?} expired={expired}"
        );
    }
}

#[test]
fn clients_see_creating_and_active_references_need_active() {
    for (state, shown, reach) in [
        (ResourceState::Creating, true, Reach::NotReady),
        (ResourceState::Active, true, Reach::Usable),
        (ResourceState::Deleting, false, Reach::NotReady),
        (ResourceState::Deleted, false, Reach::Gone),
        (ResourceState::Orphaned, false, Reach::Gone),
    ] {
        assert_eq!(client_visible(state), shown, "{state:?}");
        assert_eq!(reference_reach(state), reach, "{state:?}");
    }
}
