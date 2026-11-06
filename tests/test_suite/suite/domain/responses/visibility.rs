use std::str::FromStr;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::ids::{OrgId, ResponseId, ServiceAccountId, TeamId, UserId};
use litellm_domain::responses::{Access, ItemHash, Owner, Viewer, can_access, effective_state};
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

fn grant(role: Role, scope: RoleScope) -> RoleGrant {
    RoleGrant { role, scope }
}

fn at(second: i64) -> Timestamp {
    Timestamp::from_second(second).unwrap()
}

#[test]
fn visibility_matrix_is_uniform_404() {
    let s = Scene::new();
    let other_user = UserId::new(Ulid::new());
    let other_team = TeamId::new(Ulid::new());
    let now = at(1_800_000_000);
    let future = at(1_800_000_000 + 3600);
    let past = at(1_800_000_000 - 3600);

    let cross_team = Viewer {
        team: other_team,
        ..s.viewer(s.creator, vec![])
    };
    let cross_org = Viewer {
        org: OrgId::new(Ulid::new()),
        ..s.viewer(s.creator, vec![])
    };
    let rows: Vec<(&str, Viewer, ResponseState)> = vec![
        (
            "same team other member",
            s.viewer(other_user, vec![]),
            ResponseState::Completed,
        ),
        ("cross team", cross_team, ResponseState::Completed),
        ("cross org", cross_org, ResponseState::Completed),
        (
            "deleted",
            s.viewer(s.creator, vec![]),
            effective_state(ResponseState::Completed, Some(past), future, now),
        ),
        (
            "expired",
            s.viewer(s.creator, vec![]),
            effective_state(ResponseState::Completed, None, past, now),
        ),
        (
            "generating, not authorized",
            s.viewer(other_user, vec![]),
            ResponseState::InProgress,
        ),
        (
            "admin of another team",
            s.viewer(
                other_user,
                vec![grant(Role::TeamAdmin, RoleScope::Team(other_team))],
            ),
            ResponseState::Completed,
        ),
    ];
    for (name, viewer, state) in rows {
        assert_eq!(
            can_access(&viewer, &s.owner(), state),
            Access::NotFound,
            "{name}"
        );
    }
    assert_eq!(
        can_access(
            &s.viewer(s.creator, vec![]),
            &s.owner(),
            ResponseState::Completed
        ),
        Access::Granted
    );
}

#[test]
fn authorized_viewer_of_generating_response_is_granted() {
    let s = Scene::new();
    for state in [ResponseState::Queued, ResponseState::InProgress] {
        assert_eq!(
            can_access(&s.viewer(s.creator, vec![]), &s.owner(), state),
            Access::Granted,
            "{state:?}"
        );
    }
}

#[test]
fn team_admin_reads_all_team_responses() {
    let s = Scene::new();
    let admin = s.viewer(
        UserId::new(Ulid::new()),
        vec![grant(Role::TeamAdmin, RoleScope::Team(s.team))],
    );
    for state in [
        ResponseState::Completed,
        ResponseState::Failed,
        ResponseState::Incomplete,
        ResponseState::Cancelled,
    ] {
        assert_eq!(can_access(&admin, &s.owner(), state), Access::Granted);
    }
    let member = s.viewer(
        UserId::new(Ulid::new()),
        vec![grant(Role::Member, RoleScope::Team(s.team))],
    );
    assert_eq!(
        can_access(&member, &s.owner(), ResponseState::Completed),
        Access::NotFound
    );
}

#[test]
fn org_admin_and_platform_admin_follow_scope() {
    let s = Scene::new();
    let stranger = UserId::new(Ulid::new());
    let state = ResponseState::Completed;

    let org_admin = s.viewer(stranger, vec![grant(Role::OrgAdmin, RoleScope::Org(s.org))]);
    assert_eq!(can_access(&org_admin, &s.owner(), state), Access::Granted);

    let other_org_admin = s.viewer(
        stranger,
        vec![grant(
            Role::OrgAdmin,
            RoleScope::Org(OrgId::new(Ulid::new())),
        )],
    );
    assert_eq!(
        can_access(&other_org_admin, &s.owner(), state),
        Access::NotFound
    );

    let platform = s.viewer(
        stranger,
        vec![grant(Role::PlatformAdmin, RoleScope::Platform)],
    );
    assert_eq!(can_access(&platform, &s.owner(), state), Access::Granted);

    let viewer_only = s.viewer(
        stranger,
        vec![grant(Role::PlatformViewer, RoleScope::Platform)],
    );
    assert_eq!(
        can_access(&viewer_only, &s.owner(), state),
        Access::NotFound
    );

    let foreign_team = Viewer {
        team: TeamId::new(Ulid::new()),
        ..platform
    };
    assert_eq!(
        can_access(&foreign_team, &s.owner(), state),
        Access::NotFound,
        "the first layer is the same team, whatever the roles"
    );
}

#[test]
fn service_account_owner_survives_key_rotation() {
    let s = Scene::new();
    let sa = ServiceAccountId::new(Ulid::new());
    let owner = Owner {
        user: None,
        service_account: Some(sa),
        ..s.owner()
    };
    let rotated_key_caller = Viewer {
        user: None,
        service_account: Some(sa),
        ..s.viewer(s.creator, vec![])
    };
    assert_eq!(
        can_access(&rotated_key_caller, &owner, ResponseState::Completed),
        Access::Granted
    );

    let other_sa = Viewer {
        service_account: Some(ServiceAccountId::new(Ulid::new())),
        ..rotated_key_caller.clone()
    };
    assert_eq!(
        can_access(&other_sa, &owner, ResponseState::Completed),
        Access::NotFound
    );

    let user_creator = s.viewer(s.creator, vec![]);
    assert_eq!(
        can_access(&user_creator, &owner, ResponseState::Completed),
        Access::NotFound,
        "a user is not the service account that owns the response"
    );

    let absent_principals = Viewer {
        user: None,
        service_account: None,
        ..rotated_key_caller
    };
    let userless_owner = Owner {
        user: None,
        service_account: None,
        ..owner
    };
    assert_eq!(
        can_access(
            &absent_principals,
            &userless_owner,
            ResponseState::Completed
        ),
        Access::NotFound,
        "two missing principals never match"
    );
}

#[test]
fn effective_state_prefers_deleted_over_expired() {
    let now = at(1_800_000_000);
    let past = at(1_800_000_000 - 10);
    assert_eq!(
        effective_state(ResponseState::Completed, Some(past), past, now),
        ResponseState::Deleted
    );
    assert_eq!(
        effective_state(ResponseState::Completed, None, past, now),
        ResponseState::Expired
    );
}

#[test]
fn effective_state_expires_at_the_boundary_and_spares_generation() {
    let now = at(1_800_000_000);
    assert_eq!(
        effective_state(ResponseState::Completed, None, now, now),
        ResponseState::Expired
    );
    assert_eq!(
        effective_state(
            ResponseState::Completed,
            None,
            now.checked_add(SignedDuration::from_secs(1)).unwrap(),
            now
        ),
        ResponseState::Completed
    );
    for generating in [ResponseState::Queued, ResponseState::InProgress] {
        assert_eq!(
            effective_state(generating, None, at(0), now),
            generating,
            "retention never expires a resource that is still generating"
        );
    }
    assert_eq!(
        effective_state(ResponseState::Queued, Some(at(1)), at(0), now),
        ResponseState::Deleted
    );
}

#[test]
fn item_hash_is_content_addressed_and_roundtrips_as_hex() {
    let a = ItemHash::of(b"item a");
    assert_eq!(a, ItemHash::of(b"item a"));
    assert_ne!(a, ItemHash::of(b"item b"));
    let text = a.to_string();
    assert_eq!(text.len(), 64);
    assert_eq!(ItemHash::from_str(&text), Ok(a));
    assert_eq!(serde_json::to_value(a).unwrap(), serde_json::json!(text));
    assert_eq!(
        serde_json::from_value::<ItemHash>(serde_json::json!(text)).unwrap(),
        a
    );
    for bad in [
        String::new(),
        "abcd".to_owned(),
        "z".repeat(64),
        "a".repeat(62),
    ] {
        assert!(ItemHash::from_str(&bad).is_err(), "{bad}");
    }
}

#[test]
fn legacy_provider_ids_are_not_response_ids() {
    assert!(ResponseId::from_str("resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b").is_err());
    assert!(ResponseId::from_str("chatcmpl-abc").is_err());
}
