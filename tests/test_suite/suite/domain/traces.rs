//! The rules of the built-in trace reads (plan P9 Task 53b).

use std::collections::BTreeSet;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::admin::VisibleScope;
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId, UserId};
use litellm_domain::platform::traces::{
    PAGE_DEFAULT, PAGE_MAX, TraceScope, Window, WindowError, page_size, retention_window, scope_of,
    window,
};
use ulid::Ulid;

fn session(user: UserId, grants: &[(Role, RoleScope)]) -> Subject {
    Subject {
        caller: Caller::Session { user },
        grants: grants
            .iter()
            .map(|(role, scope)| RoleGrant {
                role: *role,
                scope: *scope,
            })
            .collect(),
    }
}

#[test]
fn platform_roles_read_all_others_read_owned_only() {
    let user = UserId::new(Ulid::new());
    for role in [Role::PlatformAdmin, Role::PlatformViewer] {
        assert_eq!(
            scope_of(&session(user, &[(role, RoleScope::Platform)])),
            TraceScope::All,
            "{role:?}"
        );
    }
    let team = TeamId::new(Ulid::new());
    let member = scope_of(&session(user, &[(Role::Member, RoleScope::Team(team))]));
    let TraceScope::Owned {
        visible,
        user: owner,
        key,
    } = member
    else {
        panic!("a member does not read every trace");
    };
    assert_eq!(owner, Some(user));
    assert_eq!(key, None);
    assert_ne!(visible, VisibleScope::Platform);
}

#[test]
fn owned_scope_includes_readable_teams_and_never_other_users_traces() {
    let user = UserId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let other_team = TeamId::new(Ulid::new());
    let org = OrgId::new(Ulid::new());
    let admin = scope_of(&session(user, &[(Role::TeamAdmin, RoleScope::Team(team))]));
    let TraceScope::Owned { visible, .. } = admin else {
        panic!("a team administrator does not read every trace");
    };
    assert_eq!(visible, VisibleScope::Teams(BTreeSet::from([team])));
    assert!(
        !matches!(&visible, VisibleScope::Teams(t) if t.contains(&other_team)),
        "another team is outside the scope"
    );
    let org_admin = scope_of(&session(user, &[(Role::OrgAdmin, RoleScope::Org(org))]));
    assert!(matches!(
        org_admin,
        TraceScope::Owned { visible: VisibleScope::Orgs(ref o), .. } if o.contains(&org)
    ));
    // A caller with no role still owns its own rows, and nothing else.
    let nobody = scope_of(&session(user, &[]));
    assert_eq!(
        nobody,
        TraceScope::Owned {
            visible: VisibleScope::Nothing,
            user: Some(user),
            key: None
        }
    );
}

#[test]
fn a_key_without_the_admin_read_scope_sees_only_its_own_rows_even_for_a_platform_admin() {
    let user = UserId::new(Ulid::new());
    let key = ApiKeyId::new(Ulid::new());
    let grants = vec![RoleGrant {
        role: Role::PlatformAdmin,
        scope: RoleScope::Platform,
    }];
    let inference_only = Subject {
        caller: Caller::Key {
            key,
            owner_user: Some(user),
            scopes: BTreeSet::from([KeyScope::Inference]),
        },
        grants: grants.clone(),
    };
    assert_eq!(
        scope_of(&inference_only),
        TraceScope::Owned {
            visible: VisibleScope::Nothing,
            user: Some(user),
            key: Some(key)
        }
    );
    let admin_read = Subject {
        caller: Caller::Key {
            key,
            owner_user: Some(user),
            scopes: BTreeSet::from([KeyScope::AdminRead]),
        },
        grants,
    };
    assert_eq!(scope_of(&admin_read), TraceScope::All);
}

fn at(day: i64) -> Timestamp {
    Timestamp::from_second(1_800_000_000)
        .unwrap()
        .checked_add(SignedDuration::from_hours(24 * day))
        .unwrap()
}

#[test]
fn window_never_reaches_before_the_retention_and_defaults_to_24h() {
    let now = at(0);
    let default = window(now, None, None, 30).unwrap();
    assert_eq!(default.to, now);
    assert_eq!(
        default.from,
        now.checked_sub(SignedDuration::from_hours(24)).unwrap()
    );
    // A start before the retention is cut to it.
    let cut = window(now, Some(at(-20)), None, 7).unwrap();
    assert_eq!(cut.from, at(-7));
    // A window that ends before the retention starts is empty, not silently widened.
    assert_eq!(
        window(now, Some(at(-20)), Some(at(-10)), 7),
        Err(WindowError::Empty)
    );
    assert_eq!(
        window(now, Some(at(-1)), Some(at(-1)), 30),
        Err(WindowError::Empty)
    );
    assert_eq!(
        window(now, Some(at(-40)), Some(at(0)), 90),
        Err(WindowError::TooWide)
    );
    assert!(window(now, Some(at(-31)), Some(at(0)), 90).is_ok());
    let lookup = retention_window(now, 30);
    assert_eq!(lookup.from, at(-30));
    assert!(lookup.to > now);
    let Window { from, to } = lookup;
    assert!(from < to);
}

#[test]
fn page_size_and_cursor_are_bounded() {
    assert_eq!(page_size(None), Ok(PAGE_DEFAULT));
    assert_eq!(page_size(Some(1)), Ok(1));
    assert_eq!(page_size(Some(PAGE_MAX)), Ok(PAGE_MAX));
    assert!(page_size(Some(0)).is_err());
    assert!(page_size(Some(PAGE_MAX + 1)).is_err());
}
