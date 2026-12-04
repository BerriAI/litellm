//! Users, ServiceAccounts and their guards (plan P10 Task 9; design §6.1, §8.11.2; Review Focus
//! 10) over real PostgreSQL.

use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::ids::UserId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{
    BulkFailure, ConflictKind, NewServiceAccount, NewUser, ServiceAccountPatch, TenancyError,
    UserFilter, UserPatch,
};

use super::rig::{BULK_MAX, actor, rig};

fn email_patch(email: &str) -> UserPatch {
    UserPatch {
        email: Some(email.to_owned()),
        ..UserPatch::default()
    }
}

fn plain(email: &str) -> NewUser {
    NewUser {
        email: email.to_owned(),
        platform_role: None,
    }
}

#[tokio::test]
async fn org_admin_cannot_modify_platform_or_multi_org_users() {
    let rig = rig("users_org_admin_refused").await;
    let boss_user = rig
        .member("boss@example.test", Role::OrgAdmin, rig.org_a, None)
        .await;
    let boss = actor(boss_user, Role::OrgAdmin, RoleScope::Org(rig.org_a));
    // A user in two organizations is beyond one organization's administrator.
    let both = rig
        .member(
            "both@example.test",
            Role::Member,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    rig.tenancy
        .add_membership(
            &rig.root,
            litellm_ports::tenancy::NewMembership {
                user: both,
                org: rig.org_b,
                team: Some(rig.team_b),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let version = rig.user_version(both).await;
    assert_eq!(
        rig.users
            .update_user(&boss, both, version, email_patch("new@example.test"))
            .await,
        Err(TenancyError::Forbidden)
    );
    // A platform administrator who also sits in the organization outranks it.
    let platform = rig
        .tenancy
        .create_user(
            &rig.root,
            NewUser {
                email: "pa@example.test".into(),
                platform_role: Some(Role::PlatformAdmin),
            },
        )
        .await
        .unwrap();
    rig.tenancy
        .add_membership(
            &rig.root,
            litellm_ports::tenancy::NewMembership {
                user: platform,
                org: rig.org_a,
                team: Some(rig.team_a),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let version = rig.user_version(platform).await;
    assert_eq!(
        rig.users
            .update_user(&boss, platform, version, email_patch("x@example.test"))
            .await,
        Err(TenancyError::RoleAboveActor)
    );
    // Nor may it grant a platform role.
    let only_a = rig
        .member(
            "only-a@example.test",
            Role::Member,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    let version = rig.user_version(only_a).await;
    let promote = UserPatch {
        platform_role: Some(Some(Role::PlatformViewer)),
        ..UserPatch::default()
    };
    assert_eq!(
        rig.users.update_user(&boss, only_a, version, promote).await,
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn org_admin_can_modify_a_user_only_in_this_org() {
    let rig = rig("users_org_admin_allowed").await;
    let boss_user = rig
        .member("boss@example.test", Role::OrgAdmin, rig.org_a, None)
        .await;
    let boss = actor(boss_user, Role::OrgAdmin, RoleScope::Org(rig.org_a));
    let only_a = rig
        .member(
            "only-a@example.test",
            Role::Member,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    let before = rig.org_revision(rig.org_a).await;
    let version = rig.user_version(only_a).await;
    let new_version = rig
        .users
        .update_user(&boss, only_a, version, email_patch("renamed@example.test"))
        .await
        .unwrap();
    assert_eq!(new_version, version + 1);
    assert!(rig.org_revision(rig.org_a).await > before);
    // A stale version is a conflict.
    assert!(matches!(
        rig.users
            .update_user(&boss, only_a, version, email_patch("again@example.test"))
            .await,
        Err(TenancyError::Conflict(_))
    ));
    // The organization's administrator lists its users, not another organization's.
    let other = rig
        .member(
            "other@example.test",
            Role::Member,
            rig.org_b,
            Some(rig.team_b),
        )
        .await;
    let listed = rig
        .users
        .list_users(&boss, UserFilter::default(), None, 100)
        .await
        .unwrap();
    assert!(listed.iter().any(|u| u.id == only_a));
    assert!(listed.iter().all(|u| u.id != other));
    assert_eq!(
        rig.users.get_user(&boss, other).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn last_platform_admin_cannot_be_removed_or_disabled() {
    let rig = rig("users_last_admin").await;
    let conflict = || TenancyError::CascadeConflict {
        kind: ConflictKind::LastPlatformAdmin,
        count: 1,
    };
    // Disabling.
    assert_eq!(
        rig.tenancy.disable_user(&rig.root, rig.root_user).await,
        Err(conflict())
    );
    // Deleting goes through the same cascade.
    assert_eq!(
        rig.users
            .delete_user(&rig.root, rig.root_user)
            .await
            .map(|_| ()),
        Err(conflict())
    );
    // Demoting.
    let version = rig.user_version(rig.root_user).await;
    let demote = UserPatch {
        platform_role: Some(Some(Role::PlatformViewer)),
        ..UserPatch::default()
    };
    assert_eq!(
        rig.users
            .update_user(&rig.root, rig.root_user, version, demote.clone())
            .await,
        Err(conflict())
    );
    // With a second administrator the first can go.
    rig.tenancy
        .create_user(
            &rig.root,
            NewUser {
                email: "second@example.test".into(),
                platform_role: Some(Role::PlatformAdmin),
            },
        )
        .await
        .unwrap();
    rig.users
        .update_user(&rig.root, rig.root_user, version, demote)
        .await
        .unwrap();
}

#[tokio::test]
async fn bulk_create_is_one_transaction_with_per_item_results() {
    let rig = rig("users_bulk_create").await;
    let ids = rig
        .users
        .bulk_create_users(
            &rig.root,
            vec![plain("b1@example.test"), plain("b2@example.test")],
        )
        .await
        .unwrap();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
    // A duplicate in the third item rolls the whole batch back.
    let failed = rig
        .users
        .bulk_create_users(
            &rig.root,
            vec![
                plain("b3@example.test"),
                plain("b4@example.test"),
                plain("b1@example.test"),
            ],
        )
        .await;
    assert!(matches!(
        failed,
        Err(BulkFailure {
            index: 2,
            error: TenancyError::Conflict(_)
        })
    ));
    let exists = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM users WHERE email IN ('b3@example.test', 'b4@example.test')"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(exists, 0, "nothing of the failed batch was written");
}

#[tokio::test]
async fn bulk_over_cap_is_rejected_before_any_write() {
    let rig = rig("users_bulk_cap").await;
    let items: Vec<NewUser> = (0..=BULK_MAX)
        .map(|i| plain(&format!("cap{i}@example.test")))
        .collect();
    let refused = rig.users.bulk_create_users(&rig.root, items).await;
    assert!(matches!(
        refused,
        Err(BulkFailure {
            index: 0,
            error: TenancyError::Validation(_)
        })
    ));
    let none = rig.users.bulk_create_users(&rig.root, Vec::new()).await;
    assert!(matches!(none, Err(BulkFailure { .. })));
    let created = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM users WHERE email LIKE 'cap%@example.test'"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(created, 0);
}

#[tokio::test]
async fn bulk_update_is_atomic_and_returns_versions_in_order() {
    let rig = rig("users_bulk_update").await;
    let a = rig.user("u1@example.test").await;
    let b = rig.user("u2@example.test").await;
    let (va, vb) = (rig.user_version(a).await, rig.user_version(b).await);
    let versions = rig
        .users
        .bulk_update_users(
            &rig.root,
            vec![
                (a, va, email_patch("u1x@example.test")),
                (b, vb, email_patch("u2x@example.test")),
            ],
        )
        .await
        .unwrap();
    assert_eq!(versions, vec![va + 1, vb + 1]);
    // A stale second item undoes the first.
    let failed = rig
        .users
        .bulk_update_users(
            &rig.root,
            vec![
                (a, va + 1, email_patch("u1y@example.test")),
                (b, vb, email_patch("u2y@example.test")),
            ],
        )
        .await;
    assert!(matches!(
        failed,
        Err(BulkFailure {
            index: 1,
            error: TenancyError::Conflict(_)
        })
    ));
    assert_eq!(rig.user_version(a).await, va + 1);
}

#[tokio::test]
async fn unblock_user_restores_access_and_is_noop_when_unchanged() {
    let rig = rig("users_unblock").await;
    let user = rig
        .member(
            "sleeper@example.test",
            Role::Member,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    // One key is blocked only by the owner's disabling; the other is also blocked by an admin.
    let plain_key = rig.key(rig.org_a, rig.team_a, user, "active", &[]).await;
    let admin_key = rig
        .key(rig.org_a, rig.team_a, user, "blocked", &["admin"])
        .await;
    rig.tenancy.disable_user(&rig.root, user).await.unwrap();
    assert_eq!(
        rig.key_state(plain_key).await,
        ("blocked".to_owned(), vec!["owner_disabled".to_owned()])
    );
    let before = rig.org_revision(rig.org_a).await;
    assert_eq!(rig.users.unblock_user(&rig.root, user).await, Ok(true));
    assert_eq!(
        rig.key_state(plain_key).await,
        ("active".to_owned(), Vec::new())
    );
    assert_eq!(
        rig.key_state(admin_key).await,
        ("blocked".to_owned(), vec!["admin".to_owned()]),
        "the administrator's block stays"
    );
    assert!(rig.org_revision(rig.org_a).await > before);
    // Unblocking an active user changes and audits nothing.
    let version = rig.user_version(user).await;
    assert_eq!(rig.users.unblock_user(&rig.root, user).await, Ok(false));
    assert_eq!(rig.user_version(user).await, version);
    let audits = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'user.unblock' AND target_id = $1"#,
        user.to_string()
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(audits, 1);
}

#[tokio::test]
async fn deleted_user_is_gone_with_its_memberships() {
    let rig = rig("users_delete").await;
    let user: UserId = rig
        .member(
            "gone@example.test",
            Role::Member,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    rig.users.delete_user(&rig.root, user).await.unwrap();
    assert_eq!(
        rig.users.get_user(&rig.root, user).await,
        Err(TenancyError::NotFound)
    );
    let memberships = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM memberships WHERE user_id = $1"#,
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(memberships, 0);
    // Its email is free again.
    rig.user("gone@example.test").await;
}

#[tokio::test]
async fn service_account_writes_stay_inside_the_team_and_the_role_ceiling() {
    let rig = rig("users_service_accounts").await;
    let lead_user = rig
        .member(
            "lead@example.test",
            Role::TeamAdmin,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    let lead = actor(lead_user, Role::TeamAdmin, RoleScope::Team(rig.team_a));
    let account = |team, name: &str| NewServiceAccount {
        team,
        name: name.into(),
        role: Role::Member,
    };
    let own = rig
        .tenancy
        .create_service_account(&rig.root, account(rig.team_a, "own-bot"))
        .await
        .unwrap();
    let foreign = rig
        .tenancy
        .create_service_account(&rig.root, account(rig.team_b, "foreign-bot"))
        .await
        .unwrap();
    let to_team_admin = ServiceAccountPatch {
        role: Some(Role::TeamAdmin),
        ..ServiceAccountPatch::default()
    };
    let version = rig
        .users
        .get_service_account(&rig.root, own)
        .await
        .unwrap()
        .version;
    rig.users
        .update_service_account(&lead, own, version, to_team_admin.clone())
        .await
        .unwrap();
    // Another team's account is out of reach, and so is a role above the actor's own.
    let foreign_version = rig
        .users
        .get_service_account(&rig.root, foreign)
        .await
        .unwrap()
        .version;
    assert_eq!(
        rig.users
            .update_service_account(&lead, foreign, foreign_version, to_team_admin)
            .await,
        Err(TenancyError::Forbidden)
    );
    let to_org_admin = ServiceAccountPatch {
        role: Some(Role::OrgAdmin),
        ..ServiceAccountPatch::default()
    };
    assert!(matches!(
        rig.users
            .update_service_account(&lead, own, version + 1, to_org_admin)
            .await,
        Err(TenancyError::Validation(_))
    ));
    // A project-level role does not fit a team-level target (`role_ceiling_allows`), whoever asks;
    // a team-level role below the actor's own does.
    let project_admin = ServiceAccountPatch {
        role: Some(Role::ProjectAdmin),
        ..ServiceAccountPatch::default()
    };
    assert_eq!(
        rig.users
            .update_service_account(&lead, own, version + 1, project_admin)
            .await,
        Err(TenancyError::Forbidden),
        "a project-level role is not a role of a team-level service account"
    );
    let viewer = ServiceAccountPatch {
        role: Some(Role::Viewer),
        ..ServiceAccountPatch::default()
    };
    assert!(
        rig.users
            .update_service_account(&lead, own, version + 1, viewer)
            .await
            .is_ok(),
        "a team admin may give a team-level role inside its own team"
    );
    // A plain member cannot write ServiceAccounts at all.
    let member_user = rig
        .member(
            "member@example.test",
            Role::Member,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    let member = actor(member_user, Role::Member, RoleScope::Team(rig.team_a));
    assert_eq!(
        rig.users
            .delete_service_account(&member, own)
            .await
            .map(|_| ()),
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn deleting_a_service_account_revokes_its_keys() {
    let rig = rig("users_service_account_delete").await;
    let account = rig
        .tenancy
        .create_service_account(
            &rig.root,
            NewServiceAccount {
                team: rig.team_a,
                name: "bot".into(),
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let owner = rig.user("owner@example.test").await;
    let key = rig.key(rig.org_a, rig.team_a, owner, "active", &[]).await;
    sqlx::query!(
        "UPDATE api_keys SET owner_user_id = NULL, owner_service_account_id = $2, bound_role = 'member'
          WHERE id = $1",
        to_uuid(key),
        to_uuid(account.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    let effects = rig
        .users
        .delete_service_account(&rig.root, account)
        .await
        .unwrap();
    assert_eq!(effects.revoked_keys, 1);
    assert_eq!(rig.key_state(key).await, ("revoked".to_owned(), Vec::new()));
    assert_eq!(
        rig.users.get_service_account(&rig.root, account).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn creating_a_user_audits_it_once_and_a_refused_duplicate_audits_nothing() {
    let rig = rig("users_create_audit").await;
    let user = rig
        .tenancy
        .create_user(&rig.root, plain("fresh@example.test"))
        .await
        .unwrap();
    let audits = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'user.create' AND target_id = $1"#,
        user.to_string()
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(audits, 1);

    let before = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'user.create'"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert!(
        rig.tenancy
            .create_user(&rig.root, plain("fresh@example.test"))
            .await
            .is_err(),
        "an email that is already registered is refused"
    );
    let after = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'user.create'"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(
        after, before,
        "the audit row is written in the failed insert's transaction"
    );
}
