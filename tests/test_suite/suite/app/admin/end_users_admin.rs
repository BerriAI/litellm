//! End user administration (plan P10 Task 9, P2 E-T20-5) over real PostgreSQL.

use litellm_domain::authz::{Role, RoleScope};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::TenancyError;

use super::rig::{Rig, actor, rig};

async fn used(rig: &Rig, org: litellm_domain::ids::OrgId) -> i32 {
    sqlx::query_scalar!(
        r#"SELECT used AS "used!" FROM org_end_user_quota WHERE org_id = $1"#,
        to_uuid(org.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn delete_decrements_quota_and_block_is_noop_when_unchanged() {
    let rig = rig("end_users_quota").await;
    let id = rig
        .ends
        .create_end_user(&rig.root, rig.org_a, "customer-1".into())
        .await
        .unwrap();
    assert_eq!(used(&rig, rig.org_a).await, 1);
    // A duplicate identity is a conflict and is not counted.
    assert!(matches!(
        rig.ends
            .create_end_user(&rig.root, rig.org_a, "customer-1".into())
            .await,
        Err(TenancyError::Conflict(_))
    ));
    assert_eq!(used(&rig, rig.org_a).await, 1);
    rig.ends.set_blocked(&rig.root, id, true).await.unwrap();
    let blocked = rig.ends.get_end_user(&rig.root, id).await.unwrap();
    assert!(blocked.blocked);
    rig.ends.set_blocked(&rig.root, id, true).await.unwrap();
    let again = rig.ends.get_end_user(&rig.root, id).await.unwrap();
    assert_eq!(
        again.version, blocked.version,
        "blocking a blocked end user changes nothing"
    );
    let audits = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'end_user.block' AND target_id = $1"#,
        id.to_string()
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(audits, 1);
    rig.ends.set_blocked(&rig.root, id, false).await.unwrap();
    rig.ends.delete_end_user(&rig.root, id).await.unwrap();
    assert_eq!(used(&rig, rig.org_a).await, 0);
    assert_eq!(
        rig.ends.get_end_user(&rig.root, id).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn org_admin_manages_only_own_org_end_users() {
    let rig = rig("end_users_scope").await;
    let boss = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let own = rig
        .ends
        .create_end_user(&boss, rig.org_a, "own".into())
        .await
        .unwrap();
    assert_eq!(
        rig.ends.create_end_user(&boss, rig.org_b, "x".into()).await,
        Err(TenancyError::Forbidden)
    );
    let foreign = rig
        .ends
        .create_end_user(&rig.root, rig.org_b, "foreign".into())
        .await
        .unwrap();
    assert_eq!(
        rig.ends.set_blocked(&boss, foreign, true).await,
        Err(TenancyError::Forbidden)
    );
    assert_eq!(
        rig.ends.delete_end_user(&boss, foreign).await,
        Err(TenancyError::Forbidden)
    );
    assert_eq!(
        rig.ends.get_end_user(&boss, foreign).await,
        Err(TenancyError::NotFound)
    );
    let listed = rig
        .ends
        .list_end_users(&boss, None, None, 10)
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, own);
    // A team administrator has no end-user rights.
    let lead = actor(
        rig.member(
            "lead@example.test",
            Role::TeamAdmin,
            rig.org_a,
            Some(rig.team_a),
        )
        .await,
        Role::TeamAdmin,
        RoleScope::Team(rig.team_a),
    );
    assert_eq!(
        rig.ends.delete_end_user(&lead, own).await,
        Err(TenancyError::Forbidden)
    );
}

#[tokio::test]
async fn the_organization_cap_refuses_one_more_end_user() {
    let rig = rig("end_users_cap").await;
    sqlx::query!(
        "UPDATE organizations SET end_user_cap = 1 WHERE id = $1",
        to_uuid(rig.org_a.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    rig.ends
        .create_end_user(&rig.root, rig.org_a, "first".into())
        .await
        .unwrap();
    assert!(matches!(
        rig.ends
            .create_end_user(&rig.root, rig.org_a, "second".into())
            .await,
        Err(TenancyError::Conflict(_))
    ));
    assert_eq!(used(&rig, rig.org_a).await, 1);
    assert!(matches!(
        rig.ends
            .create_end_user(&rig.root, rig.org_b, String::new())
            .await,
        Err(TenancyError::Validation(_))
    ));
}
