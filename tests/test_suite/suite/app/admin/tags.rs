//! Tag administration (plan P10 Task 9, P2 E-T19-7): a deleted tag leaves no key or team
//! carrying its name, and a rename moves the references with it.

use litellm_domain::authz::{Role, RoleScope};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewTag, TenancyError};
use ulid::Ulid;

use super::rig::{Rig, actor, rig};

async fn tagged_key_and_team(rig: &Rig, tag: &str) -> Ulid {
    let owner = rig.user("owner@example.test").await;
    let key = rig.key(rig.org_a, rig.team_a, owner, "active", &[]).await;
    sqlx::query!(
        "UPDATE api_keys SET allowed_tags = ARRAY[$2, 'other'], default_tags = ARRAY[$2] WHERE id = $1",
        to_uuid(key),
        tag
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE teams SET allowed_tags = ARRAY[$2], default_tags = ARRAY[$2] WHERE id = $1",
        to_uuid(rig.team_a.ulid()),
        tag
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    key
}

async fn key_tags(rig: &Rig, key: Ulid) -> (Vec<String>, Vec<String>) {
    let row = sqlx::query!(
        "SELECT allowed_tags, default_tags FROM api_keys WHERE id = $1",
        to_uuid(key)
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    (row.allowed_tags, row.default_tags)
}

async fn team_tags(rig: &Rig) -> (Vec<String>, Vec<String>) {
    let row = sqlx::query!(
        "SELECT allowed_tags, default_tags FROM teams WHERE id = $1",
        to_uuid(rig.team_a.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    (row.allowed_tags, row.default_tags)
}

#[tokio::test]
async fn delete_cleans_key_and_team_references_in_one_transaction_and_bumps_revisions() {
    let rig = rig("tags_delete").await;
    let tag = rig
        .tenancy
        .create_tag(
            &rig.root,
            NewTag {
                org: rig.org_a,
                name: "prod".into(),
                policy: None,
            },
        )
        .await
        .unwrap();
    let key = tagged_key_and_team(&rig, "prod").await;
    let before = rig.org_revision(rig.org_a).await;
    let cleanup = rig.users.delete_tag(&rig.root, tag).await.unwrap();
    assert_eq!((cleanup.keys, cleanup.teams), (1, 1));
    assert_eq!(
        key_tags(&rig, key).await,
        (vec!["other".to_owned()], Vec::new()),
        "no key keeps a default tag that no longer exists"
    );
    assert_eq!(team_tags(&rig).await, (Vec::new(), Vec::new()));
    assert!(rig.org_revision(rig.org_a).await > before);
    let details = sqlx::query_scalar!(
        r#"SELECT details AS "details!" FROM audit_log WHERE action = 'tag.delete' AND target_id = $1"#,
        tag.to_string()
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(details["cleaned_keys"], 1);
    assert_eq!(details["cleaned_teams"], 1);
    assert_eq!(
        rig.users.get_tag(&rig.root, tag).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn rename_moves_the_references_and_a_taken_name_conflicts() {
    let rig = rig("tags_rename").await;
    let tag = rig
        .tenancy
        .create_tag(
            &rig.root,
            NewTag {
                org: rig.org_a,
                name: "prod".into(),
                policy: None,
            },
        )
        .await
        .unwrap();
    rig.tenancy
        .create_tag(
            &rig.root,
            NewTag {
                org: rig.org_a,
                name: "dev".into(),
                policy: None,
            },
        )
        .await
        .unwrap();
    let key = tagged_key_and_team(&rig, "prod").await;
    let row = rig.users.get_tag(&rig.root, tag).await.unwrap();
    assert!(matches!(
        rig.users
            .update_tag(&rig.root, tag, row.version, "dev".into())
            .await,
        Err(TenancyError::Conflict(_))
    ));
    let version = rig
        .users
        .update_tag(&rig.root, tag, row.version, "staging".into())
        .await
        .unwrap();
    assert_eq!(version, row.version + 1);
    assert_eq!(
        key_tags(&rig, key).await,
        (
            vec!["staging".to_owned(), "other".to_owned()],
            vec!["staging".to_owned()]
        )
    );
    assert_eq!(team_tags(&rig).await.1, vec!["staging".to_owned()]);
    assert!(matches!(
        rig.users
            .update_tag(&rig.root, tag, version, "bad|name".into())
            .await,
        Err(TenancyError::Validation(_))
    ));
}

#[tokio::test]
async fn only_the_organization_administrator_writes_its_tags() {
    let rig = rig("tags_authz").await;
    let tag = rig
        .tenancy
        .create_tag(
            &rig.root,
            NewTag {
                org: rig.org_a,
                name: "prod".into(),
                policy: None,
            },
        )
        .await
        .unwrap();
    let boss_a = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let boss_b = actor(
        rig.member("b@example.test", Role::OrgAdmin, rig.org_b, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_b),
    );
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
        rig.users.delete_tag(&boss_b, tag).await,
        Err(TenancyError::Forbidden),
        "another organization's administrator"
    );
    assert_eq!(
        rig.users.delete_tag(&lead, tag).await,
        Err(TenancyError::Forbidden),
        "a team administrator"
    );
    assert_eq!(
        rig.users.get_tag(&boss_b, tag).await,
        Err(TenancyError::NotFound)
    );
    let listed = rig.users.list_tags(&boss_a, None, 10).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert!(
        rig.users
            .list_tags(&boss_b, None, 10)
            .await
            .unwrap()
            .is_empty()
    );
    rig.users.delete_tag(&boss_a, tag).await.unwrap();
}

fn routing_budget_policy() -> litellm_domain::limits::LimitPolicy {
    litellm_domain::limits::LimitPolicy {
        routing_budget: Some(litellm_domain::router::budget_window::RoutingBudget {
            max_budget: rust_decimal::Decimal::new(10, 0),
            period: "1d".parse().unwrap(),
        }),
        ..Default::default()
    }
}

#[tokio::test]
async fn a_tag_may_carry_a_routing_budget_and_no_other_scope_may() {
    let rig = rig("tags_routing_budget").await;
    let tag = rig
        .tenancy
        .create_tag(
            &rig.root,
            NewTag {
                org: rig.org_a,
                name: "gold".into(),
                policy: Some(routing_budget_policy()),
            },
        )
        .await
        .unwrap();
    let stored = sqlx::query!(
        "SELECT limit_policy FROM tags WHERE id = $1",
        to_uuid(tag.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert!(stored.limit_policy.unwrap().get("routing_budget").is_some());

    // The same policy on a team is refused.
    let refused = rig
        .tenancy
        .set_limit_policy(
            &rig.root,
            litellm_ports::tenancy::LimitTarget::Team(rig.team_a),
            Some(routing_budget_policy()),
            1,
        )
        .await;
    assert!(
        matches!(refused, Err(TenancyError::Validation(_))),
        "{refused:?}"
    );
}
