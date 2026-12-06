//! Limit policy templates (plan P10 Task 9b, D19) over real PostgreSQL: one edit reaches every
//! referrer, a referenced template cannot be deleted, and the ownership rules hold.

use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::ids::LimitTemplateId;
use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
use litellm_domain::money::Money;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{ConflictKind, LimitSource, LimitTarget, TenancyError};
use rust_decimal::Decimal;

use super::rig::{Rig, actor, rig};

fn hard(limit: &str) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(Decimal::from_str_exact(limit).unwrap())),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

async fn global_template(rig: &Rig, name: &str, limit: &str) -> LimitTemplateId {
    rig.templates
        .create_template(&rig.root, None, name.into(), hard(limit))
        .await
        .unwrap()
}

async fn team_version(rig: &Rig) -> u64 {
    let v = sqlx::query_scalar!(
        r#"SELECT version AS "v!" FROM teams WHERE id = $1"#,
        to_uuid(rig.team_a.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    u64::try_from(v).unwrap()
}

async fn effective_team_policy(rig: &Rig) -> Option<serde_json::Value> {
    sqlx::query_scalar!(
        "SELECT COALESCE(t.limit_policy, p.policy)
           FROM teams t LEFT JOIN limit_policy_templates p ON p.id = t.limit_template_id
          WHERE t.id = $1",
        to_uuid(rig.team_a.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn edit_applies_to_every_referrer_after_revision() {
    let rig = rig("templates_edit").await;
    let template = global_template(&rig, "gold", "100").await;
    let end_user = rig
        .ends
        .create_end_user(&rig.root, rig.org_a, "customer".into())
        .await
        .unwrap();
    let owner = rig.user("owner@example.test").await;
    let key = rig.key(rig.org_a, rig.team_a, owner, "active", &[]).await;
    let team_v = team_version(&rig).await;
    rig.templates
        .assign_limit_source(
            &rig.root,
            LimitTarget::Team(rig.team_a),
            Some(LimitSource::Template(template)),
            team_v,
        )
        .await
        .unwrap();
    let eu_version = rig
        .ends
        .get_end_user(&rig.root, end_user)
        .await
        .unwrap()
        .version;
    rig.templates
        .assign_limit_source(
            &rig.root,
            LimitTarget::EndUser(end_user),
            Some(LimitSource::Template(template)),
            eu_version,
        )
        .await
        .unwrap();
    rig.templates
        .assign_limit_source(
            &rig.root,
            LimitTarget::Key(litellm_domain::ids::ApiKeyId::new(key)),
            Some(LimitSource::Template(template)),
            1,
        )
        .await
        .unwrap();
    let before = (
        rig.org_revision(rig.org_a).await,
        team_version(&rig).await,
        rig.ends
            .get_end_user(&rig.root, end_user)
            .await
            .unwrap()
            .version,
    );
    let row = rig
        .templates
        .get_template(&rig.root, template)
        .await
        .unwrap();
    rig.templates
        .update_template(&rig.root, template, row.version, None, Some(hard("5")))
        .await
        .unwrap();
    // Every referrer is at a higher policy version, the organization at a higher revision, and
    // the loaded policy of each is the edited one.
    assert!(rig.org_revision(rig.org_a).await > before.0);
    assert_eq!(team_version(&rig).await, before.1 + 1);
    let end_user_now = rig.ends.get_end_user(&rig.root, end_user).await.unwrap();
    assert_eq!(end_user_now.version, before.2 + 1);
    assert_eq!(end_user_now.template, Some(template));
    let limit_version = sqlx::query_scalar!(
        r#"SELECT limit_version AS "v!" FROM api_keys WHERE id = $1"#,
        to_uuid(key)
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(limit_version, 3, "assigned once and edited once");
    let policy: LimitPolicy =
        serde_json::from_value(effective_team_policy(&rig).await.unwrap()).unwrap();
    assert_eq!(policy, hard("5"));
}

#[tokio::test]
async fn referenced_template_cannot_be_deleted() {
    let rig = rig("templates_delete").await;
    let template = global_template(&rig, "gold", "100").await;
    let version = team_version(&rig).await;
    rig.templates
        .assign_limit_source(
            &rig.root,
            LimitTarget::Team(rig.team_a),
            Some(LimitSource::Template(template)),
            version,
        )
        .await
        .unwrap();
    assert_eq!(
        rig.templates.delete_template(&rig.root, template).await,
        Err(TenancyError::CascadeConflict {
            kind: ConflictKind::TemplateReferenced,
            count: 1
        })
    );
    // Once nothing refers to it, it goes.
    rig.templates
        .assign_limit_source(
            &rig.root,
            LimitTarget::Team(rig.team_a),
            None,
            team_version(&rig).await,
        )
        .await
        .unwrap();
    rig.templates
        .delete_template(&rig.root, template)
        .await
        .unwrap();
    assert_eq!(
        rig.templates.get_template(&rig.root, template).await,
        Err(TenancyError::NotFound)
    );
}

#[tokio::test]
async fn inline_and_reference_are_exclusive_through_the_use_cases() {
    let rig = rig("templates_exclusive").await;
    let template = global_template(&rig, "gold", "100").await;
    let target = LimitTarget::Team(rig.team_a);
    let v1 = rig
        .templates
        .assign_limit_source(
            &rig.root,
            target,
            Some(LimitSource::Template(template)),
            team_version(&rig).await,
        )
        .await
        .unwrap();
    // Setting an own policy drops the reference.
    let v2 = rig
        .templates
        .assign_limit_source(&rig.root, target, Some(LimitSource::Inline(hard("7"))), v1)
        .await
        .unwrap();
    let row = sqlx::query!(
        "SELECT limit_template_id, limit_policy FROM teams WHERE id = $1",
        to_uuid(rig.team_a.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert!(row.limit_template_id.is_none() && row.limit_policy.is_some());
    // Pointing at a template drops the own policy.
    rig.templates
        .assign_limit_source(&rig.root, target, Some(LimitSource::Template(template)), v2)
        .await
        .unwrap();
    let row = sqlx::query!(
        "SELECT limit_template_id, limit_policy FROM teams WHERE id = $1",
        to_uuid(rig.team_a.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert!(row.limit_template_id.is_some() && row.limit_policy.is_none());
    // Organizations, projects, memberships and tags take no template.
    assert!(matches!(
        rig.templates
            .assign_limit_source(
                &rig.root,
                LimitTarget::Org(rig.org_a),
                Some(LimitSource::Template(template)),
                1
            )
            .await,
        Err(TenancyError::Validation(_))
    ));
}

#[tokio::test]
async fn org_template_cannot_be_referenced_from_another_org() {
    let rig = rig("templates_foreign").await;
    let boss = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    let own = rig
        .templates
        .create_template(&boss, Some(rig.org_a), "own".into(), hard("10"))
        .await
        .unwrap();
    let version = sqlx::query_scalar!(
        r#"SELECT version AS "v!" FROM teams WHERE id = $1"#,
        to_uuid(rig.team_b.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(
        rig.templates
            .assign_limit_source(
                &rig.root,
                LimitTarget::Team(rig.team_b),
                Some(LimitSource::Template(own)),
                u64::try_from(version).unwrap()
            )
            .await,
        Err(TenancyError::Forbidden)
    );
    // Nothing was written by the refused assignment.
    let referenced = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM teams WHERE limit_template_id IS NOT NULL"#
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    assert_eq!(referenced, 0);
}

#[tokio::test]
async fn org_admin_manages_only_own_org_templates_and_global_by_platform_only() {
    let rig = rig("templates_authz").await;
    let boss_a = actor(
        rig.member("a@example.test", Role::OrgAdmin, rig.org_a, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_a),
    );
    assert_eq!(
        rig.templates
            .create_template(&boss_a, None, "global".into(), hard("1"))
            .await,
        Err(TenancyError::Forbidden)
    );
    assert_eq!(
        rig.templates
            .create_template(&boss_a, Some(rig.org_b), "other".into(), hard("1"))
            .await,
        Err(TenancyError::Forbidden)
    );
    let global = global_template(&rig, "global", "50").await;
    let own = rig
        .templates
        .create_template(&boss_a, Some(rig.org_a), "own".into(), hard("2"))
        .await
        .unwrap();
    // Global templates are readable and not writable.
    assert!(rig.templates.get_template(&boss_a, global).await.is_ok());
    let version = rig
        .templates
        .get_template(&boss_a, global)
        .await
        .unwrap()
        .version;
    assert_eq!(
        rig.templates
            .update_template(&boss_a, global, version, Some("renamed".into()), None)
            .await,
        Err(TenancyError::Forbidden)
    );
    // The organization's own is writable; another organization's administrator cannot see it.
    let own_version = rig
        .templates
        .get_template(&boss_a, own)
        .await
        .unwrap()
        .version;
    rig.templates
        .update_template(&boss_a, own, own_version, None, Some(hard("3")))
        .await
        .unwrap();
    let boss_b = actor(
        rig.member("b@example.test", Role::OrgAdmin, rig.org_b, None)
            .await,
        Role::OrgAdmin,
        RoleScope::Org(rig.org_b),
    );
    assert_eq!(
        rig.templates.get_template(&boss_b, own).await,
        Err(TenancyError::NotFound)
    );
    let names: Vec<String> = rig
        .templates
        .list_templates(&boss_b, None, 10)
        .await
        .unwrap()
        .into_iter()
        .map(|t| t.name)
        .collect();
    assert_eq!(names, ["global"]);
    // A name is unique among an owner's live templates.
    assert!(matches!(
        rig.templates
            .create_template(&boss_a, Some(rig.org_a), "own".into(), hard("4"))
            .await,
        Err(TenancyError::Conflict(_))
    ));
}

#[tokio::test]
async fn a_team_reader_lists_only_the_templates_it_can_get() {
    let rig = rig("templates_team_reader").await;
    let global = global_template(&rig, "global", "50").await;
    let private = rig
        .templates
        .create_template(&rig.root, Some(rig.org_a), "org-a-private".into(), hard("2"))
        .await
        .unwrap();
    for role in [Role::TeamAdmin, Role::Viewer] {
        let email = format!("{role:?}@example.test").to_lowercase();
        let reader = actor(
            rig.member(&email, role, rig.org_a, Some(rig.team_a)).await,
            role,
            RoleScope::Team(rig.team_a),
        );
        let listed: Vec<LimitTemplateId> = rig
            .templates
            .list_templates(&reader, None, 10)
            .await
            .unwrap()
            .into_iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(
            listed,
            [global],
            "{role:?}: the private template of its team's organization is not listed"
        );
        assert_eq!(
            rig.templates.get_template(&reader, private).await,
            Err(TenancyError::NotFound),
            "{role:?}"
        );
        for id in listed {
            assert!(rig.templates.get_template(&reader, id).await.is_ok());
        }
    }
}

#[tokio::test]
async fn stale_version_on_assign_conflicts() {
    let rig = rig("templates_stale").await;
    let template = global_template(&rig, "gold", "100").await;
    let version = team_version(&rig).await;
    let stale = rig
        .templates
        .assign_limit_source(
            &rig.root,
            LimitTarget::Team(rig.team_a),
            Some(LimitSource::Template(template)),
            version + 5,
        )
        .await;
    assert!(matches!(stale, Err(TenancyError::Conflict(_))), "{stale:?}");
}
