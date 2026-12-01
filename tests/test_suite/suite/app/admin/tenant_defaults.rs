//! Tenant defaults (`tenant-defaults.team` and `.user`, design §8.11.2) over real PostgreSQL: they
//! fill what a new team or user leaves unset, an organization may override the team defaults for
//! itself only, and nothing a team starts with exceeds the organization's own limit or model
//! allowlist (refused, never clamped).

use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::settings::Namespace;
use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
use litellm_domain::money::Money;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{LimitTarget, NewTeam, NewUser, TenancyError};
use rust_decimal::Decimal;
use serde_json::{Value, json};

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

fn team_defaults(policy: Option<&LimitPolicy>, models: &[&str]) -> Value {
    json!({
        "limit_policy": policy.map(|p| serde_json::to_value(p).unwrap()),
        "allowed_models": models,
    })
}

fn new_team(org: OrgId, name: &str) -> NewTeam {
    NewTeam {
        org,
        name: name.to_owned(),
        limit_policy: None,
        allowed_models: None,
    }
}

async fn stored_team(rig: &Rig, team: TeamId) -> (Option<LimitPolicy>, Vec<String>) {
    let row = sqlx::query!(
        "SELECT limit_policy, allowed_models FROM teams WHERE id = $1",
        to_uuid(team.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap();
    (
        row.limit_policy
            .map(|json| serde_json::from_value(json).unwrap()),
        row.allowed_models,
    )
}

async fn platform_role(rig: &Rig, user: litellm_domain::ids::UserId) -> Option<String> {
    sqlx::query_scalar!(
        "SELECT platform_role FROM users WHERE id = $1",
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap()
}

async fn live_teams(rig: &Rig, org: OrgId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM teams WHERE org_id = $1"#,
        to_uuid(org.ulid())
    )
    .fetch_one(&rig.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn tenant_defaults_apply_to_a_new_team_and_a_new_user() {
    let rig = rig("tenant_defaults_apply").await;
    let default_policy = hard("100");
    rig.settings
        .put_defaults(
            &rig.root,
            Namespace::TenantDefaultsTeam,
            None,
            &team_defaults(Some(&default_policy), &["m1"]),
            None,
        )
        .await
        .unwrap();
    rig.settings
        .put_defaults(
            &rig.root,
            Namespace::TenantDefaultsUser,
            None,
            &json!({"platform_role": "platform_viewer"}),
            None,
        )
        .await
        .unwrap();

    // A team that states nothing takes the defaults.
    let plain = rig
        .tenancy
        .create_team(&rig.root, new_team(rig.org_a, "plain"))
        .await
        .unwrap();
    assert_eq!(
        stored_team(&rig, plain).await,
        (Some(default_policy.clone()), vec!["m1".to_owned()])
    );

    // What the creator states wins, field by field: a stated policy keeps the default models, an
    // explicit empty list inherits instead of taking the default list.
    let stated = rig
        .tenancy
        .create_team(
            &rig.root,
            NewTeam {
                limit_policy: Some(hard("50")),
                allowed_models: Some(Vec::new()),
                ..new_team(rig.org_a, "stated")
            },
        )
        .await
        .unwrap();
    assert_eq!(
        stored_team(&rig, stated).await,
        (Some(hard("50")), Vec::new())
    );
    let half = rig
        .tenancy
        .create_team(
            &rig.root,
            NewTeam {
                limit_policy: Some(hard("50")),
                ..new_team(rig.org_a, "half")
            },
        )
        .await
        .unwrap();
    assert_eq!(
        stored_team(&rig, half).await,
        (Some(hard("50")), vec!["m1".to_owned()])
    );

    // A user that states no platform role takes the default; a stated role wins; bulk creation
    // applies the default the same way.
    let defaulted = rig
        .tenancy
        .create_user(
            &rig.root,
            NewUser {
                email: "d@example.test".to_owned(),
                platform_role: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        platform_role(&rig, defaulted).await.as_deref(),
        Some("platform_viewer")
    );
    let stated_role = rig
        .tenancy
        .create_user(
            &rig.root,
            NewUser {
                email: "s@example.test".to_owned(),
                platform_role: Some(Role::BillingAdmin),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        platform_role(&rig, stated_role).await.as_deref(),
        Some("billing_admin")
    );
    let bulk = rig
        .users
        .bulk_create_users(
            &rig.root,
            vec![NewUser {
                email: "b@example.test".to_owned(),
                platform_role: None,
            }],
        )
        .await
        .unwrap();
    assert_eq!(
        platform_role(&rig, bulk[0]).await.as_deref(),
        Some("platform_viewer")
    );

    // A default is never an administrator role, and unknown fields are refused.
    for bad in [
        json!({"platform_role": "platform_admin"}),
        json!({"platform_role": "billing_admin"}),
        json!({"platform_role": "org_admin"}),
        json!({"role": "platform_viewer"}),
    ] {
        let refused = rig
            .settings
            .put_defaults(
                &rig.root,
                Namespace::TenantDefaultsUser,
                None,
                &bad,
                Some(1),
            )
            .await;
        assert!(
            matches!(
                refused,
                Err(AdminFailure::Validation { .. } | AdminFailure::InvalidRequest { .. })
            ),
            "{bad}: {refused:?}"
        );
    }
}

#[tokio::test]
async fn tenant_defaults_org_override_is_org_admin_only() {
    let rig = rig("tenant_defaults_org_override").await;
    let admin_a = rig
        .member("oa@example.test", Role::OrgAdmin, rig.org_a, None)
        .await;
    let org_admin_a = actor(admin_a, Role::OrgAdmin, RoleScope::Org(rig.org_a));
    let team_admin = rig
        .member(
            "ta@example.test",
            Role::TeamAdmin,
            rig.org_a,
            Some(rig.team_a),
        )
        .await;
    let team_admin_a = actor(team_admin, Role::TeamAdmin, RoleScope::Team(rig.team_a));
    let ns = Namespace::TenantDefaultsTeam;
    let own = team_defaults(None, &["own-model"]);

    // The organization's administrator writes and reads its own organization's row.
    let written = rig
        .settings
        .put_defaults(&org_admin_a, ns, Some(rig.org_a), &own, None)
        .await
        .unwrap();
    assert_eq!(written.version, 1);
    let read = rig
        .settings
        .get_defaults(&org_admin_a, ns, Some(rig.org_a))
        .await
        .unwrap();
    assert_eq!(read.value["allowed_models"], json!(["own-model"]));

    // Nobody else does: not the same administrator for another organization or for the platform
    // row, not a team administrator, not a plain member.
    for (who, org) in [
        (&org_admin_a, Some(rig.org_b)),
        (&org_admin_a, None),
        (&team_admin_a, Some(rig.org_a)),
        (&team_admin_a, None),
    ] {
        let write = rig.settings.put_defaults(who, ns, org, &own, None).await;
        assert!(matches!(write, Err(AdminFailure::Forbidden)), "{write:?}");
        let read = rig.settings.get_defaults(who, ns, org).await;
        assert!(matches!(read, Err(AdminFailure::Forbidden)), "{read:?}");
    }
    let member = rig
        .member("m@example.test", Role::Member, rig.org_a, Some(rig.team_a))
        .await;
    let member = actor(member, Role::Member, RoleScope::Team(rig.team_a));
    let write = rig
        .settings
        .put_defaults(&member, ns, Some(rig.org_a), &own, Some(1))
        .await;
    assert!(matches!(write, Err(AdminFailure::Forbidden)), "{write:?}");

    // Users are gateway-wide: an organization has no override of the user defaults.
    let user_override = rig
        .settings
        .put_defaults(
            &org_admin_a,
            Namespace::TenantDefaultsUser,
            Some(rig.org_a),
            &json!({"platform_role": "platform_viewer"}),
            None,
        )
        .await;
    assert!(
        matches!(user_override, Err(AdminFailure::InvalidRequest { .. })),
        "{user_override:?}"
    );

    // The organization's row replaces the platform's for its own teams only.
    rig.settings
        .put_defaults(
            &rig.root,
            ns,
            None,
            &team_defaults(None, &["platform-model"]),
            None,
        )
        .await
        .unwrap();
    let in_a = rig
        .tenancy
        .create_team(&rig.root, new_team(rig.org_a, "in-a"))
        .await
        .unwrap();
    let in_b = rig
        .tenancy
        .create_team(&rig.root, new_team(rig.org_b, "in-b"))
        .await
        .unwrap();
    assert_eq!(
        stored_team(&rig, in_a).await.1,
        vec!["own-model".to_owned()]
    );
    assert_eq!(
        stored_team(&rig, in_b).await.1,
        vec!["platform-model".to_owned()]
    );
}

#[tokio::test]
async fn tenant_defaults_wider_than_the_org_limit_are_refused_not_clamped() {
    let rig = rig("tenant_defaults_wider_than_org").await;
    rig.tenancy
        .set_limit_policy(&rig.root, LimitTarget::Org(rig.org_a), Some(hard("100")), 1)
        .await
        .unwrap();
    sqlx::query!(
        "UPDATE organizations SET allowed_models = ARRAY['m1'] WHERE id = $1",
        to_uuid(rig.org_a.ulid())
    )
    .execute(&rig.pool)
    .await
    .unwrap();
    let admin = rig
        .member("oa@example.test", Role::OrgAdmin, rig.org_a, None)
        .await;
    let org_admin = actor(admin, Role::OrgAdmin, RoleScope::Org(rig.org_a));
    let ns = Namespace::TenantDefaultsTeam;

    // An organization row wider than the organization's own limit or model list is refused and
    // nothing is stored; a row inside both is accepted.
    for (wider, path) in [
        (team_defaults(Some(&hard("200")), &[]), "limit_policy"),
        (team_defaults(None, &["m2"]), "allowed_models"),
        (
            team_defaults(Some(&hard("100")), &["m1", "m2"]),
            "allowed_models",
        ),
    ] {
        let refused = rig
            .settings
            .put_defaults(&org_admin, ns, Some(rig.org_a), &wider, None)
            .await;
        match refused {
            Err(AdminFailure::Validation { fields }) => assert_eq!(fields[0].path, path),
            other => panic!("{wider}: {other:?}"),
        }
        let none = rig
            .settings
            .get_defaults(&org_admin, ns, Some(rig.org_a))
            .await;
        assert!(matches!(none, Err(AdminFailure::NotFound)), "{none:?}");
    }
    // A platform default wider than an organization is checked when a team is created there: the
    // creation is refused and writes nothing; a creator that states something inside passes.
    rig.settings
        .put_defaults(
            &rig.root,
            ns,
            None,
            &team_defaults(Some(&hard("500")), &["m9"]),
            None,
        )
        .await
        .unwrap();
    let before = live_teams(&rig, rig.org_a).await;
    let refused = rig
        .tenancy
        .create_team(&rig.root, new_team(rig.org_a, "too-wide"))
        .await;
    assert!(
        matches!(refused, Err(TenancyError::Validation(_))),
        "{refused:?}"
    );
    assert_eq!(live_teams(&rig, rig.org_a).await, before);
    let inside = rig
        .tenancy
        .create_team(
            &rig.root,
            NewTeam {
                limit_policy: Some(hard("50")),
                allowed_models: Some(vec!["m1".to_owned()]),
                ..new_team(rig.org_a, "inside")
            },
        )
        .await
        .unwrap();
    assert_eq!(
        stored_team(&rig, inside).await,
        (Some(hard("50")), vec!["m1".to_owned()])
    );

    // A stated value is held to the same ceiling.
    let stated_wide = rig
        .tenancy
        .create_team(
            &rig.root,
            NewTeam {
                limit_policy: Some(hard("101")),
                allowed_models: Some(Vec::new()),
                ..new_team(rig.org_a, "stated-wide")
            },
        )
        .await;
    assert!(
        matches!(stated_wide, Err(TenancyError::Validation(_))),
        "{stated_wide:?}"
    );

    // The organization's own row, inside its ceiling, is accepted and then governs its teams.
    rig.settings
        .put_defaults(
            &org_admin,
            ns,
            Some(rig.org_a),
            &team_defaults(Some(&hard("100")), &["m1"]),
            None,
        )
        .await
        .unwrap();
}
