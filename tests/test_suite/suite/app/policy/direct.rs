//! The policies attached to a key, a project, a team and a user (plan P9 Task 11, design §8.23.2)
//! on their way into the principal, and the license gate on attaching them to a key.

use std::collections::BTreeSet;

use litellm_app::admin::keys::{KeyRequest, OwnerRef};
use litellm_domain::ids::{OrgId, ProjectId};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::revision::bump;
use litellm_ports::config::ConfigScope;
use litellm_ports::keys::KeyError;
use litellm_test_suite::tenant::{GuardrailFixture, PolicyFixture};
use serde_json::json;
use sqlx::PgPool;

use crate::app::identity::network::Rig;
use crate::app::keys::request;
use crate::support::bounded;

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

async fn publish(pool: &PgPool, org: OrgId) {
    let mut tx = pool.begin().await.unwrap();
    bump(&mut tx, &ConfigScope::Org(org)).await.unwrap();
    tx.commit().await.unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn direct_policies_reach_the_principal_once_each_in_layer_order() {
    bounded(async {
        let mut rig = Rig::new("pol_direct_principal").await;
        rig.grant(&["scoped_policies"]).await;
        let pool = rig.fx.h.pool.clone();
        let project =
            GuardrailFixture::project(&pool, rig.fx.org, rig.fx.team.ulid(), "pol-project")
                .await
                .unwrap();
        PolicyFixture::set_project(&pool, project, &names(&["p", "shared"]))
            .await
            .unwrap();
        PolicyFixture::set_team(&pool, rig.fx.team.ulid(), &names(&["t", "shared"]))
            .await
            .unwrap();
        PolicyFixture::set_user(&pool, rig.fx.owner.ulid(), &names(&["u", "shared"]))
            .await
            .unwrap();
        let key = rig
            .keys()
            .create(
                &rig.fx.admin,
                KeyRequest {
                    name: "alias-7".to_owned(),
                    policies: names(&["k", "shared"]),
                    ..request(rig.fx.team, OwnerRef::User(rig.fx.owner))
                },
                "direct-1",
                &json!({"name": "direct-1"}),
            )
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE api_keys SET project_id = $2 WHERE id = $1",
            to_uuid(key.key.ulid()),
            to_uuid(project)
        )
        .execute(&pool)
        .await
        .unwrap();
        publish(&pool, rig.fx.org).await;
        rig.caught_up().await;

        let principal = rig.principal(&key).await;
        assert_eq!(principal.project, Some(ProjectId::new(project)));
        assert_eq!(principal.policies, ["k", "shared", "p", "t", "u"]);
        assert_eq!(principal.key_alias.as_deref(), Some("alias-7"));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn attaching_policies_to_a_key_needs_the_scoped_policies_license() {
    bounded(async {
        let rig = Rig::new("pol_direct_key_license").await;
        let with_policies = |name: &str, policies: &[&str]| KeyRequest {
            name: name.to_owned(),
            policies: names(policies),
            ..request(rig.fx.team, OwnerRef::User(rig.fx.owner))
        };
        let refused = rig
            .keys()
            .create(
                &rig.fx.admin,
                with_policies("a", &["p"]),
                "lic-1",
                &json!({"name": "a"}),
            )
            .await;
        assert!(matches!(
            refused,
            Err(KeyError::LicenseRequired {
                feature: FeatureId::ScopedPolicies
            })
        ));
        rig.keys()
            .create(
                &rig.fx.admin,
                with_policies("core", &[]),
                "lic-2",
                &json!({"name": "core"}),
            )
            .await
            .unwrap();

        rig.grant(&["scoped_policies"]).await;
        let issued = rig
            .keys()
            .create(
                &rig.fx.admin,
                with_policies("licensed", &["p"]),
                "lic-3",
                &json!({"name": "licensed"}),
            )
            .await
            .unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT policies FROM api_keys WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            stored.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from(["p".to_owned()])
        );

        let rotated = rig
            .keys()
            .rotate(&rig.fx.admin, issued.key, "lic-4", &json!({"rotate": true}))
            .await
            .unwrap();
        let carried = sqlx::query_scalar!(
            "SELECT policies FROM api_keys WHERE id = $1",
            to_uuid(rotated.key.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(carried, names(&["p"]));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_refuses_policy_names_a_request_could_not_carry() {
    bounded(async {
        let rig = Rig::new("pol_direct_key_names").await;
        rig.grant(&["scoped_policies"]).await;
        for bad in [names(&["has space"]), names(&[""]), vec!["x".repeat(129)]] {
            let refused = rig
                .keys()
                .create(
                    &rig.fx.admin,
                    KeyRequest {
                        policies: bad.clone(),
                        ..request(rig.fx.team, OwnerRef::User(rig.fx.owner))
                    },
                    "names-1",
                    &json!({"name": "names"}),
                )
                .await;
            assert!(matches!(refused, Err(KeyError::Validation(_))), "{bad:?}");
        }
        rig.stop().await;
    })
    .await;
}
