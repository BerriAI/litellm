//! The prompts a key and a team are bound to (plan P9 Task 8 step 0, design §8.23.1): the
//! allowlist is fail closed, every layer must list a prompt, and a binding change goes through the
//! role check, the license gate and an audit that holds hashes only.

use std::collections::BTreeSet;

use litellm_app::UlidGen;
use litellm_app::admin::keys::{KeyRequest, OwnerRef};
use litellm_app::prompts::{BindingError, PromptBindings};
use litellm_domain::authz::Role;
use litellm_domain::ids::{TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_ports::keys::{Issued, KeyError};
use litellm_ports::platform::{PromptBindingRepo, PromptRepoError};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use serde_json::json;

use crate::app::identity::network::Rig;
use crate::app::keys::request;
use crate::support::bounded;

const LICENSED: [&str; 1] = ["scoped_prompts"];

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

fn bindings(
    rig: &Rig,
) -> PromptBindings<PgPromptRepo, litellm_infra_postgres::license::PgLicenseRepo, UlidGen> {
    PromptBindings::new(
        PgPromptRepo::new(&rig.fx.h.pools),
        rig.gate().clone(),
        UlidGen,
    )
}

fn key_request(rig: &Rig, prompts: &[&str]) -> KeyRequest {
    KeyRequest {
        allowed_prompts: names(prompts),
        ..request(rig.fx.team, OwnerRef::User(rig.fx.owner))
    }
}

async fn issue(rig: &Rig, name: &str, prompts: &[&str]) -> Result<Issued, KeyError> {
    rig.keys()
        .create(
            &rig.fx.admin,
            key_request(rig, prompts),
            name,
            &json!({"name": name}),
        )
        .await
}

async fn org_admin(rig: &Rig, email: &str) -> Actor {
    let user: UserId = rig.fx.h.user(email, None).await;
    rig.fx
        .h
        .member(user, rig.fx.org, None, Role::OrgAdmin)
        .await
}

async fn stored_binding(rig: &Rig, team: TeamId) -> BTreeSet<String> {
    sqlx::query_scalar!(
        "SELECT allowed_prompts FROM teams WHERE id = $1",
        to_uuid(team.ulid())
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap()
    .into_iter()
    .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_prompt_is_allowed_only_when_the_key_and_the_team_both_list_it() {
    bounded(async {
        let mut rig = Rig::new("prompt_bind_layers").await;
        rig.grant(&LICENSED).await;
        let svc = bindings(&rig);
        let admin = org_admin(&rig, "admin@example.test").await;
        svc.set(&admin, rig.fx.team, names(&["a", "b"]))
            .await
            .unwrap();
        let key = issue(&rig, "k", &["a", "c"]).await.unwrap();
        rig.caught_up().await;
        let principal = rig.principal(&key).await;
        assert!(principal.prompts.permits("a"));
        assert!(!principal.prompts.permits("b"), "the key does not list b");
        assert!(!principal.prompts.permits("c"), "the team does not list c");
        assert!(!principal.prompts.permits("unknown"));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_or_a_team_with_no_binding_may_use_no_prompt() {
    bounded(async {
        let mut rig = Rig::new("prompt_bind_fail_closed").await;
        rig.grant(&LICENSED).await;
        let svc = bindings(&rig);
        let admin = org_admin(&rig, "admin@example.test").await;
        let unbound_key = issue(&rig, "unbound-key", &[]).await.unwrap();
        let bound_key = issue(&rig, "bound-key", &["a"]).await.unwrap();
        rig.caught_up().await;
        assert!(
            !rig.principal(&bound_key).await.prompts.permits("a"),
            "the team lists none"
        );

        svc.set(&admin, rig.fx.team, names(&["a"])).await.unwrap();
        rig.caught_up().await;
        assert!(
            !rig.principal(&unbound_key).await.prompts.permits("a"),
            "the key lists none"
        );
        assert!(rig.principal(&bound_key).await.prompts.permits("a"));

        svc.set(&admin, rig.fx.team, Vec::new()).await.unwrap();
        rig.caught_up().await;
        assert!(
            !rig.principal(&bound_key).await.prompts.permits("a"),
            "clearing the team closes it"
        );
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn binding_a_key_to_prompts_needs_the_scoped_prompts_license() {
    bounded(async {
        let rig = Rig::new("prompt_bind_key_license").await;
        let refused = issue(&rig, "licensed-only", &["a"]).await;
        assert!(matches!(
            refused,
            Err(KeyError::LicenseRequired {
                feature: FeatureId::ScopedPrompts
            })
        ));
        let keys = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM api_keys WHERE name = 'licensed-only'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(keys, 0, "a refused key is not stored");
        issue(&rig, "core", &[]).await.unwrap();
        rig.grant(&LICENSED).await;
        let issued = issue(&rig, "licensed", &["a"]).await.unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT allowed_prompts FROM api_keys WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(stored, names(&["a"]));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_rotated_key_keeps_the_prompts_of_its_predecessor() {
    bounded(async {
        let rig = Rig::new("prompt_bind_rotation").await;
        rig.grant(&LICENSED).await;
        let key = issue(&rig, "rotating", &["a", "b"]).await.unwrap();
        let successor = rig
            .keys()
            .rotate(&rig.fx.admin, key.key, "rotate-1", &json!({"rotate": true}))
            .await
            .unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT allowed_prompts FROM api_keys WHERE id = $1",
            to_uuid(successor.key.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(stored, names(&["a", "b"]));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_refuses_prompt_names_that_a_request_could_not_use() {
    bounded(async {
        let rig = Rig::new("prompt_bind_key_names").await;
        rig.grant(&LICENSED).await;
        for bad in ["", "a.v2", "bad\nname"] {
            let refused = issue(&rig, "bad-name", &[bad]).await;
            assert!(matches!(refused, Err(KeyError::Validation(_))), "{bad:?}");
        }
        let many: Vec<String> = (0..1001).map(|n| format!("p{n}")).collect();
        let request = KeyRequest {
            allowed_prompts: many,
            ..request(rig.fx.team, OwnerRef::User(rig.fx.owner))
        };
        let refused = rig
            .keys()
            .create(
                &rig.fx.admin,
                request,
                "too-many",
                &json!({"name": "too-many"}),
            )
            .await;
        assert!(matches!(refused, Err(KeyError::Validation(_))));
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_an_org_admin_of_the_team_changes_its_binding() {
    bounded(async {
        let rig = Rig::new("prompt_bind_roles").await;
        rig.grant(&LICENSED).await;
        let svc = bindings(&rig);
        let team = rig.fx.team;
        let other_org = rig.fx.h.org("other").await;
        let outsider_user = rig.fx.h.user("outsider@example.test", None).await;
        let outsider = rig
            .fx
            .h
            .member(outsider_user, other_org, None, Role::OrgAdmin)
            .await;
        assert_eq!(
            svc.set(&outsider, team, names(&["a"])).await,
            Err(BindingError::NotFound),
            "another organization's admin cannot tell the team exists"
        );
        assert_eq!(svc.get(&outsider, team).await, Err(BindingError::NotFound));
        assert_eq!(
            svc.set(&rig.fx.member, team, names(&["a"])).await,
            Err(BindingError::NotFound)
        );
        assert_eq!(
            svc.set(&rig.fx.admin, team, names(&["a"])).await,
            Err(BindingError::Forbidden),
            "a team admin reads the team but does not write its binding"
        );
        assert_eq!(
            svc.set(
                &rig.fx.h.root,
                TeamId::new(ulid::Ulid::new()),
                names(&["a"])
            )
            .await,
            Err(BindingError::NotFound)
        );
        assert!(stored_binding(&rig, team).await.is_empty());

        let admin = org_admin(&rig, "admin@example.test").await;
        svc.set(&admin, team, names(&["b", "a", "a"]))
            .await
            .unwrap();
        assert_eq!(svc.get(&admin, team).await.unwrap(), names(&["a", "b"]));
        svc.set(&rig.fx.h.root, team, names(&["a"])).await.unwrap();
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_team_binding_is_gated_by_license_and_only_narrowing_is_free() {
    bounded(async {
        let rig = Rig::new("prompt_bind_team_gate").await;
        let svc = bindings(&rig);
        let admin = org_admin(&rig, "admin@example.test").await;
        let team = rig.fx.team;
        assert_eq!(
            svc.set(&admin, team, names(&["a"])).await,
            Err(BindingError::LicenseRequired {
                feature: FeatureId::ScopedPrompts
            })
        );
        assert!(stored_binding(&rig, team).await.is_empty());
        svc.set(&admin, team, Vec::new()).await.unwrap();

        let license = rig.grant(&LICENSED).await;
        svc.set(&admin, team, names(&["a", "b"])).await.unwrap();
        rig.revoke(license).await;
        assert_eq!(
            svc.set(&admin, team, names(&["a", "z"])).await,
            Err(BindingError::LicenseRequired {
                feature: FeatureId::ScopedPrompts
            }),
            "adding a name widens the binding"
        );
        svc.set(&admin, team, names(&["a"])).await.unwrap();
        svc.set(&admin, team, Vec::new()).await.unwrap();
        assert!(stored_binding(&rig, team).await.is_empty());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invalid_or_excessive_names_are_refused_and_change_nothing() {
    bounded(async {
        let rig = Rig::new("prompt_bind_team_names").await;
        rig.grant(&LICENSED).await;
        let svc = bindings(&rig);
        let admin = org_admin(&rig, "admin@example.test").await;
        let team = rig.fx.team;
        for bad in ["", "a.v2", "bad\nname"] {
            assert_eq!(
                svc.set(&admin, team, names(&[bad])).await,
                Err(BindingError::Invalid),
                "{bad:?}"
            );
        }
        let many: Vec<String> = (0..1001).map(|n| format!("p{n}")).collect();
        assert_eq!(
            svc.set(&admin, team, many).await,
            Err(BindingError::Invalid)
        );
        assert!(stored_binding(&rig, team).await.is_empty());
        rig.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stale_expectation_is_a_conflict_and_the_audit_holds_hashes_only() {
    bounded(async {
        let rig = Rig::new("prompt_bind_team_audit").await;
        rig.grant(&LICENSED).await;
        let svc = bindings(&rig);
        let admin = org_admin(&rig, "admin@example.test").await;
        let team = rig.fx.team;
        svc.set(&admin, team, names(&["secret-prompt-name", "b"]))
            .await
            .unwrap();

        let entry = AuditEntry {
            id: litellm_domain::ids::EventId::new(ulid::Ulid::new()),
            actor_kind: AuditActorKind::System,
            actor_id: "test".to_owned(),
        };
        let stale = PgPromptRepo::new(&rig.fx.h.pools)
            .set_team_binding(&entry, team, &names(&["other"]), &names(&["x"]))
            .await;
        assert_eq!(stale, Err(PromptRepoError::VersionConflict));
        assert_eq!(
            stored_binding(&rig, team).await,
            ["secret-prompt-name", "b"]
                .map(str::to_owned)
                .into_iter()
                .collect()
        );

        let rows = sqlx::query_scalar!(
            "SELECT details FROM audit_log WHERE action = 'team.prompts_bind' ORDER BY id"
        )
        .fetch_all(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        let text = rows[0].to_string();
        assert!(!text.contains("secret-prompt-name"), "{text}");
        assert_eq!(rows[0]["hash_after"].as_str().map(str::len), Some(64));
        assert_eq!(rows[0]["count"], 2);
        rig.stop().await;
    })
    .await;
}
