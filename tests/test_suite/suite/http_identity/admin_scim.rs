//! `/admin/v1/identity-providers/{id}/scim-group-links` and SCIM token rotation (plan Task 30,
//! E-T28-3 follow-up of Task 29; design §8.21.7, §8.21.14) over the real use cases.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{IdentityProviderId, OrgId, TeamId};
use litellm_ports::tenancy::{NewMembership, NewOrg, NewTeam};
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, Req, body_json};
use crate::support::bounded;

fn idem() -> String {
    Ulid::new().to_string()
}

async fn audit_rows(rig: &AdminRig, action: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
        action
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

async fn scim_provider(rig: &AdminRig, owner: Option<OrgId>, name: &str) -> String {
    let mut body = json!({"name": name, "kind": "scim", "config": {}, "max_role": "member"});
    if let Some(org) = owner {
        body["owner_org"] = json!(org.to_string());
    }
    let created = rig
        .key(Method::POST, "/admin/v1/identity-providers")
        .header("idempotency-key", &idem())
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(created.status(), StatusCode::CREATED);
    body_json(created).await["id"].as_str().unwrap().to_owned()
}

async fn team_of(rig: &AdminRig, org: OrgId, name: &str) -> TeamId {
    rig.base
        .tenancy
        .create_team(
            &rig.base.root,
            NewTeam {
                org,
                name: name.to_owned(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap()
}

async fn org_admin(rig: &AdminRig, org: OrgId, email: &str) -> Browser {
    let user = rig.base.user_with_password(email, PASSWORD).await;
    rig.base
        .tenancy
        .add_membership(
            &rig.base.root,
            NewMembership {
                user,
                org,
                team: None,
                project: None,
                role: Role::OrgAdmin,
            },
        )
        .await
        .unwrap();
    rig.login(email, PASSWORD).await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn scim_group_links_crud_and_scope() {
    bounded(async {
        let rig = AdminRig::new("admin_scim_links").await;
        rig.base.grant(&["scim", "org_idp"]).await;
        rig.bootstrap().await;
        let base = &rig.base;
        let ops = team_of(&rig, base.org, "ops").await;
        let other_org = base
            .tenancy
            .create_org(
                &base.root,
                NewOrg {
                    name: "other".to_owned(),
                },
            )
            .await
            .unwrap();
        let foreign = team_of(&rig, other_org, "foreign").await;

        let platform = scim_provider(&rig, None, "platform-directory").await;
        let links = format!("/admin/v1/identity-providers/{platform}/scim-group-links");
        let created = rig
            .key(Method::POST, &links)
            .json(&json!({"external_group": "Engineering", "team_id": base.team.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created = body_json(created).await;
        assert_eq!(created["external_group"], "Engineering");
        assert_eq!(created["team_id"], json!(base.team.to_string()));

        let listed = body_json(rig.key(Method::GET, &links).send(&rig.app).await).await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);
        let one = format!("{links}/Engineering");
        let got = rig.key(Method::GET, &one).send(&rig.app).await;
        assert_eq!(got.status(), StatusCode::OK);
        assert_eq!(body_json(got).await["team_id"], json!(base.team.to_string()));
        let missing = rig.key(Method::GET, &format!("{links}/Nobody")).send(&rig.app).await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let again = rig
            .key(Method::POST, &links)
            .json(&json!({"external_group": "Engineering", "team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(again.status(), StatusCode::CONFLICT);
        assert_eq!(code(&body_json(again).await), "duplicate");

        let moved = rig
            .key(Method::PUT, &one)
            .json(&json!({"team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(moved.status(), StatusCode::OK);
        assert_eq!(body_json(moved).await["team_id"], json!(ops.to_string()));
        let move_missing = rig
            .key(Method::PUT, &format!("{links}/Nobody"))
            .json(&json!({"team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(move_missing.status(), StatusCode::NOT_FOUND);

        let unknown_team = rig
            .key(Method::POST, &links)
            .json(&json!({"external_group": "Ghosts", "team_id": TeamId::new(Ulid::new()).to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(unknown_team.status(), StatusCode::BAD_REQUEST);
        let bad_name = rig
            .key(Method::POST, &links)
            .json(&json!({"external_group": "", "team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(bad_name.status(), StatusCode::BAD_REQUEST);

        let removed = rig.key(Method::DELETE, &one).send(&rig.app).await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        let removed_again = rig.key(Method::DELETE, &one).send(&rig.app).await;
        assert_eq!(removed_again.status(), StatusCode::NOT_FOUND);
        for action in [
            "scim.group_link.create",
            "scim.group_link.update",
            "scim.group_link.delete",
        ] {
            assert_eq!(audit_rows(&rig, action).await, 1, "{action}");
        }

        let owned = scim_provider(&rig, Some(base.org), "org-directory").await;
        let owned_links = format!("/admin/v1/identity-providers/{owned}/scim-group-links");
        let outside = rig
            .key(Method::POST, &owned_links)
            .json(&json!({"external_group": "Engineering", "team_id": foreign.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(
            outside.status(),
            StatusCode::BAD_REQUEST,
            "an organization provider links only teams of its own organization"
        );
        let own_admin = org_admin(&rig, base.org, "own-admin@example.test").await;
        let by_own = own_admin
            .write(Method::POST, &owned_links)
            .json(&json!({"external_group": "Engineering", "team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(by_own.status(), StatusCode::CREATED);

        let stranger = org_admin(&rig, other_org, "stranger-admin@example.test").await;
        let by_stranger = stranger
            .write(Method::POST, &owned_links)
            .json(&json!({"external_group": "Ops", "team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(by_stranger.status(), StatusCode::FORBIDDEN);
        let read_by_stranger = stranger.get(&owned_links).send(&rig.app).await;
        assert_eq!(read_by_stranger.status(), StatusCode::FORBIDDEN);
        let on_platform = own_admin
            .write(Method::POST, &links)
            .json(&json!({"external_group": "Ops", "team_id": ops.to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(
            on_platform.status(),
            StatusCode::FORBIDDEN,
            "an organization admin does not manage a platform provider"
        );
        let anonymous = Req::get(&owned_links).send(&rig.app).await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    })
    .await;
}

fn token_of(body: &Value) -> String {
    body["token"].as_str().unwrap().to_owned()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn scim_token_rotation_issues_a_successor_once() {
    bounded(async {
        let rig = AdminRig::new("admin_scim_rotate").await;
        rig.base.grant(&["scim"]).await;
        rig.bootstrap().await;
        let provider = scim_provider(&rig, None, "rotating-directory").await;
        let tokens = format!("/admin/v1/identity-providers/{provider}/scim-tokens");

        let first = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &idem())
            .json(&json!({"ttl_seconds": 86_400, "allowed_cidrs": ["10.0.0.0/8"]}))
            .send(&rig.app)
            .await;
        assert_eq!(first.status(), StatusCode::CREATED);
        let first = body_json(first).await;
        let first_id = first["id"].as_str().unwrap().to_owned();
        let rotate = format!("{tokens}/{first_id}/rotate");

        let no_key = rig.key(Method::POST, &rotate).send(&rig.app).await;
        assert_eq!(no_key.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code(&body_json(no_key).await), "idempotency_key_required");

        let key = idem();
        let second = rig
            .key(Method::POST, &rotate)
            .header("idempotency-key", &key)
            .send(&rig.app)
            .await;
        assert_eq!(second.status(), StatusCode::CREATED);
        let second = body_json(second).await;
        assert_ne!(second["id"], first["id"]);
        assert_ne!(token_of(&second), token_of(&first));
        assert!(token_of(&second).starts_with("scim-"));

        let replay = rig
            .key(Method::POST, &rotate)
            .header("idempotency-key", &key)
            .send(&rig.app)
            .await;
        assert_eq!(replay.status(), StatusCode::CONFLICT);
        let replay_body = body_json(replay).await;
        assert_eq!(code(&replay_body), "secret_already_issued");
        assert!(!replay_body.to_string().contains(&token_of(&second)));

        let listed = body_json(rig.key(Method::GET, &tokens).send(&rig.app).await).await;
        let items = listed["items"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        let successor = items.iter().find(|t| t["id"] == second["id"]).unwrap();
        let original = items.iter().find(|t| t["id"] == first["id"]).unwrap();
        assert_eq!(successor["allowed_cidrs"], json!(["10.0.0.0/8"]));
        assert_eq!(
            original["revoked_at"],
            Value::Null,
            "the old token stays valid"
        );
        assert!(!listed.to_string().contains(&token_of(&second)));

        let third = rig
            .key(Method::POST, &rotate)
            .header("idempotency-key", &idem())
            .send(&rig.app)
            .await;
        assert_eq!(third.status(), StatusCode::CONFLICT);
        assert_eq!(code(&body_json(third).await), "too_many_tokens");

        let revoked = rig
            .key(Method::DELETE, &format!("{tokens}/{first_id}"))
            .send(&rig.app)
            .await;
        assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
        let revoked_rotate = rig
            .key(Method::POST, &rotate)
            .header("idempotency-key", &idem())
            .send(&rig.app)
            .await;
        assert_eq!(
            revoked_rotate.status(),
            StatusCode::NOT_FOUND,
            "a revoked token is not rotated"
        );
        let next = rig
            .key(
                Method::POST,
                &format!("{tokens}/{}/rotate", second["id"].as_str().unwrap()),
            )
            .header("idempotency-key", &idem())
            .send(&rig.app)
            .await;
        assert_eq!(next.status(), StatusCode::CREATED);
        assert_eq!(audit_rows(&rig, "scim.token.create").await, 3);

        let stranger = org_admin(&rig, rig.base.org, "rotate-org-admin@example.test").await;
        let by_stranger = stranger
            .write(
                Method::POST,
                &format!("{tokens}/{}/rotate", second["id"].as_str().unwrap()),
            )
            .header("idempotency-key", &idem())
            .send(&rig.app)
            .await;
        assert_eq!(by_stranger.status(), StatusCode::FORBIDDEN);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn scim_token_plaintext_is_in_the_creating_response_only() {
    bounded(async {
        let rig = AdminRig::new("admin_scim_plaintext_once").await;
        rig.bootstrap().await;
        // A provider that exists while the deployment holds no SCIM license (a license that lapsed
        // after the provider was made): the repository writes it past the gate, as the gate only
        // guards the management write.
        let provider = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(provider, None, ProviderKind::Scim, json!({}))
            .await;
        let tokens = format!("/admin/v1/identity-providers/{provider}/scim-tokens");

        let unlicensed = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &idem())
            .json(&json!({}))
            .send(&rig.app)
            .await;
        assert_eq!(unlicensed.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(unlicensed).await), "license_required");

        rig.base.grant(&["scim"]).await;
        let key = idem();
        let created = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &key)
            .json(&json!({"ttl_seconds": 3600}))
            .send(&rig.app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created = body_json(created).await;
        let secret = token_of(&created);
        assert!(secret.starts_with("scim-"));

        let listed = rig.key(Method::GET, &tokens).send(&rig.app).await;
        assert_eq!(listed.status(), StatusCode::OK);
        assert!(!body_json(listed).await.to_string().contains(&secret));

        let replay = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &key)
            .json(&json!({"ttl_seconds": 3600}))
            .send(&rig.app)
            .await;
        assert_eq!(replay.status(), StatusCode::CONFLICT);
        let replay = body_json(replay).await;
        assert_eq!(code(&replay), "secret_already_issued");
        assert!(!replay.to_string().contains(&secret));
    })
    .await;
}
