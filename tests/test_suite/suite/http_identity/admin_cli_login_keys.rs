//! `POST /admin/v1/me/cli-keys` (design §8.11.3, §8.27.1): the key the CLI login issues to a
//! signed-in user, over the real authentication chain, PostgreSQL and Redis.

use std::str::FromStr;

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{ApiKeyId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewMembership, NewTeam};
use serde_json::{Value, json};
use sqlx::PgPool;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, Req, body_json};

const PATH: &str = "/admin/v1/me/cli-keys";
const NAME: &str = "integration:claude:laptop.example.test";
const DEFAULT_TTL_SECONDS: i64 = 30 * 86_400;

struct KeyRow {
    origin: String,
    state: String,
    scopes: Vec<String>,
    owner: Option<uuid::Uuid>,
    name: Option<String>,
    ttl_seconds: Option<i64>,
}

async fn key_row(pool: &PgPool, id: &str) -> KeyRow {
    let id = to_uuid(ApiKeyId::from_str(id).unwrap().ulid());
    let row = sqlx::query!(
        r#"SELECT origin, state, scopes, owner_user_id, name,
                  (extract(epoch from expires_at - issued_at))::bigint AS "ttl_seconds"
             FROM api_keys WHERE id = $1"#,
        id
    )
    .fetch_one(pool)
    .await
    .unwrap();
    KeyRow {
        origin: row.origin,
        state: row.state,
        scopes: row.scopes,
        owner: row.owner_user_id,
        name: row.name,
        ttl_seconds: row.ttl_seconds,
    }
}

async fn member_of(rig: &AdminRig, email: &str) -> (UserId, Browser) {
    let base = &rig.base;
    let user = base.user_with_password(email, PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    (user, rig.login(email, PASSWORD).await)
}

fn request(browser: &Browser, body: &Value) -> Req {
    browser.write(Method::POST, PATH).json(body)
}

async fn issue(rig: &AdminRig, browser: &Browser, body: &Value) -> (StatusCode, Value) {
    let resp = request(browser, body).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn live_cli_keys(rig: &AdminRig, user: UserId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM api_keys
            WHERE owner_user_id = $1 AND origin = 'cli_login' AND state = 'active'"#,
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn issues_an_inference_only_key_owned_by_the_caller_with_the_default_lifetime() {
    let rig = AdminRig::new("cli_login_issue").await;
    let (user, browser) = member_of(&rig, "cli-member@example.test").await;
    let body = json!({"team_id": rig.base.team.to_string(), "name": NAME});
    let resp = request(&browser, &body).send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(resp.headers()["cache-control"], "no-store");
    let reply = body_json(resp).await;
    assert!(reply["secret"].as_str().unwrap().starts_with("sk-"));
    assert_eq!(reply["scopes"], json!(["inference"]));
    let row = key_row(&rig.base.pool, reply["key_id"].as_str().unwrap()).await;
    assert_eq!(row.origin, "cli_login");
    assert_eq!(row.state, "active");
    assert_eq!(row.scopes, ["inference"]);
    assert_eq!(row.owner, Some(to_uuid(user.ulid())));
    assert_eq!(row.name.as_deref(), Some(NAME));
    assert_eq!(row.ttl_seconds, Some(DEFAULT_TTL_SECONDS));
}

#[tokio::test]
async fn admin_read_is_added_only_when_asked_for_and_nothing_wider_is_ever_issued() {
    let rig = AdminRig::new("cli_login_scopes").await;
    let (_, browser) = member_of(&rig, "cli-scopes@example.test").await;
    let team = rig.base.team.to_string();
    let (status, reply) = issue(
        &rig,
        &browser,
        &json!({"team_id": team, "name": NAME, "admin_read": true}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let row = key_row(&rig.base.pool, reply["key_id"].as_str().unwrap()).await;
    let mut scopes = row.scopes;
    scopes.sort();
    assert_eq!(scopes, ["admin:read", "inference"]);
    // The caller cannot name scopes, a lifetime or an owner.
    for extra in [
        json!({"scopes": ["admin:write"]}),
        json!({"expires_at": "2099-01-01T00:00:00Z"}),
        json!({"owner_user_id": "x"}),
    ] {
        let mut body = json!({"team_id": team, "name": NAME});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, _) = issue(&rig, &browser, &body).await;
        assert!(status.is_client_error(), "{body} answered {status}");
    }
}

#[tokio::test]
async fn issuing_again_under_the_same_name_revokes_the_previous_key_in_any_team() {
    let rig = AdminRig::new("cli_login_replace").await;
    let (user, browser) = member_of(&rig, "cli-replace@example.test").await;
    let base = &rig.base;
    let second_team = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: base.org,
                name: "second".to_owned(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org: base.org,
                team: Some(second_team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let team = base.team.to_string();
    let (_, first) = issue(&rig, &browser, &json!({"team_id": team, "name": NAME})).await;
    let (_, other_name) = issue(
        &rig,
        &browser,
        &json!({"team_id": team, "name": "integration:codex:laptop.example.test"}),
    )
    .await;
    let (status, second) = issue(
        &rig,
        &browser,
        &json!({"team_id": second_team.to_string(), "name": NAME}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(second["replaced_key_ids"], json!([first["key_id"]]));
    let first = key_row(&rig.base.pool, first["key_id"].as_str().unwrap()).await;
    let second = key_row(&rig.base.pool, second["key_id"].as_str().unwrap()).await;
    let other_name = key_row(&rig.base.pool, other_name["key_id"].as_str().unwrap()).await;
    assert_eq!(first.state, "revoked");
    assert_eq!(second.state, "active");
    assert_eq!(other_name.state, "active", "another name is another key");
    assert_eq!(live_cli_keys(&rig, user).await, 2);
}

#[tokio::test]
async fn concurrent_requests_for_one_name_leave_exactly_one_live_key() {
    let rig = AdminRig::new("cli_login_concurrent").await;
    let (user, browser) = member_of(&rig, "cli-concurrent@example.test").await;
    let body = json!({"team_id": rig.base.team.to_string(), "name": NAME});
    let (a, b, c) = tokio::join!(
        issue(&rig, &browser, &body),
        issue(&rig, &browser, &body),
        issue(&rig, &browser, &body),
    );
    for (status, _) in [a, b, c] {
        assert_eq!(status, StatusCode::CREATED);
    }
    assert_eq!(live_cli_keys(&rig, user).await, 1);
}

#[tokio::test]
async fn other_users_keys_of_the_same_name_are_never_revoked() {
    let rig = AdminRig::new("cli_login_isolation").await;
    let (user, browser) = member_of(&rig, "cli-iso-a@example.test").await;
    let (other, other_browser) = member_of(&rig, "cli-iso-b@example.test").await;
    let body = json!({"team_id": rig.base.team.to_string(), "name": NAME});
    issue(&rig, &other_browser, &body).await;
    issue(&rig, &browser, &body).await;
    issue(&rig, &browser, &body).await;
    assert_eq!(live_cli_keys(&rig, user).await, 1);
    assert_eq!(live_cli_keys(&rig, other).await, 1);
}

#[tokio::test]
async fn a_team_the_caller_is_not_a_member_of_is_forbidden_even_for_admin_read() {
    let rig = AdminRig::new("cli_login_foreign").await;
    let (user, browser) = member_of(&rig, "cli-foreign@example.test").await;
    let base = &rig.base;
    let foreign = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: base.org,
                name: "other".to_owned(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    for admin_read in [false, true] {
        let (status, body) = issue(
            &rig,
            &browser,
            &json!({"team_id": foreign.to_string(), "name": NAME, "admin_read": admin_read}),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(code(&body), "forbidden");
    }
    let unknown = TeamId::new(ulid::Ulid::new());
    let (status, _) = issue(
        &rig,
        &browser,
        &json!({"team_id": unknown.to_string(), "name": NAME}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(live_cli_keys(&rig, user).await, 0);
}

#[tokio::test]
async fn only_a_signed_in_user_may_ask() {
    let rig = AdminRig::new("cli_login_callers").await;
    let team = rig.base.team.to_string();
    let body = json!({"team_id": team, "name": NAME});
    let anonymous = Req::post(PATH).json(&body).send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    let master = rig.key(Method::POST, PATH).json(&body).send(&rig.app).await;
    assert!(
        matches!(
            master.status(),
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
        ),
        "the master key is not a user: {}",
        master.status()
    );
    let issued =
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM api_keys WHERE origin = 'cli_login'"#)
            .fetch_one(&rig.base.pool)
            .await
            .unwrap();
    assert_eq!(issued, 0);
}

#[tokio::test]
async fn names_other_than_integration_agent_host_are_refused() {
    let rig = AdminRig::new("cli_login_names").await;
    let (user, browser) = member_of(&rig, "cli-names@example.test").await;
    let team = rig.base.team.to_string();
    for name in [
        "",
        "playground",
        "integration:claude",
        "integration::host",
        "integration:claude:",
        "integration:Claude:host",
        "integration:claude:host name",
    ] {
        let (status, _) = issue(&rig, &browser, &json!({"team_id": team, "name": name})).await;
        assert!(status.is_client_error(), "`{name}` answered {status}");
    }
    assert_eq!(live_cli_keys(&rig, user).await, 0);
}
