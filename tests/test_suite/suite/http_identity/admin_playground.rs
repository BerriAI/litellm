//! `POST /admin/v1/me/playground-keys` (plan P10 Task 13b; design §8.11.3, §8.25.1): the console
//! user's one-hour key for the playground and the assistant, over the real authentication chain
//! (console session with CSRF, master key, API keys), PostgreSQL and Redis.

use std::str::FromStr;

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{ApiKeyId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewMembership, NewTeam};
use serde_json::{Value, json};
use sqlx::PgPool;

use super::admin_identity::{AdminRig, Browser, MASTER, code};
use super::{PASSWORD, Req, body_json};

const PATH: &str = "/admin/v1/me/playground-keys";

struct KeyRow {
    origin: String,
    state: String,
    scopes: Vec<String>,
    owner: Option<uuid::Uuid>,
    ttl_seconds: Option<i64>,
    issued_age_seconds: Option<i64>,
}

async fn key_row(pool: &PgPool, id: &str) -> KeyRow {
    let id = to_uuid(ApiKeyId::from_str(id).unwrap().ulid());
    let row = sqlx::query!(
        r#"SELECT origin, state, scopes, owner_user_id,
                  (extract(epoch from expires_at - issued_at))::bigint AS "ttl_seconds",
                  (extract(epoch from now() - issued_at))::bigint AS "issued_age_seconds"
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
        ttl_seconds: row.ttl_seconds,
        issued_age_seconds: row.issued_age_seconds,
    }
}

/// A rig with a console user who is a member of the fixture team.
async fn member(case: &str) -> (AdminRig, UserId, Browser) {
    let rig = AdminRig::new(case).await;
    let base = &rig.base;
    let user = base
        .user_with_password("playground-member@example.test", PASSWORD)
        .await;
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
    let browser = rig.login("playground-member@example.test", PASSWORD).await;
    (rig, user, browser)
}

fn request(browser: &Browser, team: TeamId) -> Req {
    browser
        .write(Method::POST, PATH)
        .json(&json!({"team_id": team.to_string()}))
}

async fn issue(rig: &AdminRig, browser: &Browser, team: TeamId) -> (StatusCode, Value) {
    let resp = request(browser, team).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn issues_a_one_hour_inference_and_mcp_key_owned_by_the_caller() {
    let (rig, user, browser) = member("playground_issue").await;
    let resp = request(&browser, rig.base.team).send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(resp.headers()["cache-control"], "no-store");
    let body = body_json(resp).await;
    let secret = body["secret"].as_str().unwrap();
    assert!(secret.starts_with("sk-"));
    let row = key_row(&rig.base.pool, body["key_id"].as_str().unwrap()).await;
    assert_eq!(row.origin, "playground");
    assert_eq!(row.state, "active");
    let mut scopes = row.scopes;
    scopes.sort();
    assert_eq!(scopes, ["inference", "mcp"]);
    assert_eq!(row.owner, Some(to_uuid(user.ulid())));
    assert_eq!(row.ttl_seconds, Some(3600));
    assert!(row.issued_age_seconds.unwrap() < 60);
}

#[tokio::test]
async fn the_secret_is_neither_audited_nor_queued_nor_listed_again() {
    let (rig, _, browser) = member("playground_secret").await;
    let (status, body) = issue(&rig, &browser, rig.base.team).await;
    assert_eq!(status, StatusCode::CREATED);
    let secret = body["secret"].as_str().unwrap().to_owned();
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE details::text LIKE '%' || $1 || '%'"#,
        secret
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(audited, 0);
    let queued = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox WHERE metadata::text LIKE '%' || $1 || '%'"#,
        secret
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(queued, 0);
    let actions = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'key.create' AND target_id = $1"#,
        body["key_id"].as_str().unwrap()
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(actions, 1);
}

#[tokio::test]
async fn a_new_request_revokes_the_previous_key_so_one_is_live() {
    let (rig, user, browser) = member("playground_replace").await;
    let (_, first) = issue(&rig, &browser, rig.base.team).await;
    let (_, second) = issue(&rig, &browser, rig.base.team).await;
    let first = key_row(&rig.base.pool, first["key_id"].as_str().unwrap()).await;
    let second = key_row(&rig.base.pool, second["key_id"].as_str().unwrap()).await;
    assert_eq!(first.state, "revoked");
    assert_eq!(second.state, "active");
    assert_eq!(live_playground_keys(&rig, user).await, 1);
}

#[tokio::test]
async fn concurrent_requests_leave_exactly_one_live_key() {
    let (rig, user, browser) = member("playground_concurrent").await;
    let team = rig.base.team;
    let (a, b, c, d) = tokio::join!(
        issue(&rig, &browser, team),
        issue(&rig, &browser, team),
        issue(&rig, &browser, team),
        issue(&rig, &browser, team),
    );
    for (status, _) in [a, b, c, d] {
        assert_eq!(status, StatusCode::CREATED);
    }
    assert_eq!(live_playground_keys(&rig, user).await, 1);
}

async fn live_playground_keys(rig: &AdminRig, user: UserId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM api_keys
            WHERE owner_user_id = $1 AND origin = 'playground' AND state = 'active'"#,
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn other_users_keys_are_never_revoked() {
    let (rig, user, browser) = member("playground_isolation").await;
    let base = &rig.base;
    let other = base
        .user_with_password("playground-other@example.test", PASSWORD)
        .await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user: other,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let other_browser = rig.login("playground-other@example.test", PASSWORD).await;
    issue(&rig, &other_browser, base.team).await;
    issue(&rig, &browser, base.team).await;
    issue(&rig, &browser, base.team).await;
    assert_eq!(live_playground_keys(&rig, user).await, 1);
    assert_eq!(live_playground_keys(&rig, other).await, 1);
}

#[tokio::test]
async fn a_team_the_caller_is_not_a_member_of_is_forbidden_and_writes_nothing() {
    let (rig, user, browser) = member("playground_foreign").await;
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
    let (status, body) = issue(&rig, &browser, foreign).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&body), "forbidden");
    assert_eq!(live_playground_keys(&rig, user).await, 0);
    let unknown = TeamId::new(ulid::Ulid::new());
    let (status, body) = issue(&rig, &browser, unknown).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "a missing team looks like a foreign one"
    );
    assert_eq!(code(&body), "forbidden");
}

#[tokio::test]
async fn only_a_console_session_may_ask() {
    let (rig, _, _) = member("playground_callers").await;
    let team = rig.base.team.to_string();
    let anonymous = Req::post(PATH)
        .json(&json!({"team_id": team}))
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    let master = rig
        .key(Method::POST, PATH)
        .json(&json!({"team_id": team}))
        .send(&rig.app)
        .await;
    assert!(
        matches!(
            master.status(),
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
        ),
        "the master key ({MASTER}) is not a console user: {}",
        master.status()
    );
}

#[tokio::test]
async fn malformed_requests_are_refused_before_any_key_is_made() {
    let (rig, user, browser) = member("playground_bad_requests").await;
    let team = rig.base.team.to_string();
    for body in [
        json!({}),
        json!({"team_id": "not-a-team"}),
        json!({"team_id": team, "scopes": ["admin:write"]}),
        json!({"team_id": team, "expires_at": "2099-01-01T00:00:00Z"}),
    ] {
        let resp = browser
            .write(Method::POST, PATH)
            .json(&body)
            .send(&rig.app)
            .await;
        assert!(
            resp.status().is_client_error(),
            "{body} answered {}",
            resp.status()
        );
    }
    assert_eq!(live_playground_keys(&rig, user).await, 0);
}
