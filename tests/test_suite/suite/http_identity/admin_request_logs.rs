//! `/admin/v1/request-logs`, `/admin/v1/sessions/{id}/request-logs` and `/admin/v1/analytics/*`
//! (plan P10 Tasks 30 and 31; design §8.26.5) over the real authentication chain and PostgreSQL.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::tenancy::{NewMembership, NewOrg, NewTeam};
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json, header};

fn window() -> String {
    let now = jiff::Timestamp::now();
    let from = now.checked_sub(jiff::SignedDuration::from_hours(24)).unwrap();
    let to = now.checked_add(jiff::SignedDuration::from_hours(24)).unwrap();
    format!("from={from}&to={to}")
}

struct Seed {
    org: Option<OrgId>,
    team: Option<TeamId>,
    user: Option<UserId>,
    outcome: &'static str,
    status: i16,
    body: Option<&'static str>,
}

async fn seed(rig: &AdminRig, s: Seed) -> String {
    let id = format!("req_{}", Ulid::new());
    let pool = &rig.base.pool;
    sqlx::query!(
        r#"INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, http_status,
                                     org_id, team_id, user_id, key_prefix, body_stored, cost_display)
           VALUES ($1, now(), 'inference', 'chat', $2, $3, $4, $5, $6, $7, $8, 999)"#,
        id,
        s.outcome,
        s.status,
        s.org.map(|o| to_uuid(o.ulid())),
        s.team.map(|t| to_uuid(t.ulid())),
        s.user.map(|u| to_uuid(u.ulid())),
        (s.outcome == "rejected_auth").then_some("abcdefgh"),
        s.body.is_some()
    )
    .execute(pool)
    .await
    .unwrap();
    if let (Some(text), Some(team)) = (s.body, s.team) {
        let sealed: Vec<u8> = text.bytes().map(|b| b ^ 0x5a).collect();
        sqlx::query!(
            r#"INSERT INTO request_log_bodies (started_at, request_id, team_id, dek_id, request_body, response_body, truncated)
               SELECT started_at, request_id, $2, 'team', $3, $3, false FROM request_logs WHERE request_id = $1"#,
            id,
            to_uuid(team.ulid()),
            sealed
        )
        .execute(pool)
        .await
        .unwrap();
    }
    id
}

async fn member_of(rig: &AdminRig, email: &str, role: Role, org: OrgId, team: Option<TeamId>) -> (UserId, Browser) {
    let base = &rig.base;
    let user = base.user_with_password(email, PASSWORD).await;
    base.tenancy
        .add_membership(&base.root, NewMembership { user, org, team, project: None, role })
        .await
        .unwrap();
    (user, rig.login(email, PASSWORD).await)
}

fn ids(page: &Value) -> Vec<String> {
    page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["request_id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn list_needs_a_window_of_at_most_31_days_and_a_selective_filter_beyond_7() {
    let rig = AdminRig::new("rl_http_window").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let now = jiff::Timestamp::now();
    let ago = |days: i64| now.checked_sub(jiff::SignedDuration::from_hours(24 * days)).unwrap();
    let get = |q: String| admin.get(&format!("/admin/v1/request-logs?{q}"));
    assert_eq!(get(String::new()).send(&rig.app).await.status(), StatusCode::BAD_REQUEST);
    let over_month = get(format!("from={}&to={now}", ago(32))).send(&rig.app).await;
    assert_eq!(over_month.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let wide = get(format!("from={}&to={now}", ago(10))).send(&rig.app).await;
    assert_eq!(wide.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&body_json(wide).await), "validation_failed");
    let selective = get(format!("from={}&to={now}&session_id=s1", ago(10))).send(&rig.app).await;
    assert_eq!(selective.status(), StatusCode::OK);
    let narrow = get(format!("from={}&to={now}", ago(6))).send(&rig.app).await;
    assert_eq!(narrow.status(), StatusCode::OK);
}

#[tokio::test]
async fn scopes_member_own_rows_org_admin_own_org_auth_failures_platform_only() {
    let rig = AdminRig::new("rl_http_scopes").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base.tenancy.create_org(&base.root, NewOrg { name: "other".into() }).await.unwrap();
    let other_team = base
        .tenancy
        .create_team(&base.root, NewTeam { org: other, name: "t".into() })
        .await
        .unwrap();
    let (me, member) = member_of(&rig, "m@example.test", Role::Member, base.org, Some(base.team)).await;
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let own = seed(&rig, Seed { org: Some(base.org), team: Some(base.team), user: Some(me), outcome: "success", status: 200, body: None }).await;
    let colleague = seed(&rig, Seed { org: Some(base.org), team: Some(base.team), user: None, outcome: "success", status: 200, body: None }).await;
    let foreign = seed(&rig, Seed { org: Some(other), team: Some(other_team), user: None, outcome: "success", status: 200, body: None }).await;
    let anonymous = seed(&rig, Seed { org: None, team: None, user: None, outcome: "rejected_auth", status: 401, body: None }).await;
    let list = |who: &Browser| {
        let uri = format!("/admin/v1/request-logs?{}", window());
        who.get(&uri).send(&rig.app)
    };
    let admin = rig.admin_browser().await;
    let all = ids(&body_json(list(&admin).await).await);
    for id in [&own, &colleague, &foreign, &anonymous] {
        assert!(all.contains(id));
    }
    let member_sees = ids(&body_json(list(&member).await).await);
    assert_eq!(member_sees, vec![own.clone()], "a member sees only its own rows");
    let admin_sees = ids(&body_json(list(&org_admin).await).await);
    assert!(admin_sees.contains(&own) && admin_sees.contains(&colleague));
    assert!(!admin_sees.contains(&foreign) && !admin_sees.contains(&anonymous));
    // A row outside the scope is not found, like one that does not exist.
    let hidden = member.get(&format!("/admin/v1/request-logs/{colleague}")).send(&rig.app).await;
    assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
    let missing = member
        .get(&format!("/admin/v1/request-logs/req_{}", Ulid::new()))
        .send(&rig.app)
        .await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let detail = body_json(admin.get(&format!("/admin/v1/request-logs/{own}")).send(&rig.app).await).await;
    assert_eq!(detail["cost_display"], "999", "the detail carries the display cost, the list does not");
    let listed = body_json(list(&admin).await).await;
    assert!(listed["items"][0].get("cost_display").is_none());
}

#[tokio::test]
async fn body_read_is_platform_only_audited_and_served_as_json_with_nosniff() {
    let rig = AdminRig::new("rl_http_body").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let stored = seed(&rig, Seed { org: Some(base.org), team: Some(base.team), user: None, outcome: "success", status: 200, body: Some("hello") }).await;
    let unstored = seed(&rig, Seed { org: Some(base.org), team: Some(base.team), user: None, outcome: "success", status: 200, body: None }).await;
    let admin = rig.admin_browser().await;
    let uri = |id: &str| format!("/admin/v1/request-logs/{id}/body");
    let denied = org_admin.get(&uri(&stored)).send(&rig.app).await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN, "pinned rule oa_body");
    let audits = || async {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'request_logs.read_body'"#)
            .fetch_one(&base.pool)
            .await
            .unwrap()
    };
    assert_eq!(audits().await, 0, "a refused read writes no audit row");
    let resp = admin.get(&uri(&stored)).send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(header(&resp, "content-type").as_deref(), Some("application/json"));
    assert_eq!(header(&resp, "x-content-type-options").as_deref(), Some("nosniff"));
    assert_eq!(header(&resp, "cache-control").as_deref(), Some("no-store"));
    let body = body_json(resp).await;
    assert_eq!((body["request"].as_str(), body["response"].as_str()), (Some("hello"), Some("hello")));
    assert_eq!(audits().await, 1);
    let audit = sqlx::query!("SELECT target_id, details FROM audit_log WHERE action = 'request_logs.read_body'")
        .fetch_one(&base.pool)
        .await
        .unwrap();
    assert_eq!(audit.target_id, stored);
    assert!(!audit.details.to_string().contains("hello"), "the audit row has no content");
    let none = admin.get(&uri(&unstored)).send(&rig.app).await;
    assert_eq!(none.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn erasure_needs_an_idempotency_key_one_subject_and_an_org_admin_names_its_own_org() {
    let rig = AdminRig::new("rl_http_erasure").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base.tenancy.create_org(&base.root, NewOrg { name: "other".into() }).await.unwrap();
    let (user, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let post = |who: &Browser, key: Option<&str>, body: Value| {
        let mut req = who.write(Method::POST, "/admin/v1/request-logs/erasure").json(&body);
        if let Some(key) = key {
            req = req.header("idempotency-key", key);
        }
        req.send(&rig.app)
    };
    let subject = json!({"user_id": user.to_string(), "org_id": base.org.to_string()});
    assert_eq!(post(&org_admin, None, subject.clone()).await.status(), StatusCode::BAD_REQUEST);
    let two = json!({"user_id": user.to_string(), "end_user_id": Ulid::new().to_string(), "org_id": base.org.to_string()});
    assert_eq!(post(&org_admin, Some("k1"), two).await.status(), StatusCode::BAD_REQUEST);
    // An organization admin that names another organization is refused, as is one that names none.
    let foreign = json!({"user_id": user.to_string(), "org_id": other.to_string()});
    assert_eq!(post(&org_admin, Some("k2"), foreign).await.status(), StatusCode::FORBIDDEN);
    let unscoped = json!({"user_id": user.to_string()});
    assert_eq!(post(&org_admin, Some("k3"), unscoped).await.status(), StatusCode::FORBIDDEN);
    let accepted = post(&org_admin, Some("k4"), subject.clone()).await;
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    let id = body_json(accepted).await["id"].as_str().unwrap().to_owned();
    // The same key and request answers with the same request; the key reused for another subject is refused.
    let again = post(&org_admin, Some("k4"), subject).await;
    assert_eq!(body_json(again).await["id"], id);
    let other_user = base.user_with_password("x@example.test", PASSWORD).await;
    base.tenancy
        .add_membership(&base.root, NewMembership { user: other_user, org: base.org, team: Some(base.team), project: None, role: Role::Member })
        .await
        .unwrap();
    let changed = json!({"user_id": other_user.to_string(), "org_id": base.org.to_string()});
    assert_eq!(post(&org_admin, Some("k4"), changed).await.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM request_log_erasures"#)
        .fetch_one(&base.pool)
        .await
        .unwrap();
    assert_eq!(rows, 1);
}

#[tokio::test]
async fn analytics_money_comes_from_the_ledger_and_windows_are_bounded() {
    let rig = AdminRig::new("rl_http_analytics").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let group = Ulid::new();
    sqlx::query!(
        r#"INSERT INTO request_rollups (day, org_id, team_id, served_group_id, provider, route_family, http_status,
                                        cache_hit, client_kind, requests, errors)
           VALUES (current_date, $1, $2, $3, 'openai', 'chat', 200, false, 'curl', 4, 1)"#,
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid()),
        to_uuid(group)
    )
    .execute(&base.pool)
    .await
    .unwrap();
    sqlx::query!(
        r#"INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider, cost,
                                      input_tokens, output_tokens, requests)
           VALUES ('org', $1, 'day', current_date, 'model_group', $2, 'openai', 5, 10, 20, 4)"#,
        base.org.to_string(),
        to_uuid(group)
    )
    .execute(&base.pool)
    .await
    .unwrap();
    // A request log row with a very different display cost must not reach the report.
    seed(&rig, Seed { org: Some(base.org), team: Some(base.team), user: None, outcome: "success", status: 200, body: None }).await;
    let admin = rig.admin_browser().await;
    let today = jiff::Timestamp::now().to_zoned(jiff::tz::TimeZone::UTC).date();
    let q = format!("from={today}&to={today}");
    let insights = body_json(admin.get(&format!("/admin/v1/analytics/model-insights?{q}")).send(&rig.app).await).await;
    let row = &insights["items"][0];
    assert_eq!((row["requests"].as_i64(), row["failed_requests"].as_i64()), (Some(4), Some(1)));
    assert_eq!(row["spend"], "5");
    assert_eq!((row["prompt_tokens"].as_i64(), row["completion_tokens"].as_i64()), (Some(10), Some(20)));
    let wide = admin
        .get(&format!("/admin/v1/analytics/requests?from={}&to={today}", today.checked_sub(jiff::Span::new().days(400)).unwrap()))
        .send(&rig.app)
        .await;
    assert_eq!(wide.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let leaky = admin
        .get(&format!("/admin/v1/analytics/prompt-caching/leaky-keys?from={}&to={today}", today.checked_sub(jiff::Span::new().days(40)).unwrap()))
        .send(&rig.app)
        .await;
    assert_eq!(leaky.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let requests = body_json(admin.get(&format!("/admin/v1/analytics/requests?{q}")).send(&rig.app).await).await;
    assert_eq!(requests["items"][0]["requests"], 4);
}
