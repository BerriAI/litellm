//! `/admin/v1/request-logs`, `/admin/v1/sessions/{id}/request-logs` and `/admin/v1/analytics/*`
//! (plan P10 Tasks 30 and 31; design §8.26.5) over the real authentication chain and PostgreSQL.

use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_ports::tenancy::{NewMembership, NewOrg, NewTeam};
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json, header};

fn window() -> String {
    let now = jiff::Timestamp::now();
    let from = now
        .checked_sub(jiff::SignedDuration::from_hours(24))
        .unwrap();
    let to = now
        .checked_add(jiff::SignedDuration::from_hours(24))
        .unwrap();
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

async fn member_of(
    rig: &AdminRig,
    email: &str,
    role: Role,
    org: OrgId,
    team: Option<TeamId>,
) -> (UserId, Browser) {
    let base = &rig.base;
    let user = base.user_with_password(email, PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user,
                org,
                team,
                project: None,
                role,
            },
        )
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
    let ago = |days: i64| {
        now.checked_sub(jiff::SignedDuration::from_hours(24 * days))
            .unwrap()
    };
    let get = |q: String| admin.get(&format!("/admin/v1/request-logs?{q}"));
    assert_eq!(
        get(String::new()).send(&rig.app).await.status(),
        StatusCode::BAD_REQUEST
    );
    let over_month = get(format!("from={}&to={now}", ago(32)))
        .send(&rig.app)
        .await;
    assert_eq!(over_month.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let wide = get(format!("from={}&to={now}", ago(10)))
        .send(&rig.app)
        .await;
    assert_eq!(wide.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&body_json(wide).await), "validation_failed");
    let selective = get(format!("from={}&to={now}&session_id=s1", ago(10)))
        .send(&rig.app)
        .await;
    assert_eq!(selective.status(), StatusCode::OK);
    let narrow = get(format!("from={}&to={now}", ago(6)))
        .send(&rig.app)
        .await;
    assert_eq!(narrow.status(), StatusCode::OK);
}

#[tokio::test]
async fn scopes_member_own_rows_org_admin_own_org_auth_failures_platform_only() {
    let rig = AdminRig::new("rl_http_scopes").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other".into(),
            },
        )
        .await
        .unwrap();
    let other_team = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: other,
                name: "t".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let (me, member) = member_of(
        &rig,
        "m@example.test",
        Role::Member,
        base.org,
        Some(base.team),
    )
    .await;
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let own = seed(
        &rig,
        Seed {
            org: Some(base.org),
            team: Some(base.team),
            user: Some(me),
            outcome: "success",
            status: 200,
            body: None,
        },
    )
    .await;
    let colleague = seed(
        &rig,
        Seed {
            org: Some(base.org),
            team: Some(base.team),
            user: None,
            outcome: "success",
            status: 200,
            body: None,
        },
    )
    .await;
    let foreign = seed(
        &rig,
        Seed {
            org: Some(other),
            team: Some(other_team),
            user: None,
            outcome: "success",
            status: 200,
            body: None,
        },
    )
    .await;
    let anonymous = seed(
        &rig,
        Seed {
            org: None,
            team: None,
            user: None,
            outcome: "rejected_auth",
            status: 401,
            body: None,
        },
    )
    .await;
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
    assert_eq!(
        member_sees,
        vec![own.clone()],
        "a member sees only its own rows"
    );
    let admin_sees = ids(&body_json(list(&org_admin).await).await);
    assert!(admin_sees.contains(&own) && admin_sees.contains(&colleague));
    assert!(!admin_sees.contains(&foreign) && !admin_sees.contains(&anonymous));
    // A row outside the scope is not found, like one that does not exist.
    let hidden = member
        .get(&format!("/admin/v1/request-logs/{colleague}"))
        .send(&rig.app)
        .await;
    assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
    let missing = member
        .get(&format!("/admin/v1/request-logs/req_{}", Ulid::new()))
        .send(&rig.app)
        .await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let detail = body_json(
        admin
            .get(&format!("/admin/v1/request-logs/{own}"))
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(
        detail["cost_display"], "999",
        "the detail carries the display cost, the list does not"
    );
    let listed = body_json(list(&admin).await).await;
    assert!(listed["items"][0].get("cost_display").is_none());
}

#[tokio::test]
async fn body_read_is_platform_only_audited_and_served_as_json_with_nosniff() {
    let rig = AdminRig::new("rl_http_body").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let stored = seed(
        &rig,
        Seed {
            org: Some(base.org),
            team: Some(base.team),
            user: None,
            outcome: "success",
            status: 200,
            body: Some("hello"),
        },
    )
    .await;
    let unstored = seed(
        &rig,
        Seed {
            org: Some(base.org),
            team: Some(base.team),
            user: None,
            outcome: "success",
            status: 200,
            body: None,
        },
    )
    .await;
    let admin = rig.admin_browser().await;
    let uri = |id: &str| format!("/admin/v1/request-logs/{id}/body");
    let denied = org_admin.get(&uri(&stored)).send(&rig.app).await;
    assert_eq!(
        denied.status(),
        StatusCode::FORBIDDEN,
        "pinned rule oa_body"
    );
    let audits = || async {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'request_logs.read_body'"#
        )
        .fetch_one(&base.pool)
        .await
        .unwrap()
    };
    assert_eq!(audits().await, 0, "a refused read writes no audit row");
    let resp = admin.get(&uri(&stored)).send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        header(&resp, "content-type").as_deref(),
        Some("application/json")
    );
    assert_eq!(
        header(&resp, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
    assert_eq!(header(&resp, "cache-control").as_deref(), Some("no-store"));
    let body = body_json(resp).await;
    assert_eq!(
        (body["request"].as_str(), body["response"].as_str()),
        (Some("hello"), Some("hello"))
    );
    assert_eq!(audits().await, 1);
    let audit = sqlx::query!(
        "SELECT target_id, details FROM audit_log WHERE action = 'request_logs.read_body'"
    )
    .fetch_one(&base.pool)
    .await
    .unwrap();
    assert_eq!(audit.target_id, stored);
    assert!(
        !audit.details.to_string().contains("hello"),
        "the audit row has no content"
    );
    let none = admin.get(&uri(&unstored)).send(&rig.app).await;
    assert_eq!(none.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn erasure_needs_an_idempotency_key_one_subject_and_an_org_admin_names_its_own_org() {
    let rig = AdminRig::new("rl_http_erasure").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other".into(),
            },
        )
        .await
        .unwrap();
    let (user, org_admin) =
        member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let post = |who: &Browser, key: Option<&str>, body: Value| {
        let mut req = who
            .write(Method::POST, "/admin/v1/request-logs/erasure")
            .json(&body);
        if let Some(key) = key {
            req = req.header("idempotency-key", key);
        }
        req.send(&rig.app)
    };
    let subject = json!({"user_id": user.to_string(), "org_id": base.org.to_string()});
    assert_eq!(
        post(&org_admin, None, subject.clone()).await.status(),
        StatusCode::BAD_REQUEST
    );
    let two = json!({"user_id": user.to_string(), "end_user_id": Ulid::new().to_string(), "org_id": base.org.to_string()});
    assert_eq!(
        post(&org_admin, Some("k1"), two).await.status(),
        StatusCode::BAD_REQUEST
    );
    // An organization admin that names another organization is refused, as is one that names none.
    let foreign = json!({"user_id": user.to_string(), "org_id": other.to_string()});
    assert_eq!(
        post(&org_admin, Some("k2"), foreign).await.status(),
        StatusCode::FORBIDDEN
    );
    let unscoped = json!({"user_id": user.to_string()});
    assert_eq!(
        post(&org_admin, Some("k3"), unscoped).await.status(),
        StatusCode::FORBIDDEN
    );
    let accepted = post(&org_admin, Some("k4"), subject.clone()).await;
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    let id = body_json(accepted).await["id"].as_str().unwrap().to_owned();
    // The same key and request answers with the same request; the key reused for another subject is refused.
    let again = post(&org_admin, Some("k4"), subject).await;
    assert_eq!(body_json(again).await["id"], id);
    let other_user = base.user_with_password("x@example.test", PASSWORD).await;
    base.tenancy
        .add_membership(
            &base.root,
            NewMembership {
                user: other_user,
                org: base.org,
                team: Some(base.team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .unwrap();
    let changed = json!({"user_id": other_user.to_string(), "org_id": base.org.to_string()});
    assert_eq!(
        post(&org_admin, Some("k4"), changed).await.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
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
    seed(
        &rig,
        Seed {
            org: Some(base.org),
            team: Some(base.team),
            user: None,
            outcome: "success",
            status: 200,
            body: None,
        },
    )
    .await;
    let admin = rig.admin_browser().await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let q = format!("from={today}&to={today}");
    let insights = body_json(
        admin
            .get(&format!("/admin/v1/analytics/model-insights?{q}"))
            .send(&rig.app)
            .await,
    )
    .await;
    let row = &insights["items"][0];
    assert_eq!(
        (row["requests"].as_i64(), row["failed_requests"].as_i64()),
        (Some(4), Some(1))
    );
    assert_eq!(row["spend"], "5");
    assert_eq!(
        (
            row["prompt_tokens"].as_i64(),
            row["completion_tokens"].as_i64()
        ),
        (Some(10), Some(20))
    );
    let wide = admin
        .get(&format!(
            "/admin/v1/analytics/requests?from={}&to={today}",
            today.checked_sub(jiff::Span::new().days(400)).unwrap()
        ))
        .send(&rig.app)
        .await;
    assert_eq!(wide.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let leaky = admin
        .get(&format!(
            "/admin/v1/analytics/prompt-caching/leaky-keys?from={}&to={today}",
            today.checked_sub(jiff::Span::new().days(40)).unwrap()
        ))
        .send(&rig.app)
        .await;
    assert_eq!(leaky.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let requests = body_json(
        admin
            .get(&format!("/admin/v1/analytics/requests?{q}"))
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(requests["items"][0]["requests"], 4);
}

#[tokio::test]
// Each case sets the one column its filter reads, so the UPDATE is built from the case.
#[allow(clippy::disallowed_methods)]
async fn each_documented_list_filter_selects_exactly_the_rows_that_match() {
    let rig = AdminRig::new("rl_http_filters").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let admin = rig.admin_browser().await;
    let uuid = || uuid::Uuid::new_v4();
    let (org, team) = (to_uuid(base.org.ulid()), to_uuid(base.team.ulid()));
    let (project, key, user, end_user, agent, group, deployment, guardrail, server) = (
        uuid(),
        uuid(),
        uuid(),
        uuid(),
        uuid(),
        uuid(),
        uuid(),
        uuid(),
        uuid(),
    );
    // (query parameter, value, the assignment that makes a row match it)
    let cases: Vec<(&str, String, String)> = vec![
        (
            "org_id",
            from_uuid(org).to_string(),
            format!("org_id = '{org}'"),
        ),
        (
            "team_id",
            from_uuid(team).to_string(),
            format!("team_id = '{team}'"),
        ),
        (
            "project_id",
            from_uuid(project).to_string(),
            format!("project_id = '{project}'"),
        ),
        (
            "key_id",
            from_uuid(key).to_string(),
            format!("key_id = '{key}'"),
        ),
        (
            "user_id",
            from_uuid(user).to_string(),
            format!("user_id = '{user}'"),
        ),
        (
            "end_user_id",
            from_uuid(end_user).to_string(),
            format!("end_user_id = '{end_user}'"),
        ),
        (
            "agent_id",
            from_uuid(agent).to_string(),
            format!("agent_id = '{agent}'"),
        ),
        (
            "model_group_id",
            from_uuid(group).to_string(),
            format!("served_group_id = '{group}'"),
        ),
        (
            "deployment_id",
            from_uuid(deployment).to_string(),
            format!("deployment_id = '{deployment}'"),
        ),
        (
            "provider",
            "anthropic".to_owned(),
            "provider = 'anthropic'".to_owned(),
        ),
        (
            "route_family",
            "messages".to_owned(),
            "route_family = 'messages'".to_owned(),
        ),
        (
            "outcome",
            "upstream_error".to_owned(),
            "outcome = 'upstream_error'".to_owned(),
        ),
        (
            "http_status",
            "502".to_owned(),
            "http_status = 502".to_owned(),
        ),
        (
            "session_id",
            "session-xyz".to_owned(),
            "session_id = 'session-xyz'".to_owned(),
        ),
        (
            "tag",
            "blue".to_owned(),
            "tags = ARRAY['blue','green']".to_owned(),
        ),
        (
            "guardrail_id",
            from_uuid(guardrail).to_string(),
            format!("guardrail_ids = ARRAY['{guardrail}']::uuid[]"),
        ),
        (
            "mcp_server_id",
            from_uuid(server).to_string(),
            format!("mcp_server_id = '{server}'"),
        ),
        (
            "tool",
            "search_docs".to_owned(),
            "tool_name = 'search_docs'".to_owned(),
        ),
        (
            "min_duration_ms",
            "500".to_owned(),
            "duration_ms = 900".to_owned(),
        ),
        (
            "request_id_prefix",
            "req_AAAA".to_owned(),
            "duration_ms = 20".to_owned(),
        ),
        (
            "trace_id",
            "0af7651916cd43dd8448eb211c80319c".to_owned(),
            "trace_id = '0af7651916cd43dd8448eb211c80319c'".to_owned(),
        ),
    ];
    assert_eq!(
        cases.len(),
        21,
        "the 20 documented filters and the trace id"
    );
    for (param, value, assignment) in &cases {
        let target = if *param == "request_id_prefix" {
            format!("req_AAAA{}", Ulid::new())
        } else {
            format!("req_{}", Ulid::new())
        };
        for (id, set) in [
            (&target, assignment.as_str()),
            (&format!("req_{}", Ulid::new()), "duration_ms = 10"),
        ] {
            sqlx::query(
                "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome) \
                 VALUES ($1, now(), 'inference', 'chat', 'success')",
            )
            .bind(id)
            .execute(&base.pool)
            .await
            .unwrap();
            sqlx::query(&format!(
                "UPDATE request_logs SET {set} WHERE request_id = $1"
            ))
            .bind(id)
            .execute(&base.pool)
            .await
            .unwrap();
        }
        let page = body_json(
            admin
                .get(&format!(
                    "/admin/v1/request-logs?{}&{param}={value}",
                    window()
                ))
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(ids(&page), vec![target], "filter {param}={value}");
    }
}

async fn rollup_row(
    rig: &AdminRig,
    org: Option<OrgId>,
    team: Option<TeamId>,
    status: i16,
    requests: i64,
) {
    sqlx::query!(
        r#"INSERT INTO request_rollups (day, org_id, team_id, route_family, http_status, cache_hit, client_kind, requests, errors)
           VALUES (current_date, $1, $2, 'chat', $3, false, 'curl', $4, 0)"#,
        org.map(|o| to_uuid(o.ulid())),
        team.map(|t| to_uuid(t.ulid())),
        status,
        requests
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

fn total(report: &Value) -> i64 {
    report["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["requests"].as_i64().unwrap())
        .sum()
}

#[tokio::test]
async fn analytics_follow_the_scope_of_each_role_and_the_tenantless_bucket_is_platform_only() {
    let rig = AdminRig::new("rl_http_analytics_scope").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other".into(),
            },
        )
        .await
        .unwrap();
    let other_team = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: other,
                name: "t".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    rollup_row(&rig, Some(base.org), Some(base.team), 200, 4).await;
    rollup_row(&rig, Some(other), Some(other_team), 200, 5).await;
    // An authentication failure belongs to no tenant.
    rollup_row(&rig, None, None, 401, 3).await;
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let (_, team_admin) = member_of(
        &rig,
        "ta@example.test",
        Role::TeamAdmin,
        base.org,
        Some(base.team),
    )
    .await;
    let (_, member) = member_of(
        &rig,
        "m@example.test",
        Role::Member,
        base.org,
        Some(base.team),
    )
    .await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let uri = format!("/admin/v1/analytics/requests?from={today}&to={today}");
    let admin = rig.admin_browser().await;
    assert_eq!(
        total(&body_json(admin.get(&uri).send(&rig.app).await).await),
        12,
        "the platform sees everything, tenantless included"
    );
    assert_eq!(
        total(&body_json(org_admin.get(&uri).send(&rig.app).await).await),
        4,
        "an organization admin sees its organization"
    );
    assert_eq!(
        total(&body_json(team_admin.get(&uri).send(&rig.app).await).await),
        4,
        "a team admin sees its team"
    );
    assert_eq!(
        member.get(&uri).send(&rig.app).await.status(),
        StatusCode::FORBIDDEN,
        "a member has no analytics"
    );
}

#[tokio::test]
async fn prompt_caching_reports_cache_tokens_per_day_weighted_by_the_sample() {
    let rig = AdminRig::new("rl_http_prompt_caching").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let row = |weight: i32, at: &'static str, usage: Value| {
        let pool = base.pool.clone();
        let org = to_uuid(base.org.ulid());
        async move {
            sqlx::query!(
                r#"INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, org_id, usage_summary, sample_weight)
                   VALUES ($1, now() - $2::text::interval, 'inference', 'chat', 'success', $3, $4, $5)"#,
                format!("req_{}", Ulid::new()),
                at,
                org,
                usage,
                weight
            )
            .execute(&pool)
            .await
            .unwrap();
        }
    };
    row(
        1,
        "0 seconds",
        json!({"input_uncached": 10, "cache_read": 100, "cache_write_5m": 50}),
    )
    .await;
    // A sampled success stands for three requests.
    row(
        3,
        "1 second",
        json!({"input_uncached": 1, "cache_read": 0, "cache_write_1h": 7}),
    )
    .await;
    // Outside the window of the request.
    row(
        1,
        "5 days",
        json!({"input_uncached": 999, "cache_read": 999}),
    )
    .await;
    let admin = rig.admin_browser().await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let report = body_json(
        admin
            .get(&format!(
                "/admin/v1/analytics/prompt-caching?from={today}&to={today}"
            ))
            .send(&rig.app)
            .await,
    )
    .await;
    let days = report["items"].as_array().unwrap();
    assert_eq!(days.len(), 1);
    let day = &days[0];
    assert_eq!(day["day"], today.to_string());
    assert_eq!(day["requests"], 4);
    assert_eq!(day["input_uncached_tokens"], 13, "10 + 3 x 1");
    assert_eq!(day["cache_read_tokens"], 100);
    assert_eq!(day["cache_write_tokens"], 71, "50 + 3 x 7");
    let wide = admin
        .get(&format!(
            "/admin/v1/analytics/prompt-caching?from={}&to={today}",
            today.checked_sub(jiff::Span::new().days(40)).unwrap()
        ))
        .send(&rig.app)
        .await;
    assert_eq!(
        wide.status(),
        StatusCode::UNPROCESSABLE_ENTITY,
        "the report reads detail rows, so the window is 31 days"
    );
}

#[tokio::test]
async fn the_errors_report_ranks_deployments_by_their_failures() {
    let rig = AdminRig::new("rl_http_errors_deployments").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let (busy, quiet) = (uuid::Uuid::new_v4(), uuid::Uuid::new_v4());
    for (deployment, requests, errors) in [(busy, 10_i64, 3_i64), (quiet, 20, 1)] {
        sqlx::query!(
            r#"INSERT INTO request_rollups (day, org_id, team_id, deployment_id, route_family, http_status, cache_hit, client_kind, requests, errors)
               VALUES (current_date, $1, $2, $3, 'chat', 502, false, 'curl', $4, $5)"#,
            to_uuid(base.org.ulid()),
            to_uuid(base.team.ulid()),
            deployment,
            requests,
            errors
        )
        .execute(&base.pool)
        .await
        .unwrap();
    }
    let admin = rig.admin_browser().await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let reply = admin
        .get(&format!(
            "/admin/v1/analytics/errors?from={today}&to={today}"
        ))
        .send(&rig.app)
        .await;
    let status = reply.status();
    let report = body_json(reply).await;
    assert_eq!(status, StatusCode::OK, "{report}");
    let ranked: Vec<(String, i64)> = report["top_deployments"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            (
                d["id"].as_str().unwrap().to_owned(),
                d["errors"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        ranked,
        vec![
            (from_uuid(busy).to_string(), 3),
            (from_uuid(quiet).to_string(), 1)
        ],
        "most failures first, each deployment's own count"
    );
}

#[tokio::test]
async fn tag_activity_comes_from_the_rollups_and_follows_the_organization_scope() {
    let rig = AdminRig::new("rl_http_tag_activity").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other".into(),
            },
        )
        .await
        .unwrap();
    let tag_of = |org: OrgId, name: &'static str, cost: i64| {
        let pool = base.pool.clone();
        async move {
            let id = uuid::Uuid::new_v4();
            sqlx::query!(
                "INSERT INTO tags (id, org_id, name) VALUES ($1, $2, $3)",
                id,
                to_uuid(org.ulid()),
                name
            )
            .execute(&pool)
            .await
            .unwrap();
            sqlx::query!(
                r#"INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider,
                                              cost, input_tokens, output_tokens, requests)
                   VALUES ('tag', $1, 'day', current_date, 'model_group', $2, 'openai', $3, 10, 20, 4)"#,
                from_uuid(id).to_string(),
                uuid::Uuid::new_v4(),
                rust_decimal::Decimal::new(cost, 0)
            )
            .execute(&pool)
            .await
            .unwrap();
        }
    };
    tag_of(base.org, "blue", 5).await;
    tag_of(other, "green", 7).await;
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let (_, team_admin) = member_of(
        &rig,
        "ta@example.test",
        Role::TeamAdmin,
        base.org,
        Some(base.team),
    )
    .await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let uri = format!("/admin/v1/analytics/tags?from={today}&to={today}");
    let names = |page: &Value| -> Vec<String> {
        let mut names: Vec<String> = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["tag_name"].as_str().unwrap().to_owned())
            .collect();
        names.sort();
        names
    };
    let admin = rig.admin_browser().await;
    let all = body_json(admin.get(&uri).send(&rig.app).await).await;
    assert_eq!(names(&all), vec!["blue".to_owned(), "green".to_owned()]);
    let blue = all["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["tag_name"] == "blue")
        .unwrap();
    assert_eq!(blue["spend"], "5", "money comes from the ledger's rollup");
    assert_eq!(
        (
            blue["requests"].as_i64(),
            blue["prompt_tokens"].as_i64(),
            blue["completion_tokens"].as_i64()
        ),
        (Some(4), Some(10), Some(20))
    );
    assert_eq!(
        names(&body_json(org_admin.get(&uri).send(&rig.app).await).await),
        vec!["blue".to_owned()]
    );
    assert!(
        names(&body_json(team_admin.get(&uri).send(&rig.app).await).await).is_empty(),
        "tags belong to an organization, so a team scope sees none"
    );
}

fn plain(org: OrgId, team: TeamId, user: Option<UserId>) -> Seed {
    Seed {
        org: Some(org),
        team: Some(team),
        user,
        outcome: "success",
        status: 200,
        body: None,
    }
}

#[tokio::test]
async fn pages_follow_the_cursor_newest_first_without_gaps_or_repeats() {
    let rig = AdminRig::new("rl_http_cursor").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let mut inserted = Vec::new();
    for _ in 0..5 {
        inserted.push(seed(&rig, plain(base.org, base.team, None)).await);
    }
    inserted.reverse();
    let admin = rig.admin_browser().await;
    let mut seen = Vec::new();
    let mut cursor: Option<String> = None;
    let mut pages = 0;
    loop {
        let uri = match &cursor {
            Some(c) => format!("/admin/v1/request-logs?{}&limit=2&cursor={c}", window()),
            None => format!("/admin/v1/request-logs?{}&limit=2", window()),
        };
        let page = body_json(admin.get(&uri).send(&rig.app).await).await;
        assert!(page["items"].as_array().unwrap().len() <= 2);
        seen.extend(ids(&page));
        pages += 1;
        cursor = page["next_cursor"].as_str().map(str::to_owned);
        if cursor.is_none() {
            break;
        }
        assert!(pages < 10, "the cursor never ends");
    }
    assert_eq!(pages, 3, "five rows in pages of two");
    assert_eq!(seen, inserted, "newest first, each row once");
    let bad = admin
        .get(&format!(
            "/admin/v1/request-logs?{}&cursor=nonsense",
            window()
        ))
        .send(&rig.app)
        .await;
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_team_admin_sees_its_own_team_and_the_body_stays_closed_to_every_role_but_platform_admin()
{
    let rig = AdminRig::new("rl_http_roles").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let sibling = base
        .tenancy
        .create_team(
            &base.root,
            NewTeam {
                org: base.org,
                name: "sibling".into(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    let (_, team_admin) = member_of(
        &rig,
        "ta@example.test",
        Role::TeamAdmin,
        base.org,
        Some(base.team),
    )
    .await;
    let billing = rig
        .browser_with("billing@example.test", Some(Role::BillingAdmin), false)
        .await;
    let viewer = rig
        .browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await;
    let stored = seed(
        &rig,
        Seed {
            body: Some("hello"),
            ..plain(base.org, base.team, None)
        },
    )
    .await;
    let sibling_row = seed(&rig, plain(base.org, sibling, None)).await;
    let org_level = seed(
        &rig,
        Seed {
            team: None,
            ..plain(base.org, base.team, None)
        },
    )
    .await;
    let list = |who: &Browser| {
        let uri = format!("/admin/v1/request-logs?{}", window());
        who.get(&uri).send(&rig.app)
    };
    let team_sees = ids(&body_json(list(&team_admin).await).await);
    assert!(team_sees.contains(&stored));
    assert!(
        !team_sees.contains(&sibling_row) && !team_sees.contains(&org_level),
        "a team administrator sees its team's rows only"
    );
    for who in [&billing, &viewer] {
        let rows = ids(&body_json(list(who).await).await);
        for id in [&stored, &sibling_row, &org_level] {
            assert!(rows.contains(id), "platform roles list every row");
        }
    }
    let body = |id: &str| format!("/admin/v1/request-logs/{id}/body");
    for (who, name) in [
        (&team_admin, "team_admin"),
        (&billing, "billing_admin"),
        (&viewer, "platform_viewer"),
    ] {
        let denied = who.get(&body(&stored)).send(&rig.app).await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN, "{name}");
    }
    // The row a team administrator cannot see is as absent as one that never existed, on every route.
    for path in [
        format!("/admin/v1/request-logs/{sibling_row}"),
        format!("/admin/v1/request-logs/{sibling_row}/body"),
        format!("/admin/v1/request-logs/req_{}", Ulid::new()),
        format!("/admin/v1/request-logs/req_{}/body", Ulid::new()),
    ] {
        let resp = team_admin.get(&path).send(&rig.app).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{path}");
        assert_eq!(code(&body_json(resp).await), "not_found", "{path}");
    }
}

#[tokio::test]
async fn a_session_lists_the_last_seven_days_unless_a_window_is_given() {
    let rig = AdminRig::new("rl_http_session").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let recent = seed(&rig, plain(base.org, base.team, None)).await;
    let old = format!("req_{}", Ulid::new());
    sqlx::query!(
        r#"INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, org_id, team_id)
           VALUES ($1, now() - interval '8 days', 'inference', 'chat', 'success', $2, $3)"#,
        old,
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid())
    )
    .execute(&base.pool)
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE request_logs SET session_id = 'sess-1' WHERE request_id = ANY($1)",
        &[recent.clone(), old.clone()][..]
    )
    .execute(&base.pool)
    .await
    .unwrap();
    let admin = rig.admin_browser().await;
    let default = body_json(
        admin
            .get("/admin/v1/sessions/sess-1/request-logs")
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(
        ids(&default),
        vec![recent.clone()],
        "the default window is 7 days"
    );
    let now = jiff::Timestamp::now();
    let from = now
        .checked_sub(jiff::SignedDuration::from_hours(24 * 10))
        .unwrap();
    let wide = body_json(
        admin
            .get(&format!(
                "/admin/v1/sessions/sess-1/request-logs?from={from}&to={now}"
            ))
            .send(&rig.app)
            .await,
    )
    .await;
    let mut both = ids(&wide);
    both.sort();
    let mut expected = vec![recent, old];
    expected.sort();
    assert_eq!(both, expected);
}

struct Rollup {
    key: Option<Ulid>,
    user: Option<Ulid>,
    group: Option<Ulid>,
    deployment: Option<Ulid>,
    status: i16,
    cache_hit: bool,
    client: &'static str,
    days_ago: i32,
    requests: i64,
    errors: i64,
}

async fn rollup_detail(rig: &AdminRig, r: Rollup) {
    let base = &rig.base;
    sqlx::query!(
        r#"INSERT INTO request_rollups (day, org_id, team_id, key_id, user_id, served_group_id, deployment_id,
                                        provider, route_family, http_status, cache_hit, client_kind, requests, errors)
           VALUES (current_date - $1::int, $2, $3, $4, $5, $6, $7, 'openai', 'chat', $8, $9, $10, $11, $12)"#,
        r.days_ago,
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid()),
        r.key.map(to_uuid),
        r.user.map(to_uuid),
        r.group.map(to_uuid),
        r.deployment.map(to_uuid),
        r.status,
        r.cache_hit,
        r.client,
        r.requests,
        r.errors
    )
    .execute(&base.pool)
    .await
    .unwrap();
}

fn find<'a>(report: &'a Value, field: &str, id: &str) -> &'a Value {
    report["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row[field] == id)
        .unwrap_or_else(|| panic!("no row with {field} = {id}"))
}

#[tokio::test]
async fn the_error_cache_client_tool_guardrail_and_leaky_key_reports_read_their_rollups() {
    let rig = AdminRig::new("rl_http_reports").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let (key1, key2, user1, user2, user3) = (
        Ulid::new(),
        Ulid::new(),
        Ulid::new(),
        Ulid::new(),
        Ulid::new(),
    );
    let (group1, group2, dep1, dep2) = (Ulid::new(), Ulid::new(), Ulid::new(), Ulid::new());
    let rollup =
        |key, user, group, deployment, status, cache_hit, client, days_ago, requests, errors| {
            Rollup {
                key,
                user,
                group,
                deployment,
                status,
                cache_hit,
                client,
                days_ago,
                requests,
                errors,
            }
        };
    for r in [
        rollup(
            Some(key1),
            Some(user1),
            Some(group1),
            Some(dep1),
            200,
            true,
            "curl",
            0,
            10,
            0,
        ),
        rollup(
            Some(key1),
            Some(user1),
            Some(group1),
            Some(dep1),
            200,
            false,
            "curl",
            0,
            30,
            0,
        ),
        rollup(
            Some(key1),
            Some(user1),
            Some(group1),
            Some(dep1),
            500,
            false,
            "curl",
            0,
            5,
            5,
        ),
        rollup(
            Some(key2),
            Some(user2),
            Some(group2),
            Some(dep2),
            502,
            false,
            "vscode",
            0,
            8,
            8,
        ),
        rollup(
            Some(key1),
            Some(user1),
            Some(group1),
            Some(dep1),
            200,
            false,
            "vscode",
            0,
            1,
            0,
        ),
        rollup(
            Some(key2),
            Some(user3),
            Some(group2),
            Some(dep2),
            200,
            false,
            "curl",
            3,
            2,
            0,
        ),
    ] {
        rollup_detail(&rig, r).await;
    }
    // Twenty-seven more callers that failed once each: every ranking keeps 25.
    sqlx::query!(
        r#"INSERT INTO request_rollups (day, org_id, team_id, key_id, user_id, served_group_id, deployment_id,
                                        route_family, http_status, requests, errors)
           SELECT current_date, $1, $2, gen_random_uuid(), gen_random_uuid(), gen_random_uuid(), gen_random_uuid(),
                  'chat', 500, 1, 1
             FROM generate_series(1, 27)"#,
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid())
    )
    .execute(&base.pool)
    .await
    .unwrap();
    let server = Ulid::new();
    sqlx::query!(
        r#"INSERT INTO tool_call_rollups (day, mcp_server_id, tool_name, org_id, team_id, calls, errors, duration_ms_sum)
           VALUES (current_date, $1, 'search', $2, $3, 9, 2, 900), (current_date, $1, 'fetch', $2, $3, 4, 0, 40)"#,
        to_uuid(server),
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid())
    )
    .execute(&base.pool)
    .await
    .unwrap();
    let guardrail = Ulid::new();
    sqlx::query!(
        r#"INSERT INTO guardrail_rollups (day, subject_kind, subject_id, org_id, team_id, decision, count, duration_ms_sum)
           VALUES (current_date, 'guardrail', $1, $2, $3, 'block', 3, 30), (current_date, 'guardrail', $1, $2, $3, 'allow', 7, 70),
                  (current_date, 'guardrail', $4, $2, $3, 'allow', 1, 10)"#,
        to_uuid(guardrail),
        to_uuid(base.org.ulid()),
        to_uuid(base.team.ulid()),
        to_uuid(Ulid::new())
    )
    .execute(&base.pool)
    .await
    .unwrap();
    // A key that wrote the prompt cache and never read it, and one that read it back.
    let (leaky, healthy) = (Ulid::new(), Ulid::new());
    for (key, usage) in [
        (leaky, json!({"cache_read": 0, "cache_write_5m": 40})),
        (leaky, json!({"cache_write_1h": 2})),
        (healthy, json!({"cache_read": 5, "cache_write_5m": 40})),
    ] {
        sqlx::query!(
            r#"INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, org_id, team_id, key_id, usage_summary)
               VALUES ($1, now(), 'inference', 'chat', 'success', $2, $3, $4, $5)"#,
            format!("req_{}", Ulid::new()),
            to_uuid(base.org.ulid()),
            to_uuid(base.team.ulid()),
            to_uuid(key),
            usage
        )
        .execute(&base.pool)
        .await
        .unwrap();
    }
    let admin = rig.admin_browser().await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let from = today.checked_sub(jiff::Span::new().days(5)).unwrap();
    let q = format!("from={from}&to={today}");
    let get = |path: &str| {
        let uri = format!("/admin/v1/analytics/{path}?{q}");
        let admin = &admin;
        let app = &rig.app;
        async move { body_json(admin.get(&uri).send(app).await).await }
    };

    let errors = get("errors").await;
    let top_keys = errors["top_keys"]["items"].as_array().unwrap();
    assert_eq!(top_keys.len(), 25, "a ranking keeps 25 entries");
    assert_eq!(top_keys[0]["id"], key2.to_string(), "most failures first");
    assert_eq!(top_keys[0]["errors"], 8);
    assert_eq!(top_keys[1]["id"], key1.to_string());
    assert_eq!(top_keys[1]["errors"], 5);
    assert_eq!(errors["top_users"]["items"][0]["id"], user2.to_string());
    assert_eq!(errors["top_groups"]["items"][0]["id"], group2.to_string());
    assert_eq!(
        errors["top_deployments"]["items"][0]["id"],
        dep2.to_string()
    );
    assert_eq!(errors["top_teams"]["items"][0]["id"], base.team.to_string());
    assert_eq!(errors["top_teams"]["items"][0]["errors"], 8 + 5 + 27);
    assert_eq!(
        errors["top_users"]["items"].as_array().unwrap().len(),
        25,
        "a ranking keeps 25 entries"
    );
    let overview = get("overview").await;
    assert_eq!(
        total(&overview["requests"]),
        10 + 30 + 5 + 8 + 1 + 2 + 27,
        "the overview counts every rollup row of the window"
    );

    let cache = get("cache").await;
    let rate = find(&cache, "model_group_id", &group1.to_string());
    assert_eq!(
        (rate["requests"].as_i64(), rate["cache_hits"].as_i64()),
        (Some(46), Some(10))
    );
    let rate2 = find(&cache, "model_group_id", &group2.to_string());
    assert_eq!(rate2["cache_hits"], 0);

    let agents = get("user-agents").await;
    let activity = |kind: &str| find(&agents["activity"], "client_kind", kind).clone();
    let (curl, vscode) = (activity("curl"), activity("vscode"));
    assert_eq!(
        (
            curl["dau"].as_i64(),
            curl["wau"].as_i64(),
            curl["mau"].as_i64()
        ),
        (Some(1), Some(2), Some(2)),
        "user3 was active three days ago: in the week, not in the day"
    );
    assert_eq!(
        (
            vscode["dau"].as_i64(),
            vscode["wau"].as_i64(),
            vscode["mau"].as_i64()
        ),
        (Some(2), Some(2), Some(2))
    );
    let users = agents["users"]["items"].as_array().unwrap();
    assert_eq!(
        users[0]["user_id"],
        user1.to_string(),
        "the busiest user first"
    );

    let tools = get("tools").await;
    let search = tools["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["tool_name"] == "search")
        .unwrap();
    assert_eq!(
        (
            search["calls"].as_i64(),
            search["errors"].as_i64(),
            search["duration_ms_sum"].as_i64()
        ),
        (Some(9), Some(2), Some(900))
    );
    assert_eq!(tools["items"][0]["tool_name"], "search", "most calls first");

    let guardrails = get("guardrails").await;
    assert_eq!(guardrails["items"].as_array().unwrap().len(), 3);
    let one = body_json(
        admin
            .get(&format!("/admin/v1/analytics/guardrails/{}?{q}", guardrail))
            .send(&rig.app)
            .await,
    )
    .await;
    let decisions: Vec<(&str, i64)> = one["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                r["decision"].as_str().unwrap(),
                r["count"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        decisions,
        [("allow", 7), ("block", 3)],
        "one guardrail, most decisions first"
    );

    let leaky_report = get("prompt-caching/leaky-keys").await;
    let keys = leaky_report["items"].as_array().unwrap();
    assert_eq!(
        keys.len(),
        1,
        "only the key that never read the cache is listed"
    );
    assert_eq!(keys[0]["key_id"], leaky.to_string());
    assert_eq!(keys[0]["cache_write_tokens"], 42);
    assert_eq!(keys[0]["requests"], 2);

    // An organization administrator reads the tools of its own organization.
    let (_, org_admin) = member_of(&rig, "oa@example.test", Role::OrgAdmin, base.org, None).await;
    let own = body_json(
        org_admin
            .get(&format!("/admin/v1/analytics/tools?{q}"))
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(
        own["items"].as_array().unwrap().len(),
        2,
        "an org admin reads its organization's tools"
    );
}

#[tokio::test]
async fn leaky_keys_are_weighted_by_the_sample_weight_like_prompt_caching() {
    let rig = AdminRig::new("rl_http_leaky_weight").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let (sampled_leaker, reader) = (Ulid::new(), Ulid::new());
    for (key, weight, usage) in [
        // A sampled success stands for four requests: 4 x 10 written, 4 requests, no read.
        (sampled_leaker, 4, json!({"cache_write_5m": 10})),
        (sampled_leaker, 1, json!({"cache_write_1h": 5})),
        // A sampled row that read the cache clears the key whatever its weight.
        (reader, 1, json!({"cache_write_5m": 10})),
        (reader, 8, json!({"cache_read": 1})),
    ] {
        sqlx::query!(
            r#"INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, org_id, team_id, key_id,
                                         usage_summary, sample_weight)
               VALUES ($1, now(), 'inference', 'chat', 'success', $2, $3, $4, $5, $6)"#,
            format!("req_{}", Ulid::new()),
            to_uuid(base.org.ulid()),
            to_uuid(base.team.ulid()),
            to_uuid(key),
            usage,
            weight
        )
        .execute(&base.pool)
        .await
        .unwrap();
    }
    let admin = rig.admin_browser().await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let report = body_json(
        admin
            .get(&format!(
                "/admin/v1/analytics/prompt-caching/leaky-keys?from={today}&to={today}"
            ))
            .send(&rig.app)
            .await,
    )
    .await;
    let keys = report["items"].as_array().unwrap();
    assert_eq!(keys.len(), 1, "{report}");
    assert_eq!(keys[0]["key_id"], sampled_leaker.to_string());
    assert_eq!(keys[0]["cache_write_tokens"], 45, "4 x 10 + 1 x 5");
    assert_eq!(keys[0]["requests"], 5, "the weights, not the row count");
}
