//! `GET /admin/v1/spend` and `GET /admin/v1/spend/events` (plan P10 Task 24; design §8.11) over
//! the real authentication chain and the rollup tables: who sees which scope, the window and
//! group rules, and that money leaves as decimal strings read from the rollups.

use http::StatusCode;
use litellm_domain::authz::Role;
use litellm_domain::ids::{MembershipId, TeamId, UserId};
use litellm_ports::tenancy::{NewMembership, NewTeam};
use serde_json::Value;
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::body_json;

pub(super) const DAY: &str = "2026-03-10";

/// One rollup row; `cost` is a decimal string.
// A rollup row has these eight columns; a struct would only rename them.
#[allow(clippy::too_many_arguments)]
pub(super) async fn rollup(
    pool: &PgPool,
    scope_type: &str,
    scope_id: &str,
    period: &str,
    day: &str,
    provider: &str,
    cost: &str,
    requests: i64,
) {
    sqlx::query!(
        "INSERT INTO spend_rollups
           (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider,
            cost, requests)
         VALUES ($1, $2, $3, $4::text::date, 'model_group', $5, $6, $7::text::numeric, $8)",
        scope_type,
        scope_id,
        period,
        day,
        Uuid::from_u128(1),
        provider,
        cost,
        requests
    )
    .execute(pool)
    .await
    .unwrap();
}

/// A signed-in user holding `role` in `team` (or in the organization when `team` is `None`).
pub(super) async fn member(
    rig: &AdminRig,
    email: &str,
    role: Role,
    team: Option<TeamId>,
) -> (Browser, UserId, MembershipId) {
    let browser = rig.browser_with(email, None, false).await;
    let user = sqlx::query_scalar!("SELECT id FROM users WHERE email = $1", email)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    let user = UserId::new(Ulid::from(user));
    let membership = rig
        .base
        .tenancy
        .add_membership(
            &rig.base.root,
            NewMembership {
                user,
                org: rig.base.org,
                team,
                project: None,
                role,
            },
        )
        .await
        .unwrap();
    (browser, user, membership)
}

pub(super) async fn second_team(rig: &AdminRig) -> TeamId {
    rig.base
        .tenancy
        .create_team(
            &rig.base.root,
            NewTeam {
                org: rig.base.org,
                name: "other".to_owned(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap()
}

/// A team of another organization.
pub(super) async fn foreign_team(rig: &AdminRig) -> (litellm_domain::ids::OrgId, TeamId) {
    let org = rig
        .base
        .tenancy
        .create_org(
            &rig.base.root,
            litellm_ports::tenancy::NewOrg {
                name: "elsewhere".to_owned(),
            },
        )
        .await
        .unwrap();
    let team = rig
        .base
        .tenancy
        .create_team(
            &rig.base.root,
            NewTeam {
                org,
                name: "elsewhere-team".to_owned(),
                limit_policy: None,
                allowed_models: None,
            },
        )
        .await
        .unwrap();
    (org, team)
}

pub(super) fn uri(scope_type: &str, scope_id: &str, extra: &str) -> String {
    format!(
        "/admin/v1/spend?scope_type={scope_type}&scope_id={scope_id}&from=2026-03-01&to=2026-04-01{extra}"
    )
}

pub(super) async fn read(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value) {
    let resp = who.get(uri).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test]
async fn member_sees_only_own_scopes() {
    let rig = AdminRig::new("spend_member").await;
    rig.bootstrap().await;
    let team = rig.base.team;
    let (alice, _, mine) = member(&rig, "alice@example.test", Role::Member, Some(team)).await;
    let (_, _, theirs) = member(&rig, "bob@example.test", Role::Member, Some(team)).await;
    for (scope, id) in [
        ("membership", mine.to_string()),
        ("membership", theirs.to_string()),
        ("team", team.to_string()),
    ] {
        rollup(&rig.base.pool, scope, &id, "day", DAY, "openai", "1.50", 3).await;
    }
    let (status, own) = read(&rig, &alice, &uri("membership", &mine.to_string(), "")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(own["items"].as_array().unwrap().len(), 1);
    assert_eq!(
        read(&rig, &alice, &uri("membership", &theirs.to_string(), ""))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(&rig, &alice, &uri("team", &team.to_string(), ""))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    // `user` + `me` is the user's own memberships.
    let (status, me) = read(&rig, &alice, &uri("user", "me", "")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(me["items"][0]["scope_id"], mine.to_string());
}

#[tokio::test]
async fn caller_without_a_spend_role_is_forbidden() {
    let rig = AdminRig::new("spend_roleless").await;
    rig.bootstrap().await;
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let (status, body) = read(&rig, &nobody, &uri("team", &rig.base.team.to_string(), "")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&body), "forbidden");
}

#[tokio::test]
async fn org_admin_cross_org_scope_is_hidden() {
    let rig = AdminRig::new("spend_cross_org").await;
    rig.bootstrap().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let (other_org, other_team) = foreign_team(&rig).await;
    rollup(
        &rig.base.pool,
        "team",
        &other_team.to_string(),
        "day",
        DAY,
        "openai",
        "9.00",
        1,
    )
    .await;
    assert_eq!(
        read(&rig, &org_admin, &uri("team", &other_team.to_string(), ""))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(&rig, &org_admin, &uri("org", &other_org.to_string(), ""))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    rollup(
        &rig.base.pool,
        "org",
        &rig.base.org.to_string(),
        "day",
        DAY,
        "openai",
        "2.00",
        1,
    )
    .await;
    assert_eq!(
        read(&rig, &org_admin, &uri("org", &rig.base.org.to_string(), ""))
            .await
            .0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn team_admin_sees_team_and_members_not_other_teams() {
    let rig = AdminRig::new("spend_team_admin").await;
    rig.bootstrap().await;
    let team = rig.base.team;
    let other = second_team(&rig).await;
    let (admin, _, _) = member(&rig, "ta@example.test", Role::TeamAdmin, Some(team)).await;
    let (_, bob, bob_membership) = member(&rig, "bob@example.test", Role::Member, Some(team)).await;
    rollup(
        &rig.base.pool,
        "team",
        &team.to_string(),
        "day",
        DAY,
        "openai",
        "5.00",
        1,
    )
    .await;
    rollup(
        &rig.base.pool,
        "team",
        &other.to_string(),
        "day",
        DAY,
        "openai",
        "7.00",
        1,
    )
    .await;
    rollup(
        &rig.base.pool,
        "membership",
        &bob_membership.to_string(),
        "day",
        DAY,
        "openai",
        "3.00",
        1,
    )
    .await;
    assert_eq!(
        read(&rig, &admin, &uri("team", &team.to_string(), ""))
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        read(&rig, &admin, &uri("team", &other.to_string(), ""))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(
            &rig,
            &admin,
            &uri("membership", &bob_membership.to_string(), "")
        )
        .await
        .0,
        StatusCode::OK
    );
    let (status, by_user) = read(
        &rig,
        &admin,
        &uri("team", &team.to_string(), "&group_by=user"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(by_user["items"][0]["user_id"], bob.to_string());
    assert_eq!(by_user["items"][0]["cost"], "3.00");
}

#[tokio::test]
async fn team_group_by_user_lists_members_from_membership_scope() {
    let rig = AdminRig::new("spend_group_user").await;
    rig.bootstrap().await;
    let team = rig.base.team;
    let admin = rig.admin_browser().await;
    let (_, alice, alice_membership) =
        member(&rig, "alice@example.test", Role::Member, Some(team)).await;
    let (_, bob, bob_membership) = member(&rig, "bob@example.test", Role::Member, Some(team)).await;
    rollup(
        &rig.base.pool,
        "membership",
        &alice_membership.to_string(),
        "day",
        DAY,
        "openai",
        "1.25",
        1,
    )
    .await;
    rollup(
        &rig.base.pool,
        "membership",
        &bob_membership.to_string(),
        "day",
        DAY,
        "openai",
        "2.50",
        1,
    )
    .await;
    let (status, body) = read(
        &rig,
        &admin,
        &uri("team", &team.to_string(), "&group_by=user"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let users: Vec<(String, String)> = body["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            (
                i["user_id"].as_str().unwrap().to_owned(),
                i["cost"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert!(users.contains(&(alice.to_string(), "1.25".to_owned())));
    assert!(users.contains(&(bob.to_string(), "2.50".to_owned())));
}

#[tokio::test]
async fn billing_admin_sees_everything_read_only() {
    let rig = AdminRig::new("spend_billing_admin").await;
    rig.bootstrap().await;
    let billing = rig
        .browser_with("b@example.test", Some(Role::BillingAdmin), false)
        .await;
    rollup(
        &rig.base.pool,
        "team",
        &rig.base.team.to_string(),
        "day",
        DAY,
        "openai",
        "4.00",
        1,
    )
    .await;
    rollup(
        &rig.base.pool,
        "org",
        &rig.base.org.to_string(),
        "day",
        DAY,
        "openai",
        "4.00",
        1,
    )
    .await;
    assert_eq!(
        read(&rig, &billing, &uri("team", &rig.base.team.to_string(), ""))
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        read(&rig, &billing, &uri("org", &rig.base.org.to_string(), ""))
            .await
            .0,
        StatusCode::OK
    );
    // Read-only: the spend routes take no writes at all.
    let post = billing
        .write(http::Method::POST, "/admin/v1/spend")
        .json(&serde_json::json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(post.status(), StatusCode::METHOD_NOT_ALLOWED);
}

#[tokio::test]
async fn range_over_366_days_is_422() {
    let rig = AdminRig::new("spend_range").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    let long =
        format!("/admin/v1/spend?scope_type=team&scope_id={team}&from=2025-01-01&to=2026-03-01");
    let (status, body) = read(&rig, &admin, &long).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&body), "validation_failed");
    let exactly =
        format!("/admin/v1/spend?scope_type=team&scope_id={team}&from=2025-03-01&to=2026-03-02");
    assert_eq!(read(&rig, &admin, &exactly).await.0, StatusCode::OK);
    let inverted =
        format!("/admin/v1/spend?scope_type=team&scope_id={team}&from=2026-03-02&to=2026-03-01");
    assert_eq!(
        read(&rig, &admin, &inverted).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn missing_range_is_422() {
    let rig = AdminRig::new("spend_no_range").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    for query in [
        format!("scope_type=team&scope_id={team}"),
        format!("scope_type=team&scope_id={team}&from=2026-03-01"),
        format!("scope_type=team&scope_id={team}&to=2026-03-01"),
    ] {
        let (status, _) = read(&rig, &admin, &format!("/admin/v1/spend?{query}")).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{query}");
    }
}

#[tokio::test]
async fn reads_rollups_not_events() {
    let rig = AdminRig::new("spend_rollups_only").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    // No spend event is seeded at all: the answer can only come from the rollup.
    rollup(
        &rig.base.pool,
        "team",
        &team,
        "day",
        DAY,
        "openai",
        "12.34",
        7,
    )
    .await;
    let (status, body) = read(&rig, &admin, &uri("team", &team, "")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["items"][0]["cost"], "12.34");
    assert_eq!(body["items"][0]["requests"], 7);
    let events = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(events, 0);
}

#[tokio::test]
async fn group_by_tag_outside_tag_scope_is_422() {
    let rig = AdminRig::new("spend_group_tag").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    let (status, _) = read(&rig, &admin, &uri("team", &team, "&group_by=tag")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = read(
        &rig,
        &admin,
        &uri("org", &rig.base.org.to_string(), "&group_by=user"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn money_is_serialized_as_decimal_strings() {
    let rig = AdminRig::new("spend_money").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    rollup(
        &rig.base.pool,
        "team",
        &team,
        "day",
        DAY,
        "openai",
        "0.1",
        1,
    )
    .await;
    rollup(
        &rig.base.pool,
        "team",
        &team,
        "day",
        DAY,
        "anthropic",
        "0.2",
        1,
    )
    .await;
    let (_, body) = read(&rig, &admin, &uri("team", &team, "&group_by=provider")).await;
    let costs: Vec<&str> = body["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["cost"].as_str().expect("a string, not a number"))
        .collect();
    assert_eq!(costs, vec!["0.2", "0.1"]);
    let (_, summed) = read(&rig, &admin, &uri("team", &team, "")).await;
    assert_eq!(
        summed["items"][0]["cost"], "0.3",
        "0.1 + 0.2 never goes through a float"
    );
}

#[tokio::test]
async fn pagination_is_stable_while_new_rollups_arrive() {
    let rig = AdminRig::new("spend_paging").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    for day in ["2026-03-01", "2026-03-02", "2026-03-04", "2026-03-05"] {
        rollup(
            &rig.base.pool,
            "team",
            &team,
            "day",
            day,
            "openai",
            "1.00",
            1,
        )
        .await;
    }
    let (_, first) = read(&rig, &admin, &uri("team", &team, "&limit=2")).await;
    let seen: Vec<String> = first["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["period_start"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(seen, vec!["2026-03-01", "2026-03-02"]);
    let cursor = first["next_cursor"].as_str().unwrap().to_owned();
    // A rollup that sorts before the cursor arrives between the pages.
    rollup(
        &rig.base.pool,
        "team",
        &team,
        "day",
        "2026-03-03",
        "openai",
        "1.00",
        1,
    )
    .await;
    rollup(
        &rig.base.pool,
        "team",
        &team,
        "day",
        "2026-02-28",
        "openai",
        "1.00",
        1,
    )
    .await;
    let (_, second) = read(
        &rig,
        &admin,
        &uri("team", &team, &format!("&limit=2&cursor={cursor}")),
    )
    .await;
    let rest: Vec<&str> = second["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["period_start"].as_str().unwrap())
        .collect();
    assert_eq!(
        rest,
        vec!["2026-03-03", "2026-03-04"],
        "nothing repeated, nothing before the cursor"
    );
    let (status, _) = read(&rig, &admin, &uri("team", &team, "&cursor=not-a-cursor")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// A settled event of `org`/`team` with the given request id.
async fn event(pool: &PgPool, request: Ulid, org: Uuid, team: Uuid) {
    sqlx::query!(
        "INSERT INTO spend_events
           (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot, role,
            origin, org_id, team_id, resource_kind, resource_id, charge_policy, status,
            catalog_version_id, overrides_revision, cost, price_missing, detail, cost_breakdown)
         VALUES (now(), $1, $2, $3, 0, 0, 0, 'primary', 'user', $4, $5, 'model_group', $6,
                 'billable', 'settled', $7, $8, 1.5, false, '{}', '{}')",
        Uuid::from(Ulid::new()),
        Uuid::from(Ulid::new()),
        Uuid::from(request),
        org,
        team,
        Uuid::from_u128(1),
        Uuid::from(Ulid::new()),
        0_i64
    )
    .execute(pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn events_by_request_id_follow_rbac() {
    let rig = AdminRig::new("spend_events").await;
    rig.bootstrap().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let (other_org, other_team) = foreign_team(&rig).await;
    let mine = Ulid::new();
    let theirs = Ulid::new();
    event(
        &rig.base.pool,
        mine,
        Uuid::from(rig.base.org.ulid()),
        Uuid::from(rig.base.team.ulid()),
    )
    .await;
    event(
        &rig.base.pool,
        theirs,
        Uuid::from(other_org.ulid()),
        Uuid::from(other_team.ulid()),
    )
    .await;
    let (status, own) = read(
        &rig,
        &org_admin,
        &format!("/admin/v1/spend/events?request_id=req_{mine}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(own["items"][0]["cost"], "1.5");
    assert_eq!(
        read(
            &rig,
            &org_admin,
            &format!("/admin/v1/spend/events?request_id=req_{theirs}")
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(&rig, &org_admin, "/admin/v1/spend/events").await.0,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn a_spend_limit_of_zero_or_above_the_cap_is_a_bad_request_not_clamped() {
    let rig = AdminRig::new("spend_limit_cap").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let team = rig.base.team.to_string();
    for limit in ["0", "201", "100000"] {
        let (status, body) = read(
            &rig,
            &admin,
            &uri("team", &team, &format!("&limit={limit}")),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "limit={limit}: {body}");
        assert_eq!(code(&body), "invalid_request", "limit={limit}");
    }
    let (status, _) = read(&rig, &admin, &uri("team", &team, "&limit=200")).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the cap itself is a valid page size"
    );
}
