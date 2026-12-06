//! The legacy spend, daily-activity, report, export and audit routes of appendix A.2 g33, each
//! requested by the served route its parity fixture maps it to (`g33-spend`, `g33-audit`): the
//! rollup of the scope type the legacy route meant, the refusals of the scope rules, the
//! exports, and the audit trail under every license condition (design 8.9, 8.11, 8.17.2, 8.23).

use http::{Method, StatusCode};
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::Role;
use litellm_domain::ids::UserId;
use litellm_infra_postgres::ids::to_uuid;
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::admin_spend::{DAY, foreign_team, member, read, rollup, uri};
use super::body_json;
use crate::support::license_kit::Condition;

const IDEM: &str = "idempotency-key";

/// The scopes of one seeded gateway: the fixture organization and team, a member with a key, a
/// tag, an end user, and the rollup rows of each.
struct Seeded {
    org: String,
    team: String,
    key: String,
    tag: String,
    end_user: String,
    alice: Browser,
    alice_user: String,
    alice_membership: String,
}

async fn created_id(resp: http::Response<axum::body::Body>, expected: StatusCode) -> String {
    assert_eq!(resp.status(), expected);
    let body = body_json(resp).await;
    body["id"]
        .as_str()
        .or_else(|| body["key_id"].as_str())
        .unwrap_or_else(|| panic!("no id in {body}"))
        .to_owned()
}

async fn seeded(rig: &AdminRig, admin: &Browser) -> Seeded {
    let (org, team) = (rig.base.org.to_string(), rig.base.team.to_string());
    let (alice, alice_user, alice_membership) =
        member(rig, "alice@example.test", Role::Member, Some(rig.base.team)).await;
    let key = created_id(
        alice
            .write(Method::POST, "/admin/v1/keys")
            .header(IDEM, "spend-legacy-key")
            .json(&json!({"team_id": team, "name": "ci", "scopes": ["inference"]}))
            .send(&rig.app)
            .await,
        StatusCode::CREATED,
    )
    .await;
    let tag = created_id(
        admin
            .write(Method::POST, "/admin/v1/tags")
            .json(&json!({"org_id": org, "name": "prod"}))
            .send(&rig.app)
            .await,
        StatusCode::CREATED,
    )
    .await;
    let end_user = created_id(
        admin
            .write(Method::POST, "/admin/v1/end-users")
            .json(&json!({"org_id": org, "external_id": "cust-1"}))
            .send(&rig.app)
            .await,
        StatusCode::CREATED,
    )
    .await;
    let seeded = Seeded {
        org,
        team,
        key,
        tag,
        end_user,
        alice,
        alice_user: alice_user.to_string(),
        alice_membership: alice_membership.to_string(),
    };
    let pool = &rig.base.pool;
    for (scope, id) in [
        ("org", &seeded.org),
        ("team", &seeded.team),
        ("key", &seeded.key),
        ("tag", &seeded.tag),
        ("end_user", &seeded.end_user),
        ("membership", &seeded.alice_membership),
    ] {
        rollup(pool, scope, id, "day", DAY, "openai", "1.50", 3).await;
        rollup(pool, scope, id, "day", DAY, "anthropic", "2.25", 2).await;
    }
    seeded
}

/// A served read that must answer 200; returns the items.
async fn items(rig: &AdminRig, who: &Browser, uri: &str, legacy: &str) -> Vec<Value> {
    let (status, body) = read(rig, who, uri).await;
    assert_eq!(status, StatusCode::OK, "{legacy} via {uri}: {body}");
    body["items"].as_array().unwrap().clone()
}

fn costs(items: &[Value]) -> Vec<&str> {
    let mut costs: Vec<&str> = items
        .iter()
        .map(|i| i["cost"].as_str().expect("money is a string"))
        .collect();
    costs.sort_unstable();
    costs
}

fn providers(items: &[Value]) -> Vec<&str> {
    let mut providers: Vec<&str> = items
        .iter()
        .map(|i| i["provider"].as_str().expect("grouped by provider"))
        .collect();
    providers.sort_unstable();
    providers
}

#[tokio::test]
async fn legacy_spend_reports_read_the_rollup_of_the_scope_type_they_map_to() {
    let rig = AdminRig::new("spend_legacy_scopes").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let s = seeded(&rig, &admin).await;
    // The scope types a legacy report meant, each summed over its providers to 3.75.
    for (legacy, scope, id) in [
        (
            "GET /global/spend, GET /organization/spend/report, GET /organization/daily/activity, \
             GET /organization/daily/activity/aggregated",
            "org",
            &s.org,
        ),
        (
            "GET /team/daily/activity, GET /team/daily/activity/aggregated",
            "team",
            &s.team,
        ),
        (
            "GET /spend/keys, GET /global/spend/keys, GET /key/spend/report",
            "key",
            &s.key,
        ),
        (
            "GET /spend/tags, GET /global/spend/tags, GET /global/spend/all_tag_names, \
             GET /tag/daily/activity, GET /tag/daily/activity/aggregated",
            "tag",
            &s.tag,
        ),
        (
            "GET /customer/daily/activity, GET /customer/daily/activity/aggregated, \
             GET /end_user/daily/activity, GET /end_user/daily/activity/aggregated, \
             GET /global/all_end_users, POST /global/spend/end_users",
            "end_user",
            &s.end_user,
        ),
        (
            "GET /spend/users, GET /user/daily/activity, GET /user/daily/activity/aggregated, \
             GET /user/spend/report",
            "user",
            &s.alice_user,
        ),
    ] {
        let rows = items(&rig, &admin, &uri(scope, id, "&granularity=day"), legacy).await;
        assert_eq!(rows.len(), 1, "{legacy}: one day, one resource");
        assert_eq!(rows[0]["cost"], "3.75", "{legacy}");
        assert_eq!(rows[0]["requests"], 5, "{legacy}");
        assert_eq!(rows[0]["period_start"], DAY, "{legacy}");
    }
    // The monthly granularity of a daily-activity report reads the month rollup, which has no
    // row here: an empty page, not an error.
    let month = items(
        &rig,
        &admin,
        &uri("org", &s.org, "&granularity=month"),
        "month",
    )
    .await;
    assert!(month.is_empty());
}

#[tokio::test]
async fn legacy_provider_and_model_reports_are_the_provider_and_resource_groupings() {
    let rig = AdminRig::new("spend_legacy_groups").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let s = seeded(&rig, &admin).await;
    let by_provider = items(
        &rig,
        &admin,
        &uri("org", &s.org, "&group_by=provider"),
        "GET /global/spend/provider, GET /global/spend/report",
    )
    .await;
    assert_eq!(providers(&by_provider), vec!["anthropic", "openai"]);
    assert_eq!(costs(&by_provider), vec!["1.50", "2.25"]);
    let by_resource = items(
        &rig,
        &admin,
        &uri("org", &s.org, "&group_by=resource"),
        "GET /global/spend/models",
    )
    .await;
    assert_eq!(costs(&by_resource), vec!["3.75"]);
    // `GET /team/spend/by_user`, `GET /team/spend/report` and `GET /global/spend/teams` are the
    // members of one team.
    let by_user = items(
        &rig,
        &admin,
        &uri("team", &s.team, "&group_by=user"),
        "GET /team/spend/by_user, GET /team/spend/report, GET /global/spend/teams",
    )
    .await;
    assert_eq!(by_user.len(), 1);
    assert_eq!(by_user[0]["user_id"], s.alice_user.as_str());
    assert_eq!(by_user[0]["cost"], "3.75");
}

#[tokio::test]
async fn legacy_agent_reports_find_no_unknown_agent_and_refuse_a_grouping_the_scope_lacks() {
    let rig = AdminRig::new("spend_legacy_agent").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    // `GET /agent/daily/activity` and `/aggregated`: the agent rollup is read as the agent's owner's,
    // and an id that names no agent is not found.
    let (status, body) = read(
        &rig,
        &admin,
        &uri("agent", &rig.base.team.to_string(), "&group_by=resource"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(code(&body), "not_found");
    let (status, body) = read(
        &rig,
        &admin,
        &uri("agent", &rig.base.team.to_string(), "&group_by=user"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(code(&body), "validation_failed");
    // A grouping the scope has no dimension for is refused the same way.
    let (status, _) = read(
        &rig,
        &admin,
        &uri("key", &rig.base.team.to_string(), "&group_by=user"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    // A legacy report with no scope names nothing to read.
    let (status, _) = read(
        &rig,
        &admin,
        "/admin/v1/spend?group_by=resource&from=2026-03-01&to=2026-04-01",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// An a2a agent row owned by `owner` (`None`: gateway-wide).
async fn agent(rig: &AdminRig, owner: Option<litellm_domain::ids::OrgId>, name: &str) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind)
         VALUES ($1, $2, $3, '{}'::jsonb, '0.3', 'a2a')",
        to_uuid(id),
        owner.map(|org| to_uuid(org.ulid())),
        name
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    id
}

/// One rollup row of the calls `agent` served, booked in the `org_team` scope `org_team`
/// (`<org>:<team>`), the only scope an agent report sums (design 8.23.7).
async fn agent_row(
    rig: &AdminRig,
    org_team: &str,
    period: &str,
    day: &str,
    agent: Ulid,
    cost: &str,
    requests: i64,
) {
    sqlx::query!(
        "INSERT INTO spend_rollups
           (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider,
            cost, requests)
         VALUES ('org_team', $1, $2, $3::text::date, 'agent', $4, 'a2a', $5::text::numeric, $6)",
        org_team,
        period,
        day,
        to_uuid(agent),
        cost,
        requests
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

/// `(period_start, cost, requests)` of each item, in the order of the page.
fn days(items: &[Value]) -> Vec<(&str, &str, i64)> {
    items
        .iter()
        .map(|i| {
            (
                i["period_start"].as_str().unwrap(),
                i["cost"].as_str().expect("money is a string"),
                i["requests"].as_i64().unwrap(),
            )
        })
        .collect()
}

/// A served read that must answer 200; returns the whole page.
async fn page(rig: &AdminRig, who: &Browser, uri: &str) -> Value {
    let (status, body) = read(rig, who, uri).await;
    assert_eq!(status, StatusCode::OK, "{uri}: {body}");
    body
}

#[tokio::test]
async fn agent_daily_activity_lists_each_day_of_the_window_summed_over_the_teams_and_pages_by_day()
{
    let rig = AdminRig::new("spend_legacy_agent_days").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let oa = rig.browser_with("org-admin@example.test", None, true).await;
    let (org, team) = (rig.base.org, rig.base.team);
    let reporting = agent(&rig, Some(org), "reporting-agent").await;
    let other = agent(&rig, Some(org), "other-agent").await;
    let mine = format!("{org}:{team}");
    let another_team = format!("{org}:{}", Ulid::new());
    // Two teams' calls on one day, one call two days later, a day before the window and the
    // day the window ends on (exclusive), another agent and the month rollup.
    agent_row(&rig, &mine, "day", DAY, reporting, "1.50", 2).await;
    agent_row(&rig, &another_team, "day", DAY, reporting, "2.25", 1).await;
    agent_row(&rig, &mine, "day", "2026-03-12", reporting, "0.40", 1).await;
    agent_row(&rig, &mine, "day", "2026-02-28", reporting, "9", 9).await;
    agent_row(&rig, &mine, "day", "2026-04-01", reporting, "9", 9).await;
    agent_row(&rig, &mine, "day", DAY, other, "7", 7).await;
    agent_row(&rig, &mine, "month", "2026-03-01", reporting, "4.15", 4).await;
    let of = |agent: Ulid, extra: &str| uri("agent", &agent.to_string(), extra);

    // `GET /agent/daily/activity`: one row per day inside [from, to), summed over the teams.
    let listed = page(&rig, &admin, &of(reporting, "")).await;
    let items = listed["items"].as_array().unwrap();
    assert_eq!(
        days(items),
        vec![("2026-03-10", "3.75", 3), ("2026-03-12", "0.40", 1)]
    );
    for item in items {
        assert_eq!(item["scope_id"], reporting.to_string());
        assert_eq!(item["resource_kind"], "agent");
        assert_eq!(item["resource_id"], to_uuid(reporting).to_string());
        assert_eq!(item["provider"], Value::Null);
    }
    assert_eq!(listed["next_cursor"], Value::Null);
    assert_eq!(
        page(&rig, &admin, &of(reporting, "&granularity=day")).await["items"],
        listed["items"],
        "day is the default granularity"
    );
    // The organization's administrator reads the agent of its organization the same way.
    assert_eq!(
        page(&rig, &oa, &of(reporting, "")).await["items"],
        listed["items"]
    );

    // Keyset pages of one day each.
    let first = page(&rig, &admin, &of(reporting, "&limit=1")).await;
    assert_eq!(
        days(first["items"].as_array().unwrap()),
        vec![("2026-03-10", "3.75", 3)]
    );
    let cursor = first["next_cursor"].as_str().unwrap().to_owned();
    let second = page(
        &rig,
        &admin,
        &of(reporting, &format!("&limit=1&cursor={cursor}")),
    )
    .await;
    assert_eq!(
        days(second["items"].as_array().unwrap()),
        vec![("2026-03-12", "0.40", 1)]
    );
    assert_eq!(second["next_cursor"], Value::Null);
}

#[tokio::test]
async fn agent_daily_activity_refuses_what_the_caller_may_not_read_and_a_query_it_cannot_answer() {
    let rig = AdminRig::new("spend_legacy_agent_refusals").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let oa = rig.browser_with("org-admin@example.test", None, true).await;
    let (alice, _, _) = member(
        &rig,
        "alice@example.test",
        Role::Member,
        Some(rig.base.team),
    )
    .await;
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let (elsewhere, elsewhere_team) = foreign_team(&rig).await;
    let own = agent(&rig, Some(rig.base.org), "own-agent").await;
    let foreign = agent(&rig, Some(elsewhere), "foreign-agent").await;
    agent_row(
        &rig,
        &format!("{elsewhere}:{elsewhere_team}"),
        "day",
        DAY,
        foreign,
        "5",
        5,
    )
    .await;
    let of = |agent: &str, extra: &str| uri("agent", agent, extra);
    let (own, foreign) = (own.to_string(), foreign.to_string());

    // Another organization's agent is not found by this organization's administrator; the
    // platform administrator reads it.
    let (status, body) = read(&rig, &oa, &of(&foreign, "")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(code(&body), "not_found");
    assert_eq!(
        days(
            page(&rig, &admin, &of(&foreign, "")).await["items"]
                .as_array()
                .unwrap()
        ),
        vec![(DAY, "5", 5)]
    );
    // A member reads no agent spend; a caller with no spend role is refused outright; an id that
    // names no agent, or is no id, is not found.
    assert_eq!(
        read(&rig, &alice, &of(&own, "")).await.0,
        StatusCode::NOT_FOUND
    );
    let (status, body) = read(&rig, &nobody, &of(&own, "")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&body), "forbidden");
    assert_eq!(
        read(&rig, &admin, &of(&Ulid::new().to_string(), ""))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        read(&rig, &admin, &of("not-an-id", "")).await.0,
        StatusCode::NOT_FOUND
    );
    // An agent is read by resource only; an unknown granularity, a missing or over-long window
    // and a cursor that is not one are refused.
    for (extra, status) in [
        ("&group_by=provider", StatusCode::UNPROCESSABLE_ENTITY),
        ("&group_by=tag", StatusCode::UNPROCESSABLE_ENTITY),
        ("&granularity=week", StatusCode::UNPROCESSABLE_ENTITY),
        ("&cursor=not-a-cursor", StatusCode::BAD_REQUEST),
        ("&limit=0", StatusCode::BAD_REQUEST),
    ] {
        let (got, body) = read(&rig, &admin, &of(&own, extra)).await;
        assert_eq!(got, status, "{extra}: {body}");
    }
    for query in [
        format!("scope_type=agent&scope_id={own}"),
        format!("scope_type=agent&scope_id={own}&from=2025-01-01&to=2026-03-01"),
    ] {
        let (status, _) = read(&rig, &admin, &format!("/admin/v1/spend?{query}")).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{query}");
    }
}

#[tokio::test]
async fn agent_daily_activity_aggregated_reads_the_month_rollup_and_never_mixes_in_the_day_rows() {
    let rig = AdminRig::new("spend_legacy_agent_months").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let (org, team) = (rig.base.org, rig.base.team);
    let reporting = agent(&rig, Some(org), "reporting-agent").await;
    let mine = format!("{org}:{team}");
    let another_team = format!("{org}:{}", Ulid::new());
    agent_row(&rig, &mine, "month", "2026-03-01", reporting, "4.15", 4).await;
    agent_row(
        &rig,
        &another_team,
        "month",
        "2026-03-01",
        reporting,
        "1.00",
        1,
    )
    .await;
    agent_row(&rig, &mine, "month", "2026-02-01", reporting, "9", 9).await;
    agent_row(&rig, &mine, "day", DAY, reporting, "1.50", 2).await;
    let of = |extra: &str| uri("agent", &reporting.to_string(), extra);

    // `GET /agent/daily/activity/aggregated`: the month of the window, summed over the teams.
    let month = page(&rig, &admin, &of("&granularity=month")).await;
    assert_eq!(
        days(month["items"].as_array().unwrap()),
        vec![("2026-03-01", "5.15", 5)]
    );
    // A window over two months lists both in order.
    let both = page(
        &rig,
        &admin,
        &format!(
            "/admin/v1/spend?scope_type=agent&scope_id={reporting}&from=2026-02-01&to=2026-04-01&granularity=month"
        ),
    )
    .await;
    assert_eq!(
        days(both["items"].as_array().unwrap()),
        vec![("2026-02-01", "9", 9), ("2026-03-01", "5.15", 5)]
    );
    // The day report of the same window reads only the day rollup.
    assert_eq!(
        days(
            page(&rig, &admin, &of("")).await["items"]
                .as_array()
                .unwrap()
        ),
        vec![(DAY, "1.50", 2)]
    );
    // Refusals: no spend role, an inverted window.
    assert_eq!(
        read(&rig, &nobody, &of("&granularity=month")).await.0,
        StatusCode::FORBIDDEN
    );
    let inverted = format!(
        "/admin/v1/spend?scope_type=agent&scope_id={reporting}&from=2026-04-01&to=2026-03-01&granularity=month"
    );
    assert_eq!(
        read(&rig, &admin, &inverted).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

/// The organization rows the organization reports read: two providers on one day, one provider
/// on the next day, a row before the window and one on its exclusive end, the month rollup, and
/// a team row that an organization report never reads.
async fn organization_rows(rig: &AdminRig) {
    let pool = &rig.base.pool;
    let (org, team) = (rig.base.org.to_string(), rig.base.team.to_string());
    rollup(pool, "org", &org, "day", DAY, "openai", "1.50", 3).await;
    rollup(pool, "org", &org, "day", DAY, "anthropic", "2.25", 2).await;
    rollup(pool, "org", &org, "day", "2026-03-11", "openai", "0.75", 1).await;
    rollup(pool, "org", &org, "day", "2026-02-28", "openai", "9", 9).await;
    rollup(pool, "org", &org, "day", "2026-04-01", "openai", "9", 9).await;
    rollup(
        pool,
        "org",
        &org,
        "month",
        "2026-03-01",
        "openai",
        "2.25",
        4,
    )
    .await;
    rollup(pool, "team", &team, "day", DAY, "openai", "100", 100).await;
}

/// An organization report (`extra` selects it) is the organization's: its administrator and the
/// platform administrator read it; a team administrator and a member find no such scope, another
/// organization's administrator finds none, and a caller with no spend role is refused.
async fn organization_report_stays_inside_the_callers_scope(rig: &AdminRig, extra: &str) {
    let admin = rig.admin_browser().await;
    let oa = rig.browser_with("org-admin@example.test", None, true).await;
    let (team_admin, _, _) =
        member(rig, "ta@example.test", Role::TeamAdmin, Some(rig.base.team)).await;
    let (alice, _, _) = member(rig, "alice@example.test", Role::Member, Some(rig.base.team)).await;
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let org = rig.base.org.to_string();
    let own = uri("org", &org, extra);
    let rows = page(rig, &admin, &own).await["items"].clone();
    assert!(!rows.as_array().unwrap().is_empty(), "{extra}");
    assert_eq!(page(rig, &oa, &own).await["items"], rows, "{extra}");
    for (who, name) in [(&team_admin, "team admin"), (&alice, "member")] {
        let (status, body) = read(rig, who, &own).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{extra} {name}: {body}");
        assert_eq!(code(&body), "not_found", "{extra} {name}");
    }
    let (status, body) = read(rig, &nobody, &own).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{extra}");
    assert_eq!(code(&body), "forbidden");
    let (elsewhere, _) = foreign_team(rig).await;
    let foreign = uri("org", &elsewhere.to_string(), extra);
    assert_eq!(
        read(rig, &oa, &foreign).await.0,
        StatusCode::NOT_FOUND,
        "{extra}: another organization"
    );
    assert!(
        page(rig, &admin, &foreign).await["items"]
            .as_array()
            .unwrap()
            .is_empty(),
        "{extra}: the platform reads another organization, which has no rows"
    );
}

#[tokio::test]
async fn global_spend_report_lists_the_organizations_spend_per_day_and_provider_within_the_window()
{
    let rig = AdminRig::new("spend_legacy_global_report").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    organization_rows(&rig).await;
    let org = rig.base.org.to_string();
    let report = |extra: &str| uri("org", &org, &format!("&group_by=provider{extra}"));

    // `GET /global/spend/report`: per day and provider, in day then provider order.
    let listed = page(&rig, &admin, &report("")).await;
    let items = listed["items"].as_array().unwrap();
    let rows: Vec<(&str, &str, &str, i64)> = items
        .iter()
        .map(|i| {
            (
                i["period_start"].as_str().unwrap(),
                i["provider"].as_str().unwrap(),
                i["cost"].as_str().unwrap(),
                i["requests"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (DAY, "anthropic", "2.25", 2),
            (DAY, "openai", "1.50", 3),
            ("2026-03-11", "openai", "0.75", 1),
        ]
    );
    for item in items {
        assert_eq!(item["scope_id"], org.as_str());
        assert_eq!(item["resource_kind"], Value::Null);
    }
    // The month rollup by provider.
    let month = page(&rig, &admin, &report("&granularity=month")).await;
    assert_eq!(month["items"].as_array().unwrap().len(), 1);
    assert_eq!(month["items"][0]["period_start"], "2026-03-01");
    assert_eq!(month["items"][0]["provider"], "openai");
    assert_eq!(month["items"][0]["cost"], "2.25");
    // Keyset pages continue inside a day.
    let first = page(&rig, &admin, &report("&limit=2")).await;
    assert_eq!(first["items"].as_array().unwrap().len(), 2);
    let cursor = first["next_cursor"].as_str().unwrap().to_owned();
    let second = page(&rig, &admin, &report(&format!("&limit=2&cursor={cursor}"))).await;
    assert_eq!(second["items"].as_array().unwrap().len(), 1);
    assert_eq!(second["items"][0]["period_start"], "2026-03-11");
    assert_eq!(second["next_cursor"], Value::Null);
    // A grouping the report has no dimension for.
    let (status, body) = read(&rig, &admin, &uri("org", &org, "&group_by=model")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(code(&body), "validation_failed");

    organization_report_stays_inside_the_callers_scope(&rig, "&group_by=provider").await;
}

#[tokio::test]
async fn organization_daily_activity_lists_one_row_per_day_summed_over_providers_within_the_window()
{
    let rig = AdminRig::new("spend_legacy_org_days").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    organization_rows(&rig).await;
    let org = rig.base.org.to_string();
    let report = |extra: &str| uri("org", &org, &format!("&granularity=day{extra}"));

    // `GET /organization/daily/activity`: one row per day and resource, over every provider.
    let listed = page(&rig, &admin, &report("")).await;
    let items = listed["items"].as_array().unwrap();
    assert_eq!(
        days(items),
        vec![(DAY, "3.75", 5), ("2026-03-11", "0.75", 1)]
    );
    for item in items {
        assert_eq!(item["scope_id"], org.as_str());
        assert_eq!(item["resource_kind"], "model_group");
        assert_eq!(item["provider"], Value::Null);
    }
    assert_eq!(listed["next_cursor"], Value::Null);
    // One day per page.
    let first = page(&rig, &admin, &report("&limit=1")).await;
    assert_eq!(
        days(first["items"].as_array().unwrap()),
        vec![(DAY, "3.75", 5)]
    );
    let cursor = first["next_cursor"].as_str().unwrap().to_owned();
    let second = page(&rig, &admin, &report(&format!("&limit=1&cursor={cursor}"))).await;
    assert_eq!(
        days(second["items"].as_array().unwrap()),
        vec![("2026-03-11", "0.75", 1)]
    );
    assert_eq!(second["next_cursor"], Value::Null);
    // Refusals of the query itself: a page size outside 1 to 200 (refused, never clamped), a
    // cursor that is not one, an unknown granularity, a missing or over-long window.
    for (extra, status) in [
        ("&limit=0", StatusCode::BAD_REQUEST),
        ("&limit=201", StatusCode::BAD_REQUEST),
        ("&cursor=zz", StatusCode::BAD_REQUEST),
    ] {
        let (got, body) = read(&rig, &admin, &report(extra)).await;
        assert_eq!(got, status, "{extra}: {body}");
    }
    let (status, _) = read(&rig, &admin, &uri("org", &org, "&granularity=week")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    for query in [
        format!("scope_type=org&scope_id={org}&granularity=day"),
        format!("scope_type=org&scope_id={org}&from=2025-01-01&to=2026-03-01"),
    ] {
        let (status, _) = read(&rig, &admin, &format!("/admin/v1/spend?{query}")).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{query}");
    }

    organization_report_stays_inside_the_callers_scope(&rig, "&granularity=day").await;
}

#[tokio::test]
async fn legacy_report_scopes_stay_inside_what_the_caller_may_read() {
    let rig = AdminRig::new("spend_legacy_refusals").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let s = seeded(&rig, &admin).await;
    // A member reads its own memberships, not the organization, its team or its tags.
    assert_eq!(
        read(&rig, &s.alice, &uri("membership", &s.alice_membership, ""))
            .await
            .0,
        StatusCode::OK
    );
    for (scope, id) in [("org", &s.org), ("tag", &s.tag), ("team", &s.team)] {
        assert_eq!(
            read(&rig, &s.alice, &uri(scope, id, "")).await.0,
            StatusCode::NOT_FOUND,
            "a member reads no {scope} spend"
        );
    }
    // A caller without any spend role is told nothing about which scope exists.
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let (status, body) = read(&rig, &nobody, &uri("key", &s.key, "")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&body), "forbidden");
    // A scope that is not an id is a 404, never a 500.
    assert_eq!(
        read(&rig, &admin, &uri("key", "not-an-id", "")).await.0,
        StatusCode::NOT_FOUND
    );
}

fn export_body(org: &str, format: &str) -> Value {
    json!({"org_id": org, "format": format, "from": "2026-03-01", "to": "2026-04-01"})
}

async fn export(
    rig: &AdminRig,
    who: &Browser,
    idem: Option<&str>,
    body: &Value,
) -> (StatusCode, Value) {
    let mut req = who
        .write(Method::POST, "/admin/v1/spend/exports")
        .json(body);
    if let Some(idem) = idem {
        req = req.header(IDEM, idem);
    }
    let resp = req.send(&rig.app).await;
    (resp.status(), body_json(resp).await)
}

#[tokio::test]
async fn legacy_daily_activity_exports_are_spend_exports_of_the_requesters_scope() {
    let rig = AdminRig::new("spend_legacy_exports").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let org = rig.base.org.to_string();
    // `GET /{agent,customer,end_user,organization,tag,team,user}/daily/activity/export`: the
    // export is an idempotent job that starts queued.
    let (status, made) = export(
        &rig,
        &admin,
        Some("legacy-export"),
        &export_body(&org, "csv"),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    assert_eq!(made["state"], "queued");
    let (status, state) = {
        let resp = admin
            .get(&format!(
                "/admin/v1/spend/exports/{}",
                made["id"].as_str().unwrap()
            ))
            .send(&rig.app)
            .await;
        (resp.status(), body_json(resp).await)
    };
    assert_eq!(status, StatusCode::OK);
    assert_eq!(state["state"], "queued");
    // Refusals: no idempotency key, an unknown format, a team admin (reads a team, not the
    // organization) and a caller with no spend role.
    let (status, missing) = export(&rig, &admin, None, &export_body(&org, "csv")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&missing), "idempotency_key_required");
    let (status, _) = export(&rig, &admin, Some("bad-format"), &export_body(&org, "xml")).await;
    assert!(
        status == StatusCode::UNPROCESSABLE_ENTITY || status == StatusCode::BAD_REQUEST,
        "an unknown format is refused: {status}"
    );
    let (team_admin, _, _) = member(
        &rig,
        "ta@example.test",
        Role::TeamAdmin,
        Some(rig.base.team),
    )
    .await;
    assert_eq!(
        export(&rig, &team_admin, Some("ta"), &export_body(&org, "csv"))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let (status, refused) = export(&rig, &nobody, Some("nb"), &export_body(&org, "csv")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&refused), "forbidden");
}

fn window() -> String {
    let now = Timestamp::now();
    format!(
        "from={}&to={}",
        now - SignedDuration::from_hours(1),
        now + SignedDuration::from_hours(1)
    )
}

async fn audit_count(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

/// Under `condition` (`None`: a license with the enterprise features): the audit trail records a
/// write, lists it and reads it back by id, so a license never decides whether evidence exists.
async fn audit_trail_is_complete(case: &str, condition: Option<Condition>) {
    let rig = AdminRig::new(case).await;
    rig.bootstrap().await;
    match condition {
        Some(condition) => rig.base.condition(condition, &["scim", "saml_sso"]).await,
        None => rig.base.grant(&["scim", "saml_sso"]).await,
    }
    let admin = rig.admin_browser().await;
    let before = audit_count(&rig).await;
    let resp = admin
        .write(Method::POST, "/admin/v1/tags")
        .json(&json!({"org_id": rig.base.org.to_string(), "name": "audited"}))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::CREATED, "{condition:?}");
    assert!(
        audit_count(&rig).await > before,
        "{condition:?}: a write is audited without a license"
    );
    let listed = admin
        .get(&format!(
            "/admin/v1/audit-logs?{}&action=tag.create",
            window()
        ))
        .send(&rig.app)
        .await;
    assert_eq!(listed.status(), StatusCode::OK, "{condition:?}");
    let listed = body_json(listed).await;
    let row = &listed["items"][0];
    assert_eq!(row["action"], "tag.create", "{condition:?}");
    let id = row["id"].as_str().unwrap();
    let read = admin
        .get(&format!("/admin/v1/audit-logs/{id}"))
        .send(&rig.app)
        .await;
    assert_eq!(read.status(), StatusCode::OK, "{condition:?}");
    assert_eq!(body_json(read).await["id"], id);
}

#[tokio::test]
async fn audit_list_and_read_work_and_writes_are_recorded_with_a_license() {
    audit_trail_is_complete("spend_legacy_audit_licensed", None).await;
}

#[tokio::test]
async fn audit_list_and_read_work_and_writes_are_recorded_without_a_license() {
    audit_trail_is_complete("spend_legacy_audit_community", Some(Condition::Community)).await;
}

#[tokio::test]
async fn audit_list_and_read_work_and_writes_are_recorded_after_a_license_lapsed() {
    audit_trail_is_complete("spend_legacy_audit_lapsed", Some(Condition::Lapsed)).await;
}

#[test]
fn legacy_audit_route_parity() {
    super::admin_parity::check(&["g33-audit"]);
}

/// One `request_rollups` row of today for the fixture team: a user, a client kind and a model group.
async fn analytics_row(
    rig: &AdminRig,
    user: Option<UserId>,
    client_kind: &str,
    group: Ulid,
    cache_hit: bool,
    requests: i64,
) {
    sqlx::query!(
        r#"INSERT INTO request_rollups (day, org_id, team_id, user_id, served_group_id, route_family, http_status,
                                        cache_hit, client_kind, requests, errors)
           VALUES (current_date, $1, $2, $3, $4, 'chat', 200, $5, $6, $7, 0)"#,
        to_uuid(rig.base.org.ulid()),
        to_uuid(rig.base.team.ulid()),
        user.map(|u| to_uuid(u.ulid())),
        to_uuid(group),
        cache_hit,
        client_kind,
        requests
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn legacy_cache_hit_and_user_agent_reports_are_served_by_analytics() {
    let rig = AdminRig::new("spend_legacy_analytics").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let (_, alice, _) = member(
        &rig,
        "alice@example.test",
        Role::Member,
        Some(rig.base.team),
    )
    .await;
    let (_, bob, _) = member(&rig, "bob@example.test", Role::Member, Some(rig.base.team)).await;
    let group = Ulid::new();
    analytics_row(&rig, Some(alice), "claude-code", group, true, 6).await;
    analytics_row(&rig, Some(alice), "claude-code", group, false, 2).await;
    analytics_row(&rig, Some(bob), "curl", group, false, 4).await;
    let today = jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date();
    let query = format!("from={today}&to={today}");
    // `GET /global/activity/cache_hits`: hits against requests per model group.
    let cache = admin
        .get(&format!("/admin/v1/analytics/cache?{query}"))
        .send(&rig.app)
        .await;
    assert_eq!(cache.status(), StatusCode::OK);
    let cache = body_json(cache).await;
    assert_eq!(cache["items"][0]["model_group_id"], group.to_string());
    assert_eq!(cache["items"][0]["requests"], 12);
    assert_eq!(cache["items"][0]["cache_hits"], 6);
    // `GET /tag/{dau,wau,mau,summary}` and `/tag/user-agent/per-user-analytics`: distinct users
    // per client kind, and the requests of each user.
    let agents = admin
        .get(&format!("/admin/v1/analytics/user-agents?{query}"))
        .send(&rig.app)
        .await;
    assert_eq!(agents.status(), StatusCode::OK);
    let agents = body_json(agents).await;
    let activity = agents["activity"]["items"].as_array();
    let activity = activity.unwrap_or_else(|| agents["activity"].as_array().unwrap());
    let of = |kind: &str| {
        activity
            .iter()
            .find(|a| a["client_kind"] == kind)
            .unwrap_or_else(|| panic!("no activity for {kind}: {agents}"))
    };
    for kind in ["claude-code", "curl"] {
        for window in ["dau", "wau", "mau"] {
            assert_eq!(of(kind)[window], 1, "{kind} {window}: one distinct user");
        }
    }
    let users = agents["users"]["items"].as_array();
    let users = users.unwrap_or_else(|| agents["users"].as_array().unwrap());
    let requests_of = |user: UserId| {
        users
            .iter()
            .find(|u| u["user_id"] == user.to_string())
            .map(|u| u["requests"].as_i64().unwrap())
    };
    assert_eq!(requests_of(alice), Some(8));
    assert_eq!(requests_of(bob), Some(4));
    // Refusals: a member has no analytics, a missing window is a 400, a window over 366 days 422.
    let (member_browser, _, _) = member(
        &rig,
        "carol@example.test",
        Role::Member,
        Some(rig.base.team),
    )
    .await;
    for route in ["cache", "user-agents"] {
        assert_eq!(
            member_browser
                .get(&format!("/admin/v1/analytics/{route}?{query}"))
                .send(&rig.app)
                .await
                .status(),
            StatusCode::FORBIDDEN,
            "{route}"
        );
        assert_eq!(
            admin
                .get(&format!("/admin/v1/analytics/{route}"))
                .send(&rig.app)
                .await
                .status(),
            StatusCode::BAD_REQUEST,
            "{route}"
        );
        assert_eq!(
            admin
                .get(&format!(
                    "/admin/v1/analytics/{route}?from=2024-01-01&to=2026-03-01"
                ))
                .send(&rig.app)
                .await
                .status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{route}"
        );
    }
}
