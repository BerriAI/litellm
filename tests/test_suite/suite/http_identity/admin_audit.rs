//! `GET /admin/v1/audit-logs` (plan P10 Task 5b; design §8.9, §8.11.8): visibility by role, the
//! 31 day window, and that no route can modify a row.

use http::{Method, StatusCode};
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::Role;
use litellm_domain::ids::OrgId;
use litellm_ports::tenancy::{NewMembership, NewOrg};
use serde_json::Value;

use super::admin_identity::{AdminRig, Browser, code};
use super::{PASSWORD, body_json};

fn window() -> String {
    let now = Timestamp::now();
    format!(
        "from={}&to={}",
        now - SignedDuration::from_hours(1),
        now + SignedDuration::from_hours(1)
    )
}

async fn list(rig: &AdminRig, who: &Browser, extra: &str) -> (StatusCode, Value) {
    let resp = who
        .get(&format!("/admin/v1/audit-logs?{}{extra}", window()))
        .send(&rig.app)
        .await;
    (resp.status(), body_json(resp).await)
}

pub(super) async fn member_of_fixture_team(rig: &AdminRig, email: &str, role: Role) -> Browser {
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
                role,
            },
        )
        .await
        .unwrap();
    rig.login(email, PASSWORD).await
}

/// A second organization, which writes an audit row of its own.
async fn other_org(rig: &AdminRig) -> OrgId {
    let base = &rig.base;
    base.tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "audit-other-org".into(),
            },
        )
        .await
        .unwrap()
}

fn orgs_of(body: &Value) -> Vec<String> {
    body["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| row["org_id"].as_str().map(str::to_owned))
        .collect()
}

#[tokio::test]
async fn list_is_org_scoped_for_org_admin_and_complete_for_platform_roles() {
    let rig = AdminRig::new("audit_http_scope").await;
    let other = other_org(&rig).await;
    let own = rig.base.org.to_string();
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let (status, body) = list(&rig, &org_admin, "").await;
    assert_eq!(status, StatusCode::OK);
    let orgs = orgs_of(&body);
    assert!(!orgs.is_empty());
    assert!(
        orgs.iter().all(|o| *o == own),
        "an organization admin reads only its organization's rows: {orgs:?}"
    );
    // Asking for the other organization's rows by filter yields nothing, not an error.
    let (status, body) = list(&rig, &org_admin, &format!("&org_id={other}")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["items"].as_array().unwrap().is_empty());
    // A platform viewer reads both organizations.
    let viewer = rig
        .browser_with("pv@example.test", Some(Role::PlatformViewer), false)
        .await;
    let (status, body) = list(&rig, &viewer, "").await;
    assert_eq!(status, StatusCode::OK);
    let orgs = orgs_of(&body);
    assert!(orgs.contains(&own) && orgs.contains(&other.to_string()));
}

#[tokio::test]
async fn team_admin_member_and_viewer_are_refused() {
    let rig = AdminRig::new("audit_http_refused").await;
    for (email, role) in [
        ("ta@example.test", Role::TeamAdmin),
        ("m@example.test", Role::Member),
        ("v@example.test", Role::Viewer),
    ] {
        let who = member_of_fixture_team(&rig, email, role).await;
        let (status, body) = list(&rig, &who, "").await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{email}");
        assert_eq!(code(&body), "forbidden");
    }
}

#[tokio::test]
async fn window_is_required_forward_and_at_most_31_days() {
    let rig = AdminRig::new("audit_http_window").await;
    let viewer = rig
        .browser_with("pv@example.test", Some(Role::PlatformViewer), false)
        .await;
    let now = Timestamp::now();
    let span = |from_days: i64, to_days: i64| {
        format!(
            "from={}&to={}",
            now - SignedDuration::from_hours(24 * from_days),
            now - SignedDuration::from_hours(24 * to_days)
        )
    };
    for (query, expected, label) in [
        (span(40, 1), StatusCode::UNPROCESSABLE_ENTITY, "40 days"),
        (
            span(1, 2),
            StatusCode::UNPROCESSABLE_ENTITY,
            "to before from",
        ),
        (span(31, 1), StatusCode::OK, "30 days"),
    ] {
        let resp = viewer
            .get(&format!("/admin/v1/audit-logs?{query}"))
            .send(&rig.app)
            .await;
        assert_eq!(resp.status(), expected, "{label}");
    }
    let missing = viewer.get("/admin/v1/audit-logs").send(&rig.app).await;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn get_of_a_foreign_organizations_row_is_not_found() {
    let rig = AdminRig::new("audit_http_get").await;
    let other = other_org(&rig).await;
    let foreign_row = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM audit_log WHERE org_id = $1 LIMIT 1"#,
        litellm_infra_postgres::ids::to_uuid(other.ulid())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let resp = org_admin
        .get(&format!(
            "/admin/v1/audit-logs/{}",
            litellm_infra_postgres::ids::from_uuid(foreign_row)
        ))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let viewer = rig
        .browser_with("pv@example.test", Some(Role::PlatformViewer), false)
        .await;
    let resp = viewer
        .get(&format!(
            "/admin/v1/audit-logs/{}",
            litellm_infra_postgres::ids::from_uuid(foreign_row)
        ))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn no_route_can_modify_audit_rows() {
    let rig = AdminRig::new("audit_http_readonly").await;
    let admin = rig
        .browser_with("pa@example.test", Some(Role::PlatformAdmin), false)
        .await;
    let any_id = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM audit_log LIMIT 1"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    let id = litellm_infra_postgres::ids::from_uuid(any_id);
    for uri in [
        "/admin/v1/audit-logs".to_owned(),
        format!("/admin/v1/audit-logs/{id}"),
    ] {
        for method in [Method::PUT, Method::PATCH, Method::DELETE] {
            let resp = admin
                .write(method.clone(), &uri)
                .json(&serde_json::json!({}))
                .send(&rig.app)
                .await;
            assert_eq!(
                resp.status(),
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {uri}"
            );
        }
    }
}
