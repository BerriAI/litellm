//! The legacy callback routes (appendix A.2 g39) as served by the integration routes: the
//! team callback list, add and delete (`/team/{id}/callback`), `disable_logging` (a team logging
//! policy), the active and configured callback lists (the integration list with its `enabled`
//! flag) and the callback kinds (`integration-kinds`).

use axum::http::StatusCode;
use litellm_domain::ids::IntegrationId;
use serde_json::{Value, json};

use super::{ENDPOINT, ORG_A, ORG_B, Site, TEAM_A, path};
use crate::support::bounded;

fn team_scope(site: &Site) -> Value {
    json!({"type": "team", "team_id": site.a.team.to_string()})
}

fn ids(body: &Value) -> Vec<String> {
    body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_admin_adds_lists_and_deletes_only_its_own_team_callbacks() {
    bounded(async {
        let site = Site::open("itg_team_callbacks").await;
        let org_level = site.create_org(ORG_A, &site.a, "org level").await;

        let (status, created) = site.create_in(TEAM_A, team_scope(&site), "team hook").await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        assert_eq!(created["scope"]["type"], "team");
        let team_level: IntegrationId = created["id"].as_str().unwrap().parse().unwrap();

        let (status, listed) = site.get(TEAM_A, "/admin/v1/integrations").await;
        assert_eq!(status, StatusCode::OK, "{listed}");
        assert_eq!(
            ids(&listed),
            vec![team_level.to_string()],
            "a team admin lists its team's callbacks, not the organization's"
        );

        let (status, _, _) = site
            .call(Some(TEAM_A), "DELETE", &path(org_level, ""), None, &[])
            .await;
        assert!(
            matches!(status, StatusCode::FORBIDDEN | StatusCode::NOT_FOUND),
            "a team admin cannot delete an organization callback: {status}"
        );
        let (status, _, _) = site
            .call(Some(ORG_B), "DELETE", &path(team_level, ""), None, &[])
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "another org sees nothing");

        let (status, _, _) = site
            .call(Some(TEAM_A), "DELETE", &path(team_level, ""), None, &[])
            .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (_, listed) = site.get(TEAM_A, "/admin/v1/integrations").await;
        assert!(ids(&listed).is_empty(), "{listed}");
        let (_, listed) = site.get(ORG_A, "/admin/v1/integrations").await;
        assert_eq!(ids(&listed), vec![org_level.to_string()]);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_callback_without_the_scoped_callbacks_license_is_refused() {
    bounded(async {
        let site = Site::open("itg_team_callbacks_license").await;
        let (status, created) = site.create_in(TEAM_A, team_scope(&site), "licensed").await;
        assert_eq!(status, StatusCode::CREATED, "{created}");

        site.entitlement
            .0
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let (status, body) = site
            .create_in(TEAM_A, team_scope(&site), "unlicensed")
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert_eq!(body["error"]["code"], "license_required");
        let (_, listed) = site.get(TEAM_A, "/admin/v1/integrations").await;
        assert_eq!(ids(&listed).len(), 1, "the refused add stored nothing");

        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": {"type": "org", "org_id": site.a.org.to_string()},
                       "kind": "generic_api", "name": "org level",
                       "config": {"endpoint": ENDPOINT}}),
            )
            .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "organization callbacks need no license: {body}"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn paused_callback_is_listed_as_disabled_and_resume_makes_it_active_again() {
    bounded(async {
        let site = Site::open("itg_active_callbacks").await;
        let id = site.create_org(ORG_A, &site.a, "toggle").await;
        let enabled = |listed: &Value| listed["data"][0]["enabled"].as_bool().unwrap();

        let (_, listed) = site.get(ORG_A, "/admin/v1/integrations").await;
        assert!(enabled(&listed), "{listed}");
        let (status, _) = site.post(ORG_A, &path(id, "/pause"), json!({})).await;
        assert_eq!(status, StatusCode::OK);
        let (_, listed) = site.get(ORG_A, "/admin/v1/integrations").await;
        assert!(!enabled(&listed), "{listed}");
        let (status, _) = site.post(ORG_A, &path(id, "/resume"), json!({})).await;
        assert_eq!(status, StatusCode::OK);
        let (_, listed) = site.get(ORG_A, "/admin/v1/integrations").await;
        assert!(enabled(&listed), "{listed}");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_logging_off_is_a_team_policy_its_org_admin_sets_and_other_orgs_cannot() {
    bounded(async {
        let site = Site::open("itg_team_disable_logging").await;
        let target = format!("/admin/v1/teams/{}/logging-policy", site.a.team);
        let off = json!({"content": "none"});

        let (status, _, body) = site
            .call(Some(ORG_B), "PUT", &target, Some(off.clone()), &[])
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        let (_, body) = site.get(ORG_A, &target).await;
        assert!(body["policy"].is_null(), "a refused write stores nothing");

        let (status, _, body) = site.call(Some(ORG_A), "PUT", &target, Some(off), &[]).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) = site.get(ORG_A, &target).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["policy"]["content"], "none");
        let org = format!("/admin/v1/orgs/{}/logging-policy", site.a.org);
        let (_, body) = site.get(ORG_A, &org).await;
        assert!(
            body["policy"].is_null(),
            "switching a team off leaves the organization policy alone"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn callback_kinds_list_needs_a_login_and_names_the_logging_destinations() {
    bounded(async {
        let site = Site::open("itg_callback_kinds").await;
        let (status, _, _) = site
            .call(None, "GET", "/admin/v1/integration-kinds", None, &[])
            .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, body) = site.get(TEAM_A, "/admin/v1/integration-kinds").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let kinds = ids(&body);
        for kind in ["generic_api", "cloudzero", "vantage"] {
            assert!(kinds.iter().any(|id| id == kind), "{kind} in {kinds:?}");
        }
        site.close().await;
    })
    .await;
}
