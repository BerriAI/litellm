//! The CloudZero and Vantage export destinations through the generic integration routes: the
//! legacy `/cloudzero/*` and `/vantage/*` routes (appendix A.2 g36) map onto create (init), get
//! and patch (settings), test (dry-run), the export run, and delete. Each case runs for both
//! kinds, over the real use cases and PostgreSQL store of the parent rig.

use axum::http::StatusCode;
use litellm_domain::ids::IntegrationId;
use serde_json::{Value, json};

use super::{ORG_A, ORG_B, PLATFORM, Site, path};
use crate::support::bounded;

const KINDS: [(&str, &str); 2] = [
    ("cloudzero", r#"{"connection_id": "conn-1"}"#),
    ("vantage", "{}"),
];

fn config(_site: &Site, extra: &str) -> Value {
    let mut config = json!({"endpoint": super::ENDPOINT, "cadence": "daily"});
    let extra: Value = serde_json::from_str(extra).unwrap();
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    config
}

async fn init_global(site: &Site, token: &str, kind: &str, config: Value) -> (StatusCode, Value) {
    site.post(
        token,
        "/admin/v1/integrations",
        json!({"scope": {"type": "global"}, "kind": kind, "name": format!("{kind} export"),
               "config": config}),
    )
    .await
}

async fn init_org(site: &Site, kind: &str, config: Value) -> IntegrationId {
    let (status, body) = site
        .post(
            ORG_A,
            "/admin/v1/integrations",
            json!({"scope": {"type": "org", "org_id": site.a.org.to_string()},
                   "kind": kind, "name": format!("{kind} export"), "config": config}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{kind}: {body}");
    body["id"].as_str().unwrap().parse().unwrap()
}

#[tokio::test]
async fn finops_export_init_stores_the_kind_and_only_platform_admin_creates_global() {
    bounded(async {
        let site = Site::open("itg_finops_init").await;
        for (kind, extra) in KINDS {
            let (status, body) = init_global(&site, ORG_A, kind, config(&site, extra)).await;
            // Visible, then writable: the global scope is not visible to an organization's
            // administrator, so the refusal is the one a missing scope gets (design D3).
            assert_eq!(
                status,
                StatusCode::NOT_FOUND,
                "{kind}: an org admin may not create a global destination: {body}"
            );
            let (status, body) = init_global(&site, PLATFORM, kind, config(&site, extra)).await;
            assert_eq!(status, StatusCode::CREATED, "{kind}: {body}");
            assert_eq!(body["kind"], kind);
            assert_eq!(body["config"]["cadence"], "daily");
            let id: IntegrationId = body["id"].as_str().unwrap().parse().unwrap();
            let (status, body) = site.get(PLATFORM, &path(id, "")).await;
            assert_eq!(status, StatusCode::OK, "{kind}: {body}");
            assert_eq!(body["kind"], kind);
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn finops_export_settings_read_and_update_validate_the_config_schema() {
    bounded(async {
        let site = Site::open("itg_finops_settings").await;
        for (kind, extra) in KINDS {
            let id = init_org(&site, kind, config(&site, extra)).await;
            let (status, body) = site.get(ORG_A, &path(id, "")).await;
            assert_eq!(status, StatusCode::OK, "{kind}: {body}");
            assert_eq!(body["config"]["cadence"], "daily");
            assert_eq!(body["version"], 1);

            let mut hourly = config(&site, extra);
            hourly["cadence"] = json!("hourly");
            let (status, _, patched) = site
                .call(
                    Some(ORG_A),
                    "PATCH",
                    &path(id, ""),
                    Some(json!({"config": hourly})),
                    &[("if-match", "1")],
                )
                .await;
            assert_eq!(status, StatusCode::OK, "{kind}: {patched}");
            assert_eq!(patched["config"]["cadence"], "hourly");
            assert_eq!(patched["version"], 2);

            for (bad, field) in [
                (json!({"cadence": "weekly"}), "cadence"),
                (json!({"unknown_setting": 1}), "unknown_setting"),
            ] {
                let mut config = config(&site, extra);
                for (key, value) in bad.as_object().unwrap() {
                    config[key] = value.clone();
                }
                let (status, _, refused) = site
                    .call(
                        Some(ORG_A),
                        "PATCH",
                        &path(id, ""),
                        Some(json!({"config": config})),
                        &[("if-match", "2")],
                    )
                    .await;
                assert_eq!(
                    status,
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "{kind}: {refused}"
                );
                assert_eq!(refused["error"]["field"], field, "{kind}");
            }
            let (_, body) = site.get(ORG_A, &path(id, "")).await;
            assert_eq!(
                body["config"]["cadence"], "hourly",
                "{kind}: a refused update changes nothing"
            );

            let (status, _, _) = site
                .call(
                    Some(ORG_B),
                    "PATCH",
                    &path(id, ""),
                    Some(json!({"name": "stolen"})),
                    &[("if-match", "2")],
                )
                .await;
            assert_eq!(
                status,
                StatusCode::NOT_FOUND,
                "{kind}: another org sees nothing"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn finops_export_dry_run_goes_through_the_test_route_and_is_audited() {
    bounded(async {
        let site = Site::open("itg_finops_dry_run").await;
        for (kind, extra) in KINDS {
            let org = init_org(&site, kind, config(&site, extra)).await;
            let (status, body) = site.post(ORG_B, &path(org, "/test"), json!({})).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{kind}: {body}");
            let mut local = config(&site, extra);
            local["endpoint"] = json!(site.fake.endpoint());
            let (status, body) = init_global(&site, PLATFORM, kind, local).await;
            assert_eq!(status, StatusCode::CREATED, "{kind}: {body}");
            let id: IntegrationId = body["id"].as_str().unwrap().parse().unwrap();
            let (status, body) = site.post(PLATFORM, &path(id, "/test"), json!({})).await;
            assert_eq!(status, StatusCode::OK, "{kind}: {body}");
            assert!(body["delivered"].is_boolean(), "{kind}: {body}");
        }
        assert_eq!(site.audit_actions("integration.test").await, 2);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn finops_export_run_starts_the_runner_only_for_a_permitted_caller() {
    bounded(async {
        let site = Site::open("itg_finops_run").await;
        for (kind, extra) in KINDS {
            let id = init_org(&site, kind, config(&site, extra)).await;
            let run = format!("/admin/v1/exports/{id}/run");
            let (status, _) = site.post(ORG_B, &run, json!({})).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{kind}");
            assert!(
                !site.exports.started.lock().unwrap().contains(&id),
                "{kind}: a refused caller starts nothing"
            );
            let (status, body) = site.post(ORG_A, &run, json!({})).await;
            assert_eq!(status, StatusCode::ACCEPTED, "{kind}: {body}");
            assert!(site.exports.started.lock().unwrap().contains(&id));
        }
        assert_eq!(site.audit_actions("integration.export_run").await, 2);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn finops_export_delete_removes_the_destination_and_is_scoped_to_its_org() {
    bounded(async {
        let site = Site::open("itg_finops_delete").await;
        for (kind, extra) in KINDS {
            let id = init_org(&site, kind, config(&site, extra)).await;
            let (status, _, _) = site
                .call(Some(ORG_B), "DELETE", &path(id, ""), None, &[])
                .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{kind}");
            let (status, _, _) = site
                .call(Some(ORG_A), "DELETE", &path(id, ""), None, &[])
                .await;
            assert_eq!(status, StatusCode::NO_CONTENT, "{kind}");
            let (status, _) = site.get(ORG_A, &path(id, "")).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{kind}: gone after delete");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn finops_export_at_team_or_key_scope_is_refused_and_stores_nothing() {
    bounded(async {
        let site = Site::open("itg_finops_scope_refused").await;
        let scopes = [
            (
                "team",
                json!({"type": "team", "team_id": site.a.team.to_string()}),
            ),
            (
                "key",
                json!({"type": "key", "key_id": site.a.key.to_string()}),
            ),
        ];
        for (kind, extra) in KINDS {
            for (level, scope) in &scopes {
                for token in [ORG_A, PLATFORM] {
                    let (status, body) = site
                        .post(
                            token,
                            "/admin/v1/integrations",
                            json!({"scope": scope, "kind": kind,
                                   "name": format!("{kind} {level} export"),
                                   "config": config(&site, extra)}),
                        )
                        .await;
                    assert_eq!(
                        status,
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "{kind} at {level} scope: {body}"
                    );
                    assert_eq!(body["error"]["code"], "scope_not_allowed", "{kind}: {body}");
                }
            }
        }
        let (status, body) = site.get(PLATFORM, "/admin/v1/integrations").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(
            body["data"].as_array().unwrap().is_empty(),
            "a refused destination is never stored: {body}"
        );
        site.close().await;
    })
    .await;
}
