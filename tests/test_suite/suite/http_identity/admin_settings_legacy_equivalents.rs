//! The served equivalents of the legacy settings routes (appendix A.2: `/get|update/ui_settings`,
//! `ui_theme_settings`, `user_banner`, `websearch_interception_settings`, `default_team_settings`,
//! `internal_user_settings`, `latest_release_info`, `/config_overrides/*`) over the real
//! authentication chain and PostgreSQL. Each test states the behaviour it pins in its name.

use http::{Method, StatusCode};
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, code};
use super::{Req, body_json, header};

fn refused(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
    )
}

#[tokio::test]
async fn ui_settings_theme_and_banner_read_back_what_was_written_and_refuse_bad_values() {
    let rig = AdminRig::new("settings_legacy_ui").await;
    rig.bootstrap().await;
    rig.base.grant(&["ui_customization"]).await;
    let admin = rig.admin_browser().await;
    assert_eq!(
        admin
            .get("/admin/v1/ui-settings")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NOT_FOUND,
        "nothing stored: the console falls back to its defaults"
    );
    let value = json!({"theme": "dark", "nav_visibility": ["keys"], "page_access": ["usage"], "banner": "maintenance tonight", "default_language": "en"});
    let created = admin
        .write(Method::PUT, "/admin/v1/ui-settings")
        .json(&value)
        .send(&rig.app)
        .await;
    assert_eq!(created.status(), StatusCode::OK);
    assert_eq!(header(&created, "etag").as_deref(), Some("\"1\""));
    let read = body_json(admin.get("/admin/v1/ui-settings").send(&rig.app).await).await;
    assert_eq!(read["value"], value);
    assert_eq!(read["version"], 1);
    let put = |body: &Value| {
        admin
            .write(Method::PUT, "/admin/v1/ui-settings")
            .header("if-match", "\"1\"")
            .json(body)
    };
    let mut long_banner = value.clone();
    long_banner["banner"] = Value::String("x".repeat(501));
    assert!(refused(put(&long_banner).send(&rig.app).await.status()));
    let mut many = value.clone();
    many["nav_visibility"] = Value::Array(vec![json!("page"); 101]);
    assert!(refused(put(&many).send(&rig.app).await.status()));
    let mut language = value.clone();
    language["default_language"] = json!("tlh");
    assert!(refused(put(&language).send(&rig.app).await.status()));
    let mut theme = value.clone();
    theme["theme"] = json!("ocean");
    assert!(
        refused(put(&theme).send(&rig.app).await.status()),
        "a theme outside light and dark is refused, not mapped"
    );
    let after = body_json(admin.get("/admin/v1/ui-settings").send(&rig.app).await).await;
    assert_eq!(after["value"], value, "a refused write stores nothing");
    assert_eq!(after["version"], 1);
}

#[tokio::test]
async fn websearch_interception_settings_need_a_tool_when_enabled_and_bump_the_revision() {
    let rig = AdminRig::new("settings_legacy_websearch").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let revision = || async {
        sqlx::query_scalar!(r#"SELECT revision AS "r!" FROM config_revision WHERE org_id IS NULL"#)
            .fetch_one(&rig.base.pool)
            .await
            .unwrap()
    };
    let path = "/admin/v1/settings/websearch-interception";
    assert_eq!(
        admin.get(path).send(&rig.app).await.status(),
        StatusCode::NOT_FOUND
    );
    let enabled_without_tool = admin
        .write(Method::PUT, path)
        .json(&json!({"enabled": true, "enabled_providers": ["openai"]}))
        .send(&rig.app)
        .await;
    assert!(refused(enabled_without_tool.status()));
    let before = revision().await;
    let value = json!({"enabled": true, "enabled_providers": ["openai", "anthropic"], "search_tool_name": "tavily"});
    let created = admin
        .write(Method::PUT, path)
        .json(&value)
        .send(&rig.app)
        .await;
    assert_eq!(created.status(), StatusCode::OK);
    assert_eq!(
        revision().await,
        before + 1,
        "the setting changes request handling, so it enters the config snapshot"
    );
    assert_eq!(
        body_json(admin.get(path).send(&rig.app).await).await["value"],
        value
    );
    let again = admin
        .write(Method::PUT, path)
        .json(&value)
        .send(&rig.app)
        .await;
    assert_eq!(again.status(), StatusCode::PRECONDITION_REQUIRED);
    let empty_provider = admin
        .write(Method::PUT, path)
        .header("if-match", "\"1\"")
        .json(&json!({"enabled": false, "enabled_providers": [""]}))
        .send(&rig.app)
        .await;
    assert!(refused(empty_provider.status()));
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let forbidden = org_admin
        .write(Method::PUT, path)
        .header("if-match", "\"1\"")
        .json(&json!({"enabled": false}))
        .send(&rig.app)
        .await;
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    assert_eq!(code(&body_json(forbidden).await), "forbidden");
}

#[tokio::test]
async fn release_check_setting_is_off_by_default_and_refuses_a_url_field() {
    let rig = AdminRig::new("settings_legacy_release_check").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let path = "/admin/v1/settings/release-check";
    for body in [
        json!({"enabled": true, "url": null}),
        json!({"enabled": true, "url": "https://releases.example.test/latest"}),
        json!({"enabled": "yes"}),
    ] {
        let resp = admin
            .write(Method::PUT, path)
            .json(&body)
            .send(&rig.app)
            .await;
        assert!(refused(resp.status()), "{body}");
    }
    assert_eq!(
        admin.get(path).send(&rig.app).await.status(),
        StatusCode::NOT_FOUND,
        "a refused write stores nothing: the check stays off"
    );
    let enabled = json!({"enabled": true});
    let stored = admin
        .write(Method::PUT, path)
        .json(&enabled)
        .send(&rig.app)
        .await;
    assert_eq!(stored.status(), StatusCode::OK);
    assert_eq!(
        body_json(admin.get(path).send(&rig.app).await).await["value"],
        enabled
    );
}

#[tokio::test]
async fn tenant_defaults_team_and_user_round_trip_with_the_version_rule_and_refuse_wide_roles() {
    let rig = AdminRig::new("settings_legacy_tenant_defaults").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    assert_eq!(
        admin
            .get("/admin/v1/tenant-defaults/team")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let team = json!({"limit_policy": null, "allowed_models": ["gpt-4o", "claude-sonnet"]});
    let created = admin
        .write(Method::PUT, "/admin/v1/tenant-defaults/team")
        .json(&team)
        .send(&rig.app)
        .await;
    assert_eq!(created.status(), StatusCode::OK);
    assert_eq!(header(&created, "etag").as_deref(), Some("\"1\""));
    let read = body_json(
        admin
            .get("/admin/v1/tenant-defaults/team")
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(read["value"], team);
    let blind = admin
        .write(Method::PUT, "/admin/v1/tenant-defaults/team")
        .json(&team)
        .send(&rig.app)
        .await;
    assert_eq!(blind.status(), StatusCode::PRECONDITION_REQUIRED);
    let stale = admin
        .write(Method::PUT, "/admin/v1/tenant-defaults/team")
        .header("if-match", "\"9\"")
        .json(&team)
        .send(&rig.app)
        .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    let empty_name = admin
        .write(Method::PUT, "/admin/v1/tenant-defaults/team")
        .header("if-match", "\"1\"")
        .json(&json!({"allowed_models": [""]}))
        .send(&rig.app)
        .await;
    assert!(refused(empty_name.status()));

    for role in ["platform_admin", "billing_admin", "nonsense"] {
        let resp = admin
            .write(Method::PUT, "/admin/v1/tenant-defaults/user")
            .json(&json!({"platform_role": role}))
            .send(&rig.app)
            .await;
        assert!(refused(resp.status()), "a default role of {role}");
    }
    let viewer = admin
        .write(Method::PUT, "/admin/v1/tenant-defaults/user")
        .json(&json!({"platform_role": "platform_viewer"}))
        .send(&rig.app)
        .await;
    assert_eq!(viewer.status(), StatusCode::OK);
    let org = rig.base.org.to_string();
    let user_override = admin
        .write(
            Method::PUT,
            &format!("/admin/v1/tenant-defaults/user?org_id={org}"),
        )
        .json(&json!({"platform_role": "platform_viewer"}))
        .send(&rig.app)
        .await;
    assert!(
        refused(user_override.status()),
        "users are gateway-wide: no organization row"
    );
    assert_eq!(
        admin
            .get("/admin/v1/tenant-defaults/group")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn tenant_defaults_platform_row_is_platform_admin_only_and_anonymous_is_refused() {
    let rig = AdminRig::new("settings_legacy_defaults_authz").await;
    rig.bootstrap().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    for who in [&org_admin, &plain] {
        for kind in ["team", "user"] {
            let path = format!("/admin/v1/tenant-defaults/{kind}");
            let write = who
                .write(Method::PUT, &path)
                .json(&json!({}))
                .send(&rig.app)
                .await;
            assert_eq!(write.status(), StatusCode::FORBIDDEN, "PUT {path}");
        }
    }
    let anonymous = Req::get("/admin/v1/tenant-defaults/team")
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn secret_backend_status_reads_without_probing_and_the_probe_needs_write_rights() {
    let rig = AdminRig::new("settings_legacy_secret_backends").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let status = body_json(
        admin
            .get("/admin/v1/system/secret-backends")
            .send(&rig.app)
            .await,
    )
    .await;
    let item = &status["items"][0];
    assert_eq!(item["configured"], true);
    assert_eq!(
        item["reachable"],
        Value::Null,
        "a read reports the configuration only; it opens no connection"
    );
    let probed = body_json(
        admin
            .write(Method::POST, "/admin/v1/system/secret-backends:test")
            .json(&json!({}))
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(probed["items"][0]["reachable"], true);
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let denied = plain
        .write(Method::POST, "/admin/v1/system/secret-backends:test")
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        Req::get("/admin/v1/system/secret-backends")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn public_ui_config_follows_the_hub_setting_and_legacy_discovery_paths_are_not_served() {
    let rig = AdminRig::new("settings_legacy_ui_config").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let public = || async {
        body_json(Req::get("/ui/v1/config").send(&rig.app).await).await["public_catalog"].clone()
    };
    assert_eq!(
        public().await,
        json!(false),
        "the public catalog is off until the platform opens it"
    );
    let hub = |open: bool, version: Option<&str>| {
        let req = admin
            .write(Method::PUT, "/admin/v1/hub-settings")
            .json(&json!({"public_catalog": open, "introduction": null, "useful_links": []}));
        match version {
            Some(version) => req.header("if-match", version),
            None => req,
        }
    };
    assert_eq!(
        hub(true, None).send(&rig.app).await.status(),
        StatusCode::OK
    );
    assert_eq!(public().await, json!(true));
    assert_eq!(
        hub(false, Some("\"1\"")).send(&rig.app).await.status(),
        StatusCode::OK
    );
    assert_eq!(public().await, json!(false));
    for legacy in [
        "/.well-known/litellm-ui-config",
        "/litellm/.well-known/litellm-ui-config",
    ] {
        assert_eq!(
            Req::get(legacy).send(&rig.app).await.status(),
            StatusCode::NOT_FOUND,
            "{legacy}: the design drops the legacy discovery aliases"
        );
    }
}

#[test]
fn product_telemetry_is_not_served_by_any_document_and_its_legacy_rows_are_mapped() {
    use litellm_test_suite::workspace_root;

    let design = std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap();
    let fixture = std::fs::read_to_string(
        workspace_root().join("tests/test_suite/fixtures/admin/parity/g44-telemetry.toml"),
    )
    .unwrap();
    let table: toml::Table = toml::from_str(&fixture).unwrap();
    let rows = table["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 5);
    for row in rows {
        let cells: Vec<&str> = row
            .as_array()
            .unwrap()
            .iter()
            .map(|cell| cell.as_str().unwrap())
            .collect();
        assert!(
            design.contains(&format!("| {} | `{}` |", cells[0], cells[1])),
            "{cells:?} is not a row of appendix A.2"
        );
        assert_eq!(cells[2], "not_applicable");
    }
    for document in [
        litellm_api_http::admin::openapi::admin_document().unwrap(),
        litellm_api_http::data_plane_openapi::data_plane_document().unwrap(),
    ] {
        let doc: Value = serde_json::from_str(&document).unwrap();
        assert!(
            doc["paths"]
                .as_object()
                .unwrap()
                .keys()
                .all(|path| !path.contains("telemetry")),
            "no operation of a served document is product telemetry"
        );
    }
}

#[test]
fn legacy_alerting_and_event_mail_rows_name_documented_operations() {
    use litellm_test_suite::workspace_root;

    let design = std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap();
    let fixture = std::fs::read_to_string(
        workspace_root().join("tests/test_suite/fixtures/admin/parity/g41-alerting.toml"),
    )
    .unwrap();
    let table: toml::Table = toml::from_str(&fixture).unwrap();
    let doc: Value =
        serde_json::from_str(&litellm_api_http::admin::openapi::admin_document().unwrap()).unwrap();
    let rows = table["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    for row in rows {
        let cells: Vec<&str> = row
            .as_array()
            .unwrap()
            .iter()
            .map(|cell| cell.as_str().unwrap())
            .collect();
        assert!(
            design.contains(&format!("| {} | `{}` |", cells[0], cells[1])),
            "{cells:?} is not a row of appendix A.2"
        );
        let (method, path) = cells[3].split_once(' ').unwrap();
        assert!(
            doc["paths"][path][method.to_lowercase()].is_object(),
            "{path} {method} is not in the management document"
        );
    }
}
