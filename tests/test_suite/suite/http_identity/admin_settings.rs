//! `/admin/v1/settings`, `ui-settings`, `hub-settings`, the branding uploads and the public
//! images (plan P10 Task 33; design §8.11.9) over the real authentication chain and PostgreSQL.

use http::{Method, StatusCode};
use serde_json::json;

use super::admin_identity::{AdminRig, code};
use super::{Req, body_bytes, body_json, header};

pub(super) const PNG: [u8; 12] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];

#[tokio::test]
async fn pricing_setting_round_trips_with_version_and_etag() {
    let rig = AdminRig::new("settings_pricing").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let created = admin
        .write(Method::PUT, "/admin/v1/settings/pricing")
        .json(&json!({"block_requests_without_pricing": true}))
        .send(&rig.app)
        .await;
    assert_eq!(created.status(), StatusCode::OK);
    assert_eq!(header(&created, "etag").as_deref(), Some("\"1\""));
    let read = admin.get("/admin/v1/settings/pricing").send(&rig.app).await;
    let body = body_json(read).await;
    assert_eq!(body["version"], 1);
    assert_eq!(
        body["value"],
        json!({"block_requests_without_pricing": true})
    );
    // A second write needs If-Match, a stale one conflicts, the right one wins.
    let put = |version: Option<&str>| {
        let mut req = admin
            .write(Method::PUT, "/admin/v1/settings/pricing")
            .json(&json!({"block_requests_without_pricing": false}));
        if let Some(version) = version {
            req = req.header("if-match", version);
        }
        req
    };
    assert_eq!(
        put(None).send(&rig.app).await.status(),
        StatusCode::PRECONDITION_REQUIRED
    );
    assert_eq!(
        put(Some("\"7\"")).send(&rig.app).await.status(),
        StatusCode::CONFLICT
    );
    assert_eq!(
        put(Some("\"1\"")).send(&rig.app).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn each_namespace_rejects_unknown_fields_and_bad_bounds() {
    let rig = AdminRig::new("settings_unknown_fields").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    for (path, body) in [
        (
            "/admin/v1/settings/pricing",
            json!({"block_requests_without_pricing": true, "x": 1}),
        ),
        (
            "/admin/v1/settings/observability",
            json!({"trace_url_template": "http://t.example.test/{trace_id}"}),
        ),
        (
            "/admin/v1/settings/release-check",
            json!({"enabled": true, "url": null}),
        ),
        (
            "/admin/v1/settings/routing-defaults",
            json!({"surprise": 1}),
        ),
        (
            "/admin/v1/settings/request-logging",
            json!({"body_retention_days": 999}),
        ),
        (
            "/admin/v1/settings/websearch-interception",
            json!({"enabled": true}),
        ),
        (
            "/admin/v1/ui-settings",
            json!({"theme": null, "nav_visibility": [], "page_access": [], "banner": null, "default_language": "xx"}),
        ),
        (
            "/admin/v1/hub-settings",
            json!({"public_catalog": true, "introduction": null, "useful_links": ["http://x"]}),
        ),
    ] {
        let resp = admin
            .write(Method::PUT, path)
            .json(&body)
            .send(&rig.app)
            .await;
        assert!(
            matches!(
                resp.status(),
                StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
            ),
            "{path}: {}",
            resp.status()
        );
    }
    let unknown = admin
        .get("/admin/v1/settings/not-a-namespace")
        .send(&rig.app)
        .await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn request_affecting_writes_bump_the_global_revision() {
    let rig = AdminRig::new("settings_revision").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let revision = || async {
        sqlx::query_scalar!(r#"SELECT revision AS "r!" FROM config_revision WHERE org_id IS NULL"#)
            .fetch_one(&rig.base.pool)
            .await
            .unwrap()
    };
    let before = revision().await;
    let resp = admin
        .write(Method::PUT, "/admin/v1/settings/pricing")
        .json(&json!({"block_requests_without_pricing": true}))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(revision().await, before + 1);
    let hub = admin
        .write(Method::PUT, "/admin/v1/hub-settings")
        .json(&json!({"public_catalog": false, "introduction": null, "useful_links": []}))
        .send(&rig.app)
        .await;
    assert_eq!(hub.status(), StatusCode::OK);
    assert_eq!(
        revision().await,
        before + 1,
        "hub settings do not enter the snapshot"
    );
}

#[tokio::test]
async fn org_admin_member_and_anonymous_cannot_write_settings() {
    let rig = AdminRig::new("settings_forbidden").await;
    rig.bootstrap().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    for who in [&org_admin, &plain] {
        for path in [
            "/admin/v1/settings/pricing",
            "/admin/v1/hub-settings",
            "/admin/v1/ui-settings",
        ] {
            let resp = who
                .write(Method::PUT, path)
                .json(&json!({}))
                .send(&rig.app)
                .await;
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{path}");
            assert_eq!(code(&body_json(resp).await), "forbidden");
        }
        let read = who.get("/admin/v1/settings/pricing").send(&rig.app).await;
        assert_eq!(read.status(), StatusCode::FORBIDDEN);
    }
    let anonymous = Req::new(Method::PUT, "/admin/v1/settings/pricing")
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn logo_upload_limits_types_and_public_headers() {
    let rig = AdminRig::new("settings_logo").await;
    rig.bootstrap().await;
    rig.base.grant(&["ui_customization"]).await;
    let admin = rig.admin_browser().await;
    let upload = |bytes: Vec<u8>| {
        admin
            .write(Method::PUT, "/admin/v1/ui-settings/logo")
            .raw("application/octet-stream", bytes)
    };
    let mut big = PNG.to_vec();
    big.resize(512 * 1024 + 1, 0);
    assert_eq!(
        upload(big).send(&rig.app).await.status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    for hostile in [
        &b"<svg xmlns='http://www.w3.org/2000/svg' onload='alert(1)'/>"[..],
        b"<html></html>",
    ] {
        assert_eq!(
            upload(hostile.to_vec()).send(&rig.app).await.status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
    }
    assert_eq!(
        upload(PNG.to_vec()).send(&rig.app).await.status(),
        StatusCode::NO_CONTENT
    );
    let public = Req::get("/ui/v1/logo").send(&rig.app).await;
    assert_eq!(public.status(), StatusCode::OK);
    assert_eq!(
        header(&public, "content-type").as_deref(),
        Some("image/png")
    );
    assert_eq!(
        header(&public, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
    assert_eq!(
        header(&public, "content-security-policy").as_deref(),
        Some("default-src 'none'; sandbox")
    );
    let etag = header(&public, "etag").unwrap();
    assert_eq!(body_bytes(public).await, PNG.to_vec());
    let again = Req::get("/ui/v1/logo")
        .header("if-none-match", &etag)
        .send(&rig.app)
        .await;
    assert_eq!(again.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        Req::get("/ui/v1/favicon").send(&rig.app).await.status(),
        StatusCode::NOT_FOUND
    );
    // Only a platform administrator uploads.
    let plain = rig.browser_with("p@example.test", None, false).await;
    let resp = plain
        .write(Method::PUT, "/admin/v1/ui-settings/logo")
        .raw("image/png", PNG.to_vec())
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn ui_assets_table_is_the_single_source_of_the_logo() {
    let rig = AdminRig::new("settings_ssot").await;
    rig.bootstrap().await;
    rig.base.grant(&["ui_customization"]).await;
    let admin = rig.admin_browser().await;
    admin
        .write(Method::PUT, "/admin/v1/ui-settings/logo")
        .raw("image/png", PNG.to_vec())
        .send(&rig.app)
        .await;
    let stored = sqlx::query_scalar!(r#"SELECT bytes AS "b!" FROM ui_assets WHERE kind = 'logo'"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(stored, PNG.to_vec());
    let tables = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM information_schema.columns
            WHERE table_schema = 'public' AND column_name IN ('logo', 'logo_bytes', 'favicon', 'favicon_bytes')"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(tables, 0, "no second logo storage exists");
}

#[tokio::test]
async fn branding_is_gated_by_ui_customization_and_defaults_and_narrowing_pass() {
    let rig = AdminRig::new("settings_branding_gate").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let branded = json!({"theme": "dark", "nav_visibility": [], "page_access": [], "banner": "hello", "default_language": "en"});
    let defaults = json!({"theme": null, "nav_visibility": [], "page_access": [], "banner": null, "default_language": "en"});
    // Unlicensed: a logo and a branded ui-settings are refused with the feature named, nothing is stored.
    let logo = admin
        .write(Method::PUT, "/admin/v1/ui-settings/logo")
        .raw("image/png", PNG.to_vec())
        .send(&rig.app)
        .await;
    assert_eq!(logo.status(), StatusCode::FORBIDDEN);
    let body = body_json(logo).await;
    assert_eq!(code(&body), "license_required");
    assert_eq!(body["error"]["details"]["feature_id"], "ui_customization");
    let first = admin
        .write(Method::PUT, "/admin/v1/ui-settings")
        .json(&branded)
        .send(&rig.app)
        .await;
    assert_eq!(first.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        Req::get("/ui/v1/logo").send(&rig.app).await.status(),
        StatusCode::NOT_FOUND
    );
    // Writing the defaults is not a customization and passes.
    let restored = admin
        .write(Method::PUT, "/admin/v1/ui-settings")
        .json(&defaults)
        .send(&rig.app)
        .await;
    assert_eq!(restored.status(), StatusCode::OK);
    // Licensed: the branding goes through; once the license lapses a different branding is refused
    // while restoring the defaults still passes.
    rig.base.grant(&["ui_customization"]).await;
    let put = |version: &str, body: &serde_json::Value| {
        admin
            .write(Method::PUT, "/admin/v1/ui-settings")
            .header("if-match", version)
            .json(body)
    };
    assert_eq!(
        put("\"1\"", &branded).send(&rig.app).await.status(),
        StatusCode::OK
    );
    rig.base
        .condition(
            crate::support::license_kit::Condition::Lapsed,
            &["ui_customization"],
        )
        .await;
    let other = json!({"theme": "light", "nav_visibility": [], "page_access": [], "banner": "other", "default_language": "en"});
    assert_eq!(
        put("\"2\"", &other).send(&rig.app).await.status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        put("\"2\"", &defaults).send(&rig.app).await.status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn ui_config_is_public_minimal_no_cache_and_has_a_fixed_key_set() {
    let rig = AdminRig::new("settings_ui_config").await;
    // Before bootstrap: public, uninitialized, nothing branded.
    let before = Req::get("/ui/v1/config").send(&rig.app).await;
    assert_eq!(before.status(), StatusCode::OK);
    assert_eq!(
        header(&before, "cache-control").as_deref(),
        Some("no-cache")
    );
    let body = body_json(before).await;
    let keys: std::collections::BTreeSet<&str> = body
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        std::collections::BTreeSet::from([
            "bootstrap",
            "brand",
            "data_plane_base_url",
            "default_language",
            "features",
            "login",
            "public_catalog"
        ])
    );
    assert_eq!(body["bootstrap"]["initialized"], false);
    assert_eq!(body["brand"]["logo_url"], serde_json::Value::Null);
    assert_eq!(
        body["features"],
        json!({"telemetry": false, "moyai": false})
    );
    assert_eq!(body["login"]["local"], true);
    // After bootstrap, branding with a licensed logo shows up as a URL, never as bytes or secrets.
    rig.bootstrap().await;
    rig.base.grant(&["ui_customization"]).await;
    let admin = rig.admin_browser().await;
    admin
        .write(Method::PUT, "/admin/v1/ui-settings/logo")
        .raw("image/png", PNG.to_vec())
        .send(&rig.app)
        .await;
    let stored = admin
        .write(Method::PUT, "/admin/v1/ui-settings")
        .json(&json!({"theme": "dark", "nav_visibility": ["api-keys", "usage"], "page_access": ["usage"], "banner": "maintenance tonight", "default_language": "en"}))
        .send(&rig.app)
        .await;
    assert_eq!(stored.status(), StatusCode::OK);
    let after = body_json(Req::get("/ui/v1/config").send(&rig.app).await).await;
    assert_eq!(after["bootstrap"]["initialized"], true);
    assert_eq!(after["brand"]["logo_url"], "/ui/v1/logo");
    assert_eq!(after["brand"]["theme"], "dark");
    assert_eq!(after["brand"]["banner"], "maintenance tonight");
    assert!(
        after.get("navigation").is_none() && !after.to_string().contains("page_access"),
        "the page lists never reach an anonymous caller: {after}"
    );
    let text = after.to_string();
    for forbidden in ["secret", "password", "client_secret", "master", "token"] {
        assert!(
            !text.contains(forbidden),
            "{forbidden} in the public config: {text}"
        );
    }
    // Only GET: the route accepts no write.
    let put = Req::new(Method::PUT, "/ui/v1/config").send(&rig.app).await;
    assert_eq!(put.status(), StatusCode::METHOD_NOT_ALLOWED);
}

#[tokio::test]
async fn me_carries_the_page_lists_that_bind_the_caller_and_none_bind_a_ui_settings_writer() {
    let rig = AdminRig::new("settings_me_navigation").await;
    rig.bootstrap().await;
    rig.base.grant(&["ui_customization"]).await;
    let admin = rig.admin_browser().await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let navigation_of = |me: serde_json::Value| me["navigation"].clone();
    let unbound = json!({"nav_visibility": [], "page_access": []});
    // Nothing stored: no list binds anyone.
    let me = body_json(plain.get("/admin/v1/me").send(&rig.app).await).await;
    assert_eq!(navigation_of(me), unbound);
    let stored = admin
        .write(Method::PUT, "/admin/v1/ui-settings")
        .json(&json!({"theme": null, "nav_visibility": ["api-keys", "usage"], "page_access": ["usage"], "banner": null, "default_language": "en"}))
        .send(&rig.app)
        .await;
    assert_eq!(stored.status(), StatusCode::OK);
    let me = body_json(plain.get("/admin/v1/me").send(&rig.app).await).await;
    assert_eq!(
        navigation_of(me),
        json!({"nav_visibility": ["api-keys", "usage"], "page_access": ["usage"]}),
        "a caller without ui_settings:write is bound by the stored lists"
    );
    let me = body_json(admin.get("/admin/v1/me").send(&rig.app).await).await;
    assert!(
        me["permissions"]
            .as_array()
            .unwrap()
            .contains(&json!("ui_settings:write"))
    );
    assert_eq!(
        navigation_of(me),
        unbound,
        "the lists never lock out the holder of ui_settings:write"
    );
    let anonymous = Req::get("/admin/v1/me").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

fn policy(mode: &str, days: u32, bytes: u32, rate: f64) -> serde_json::Value {
    json!({
        "body_mode": mode,
        "body_retention_days": days,
        "max_body_bytes": bytes,
        "redaction": {"extra_patterns": [], "use_guardrail_mask": false},
        "store_upstream_request": false,
        "success_sample_rate": rate,
    })
}

#[tokio::test]
async fn request_logging_org_override_can_only_tighten() {
    let rig = AdminRig::new("settings_request_logging_override").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let org = rig.base.org;
    let platform = admin
        .write(Method::PUT, "/admin/v1/settings/request-logging")
        .json(&policy("errors_only", 10, 1000, 0.5))
        .send(&rig.app)
        .await;
    assert_eq!(platform.status(), StatusCode::OK);
    let path = format!("/admin/v1/settings/request-logging?org_id={org}");
    // Every way to loosen the platform value is refused with the field named, nothing is stored.
    for (field, widened) in [
        ("body_mode", policy("all", 10, 1000, 0.5)),
        ("body_retention_days", policy("errors_only", 11, 1000, 0.5)),
        ("max_body_bytes", policy("errors_only", 10, 1001, 0.5)),
        ("success_sample_rate", policy("errors_only", 10, 1000, 0.9)),
    ] {
        let refused = admin
            .write(Method::PUT, &path)
            .json(&widened)
            .send(&rig.app)
            .await;
        assert_eq!(
            refused.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{field}"
        );
        let body = body_json(refused).await;
        assert_eq!(body["error"]["details"]["fields"][0]["path"], field);
    }
    let missing = admin.get(&path).send(&rig.app).await;
    assert_eq!(
        missing.status(),
        StatusCode::NOT_FOUND,
        "no override was stored"
    );
    // A tighter one is stored and read back; the platform row is untouched.
    let tighter = admin
        .write(Method::PUT, &path)
        .json(&policy("none", 3, 100, 0.1))
        .send(&rig.app)
        .await;
    assert_eq!(tighter.status(), StatusCode::OK);
    let read = body_json(admin.get(&path).send(&rig.app).await).await;
    assert_eq!(read["value"]["body_mode"], "none");
    let platform = body_json(
        admin
            .get("/admin/v1/settings/request-logging")
            .send(&rig.app)
            .await,
    )
    .await;
    assert_eq!(platform["value"]["body_mode"], "errors_only");
    // Other namespaces take no override.
    let pricing = admin
        .write(
            Method::PUT,
            &format!("/admin/v1/settings/pricing?org_id={org}"),
        )
        .json(&json!({"block_requests_without_pricing": true}))
        .send(&rig.app)
        .await;
    assert_eq!(pricing.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn team_override_is_bounded_by_the_organization_override_and_needs_its_own_organization() {
    use litellm_ports::tenancy::NewOrg;
    let rig = AdminRig::new("settings_request_logging_team").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let base = &rig.base;
    let org_path = format!("/admin/v1/settings/request-logging?org_id={}", base.org);
    let team_path = format!(
        "/admin/v1/settings/request-logging?org_id={}&team_id={}",
        base.org, base.team
    );
    let set =
        |path: &str, p: serde_json::Value| admin.write(Method::PUT, path).json(&p).send(&rig.app);
    // The platform value is looser than every override below (the unset default keeps no bodies).
    assert_eq!(
        set(
            "/admin/v1/settings/request-logging",
            policy("all", 10, 1000, 1.0)
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert_eq!(
        set(&org_path, policy("errors_only", 5, 500, 0.5))
            .await
            .status(),
        StatusCode::OK
    );
    // The team may not exceed what its organization allows, though the platform default would.
    assert_eq!(
        set(&team_path, policy("all", 5, 500, 0.5)).await.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        set(&team_path, policy("errors_only", 4, 500, 0.5))
            .await
            .status(),
        StatusCode::OK
    );
    // A team named with another organization's id is not found.
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "elsewhere".into(),
            },
        )
        .await
        .unwrap();
    let crossed = format!(
        "/admin/v1/settings/request-logging?org_id={other}&team_id={}",
        base.team
    );
    assert_eq!(
        set(&crossed, policy("none", 1, 1, 0.0)).await.status(),
        StatusCode::NOT_FOUND
    );
    let lonely = "/admin/v1/settings/request-logging?team_id=01ARZ3NDEKTSV4RRFFQ69G5FAV";
    assert_eq!(
        set(lonely, policy("none", 1, 1, 0.0)).await.status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn org_admin_overrides_only_its_own_organization_and_a_member_cannot() {
    use litellm_domain::authz::Role;
    use litellm_ports::tenancy::{NewMembership, NewOrg};
    let rig = AdminRig::new("settings_request_logging_roles").await;
    rig.bootstrap().await;
    let base = &rig.base;
    let other = base
        .tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "second-org".into(),
            },
        )
        .await
        .unwrap();
    for (email, role, org, team) in [
        ("oa@example.test", Role::OrgAdmin, base.org, None),
        ("mem@example.test", Role::Member, base.org, Some(base.team)),
    ] {
        let user = base.user_with_password(email, super::PASSWORD).await;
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
    }
    let oa = rig.login("oa@example.test", super::PASSWORD).await;
    let member = rig.login("mem@example.test", super::PASSWORD).await;
    let own = format!("/admin/v1/settings/request-logging?org_id={}", base.org);
    let foreign = format!("/admin/v1/settings/request-logging?org_id={other}");
    let put = |who: &super::admin_identity::Browser, path: &str| {
        who.write(Method::PUT, path)
            .json(&policy("none", 7, 65536, 1.0))
            .send(&rig.app)
    };
    assert_eq!(put(&oa, &own).await.status(), StatusCode::OK);
    assert_eq!(put(&oa, &foreign).await.status(), StatusCode::FORBIDDEN);
    assert_eq!(put(&member, &own).await.status(), StatusCode::FORBIDDEN);
    // The organization admin cannot write the platform value.
    let platform = oa
        .write(Method::PUT, "/admin/v1/settings/request-logging")
        .json(&policy("none", 7, 65536, 1.0))
        .send(&rig.app)
        .await;
    assert_eq!(platform.status(), StatusCode::FORBIDDEN);
}
