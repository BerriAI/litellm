//! UI plugins over HTTP (design §8.23.21): the registry at `/admin/v1/ui-plugins` with its
//! versions and refusals, and the proxy, the claims and `verify-token` behind real login sessions,
//! over PostgreSQL and Redis. The plugin's key store, its egress and the key ring are stand-ins
//! (`ui_plugin_fakes`); the registry, the use cases, the routes and the authentication are real.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::admin::ui_plugins as ui_plugin_admin;
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::throttle::AdminThrottleConfig;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::ui_plugins::{UiPluginSettings, UiPlugins};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::Role;
use litellm_domain::ids::CredentialId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::ui_plugins::PgUiPluginRepo;
use litellm_test_suite::ui_plugin_fakes::{MemKeys, Ring, ScriptedUpstream};
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::admin_identity::{AdminRig, Browser};
use super::{Base, body_json, header};

/// What the tests reach behind the routes: the key store and the egress.
pub(super) struct Handles {
    keys: MemKeys,
    upstream: ScriptedUpstream,
}

const CAP: usize = 1024;

pub(super) fn routes<Au: AdminAuthority, A: ApiAuthentication + 'static>(
    base: &Base,
    auth: Au,
    edge: PublicEdge,
    api: Arc<A>,
) -> (Router, Handles) {
    let keys = MemKeys::default();
    let upstream = ScriptedUpstream::default();
    let service = Arc::new(UiPlugins::new(
        (
            PgUiPluginRepo::new(&base.pools),
            keys.clone(),
            upstream.clone(),
        ),
        (Ring, SystemClock, UlidGen),
        UiPluginSettings {
            console_origin: Some(Url::parse("https://console.example.test").unwrap()),
            target_check: Arc::new(|_| true),
            custom_key_headers: Vec::new(),
            claim_lifetime_seconds: 30,
            max_body_bytes: CAP,
        },
    ));
    let router = ui_plugin_admin::router(auth.clone(), Arc::clone(&service), edge.clone()).merge(
        litellm_api_http::ui_plugins::router(auth, service, edge, api),
    );
    (router, Handles { keys, upstream })
}

const PLUGIN_URL: &str = "https://plugin.example.test/app";

async fn platform(rig: &AdminRig) -> Browser {
    rig.bootstrap().await;
    rig.admin_browser().await
}

async fn org_admin(rig: &AdminRig) -> Browser {
    rig.browser_with("org-admin@example.test", None, true).await
}

async fn viewer(rig: &AdminRig) -> Browser {
    rig.browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await
}

/// A gateway-wide `api_key` credential row, with `key` as the plugin key it opens to.
async fn key_credential(rig: &AdminRig, name: &str, key: &str) -> CredentialId {
    let id = CredentialId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, $3, 'api_key', $4, $5, 'test-kek')",
        to_uuid(id.ulid()),
        None::<uuid::Uuid>,
        name,
        &b"sealed"[..],
        &b"wrapped"[..],
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    rig.plugins
        .keys
        .0
        .lock()
        .unwrap()
        .insert(id, key.to_owned());
    id
}

async fn create(rig: &AdminRig, who: &Browser, body: &Value) -> (StatusCode, Value) {
    let resp = who
        .write(Method::POST, "/admin/v1/ui-plugins")
        .json(body)
        .send(&rig.app)
        .await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn make(
    rig: &AdminRig,
    who: &Browser,
    name: &str,
    credential: Option<CredentialId>,
) -> Value {
    let mut body = json!({"name": name, "url": PLUGIN_URL});
    if let Some(credential) = credential {
        body["credential_id"] = json!(credential.to_string());
    }
    let (status, made) = create(rig, who, &body).await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    made
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or("")
}

#[tokio::test]
async fn crud_runs_under_if_match_and_a_stale_version_is_refused() {
    let rig = AdminRig::new("ui_plugins_crud").await;
    let admin = platform(&rig).await;
    let made = make(&rig, &admin, "one", None).await;
    assert_eq!(made["enabled"], json!(true));
    assert_eq!(made["version"], json!(1));
    let uri = format!("/admin/v1/ui-plugins/{}", made["id"].as_str().unwrap());

    let read = admin.get(&uri).send(&rig.app).await;
    assert_eq!(read.status(), StatusCode::OK);
    assert_eq!(header(&read, "etag").as_deref(), Some("\"1\""));

    let patch = |if_match: Option<&'static str>, body: Value| {
        let mut req = admin.write(Method::PATCH, &uri);
        if let Some(version) = if_match {
            req = req.header("if-match", version);
        }
        req.json(&body)
    };
    let off = patch(Some("\"1\""), json!({"enabled": false}))
        .send(&rig.app)
        .await;
    assert_eq!(off.status(), StatusCode::OK);
    let off = body_json(off).await;
    assert_eq!(
        (off["enabled"].clone(), off["version"].clone()),
        (json!(false), json!(2))
    );

    let stale = patch(Some("\"1\""), json!({"enabled": true}))
        .send(&rig.app)
        .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    assert_eq!(error_code(&body_json(stale).await), "version_conflict");
    let missing = patch(None, json!({"enabled": true})).send(&rig.app).await;
    assert_eq!(missing.status(), StatusCode::PRECONDITION_REQUIRED);

    let (status, body) = create(&rig, &admin, &json!({"name": "one", "url": PLUGIN_URL})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(error_code(&body), "conflict");

    let listed = body_json(admin.get("/admin/v1/ui-plugins").send(&rig.app).await).await;
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);

    let removed = admin.write(Method::DELETE, &uri).send(&rig.app).await;
    assert_eq!(removed.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        admin.get(&uri).send(&rig.app).await.status(),
        StatusCode::NOT_FOUND
    );
    // The name is free again once the plugin is deleted.
    make(&rig, &admin, "one", None).await;
}

#[tokio::test]
async fn a_root_on_the_console_origin_or_a_bad_name_is_a_validation_failure() {
    let rig = AdminRig::new("ui_plugins_validation").await;
    let admin = platform(&rig).await;
    for (body, field) in [
        (
            json!({"name": "one", "url": "https://console.example.test/x"}),
            "url",
        ),
        (json!({"name": "One!", "url": PLUGIN_URL}), "name"),
        (
            json!({"name": "one", "url": "ftp://plugin.example.test/"}),
            "url",
        ),
        (
            json!({"name": "one", "url": PLUGIN_URL, "credential_id": CredentialId::new(Ulid::new()).to_string()}),
            "credential_id",
        ),
    ] {
        let (status, body) = create(&rig, &admin, &body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(
            body["error"]["details"]["fields"][0]["path"].as_str(),
            Some(field),
            "{body}"
        );
    }
}

#[tokio::test]
async fn callers_who_are_not_the_platform_administrator_are_refused_with_403() {
    let rig = AdminRig::new("ui_plugins_refusals").await;
    let admin = platform(&rig).await;
    let made = make(&rig, &admin, "one", None).await;
    let uri = format!("/admin/v1/ui-plugins/{}", made["id"].as_str().unwrap());
    let org = org_admin(&rig).await;
    let look = viewer(&rig).await;

    for who in [&org, &look] {
        let (status, body) = create(&rig, who, &json!({"name": "two", "url": PLUGIN_URL})).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert_eq!(error_code(&body), "forbidden");
        let patched = who
            .write(Method::PATCH, &uri)
            .header("if-match", "\"1\"")
            .json(&json!({"enabled": false}))
            .send(&rig.app)
            .await;
        assert_eq!(patched.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            who.write(Method::DELETE, &uri)
                .send(&rig.app)
                .await
                .status(),
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        org.get("/admin/v1/ui-plugins")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::FORBIDDEN,
        "an organization's administrator does not see platform plugins"
    );
    assert_eq!(
        look.get("/admin/v1/ui-plugins")
            .send(&rig.app)
            .await
            .status(),
        StatusCode::OK
    );
    let anonymous = super::Req::get("/admin/v1/ui-plugins").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    // The plugin is untouched.
    let after = body_json(admin.get(&uri).send(&rig.app).await).await;
    assert_eq!(
        (after["enabled"].clone(), after["version"].clone()),
        (json!(true), json!(1))
    );
}

/// `GET /api/plugins` as `who` sees it: 200 and the plugins by name.
async fn public_list(rig: &AdminRig, who: &Browser) -> Vec<Value> {
    let resp = who.get("/api/plugins").send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let mut listed = body_json(resp).await.as_array().unwrap().clone();
    listed.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    listed
}

#[tokio::test]
async fn the_plugin_list_shows_every_signed_in_caller_the_enabled_plugins_without_their_key() {
    let rig = AdminRig::new("ui_plugins_public_list").await;
    let admin = platform(&rig).await;
    let key = key_credential(&rig, "plugin-key", "plugin-key-0001").await;
    let one = make(&rig, &admin, "one", None).await;
    let (status, two) = create(
        &rig,
        &admin,
        &json!({"name": "two", "display_name": "Second Plugin",
                "url": "https://two.example.test/", "credential_id": key.to_string()}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{two}");
    let (status, off) = create(
        &rig,
        &admin,
        &json!({"name": "off", "url": PLUGIN_URL, "enabled": false}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{off}");

    let expected = json!([
        {"name": "one", "display_name": "one", "url": PLUGIN_URL},
        {"name": "two", "display_name": "Second Plugin", "url": "https://two.example.test/"},
    ]);
    // Any signed-in principal lists them (design 8.23.21): a plain user with no role, an
    // organization's administrator, a platform viewer and the platform administrator. Each entry
    // is exactly name, display_name (the name when unset) and url: never the key or its credential.
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let org = org_admin(&rig).await;
    let look = viewer(&rig).await;
    for (who, name) in [
        (&plain, "plain user"),
        (&org, "organization administrator"),
        (&look, "platform viewer"),
        (&admin, "platform administrator"),
    ] {
        let listed = public_list(&rig, who).await;
        assert_eq!(Value::Array(listed.clone()), expected, "{name}");
        let wire = Value::Array(listed).to_string();
        assert!(
            !wire.contains("plugin-key-0001") && !wire.contains(&key.to_string()),
            "{name}: {wire}"
        );
    }

    // A plugin switched off leaves the list, and comes back when switched on.
    let uri = format!("/admin/v1/ui-plugins/{}", one["id"].as_str().unwrap());
    let switched = admin
        .write(Method::PATCH, &uri)
        .header("if-match", "\"1\"")
        .json(&json!({"enabled": false}))
        .send(&rig.app)
        .await;
    assert_eq!(switched.status(), StatusCode::OK);
    let names = |listed: Vec<Value>| -> Vec<String> {
        listed
            .iter()
            .map(|p| p["name"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(names(public_list(&rig, &plain).await), ["two"]);
    let off_uri = format!("/admin/v1/ui-plugins/{}", off["id"].as_str().unwrap());
    let switched = admin
        .write(Method::PATCH, &off_uri)
        .header("if-match", "\"1\"")
        .json(&json!({"enabled": true}))
        .send(&rig.app)
        .await;
    assert_eq!(switched.status(), StatusCode::OK);
    assert_eq!(names(public_list(&rig, &plain).await), ["off", "two"]);
}

#[tokio::test]
async fn the_plugin_list_refuses_a_caller_who_is_not_signed_in() {
    let rig = AdminRig::new("ui_plugins_public_list_anonymous").await;
    let admin = platform(&rig).await;
    make(&rig, &admin, "one", None).await;
    let anonymous = super::Req::get("/api/plugins").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    let wrong_key = super::Req::get("/api/plugins")
        .header(
            "authorization",
            "Bearer not-the-master-key-0000000000000000",
        )
        .send(&rig.app)
        .await;
    assert_eq!(wrong_key.status(), StatusCode::UNAUTHORIZED);
    let wire = body_json(wrong_key).await.to_string();
    assert!(!wire.contains(PLUGIN_URL), "{wire}");
}

#[tokio::test]
async fn the_proxy_carries_a_logged_in_administrators_request_and_nobody_elses() {
    let rig = AdminRig::new("ui_plugins_proxy").await;
    let admin = platform(&rig).await;
    let key = key_credential(&rig, "plugin-key", "plugin-key-0001").await;
    make(&rig, &admin, "one", Some(key)).await;

    let resp = admin
        .get("/plugin-proxy/one/static/app.js?v=2")
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        header(&resp, "content-security-policy").as_deref(),
        Some("sandbox")
    );
    assert_eq!(
        header(&resp, "x-content-type-options").as_deref(),
        Some("nosniff")
    );
    let sent = rig.plugins.upstream.sent.lock().unwrap().remove(0);
    assert_eq!(
        sent.url,
        "https://plugin.example.test/app/static/app.js?v=2"
    );
    assert_eq!(sent.bearer.as_deref(), Some("plugin-key-0001"));
    let wire = format!("{sent:?}");
    assert!(
        !wire.contains("litellm_csrf") && !wire.contains("__Host-litellm_session"),
        "{wire}"
    );
    assert!(
        sent.headers
            .iter()
            .any(|(name, _)| name == "x-litellm-user-role"),
        "{wire}"
    );
    assert!(
        sent.headers
            .iter()
            .all(|(name, _)| name != "x-litellm-plugin-claim"),
        "the claim never goes on to the plugin"
    );

    let org = org_admin(&rig).await;
    let look = viewer(&rig).await;
    for who in [&org, &look] {
        for plugin in ["one", "absent"] {
            let refused = who
                .get(&format!("/plugin-proxy/{plugin}/x"))
                .send(&rig.app)
                .await;
            assert_eq!(refused.status(), StatusCode::FORBIDDEN, "{plugin}");
        }
    }
    let anonymous = super::Req::get("/plugin-proxy/one/x").send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    assert!(
        rig.plugins.upstream.sent.lock().unwrap().is_empty(),
        "no refused request reached the plugin"
    );
    let climb = admin
        .get("/plugin-proxy/one/a/%2e%2e/b")
        .send(&rig.app)
        .await;
    assert_eq!(climb.status(), StatusCode::BAD_REQUEST);
    let absent = admin.get("/plugin-proxy/absent/x").send(&rig.app).await;
    assert_eq!(absent.status(), StatusCode::NOT_FOUND);
    let big = admin
        .write(Method::POST, "/plugin-proxy/one/x")
        .json(&json!({"pad": "x".repeat(CAP + 1)}))
        .send(&rig.app)
        .await;
    assert_eq!(big.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn a_write_through_the_cookie_needs_the_csrf_header_or_a_claim_for_that_plugin() {
    let rig = AdminRig::new("ui_plugins_write").await;
    let admin = platform(&rig).await;
    make(&rig, &admin, "one", None).await;
    make(&rig, &admin, "two", None).await;
    let post = |plugin: &str| {
        admin.write_without_csrf(Method::POST, &format!("/plugin-proxy/{plugin}/save"))
    };
    let sent = || rig.plugins.upstream.sent.lock().unwrap().len();

    let cookie_only = post("one").json(&json!({"a": 1})).send(&rig.app).await;
    assert_eq!(cookie_only.status(), StatusCode::FORBIDDEN);
    assert_eq!(sent(), 0, "a cookie alone never authorizes a write");

    let with_csrf = admin
        .write(Method::POST, "/plugin-proxy/one/save")
        .json(&json!({"a": 1}))
        .send(&rig.app)
        .await;
    assert_eq!(with_csrf.status(), StatusCode::OK);
    assert_eq!(sent(), 1);

    let token = |plugin: &str| {
        let uri = format!("/api/plugins/auth-token?plugin_name={plugin}");
        let app = &rig.app;
        let req = admin.get(&uri);
        async move {
            body_json(req.send(app).await).await["session_claim"]
                .as_str()
                .unwrap()
                .to_owned()
        }
    };
    let claim_one = token("one").await;
    let with_claim = post("one")
        .header("x-litellm-plugin-claim", &claim_one)
        .json(&json!({"a": 1}))
        .send(&rig.app)
        .await;
    assert_eq!(with_claim.status(), StatusCode::OK);
    assert_eq!(sent(), 2);
    // Read in place: taking the call out would change the count below.
    let claim_forwarded = rig
        .plugins
        .upstream
        .sent
        .lock()
        .unwrap()
        .last()
        .unwrap()
        .headers
        .iter()
        .any(|(name, _)| name == "x-litellm-plugin-claim");
    assert!(!claim_forwarded, "the claim never goes on to the plugin");

    for bad in [token("two").await, "not-a-claim".to_owned(), String::new()] {
        let refused = post("one")
            .header("x-litellm-plugin-claim", &bad)
            .json(&json!({"a": 1}))
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN, "{bad:.12}");
    }
    assert_eq!(sent(), 2, "no refused write reached the plugin");

    // A key is not a cookie: the master key writes without either.
    let by_key = rig
        .key(Method::POST, "/plugin-proxy/one/save")
        .json(&json!({"a": 1}))
        .send(&rig.app)
        .await;
    assert_eq!(by_key.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_claim_is_verified_by_the_plugin_with_its_key() {
    let rig = AdminRig::new("ui_plugins_verify").await;
    let admin = platform(&rig).await;
    let key = key_credential(&rig, "plugin-key", "plugin-key-0001").await;
    make(&rig, &admin, "one", Some(key)).await;
    let claim = body_json(
        admin
            .get("/api/plugins/auth-token?plugin_name=one")
            .send(&rig.app)
            .await,
    )
    .await["session_claim"]
        .as_str()
        .unwrap()
        .to_owned();
    let verify = |bearer: Option<&str>, token: &str| {
        let mut req = super::Req::post("/api/plugins/verify-token");
        if let Some(key) = bearer {
            req = req.header("authorization", &format!("Bearer {key}"));
        }
        req.json(&json!({"plugin_name": "one", "token": token}))
    };

    let ok = verify(Some("plugin-key-0001"), &claim).send(&rig.app).await;
    assert_eq!(ok.status(), StatusCode::OK);
    let ok = body_json(ok).await;
    assert_eq!(ok["plugin"], json!("one"));
    assert_eq!(ok["user_role"], json!("platform_admin"));

    for (bearer, token, code) in [
        (Some("wrong-key"), claim.as_str(), "unauthorized"),
        (None, claim.as_str(), "unauthorized"),
        (Some("plugin-key-0001"), "tampered", "invalid_token"),
    ] {
        let refused = verify(bearer, token).send(&rig.app).await;
        assert_eq!(refused.status(), StatusCode::UNAUTHORIZED, "{code}");
        assert_eq!(error_code(&body_json(refused).await), code);
    }
    // The key is the plugin's, not a user's: a session cookie does not verify.
    let cookie = admin
        .write(Method::POST, "/api/plugins/verify-token")
        .json(&json!({"plugin_name": "one", "token": claim}))
        .send(&rig.app)
        .await;
    assert_eq!(cookie.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn bad_tokens_from_one_address_end_in_a_refusal_of_the_next_attempt() {
    let rig = AdminRig::new("ui_plugins_throttle").await;
    let admin = platform(&rig).await;
    let key = key_credential(&rig, "plugin-key", "plugin-key-0001").await;
    make(&rig, &admin, "one", Some(key)).await;
    let claim = body_json(
        admin
            .get("/api/plugins/auth-token?plugin_name=one")
            .send(&rig.app)
            .await,
    )
    .await["session_claim"]
        .as_str()
        .unwrap()
        .to_owned();
    let attempt = |bearer: &str, token: &str| {
        super::Req::post("/api/plugins/verify-token")
            .from([198, 51, 100, 7])
            .header("authorization", &format!("Bearer {bearer}"))
            .json(&json!({"plugin_name": "one", "token": token}))
    };
    let mut refused_after = None;
    for n in 1..=200 {
        let status = attempt("plugin-key-0001", "tampered")
            .send(&rig.app)
            .await
            .status();
        if status == StatusCode::TOO_MANY_REQUESTS {
            refused_after = Some(n);
            break;
        }
        assert_eq!(status, StatusCode::UNAUTHORIZED, "attempt {n}");
    }
    assert!(refused_after.is_some(), "no refusal after 200 bad tokens");
    let genuine = attempt("plugin-key-0001", &claim).send(&rig.app).await;
    assert_eq!(
        genuine.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "a refused address is refused even with a good claim"
    );
    // Another address is not affected.
    let other = super::Req::post("/api/plugins/verify-token")
        .from([198, 51, 100, 8])
        .header("authorization", "Bearer plugin-key-0001")
        .json(&json!({"plugin_name": "one", "token": claim}))
        .send(&rig.app)
        .await;
    assert_eq!(other.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_write_authorized_by_a_claim_keeps_its_method_and_counts_in_the_write_class() {
    let limits = AdminThrottleConfig {
        read_per_min: 1000,
        write_per_min: 3,
        expensive_per_min: 1000,
        invitation_per_min: 1000,
    };
    let rig = AdminRig::with_throttle("ui_plugins_write_throttle", limits).await;
    let admin = rig
        .browser_with("admin@example.test", Some(Role::PlatformAdmin), false)
        .await;
    // The create is the first write of the minute.
    make(&rig, &admin, "one", None).await;
    let claim = body_json(
        admin
            .get("/api/plugins/auth-token?plugin_name=one")
            .send(&rig.app)
            .await,
    )
    .await["session_claim"]
        .as_str()
        .unwrap()
        .to_owned();
    let write = || {
        admin
            .write_without_csrf(Method::POST, "/plugin-proxy/one/save")
            .header("x-litellm-plugin-claim", &claim)
            .json(&json!({"a": 1}))
    };
    for _ in 0..2 {
        assert_eq!(write().send(&rig.app).await.status(), StatusCode::OK);
    }
    let sent = rig.plugins.upstream.sent.lock().unwrap().clone();
    assert!(
        sent.iter().all(|call| call.method == "POST"),
        "the authentication never rewrites the method: {sent:?}"
    );
    let third = write().send(&rig.app).await;
    assert_eq!(
        third.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "a claim-authorized write is counted as a write"
    );
    assert_eq!(rig.plugins.upstream.sent.lock().unwrap().len(), 2);
}
