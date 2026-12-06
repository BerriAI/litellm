//! The `[mcp]` section of the bootstrap configuration (plan P7 Task 40, design §8.10.5): offline
//! checks through `check-config` and the effective values the server logs at startup. Also the
//! OAuth relay of server drafts as the running binary wires it (design §8.10.15, user rulings 59
//! and 85): a spawned gateway whose authorization server signs with a key from a test-only file
//! secret, a draft created through the management API, and a fake upstream authorization server.

use std::time::Duration;

use ed25519_dalek::pkcs8::EncodePrivateKey as _;
use http::Method;
use http::header::SET_COOKIE;
use litellm_test_suite::http_fixture::{LocalHttp, LocalReply};
use litellm_test_suite::oauth_fixture::{FakeOAuthConfig, FakeOAuthServer};
use litellm_test_suite::server::{ServerProcess, free_port};
use rand::RngCore as _;
use serde_json::{Value, json};
use serial_test::serial;
use url::Url;

use super::config::check_config;
use super::p6_wiring::{ADMIN_EMAIL, MASTER, with_master_key};
use super::{Fixture, STARTUP, set};

fn mcp_config(fx: &Fixture, key: &str, value: toml::Value) -> String {
    let mut config = fx.config();
    set(&mut config, key, value);
    toml::to_string(&config).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_keys_outside_their_range_or_unknown_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_mcp_check");
    let cases: [(&str, toml::Value); 27] = [
        ("mcp.replay_window_secs", 0.into()),
        ("mcp.replay_window_secs", 86_401.into()),
        ("mcp.per_owner_session_cap", 0.into()),
        ("mcp.replay_max_events", 0.into()),
        ("mcp.max_message_bytes", 1023.into()),
        ("mcp.max_sse_event_bytes", 1023.into()),
        ("mcp.page_cap", 0.into()),
        ("mcp.page_cap", 10_001.into()),
        ("mcp.bridge_max_rounds", 0.into()),
        ("mcp.bridge_max_rounds", 101.into()),
        ("mcp.semantic_filter_fetch_limit", 0.into()),
        ("mcp.semantic_filter_fetch_limit", 100_001.into()),
        ("mcp.semantic_filter_tools_header_max", 0.into()),
        ("mcp.semantic_filter_tools_header_max", 8193.into()),
        ("mcp.semantic_filter_index_ttl", "0s".into()),
        ("mcp.semantic_filter_index_ttl", "never".into()),
        ("mcp.jwt_signer_jwks_cache", "604801s".into()),
        ("mcp.jwt_signer_jwks_cache", "never".into()),
        ("mcp.session_idle_timeout", "never".into()),
        ("mcp.allowed_hosts", vec!["ok.example", " "].into()),
        ("mcp.allowed_origins", vec![""].into()),
        ("mcp.allowed_clients", vec!["cursor", ""].into()),
        ("mcp.protocol_versions", vec!["1999-01-01"].into()),
        ("mcp.internal_cidrs", vec!["10.0.0.0/33"].into()),
        ("mcp.user_management_mode", "everyone".into()),
        ("mcp.tool_prefix_separator", "ab".into()),
        ("mcp.tool_prefix_separator", "a".into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_mcp_range_{n}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_mcp_unknown",
        &mcp_config(&fx, "mcp.session_cap", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("session_cap"), "{stderr}");
    let (code, stderr) = check_config(
        "server_mcp_secret_value",
        &mcp_config(
            &fx,
            "mcp.user_management_mode",
            "canary-mcp-mode-5c1d".into(),
        ),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(!stderr.contains("canary-mcp-mode-5c1d"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_defaults_and_boundary_values_are_accepted() {
    let fx = Fixture::new("server_mcp_ok");
    let (code, stderr) = check_config(
        "server_mcp_defaults",
        &toml::to_string(&fx.config()).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let mut config = fx.config();
    for (key, value) in [
        ("mcp.replay_window_secs", toml::Value::from(86_400)),
        ("mcp.replay_max_events", 1_000_000.into()),
        ("mcp.per_owner_session_cap", 1.into()),
        ("mcp.max_message_bytes", 1024.into()),
        ("mcp.page_cap", 10_000.into()),
        ("mcp.bridge_max_rounds", 100.into()),
        ("mcp.semantic_filter_fetch_limit", 100_000.into()),
        ("mcp.semantic_filter_tools_header_max", 8192.into()),
        ("mcp.semantic_filter_index_ttl", "3600s".into()),
        ("mcp.jwt_signer_jwks_cache", "0s".into()),
        ("mcp.session_idle_timeout", "90s".into()),
        (
            "mcp.allowed_hosts",
            vec!["gateway.example", "[::1]:8080"].into(),
        ),
        (
            "mcp.allowed_origins",
            vec!["https://app.example.com"].into(),
        ),
        (
            "mcp.protocol_versions",
            vec!["2025-11-25", "2026-07-28"].into(),
        ),
        ("mcp.internal_cidrs", vec!["10.0.0.0/8", "fd00::/8"].into()),
        ("mcp.user_management_mode", "view_all".into()),
        ("mcp.tool_prefix_separator", "_".into()),
    ] {
        set(&mut config, key, value);
    }
    let (code, stderr) = check_config("server_mcp_edges", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_logs_the_effective_mcp_settings() {
    let fx = Fixture::new("server_mcp_log");
    let mut config = fx.config();
    set(&mut config, "mcp.per_owner_session_cap", 7.into());
    set(&mut config, "mcp.replay_window_secs", 42.into());
    set(&mut config, "mcp.user_management_mode", "view_all".into());
    set(
        &mut config,
        "mcp.allowed_hosts",
        vec!["a.example", "b.example"].into(),
    );
    let server = fx.spawn("server_mcp_log", &config, &[]);
    let line = server
        .wait_for_log(|line| line["message"] == "mcp_configured", STARTUP)
        .await
        .unwrap();
    let fields = &line["fields"];
    assert_eq!(fields["per_owner_session_cap"], 7, "{line}");
    assert_eq!(fields["replay_window_secs"], 42, "{line}");
    assert_eq!(fields["user_management_mode"], "view_all", "{line}");
    assert_eq!(fields["allowed_hosts"], 2, "{line}");
    assert_eq!(fields["tool_prefix_separator"], "-", "{line}");
    assert_eq!(fields["session_idle_timeout_secs"], 1800, "{line}");
}

fn table(raw: &str) -> toml::Value {
    toml::from_str(raw).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn oauth_authorization_server_keys_are_checked_offline() {
    let fx = Fixture::new("server_oauth_check");
    let keys = |kids: [&str; 2]| {
        toml::Value::Array(vec![
            table(&format!(
                "kid = \"{}\"\nsecret_ref = \"secret://env/OAUTH_KEY_ONE\"",
                kids[0]
            )),
            table(&format!(
                "kid = \"{}\"\nsecret_ref = \"secret://env/OAUTH_KEY_TWO\"",
                kids[1]
            )),
        ])
    };
    let cases: [(&str, toml::Value); 6] = [
        ("oauth.signing_keys", keys(["a", "a"])),
        ("oauth.signing_keys", keys(["a", " "])),
        (
            "oauth.trusted_redirect_origins",
            vec!["https://app.example.com/callback"].into(),
        ),
        ("oauth.native_callbacks", vec!["cursor://cb", " "].into()),
        (
            "oauth.idjag_apps",
            toml::Value::Array(vec![
                table("client_id = \"app\""),
                table("client_id = \"app\""),
            ]),
        ),
        ("oauth.signing_key", 1.into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_oauth_range_{n}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("oauth"), "{key}: {stderr}");
    }
    let mut config = fx.config();
    for (key, value) in [
        ("oauth.signing_keys", keys(["k1", "k2"])),
        (
            "oauth.trusted_redirect_origins",
            vec!["app.example.com", "*.example.org:8443"].into(),
        ),
        (
            "oauth.native_callbacks",
            vec!["cursor://anysphere.cursor-mcp/oauth/callback"].into(),
        ),
        (
            "oauth.idjag_apps",
            toml::Value::Array(vec![
                table("client_id = \"public-app\""),
                table("client_id = \"secret-app\"\nsecret_ref = \"secret://env/OAUTH_APP_SECRET\""),
            ]),
        ),
    ] {
        set(&mut config, key, value);
    }
    let (code, stderr) = check_config("server_oauth_ok", &toml::to_string(&config).unwrap());
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn public_catalog_limits_are_checked_offline() {
    let fx = Fixture::new("server_public_catalog_check");
    for (n, (key, value)) in [
        ("public_catalog.rate_limit_per_window", toml::Value::from(0)),
        ("public_catalog.tracked_addresses", 0.into()),
        ("public_catalog.rate_limit_window", "0s".into()),
        ("public_catalog.rate_limit_window", "500ms".into()),
        ("public_catalog.rate_limit_window", "soon".into()),
        ("public_catalog.remote_timeout", "0s".into()),
        ("public_catalog.remote_timeout", "61s".into()),
        ("public_catalog.remote_max_bytes", 10.into()),
        ("public_catalog.cost_map_max_bytes", 10.into()),
        ("public_catalog.cost_map_max_bytes", 300_000_000.into()),
        (
            "public_catalog.blog_posts_url",
            "http://docs.example.test/rss.xml".into(),
        ),
        ("public_catalog.autorouter_presets_url", "not a url".into()),
        (
            "public_catalog.blog_posts_url",
            "https://user:pw@docs.example.test/rss.xml".into(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (code, stderr) = check_config(
            &format!("server_public_catalog_range_{n}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("public_catalog"), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_public_catalog_unknown",
        &mcp_config(&fx, "public_catalog.burst", 2.into()),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("burst"), "{stderr}");
    let mut config = fx.config();
    set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        1.into(),
    );
    set(&mut config, "public_catalog.rate_limit_window", "1s".into());
    set(&mut config, "public_catalog.tracked_addresses", 1.into());
    let (code, stderr) = check_config(
        "server_public_catalog_edges",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn startup_logs_the_effective_public_catalog_limit() {
    let fx = Fixture::new("server_public_catalog_log");
    let mut config = fx.config();
    set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        2.into(),
    );
    set(
        &mut config,
        "public_catalog.rate_limit_window",
        "90s".into(),
    );
    set(&mut config, "public_catalog.tracked_addresses", 5.into());
    let server = fx.spawn("server_public_catalog_log", &config, &[]);
    let line = server
        .wait_for_log(
            |line| line["message"] == "public_catalog_configured",
            STARTUP,
        )
        .await
        .unwrap();
    let fields = &line["fields"];
    assert_eq!(fields["rate_limit_per_window"], 2, "{line}");
    assert_eq!(fields["rate_limit_window_secs"], 90, "{line}");
    assert_eq!(fields["tracked_addresses"], 5, "{line}");
}

/// The configured address limit reaches the running binary: with two requests allowed per window
/// the third catalog request from the same address is refused with `429` and `Retry-After`.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn public_catalog_rate_limit_from_the_config_file_refuses_the_third_request() {
    let fx = Fixture::new("server_public_catalog_limit");
    let mut config = fx.config();
    set(
        &mut config,
        "public_catalog.rate_limit_per_window",
        2.into(),
    );
    set(&mut config, "public_catalog.rate_limit_window", "1h".into());
    let server = fx.spawn("server_public_catalog_limit", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    // Switch the hub on in the database the server reads; the two requests below are the whole
    // budget of the window.
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!(
        "INSERT INTO settings (namespace, value)
         VALUES ('hub', '{\"public_catalog\": true, \"introduction\": null, \"useful_links\": []}'::jsonb)"
    )
    .execute(&pool)
    .await
    .unwrap();
    for n in 1..=2 {
        let (status, _, body) = server.get_with_head("/public/model_hub").await.unwrap();
        assert_eq!(status, 200, "request {n}: {body}");
    }
    let (status, head, body) = server.get_with_head("/public/model_hub").await.unwrap();
    assert_eq!(status, 429, "{body}");
    let head = head.to_lowercase();
    assert!(head.contains("retry-after: 3600"), "{head}");
    // The window is the address's, shared by the other catalog routes.
    let (status, _, _) = server.get_with_head("/public/agent_hub").await.unwrap();
    assert_eq!(status, 429);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn bad_mcp_config_exits_2_with_only_the_key_path() {
    let fx = Fixture::new("server_mcp_bad_config");
    for (case, key, value) in [
        (
            "replay_window",
            "mcp.replay_window_secs",
            toml::Value::from(0),
        ),
        (
            "session_cap",
            "mcp.per_owner_session_cap",
            toml::Value::from(0),
        ),
        ("health_interval", "mcp.health_check_interval", "1s".into()),
        (
            "openapi_interval",
            "mcp.openapi_refresh_interval",
            "1s".into(),
        ),
    ] {
        let (code, stderr) = check_config(
            &format!("server_mcp_bad_{case}"),
            &mcp_config(&fx, key, value),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains(key), "{key}: {stderr}");
        assert!(!stderr.contains("1s"), "the value is not echoed: {stderr}");
    }
}

/// The leader-elected jobs of the MCP side: no role is excluded from them.
const MCP_JOBS: [&str; 4] = [
    "mcp_health_check",
    "mcp_discovery_retry",
    "oauth_record_cleanup",
    "openapi_spec_refresh",
];

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn jobs_are_registered_and_elected_on_every_role() {
    for role in ["all", "data-plane", "admin"] {
        let case = format!("server_mcp_jobs_{}", role.replace('-', "_"));
        let fx = Fixture::new(&case);
        let server = fx.spawn(&case, &fx.config(), &["--role", role]);
        server.wait_ready(STARTUP).await.unwrap();
        let pool = fx.db.pool().await.unwrap();
        let names: Vec<String> = MCP_JOBS.iter().map(|name| (*name).to_owned()).collect();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let led = sqlx::query!(
                "SELECT job_name FROM job_runs WHERE job_name = ANY($1) AND leader_instance_id IS NOT NULL",
                &names[..]
            )
            .fetch_all(&pool)
            .await
            .unwrap();
            if led.len() == MCP_JOBS.len() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{role}: {} of {} MCP jobs elected: {:?}",
                led.len(),
                MCP_JOBS.len(),
                led.iter()
                    .map(|row| row.job_name.as_str())
                    .collect::<Vec<_>>()
            );
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
        pool.close().await;
    }
}

const RIG_ADMIN_PASSWORD: &str = "initial-admin-password";
const SIGNING_KID: &str = "gateway-rig-signing-key";
const CSRF_COOKIE: &str = "litellm_csrf";
const DRAFT_RETURN: &str = "/ui/mcp-servers";
const RIG_TIMEOUT: Duration = Duration::from_secs(60);

/// How a [`AuthorizationRig`] gateway is configured.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RigSetup {
    /// `oauth.signing_keys` names a key: the gateway is an OAuth authorization server. Without it
    /// every authorization server route answers 503. `server.public_base_url` is always the
    /// address the gateway listens on (plain-http session cookies need a loopback base).
    pub(crate) authorization_server: bool,
    /// `console.enabled`: the gateway serves its console (and the draft callback page) under `/ui`.
    pub(crate) console: bool,
}

/// Writes a fresh Ed25519 PKCS#8 key into a test-only file under `dist/test_suite/<case>_signing/`
/// and returns its `secret://file/` reference, which the bootstrap view of the resolver reads
/// (design §8.13, ruling 54). The directory is canonical: the reference refuses dot segments, and
/// it is not the case's own directory, which the server spawn recreates.
fn signing_key_file(case: &str) -> String {
    let dir = litellm_test_suite::dist_dir(&format!("{case}_signing")).unwrap();
    let path = std::fs::canonicalize(dir)
        .unwrap()
        .join("oauth_signing_key.pem");
    let mut seed = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut seed);
    let pem = ed25519_dalek::SigningKey::from_bytes(&seed)
        .to_pkcs8_pem(rsa::pkcs8::LineEnding::LF)
        .unwrap()
        .to_string();
    std::fs::write(&path, pem).unwrap();
    format!("secret://file{}", path.to_str().unwrap())
}

/// A running gateway with a bootstrapped platform administrator signed in through the local
/// password login, and a fake upstream OAuth authorization server (the vendor boundary) a draft
/// names. `server` is declared before `fx` so that the process is killed before its database is
/// dropped.
pub(crate) struct AuthorizationRig {
    _server: ServerProcess,
    _fx: Fixture,
    origin: Url,
    upstream: FakeOAuthServer,
    http: LocalHttp,
    cookies: Vec<(String, String)>,
}

impl AuthorizationRig {
    pub(crate) async fn start(case: &str, setup: RigSetup) -> AuthorizationRig {
        let fx = Fixture::new(case);
        let port = free_port().unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let mut config = with_master_key(&fx);
        set(
            &mut config,
            "server.listen",
            format!("127.0.0.1:{port}").into(),
        );
        set(&mut config, "server.public_base_url", origin.clone().into());
        set(&mut config, "session.secure", toml::Value::Boolean(false));
        set(&mut config, "console.enabled", setup.console.into());
        if setup.authorization_server {
            let mut entry = toml::Table::new();
            entry.insert("kid".to_owned(), SIGNING_KID.into());
            entry.insert("secret_ref".to_owned(), signing_key_file(case).into());
            set(
                &mut config,
                "oauth.signing_keys",
                toml::Value::Array(vec![toml::Value::Table(entry)]),
            );
        }
        let server = fx.spawn(case, &config, &[]);
        server.wait_ready(STARTUP).await.unwrap();
        let mut rig = AuthorizationRig {
            _server: server,
            _fx: fx,
            origin: Url::parse(&origin).unwrap(),
            upstream: FakeOAuthServer::start(FakeOAuthConfig::default())
                .await
                .unwrap(),
            http: LocalHttp::new(RIG_TIMEOUT).unwrap(),
            cookies: Vec::new(),
        };
        let (status, admin) = rig
            .send(
                Method::POST,
                "/admin/v1/bootstrap",
                &rig.bearer(MASTER),
                &json!({"email": ADMIN_EMAIL, "password": RIG_ADMIN_PASSWORD}),
            )
            .await;
        assert_eq!(status, 201, "{admin}");
        rig.sign_in().await;
        rig
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.origin.as_str().trim_end_matches('/'))
    }

    /// One request with a fresh idempotency key (and the JSON content type for a non-null body).
    async fn send_raw(
        &self,
        method: Method,
        path: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> LocalReply {
        let key = ulid::Ulid::new().to_string();
        let mut all: Vec<(&str, &str)> = headers
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        all.push(("idempotency-key", key.as_str()));
        let text = if body.is_null() {
            String::new()
        } else {
            all.push(("content-type", "application/json"));
            body.to_string()
        };
        self.http
            .send(method, &self.url(path), &all, text)
            .await
            .unwrap()
    }

    /// One request; the reply's status and JSON body (`Null` when it has none).
    pub(crate) async fn send(
        &self,
        method: Method,
        path: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> (u16, Value) {
        let reply = self.send_raw(method, path, headers, body).await;
        (
            reply.status,
            serde_json::from_slice(&reply.body).unwrap_or(Value::Null),
        )
    }

    pub(crate) fn bearer(&self, token: &str) -> Vec<(String, String)> {
        vec![("authorization".to_owned(), format!("Bearer {token}"))]
    }

    /// The headers of the signed-in administrator's browser: its cookies and the CSRF token the
    /// gateway set, echoed as a page does.
    pub(crate) fn session(&self) -> Vec<(String, String)> {
        let jar = self
            .cookies
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join("; ");
        let mut headers = vec![("cookie".to_owned(), jar)];
        if let Some((_, csrf)) = self.cookies.iter().find(|(name, _)| name == CSRF_COOKIE) {
            headers.push(("x-csrf-token".to_owned(), csrf.clone()));
        }
        headers
    }

    async fn sign_in(&mut self) {
        let reply = self
            .send_raw(
                Method::POST,
                "/auth/v1/local/login",
                &[],
                &json!({"email": ADMIN_EMAIL, "password": RIG_ADMIN_PASSWORD}),
            )
            .await;
        assert_eq!(reply.status, 200, "sign in: {}", reply.text());
        for header in reply.headers.get_all(SET_COOKIE) {
            let pair = header.to_str().unwrap().split(';').next().unwrap();
            let (name, value) = pair.split_once('=').unwrap();
            self.cookies.retain(|(n, _)| n != name);
            self.cookies.push((name.to_owned(), value.to_owned()));
        }
        assert!(
            self.cookies.iter().any(|(name, _)| name == CSRF_COOKIE),
            "the gateway set no CSRF cookie"
        );
    }

    /// Signs the administrator out; the headers its browser held are kept for a replay.
    pub(crate) async fn sign_out(&self) -> Vec<(String, String)> {
        let held = self.session();
        let (status, reply) = self
            .send(Method::POST, "/auth/v1/logout", &held, &Value::Null)
            .await;
        assert!((200..300).contains(&status), "sign out: {status} {reply}");
        held
    }

    /// A platform draft whose server is the fake upstream, created by the signed-in administrator
    /// through the management API (design §8.10.15); its id.
    pub(crate) async fn draft(&self) -> String {
        let url = self.upstream.base().unwrap().join("mcp").unwrap();
        let (status, created) = self
            .send(
                Method::POST,
                "/admin/v1/mcp-server-drafts",
                &self.session(),
                &json!({
                    "owner_org": null,
                    "name": "rig_draft",
                    "transport": "http",
                    "url": url.as_str(),
                    "auth": {"kind": "oauth_delegate", "dcr_bridge": false},
                }),
            )
            .await;
        assert_eq!(status, 201, "{created}");
        created["id"].as_str().unwrap().to_owned()
    }

    /// The draft's upstream client registration (`oauth/register`) with `headers`.
    pub(crate) async fn register(&self, draft: &str, headers: &[(String, String)]) -> (u16, Value) {
        self.send(
            Method::POST,
            &format!("/admin/v1/mcp-server-drafts/{draft}/oauth/register"),
            headers,
            &json!({}),
        )
        .await
    }

    /// The draft's upstream authorization (`oauth/authorize`) with `headers`.
    pub(crate) async fn authorize(
        &self,
        draft: &str,
        headers: &[(String, String)],
    ) -> (u16, Value) {
        self.send(
            Method::POST,
            &format!("/admin/v1/mcp-server-drafts/{draft}/oauth/authorize"),
            headers,
            &json!({"return_to": DRAFT_RETURN}),
        )
        .await
    }

    /// Every request the fake upstream received: metadata, registrations, authorizations, tokens.
    pub(crate) fn upstream_contacts(&self) -> usize {
        self.upstream.metadata_requests()
            + self.upstream.registrations().len()
            + self.upstream.authorizations().len()
            + self.upstream.token_requests()
    }

    /// The gateway's JWK Set route (an authorization server route): status and body.
    pub(crate) async fn jwks(&self) -> (u16, Value) {
        self.send(Method::GET, "/.well-known/jwks.json", &[], &Value::Null)
            .await
    }
}

fn error_code(reply: &Value) -> &str {
    reply["error"]["code"].as_str().unwrap_or_default()
}

/// The authorization server of a rig gateway is on and publishes the key it read from the file.
async fn assert_signing_key_published(rig: &AuthorizationRig) {
    let (status, jwks) = rig.jwks().await;
    assert_eq!(status, 200, "{jwks}");
    let kids: Vec<&str> = jwks["keys"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|key| key["kid"].as_str())
        .collect();
    assert!(kids.contains(&SIGNING_KID), "{jwks}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn without_a_served_console_the_draft_relay_refuses_before_the_upstream() {
    let rig = AuthorizationRig::start(
        "server_draft_relay_no_console",
        RigSetup {
            authorization_server: true,
            console: false,
        },
    )
    .await;
    assert_signing_key_published(&rig).await;
    let draft = rig.draft().await;

    let (status, reply) = rig.register(&draft, &rig.session()).await;
    assert_eq!(status, 503, "{reply}");
    assert_eq!(
        error_code(&reply),
        "console_callback_unavailable",
        "{reply}"
    );
    let (status, reply) = rig.authorize(&draft, &rig.session()).await;
    assert_eq!(status, 503, "{reply}");
    assert_eq!(
        error_code(&reply),
        "console_callback_unavailable",
        "{reply}"
    );
    assert_eq!(
        rig.upstream_contacts(),
        0,
        "refused before anything is asked of the upstream, and never at the gateway's /callback"
    );
}

/// The positive control of the console rule: with the console served the draft flow passes the
/// console check and goes on to the upstream, where the outbound policy of the relay (public
/// addresses only) refuses the loopback fake before a byte is sent. That the redirect the upstream
/// then gets is the configured console page is pinned in-process
/// (`http_mcp::admin_servers::draft_oauth::forwarded_host_headers_never_change_the_console_callback_a_draft_flow_sends`).
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_served_console_lets_a_draft_flow_past_the_console_check_to_the_egress_policy() {
    let rig = AuthorizationRig::start(
        "server_draft_relay_console",
        RigSetup {
            authorization_server: true,
            console: true,
        },
    )
    .await;
    assert_signing_key_published(&rig).await;
    let draft = rig.draft().await;

    let (status, reply) = rig.register(&draft, &rig.session()).await;
    assert_eq!(status, 422, "{reply}");
    assert_eq!(error_code(&reply), "destination_refused", "{reply}");
    let (status, reply) = rig.authorize(&draft, &rig.session()).await;
    assert_eq!(status, 422, "{reply}");
    assert_eq!(error_code(&reply), "destination_refused", "{reply}");
    assert_eq!(rig.upstream_contacts(), 0);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn without_an_authorization_server_the_draft_relay_is_not_served() {
    let rig = AuthorizationRig::start(
        "server_draft_relay_no_oauth",
        RigSetup {
            authorization_server: false,
            console: true,
        },
    )
    .await;
    let (status, jwks) = rig.jwks().await;
    assert_eq!(status, 503, "the authorization server is off: {jwks}");
    let draft = rig.draft().await;

    let (status, reply) = rig.register(&draft, &rig.session()).await;
    assert_eq!(status, 404, "{reply}");
    let (status, reply) = rig.authorize(&draft, &rig.session()).await;
    assert_eq!(status, 404, "{reply}");
    assert_eq!(rig.upstream_contacts(), 0);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_draft_relay_request_without_the_creators_live_credential_is_refused() {
    let rig = AuthorizationRig::start(
        "server_draft_relay_credentials",
        RigSetup {
            authorization_server: true,
            console: true,
        },
    )
    .await;
    let draft = rig.draft().await;
    let unknown = ulid::Ulid::new().to_string();
    let not_a_key = "sk-gateway-rig-not-a-key-0000000000000000";

    for (name, headers, expected) in [
        ("no credential", Vec::new(), 401),
        ("an unknown bearer", rig.bearer(not_a_key), 401),
        (
            "the master key, which names no user",
            rig.bearer(MASTER),
            403,
        ),
    ] {
        let (status, reply) = rig.register(&draft, &headers).await;
        assert_eq!(status, expected, "register, {name}: {reply}");
        let (status, reply) = rig.authorize(&draft, &headers).await;
        assert_eq!(status, expected, "authorize, {name}: {reply}");
    }
    let (status, reply) = rig.authorize(&unknown, &rig.session()).await;
    assert_eq!(status, 404, "an unknown draft: {reply}");

    let discarded = rig.draft().await;
    let (status, reply) = rig
        .send(
            Method::DELETE,
            &format!("/admin/v1/mcp-server-drafts/{discarded}"),
            &rig.session(),
            &Value::Null,
        )
        .await;
    assert!((200..300).contains(&status), "discard: {status} {reply}");
    let (status, reply) = rig.authorize(&discarded, &rig.session()).await;
    assert_eq!(status, 404, "a discarded draft: {reply}");

    let signed_out = rig.sign_out().await;
    let (status, reply) = rig.register(&draft, &signed_out).await;
    assert_eq!(status, 401, "a signed-out session: {reply}");
    let (status, reply) = rig.authorize(&draft, &signed_out).await;
    assert_eq!(status, 401, "a signed-out session: {reply}");
    assert_eq!(rig.upstream_contacts(), 0);
}
