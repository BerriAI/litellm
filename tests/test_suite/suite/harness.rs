mod faults;
mod replay;

use litellm_test_suite::{env::TestEnv, live, pg::TestDb, redis::TestRedis};
use xtask::db::{DbKind, assert_owned_name, owned_db_name};

#[test]
fn database_names_are_namespaced_and_foreign_names_are_refused() {
    let tag = &TestEnv::get().unwrap().workspace_tag;
    assert_eq!(tag.len(), 8);
    let case = owned_db_name(tag, &DbKind::Case(ulid::Ulid::nil()));
    assert_eq!(
        case,
        format!("litellm_rust_{tag}_t_00000000000000000000000000")
    );
    assert!(assert_owned_name(&case).is_ok());
    for foreign in [
        "postgres",
        "trading_system",
        "h_series_futures_trading_test",
        "_sqlx_test_abc",
        "litellm_rust_test",
        "litellm_rust_zzzzzzzz_dev",
    ] {
        assert!(
            matches!(assert_owned_name(foreign), Err(xtask::XtaskError::ForeignDatabase(n)) if n == foreign)
        );
    }
}

#[test]
fn empty_test_db_is_created_reachable_and_dropped() {
    let db = TestDb::empty("harness_empty").unwrap();
    let name = db.name().to_owned();
    let out = std::process::Command::new("psql")
        .args(["-Atc", "select current_database()", &db.url()])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), name);
    drop(db);
    // The drop runs on a background worker, so the database disappears shortly after.
    let admin = TestEnv::get().unwrap().pg_admin_url.to_string();
    let remaining = || {
        let out = std::process::Command::new("psql")
            .args([
                "-Atc",
                &format!("select count(*) from pg_database where datname = '{name}'"),
                &admin,
            ])
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while remaining() != "0" {
        assert!(
            std::time::Instant::now() < deadline,
            "{name} still exists 30s after the drop"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn redis_keys_are_prefixed_and_cleaned() {
    let other = TestRedis::new("harness_other").unwrap();
    let mut oc = other.connection().await.unwrap();
    let keep = format!("{}keep", other.prefix());
    redis::cmd("SET")
        .arg(&keep)
        .arg("1")
        .query_async::<()>(&mut oc)
        .await
        .unwrap();
    let r = TestRedis::new("harness_redis").unwrap();
    assert!(r.prefix().starts_with(&format!(
        "lgwtest:{}:harness_redis:",
        TestEnv::get().unwrap().workspace_tag
    )));
    let key = format!("{}k", r.prefix());
    let mut c = r.connection().await.unwrap();
    redis::cmd("SET")
        .arg(&key)
        .arg("v")
        .query_async::<()>(&mut c)
        .await
        .unwrap();
    drop(r);
    let exists: i64 = redis::cmd("EXISTS")
        .arg(&key)
        .query_async(&mut oc)
        .await
        .unwrap();
    assert_eq!(exists, 0);
    let kept: i64 = redis::cmd("EXISTS")
        .arg(&keep)
        .query_async(&mut oc)
        .await
        .unwrap();
    assert_eq!(kept, 1);
}

#[test]
fn live_gate_skips_with_reason_in_local_mode_and_fails_in_release() {
    let dir = litellm_test_suite::dist_dir("harness_live").unwrap();
    let log = dir.join("skipped.tsv");
    let missing = ["LITELLM_TEST_NEVER_SET_7F3A"];
    assert!(!live::evaluate(live::TestMode::Local, "harness::x", &missing, &log).unwrap());
    assert_eq!(
        std::fs::read_to_string(&log).unwrap(),
        "harness::x\tmissing: LITELLM_TEST_NEVER_SET_7F3A\n"
    );
    let err = live::evaluate(live::TestMode::Release, "harness::x", &missing, &log).unwrap_err();
    assert!(matches!(
        err,
        litellm_test_suite::SupportError::MissingLiveDependency { .. }
    ));
    assert!(live::evaluate(live::TestMode::Release, "harness::y", &[], &log).unwrap());
}

#[test]
fn test_id_is_the_libtest_id_of_the_test_it_expands_in() {
    assert_eq!(
        litellm_test_suite::test_id!(),
        "harness::test_id_is_the_libtest_id_of_the_test_it_expands_in"
    );
    assert_eq!(
        litellm_test_suite::test_id!(),
        std::thread::current().name().unwrap()
    );
}

#[tokio::test]
async fn test_id_in_an_async_test_drops_the_closure_segments() {
    assert_eq!(
        litellm_test_suite::test_id!(),
        "harness::test_id_in_an_async_test_drops_the_closure_segments"
    );
}

#[test]
fn test_id_of_drops_the_crate_closures_and_the_marker_function() {
    assert_eq!(
        live::test_id_of("test_suite::a::b::case::{{closure}}::here"),
        "a::b::case"
    );
    assert_eq!(live::test_id_of("test_suite::a::case::here"), "a::case");
}

#[test]
fn skip_log_is_truncated_once_per_process() {
    let path = live::skip_log().unwrap();
    assert!(path.ends_with("dist/test_suite/skipped.tsv"));
    assert!(path.exists());
    assert_eq!(live::skip_log().unwrap(), path); // 同一进程内不再截断
}

#[test]
fn concurrent_skip_records_stay_whole_rows() {
    const THREADS: usize = 16;
    const ROWS_PER_THREAD: usize = 50;
    let dir = litellm_test_suite::dist_dir("harness_live_parallel").unwrap();
    let log = dir.join("skipped.tsv");
    std::fs::File::create(&log).unwrap();
    let long_dep = "LITELLM_TEST_NEVER_SET_".to_owned() + &"X".repeat(2048);
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let (log, long_dep) = (&log, &long_dep);
            scope.spawn(move || {
                for i in 0..ROWS_PER_THREAD {
                    let name = format!("harness::parallel_{t}_{i}");
                    let missing = [long_dep.as_str()];
                    assert!(!live::evaluate(live::TestMode::Local, &name, &missing, log).unwrap());
                }
            });
        }
    });
    let content = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), THREADS * ROWS_PER_THREAD);
    let mut names = std::collections::BTreeSet::new();
    for line in lines {
        let (name, rest) = line.split_once('\t').unwrap();
        assert_eq!(rest, format!("missing: {long_dep}"));
        assert!(names.insert(name.to_owned()), "duplicate row {name}");
    }
}

#[test]
fn span_capture_records_fields() {
    let capture = litellm_test_suite::spans::SpanCapture::install();
    {
        let span = tracing::info_span!(
            "billing.admit_txn",
            db.statements = 5_u64,
            db.statements_after_lock = 1_u64
        );
        let _entered = span.enter();
    }
    {
        let late = tracing::info_span!("billing.admit_txn", db.statements = tracing::field::Empty);
        late.record("db.statements", 7_u64);
    }
    tracing::info_span!("billing.other", db.statements = 9_u64);
    let closed = capture.closed("billing.admit_txn");
    assert_eq!(closed.len(), 2);
    assert_eq!(closed[0]["db.statements"], "5");
    assert_eq!(closed[0]["db.statements_after_lock"], "1");
    assert_eq!(closed[1]["db.statements"], "7");
    assert_eq!(capture.closed("billing.other").len(), 1);
    assert!(capture.closed("never.opened").is_empty());
}

async fn probe_connection(url: &str, application_name: &str) -> sqlx::PgConnection {
    use sqlx::{ConnectOptions, postgres::PgConnectOptions};
    use std::str::FromStr;
    PgConnectOptions::from_str(url)
        .unwrap()
        .application_name(application_name)
        .connect()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn terminate_own_backends_spares_other_databases() {
    use sqlx::Connection;
    let a = TestDb::empty("harness_term_a").unwrap();
    let b = TestDb::empty("harness_term_b").unwrap();
    let mut conn_a = probe_connection(&a.url(), "p2_term_probe").await;
    let mut conn_b = probe_connection(&b.url(), "p2_term_probe").await;
    conn_a.ping().await.unwrap();
    conn_b.ping().await.unwrap();
    let killed = litellm_test_suite::pg::terminate_own_backends(&a, "p2_term_probe")
        .await
        .unwrap();
    assert_eq!(killed, 1);
    sqlx::query_scalar!("SELECT 1 AS \"n!\"")
        .fetch_one(&mut conn_b)
        .await
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while sqlx::query_scalar!("SELECT 1 AS \"n!\"")
        .fetch_one(&mut conn_a)
        .await
        .is_ok()
    {
        assert!(std::time::Instant::now() < deadline, "A was not terminated");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let again = litellm_test_suite::pg::terminate_own_backends(&b, "p2_no_such_app")
        .await
        .unwrap();
    assert_eq!(again, 0);
}

fn redis_client() -> litellm_infra_redis::RedisClient {
    use litellm_infra_redis::{RedisConfig, RedisMode};
    let url = TestEnv::get().unwrap().redis_url.clone();
    litellm_infra_redis::RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
        url: litellm_util::secret::SecretValue::new(url),
    }))
}

#[tokio::test(flavor = "multi_thread")]
async fn kill_client_only_kills_given_connection() {
    use litellm_infra_redis::{RedisError, Script};
    let r = TestRedis::new("harness_kill").unwrap();
    let (c1, c2) = (redis_client(), redis_client());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while c1.ping().await.is_err() || c2.ping().await.is_err() {
        assert!(
            std::time::Instant::now() < deadline,
            "clients never came up"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let (id1, id2) = (
        c1.connection_id().await.unwrap(),
        c2.connection_id().await.unwrap(),
    );
    assert_ne!(id1, id2);
    litellm_test_suite::redis::kill_client(&r, id1)
        .await
        .unwrap();
    c2.ping().await.unwrap();
    let script = Script::new("return 1");
    let key = format!("{}{{k}}", r.prefix());
    let outcome = c1.eval(&script, &[key], &[]).await;
    assert!(matches!(outcome, Err(RedisError::Down)), "{outcome:?}");
    assert!(
        litellm_test_suite::redis::kill_client(&r, id1)
            .await
            .is_err(),
        "killing a gone id must be reported"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn unlink_case_keys_keeps_other_prefixes() {
    let mine = TestRedis::new("harness_unlink_mine").unwrap();
    let other = TestRedis::new("harness_unlink_other").unwrap();
    let mut conn = mine.connection().await.unwrap();
    for i in 0..3 {
        redis::cmd("SET")
            .arg(format!("{}k{i}", mine.prefix()))
            .arg("v")
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
    }
    let foreign = format!("{}keep", other.prefix());
    redis::cmd("SET")
        .arg(&foreign)
        .arg("v")
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    assert_eq!(
        litellm_test_suite::redis::unlink_case_keys(&mine)
            .await
            .unwrap(),
        3
    );
    let exists: i64 = redis::cmd("EXISTS")
        .arg(&foreign)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(exists, 1);
    assert_eq!(
        litellm_test_suite::redis::unlink_case_keys(&mine)
            .await
            .unwrap(),
        0
    );
}

use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use ed25519_dalek::Signer;
use hmac::{Hmac, Mac};
use http::{Method, Request, StatusCode};
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use litellm_infra_license::TrustedKeys;
use litellm_test_suite::browser::{Browser, saml_post_form};
use litellm_test_suite::keycloak::{KeycloakAdmin, OidcClientSpec, UserSpec};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use litellm_util::secret::SecretValue;
use sha2::Sha256;
use url::Url;

fn loopback() -> Vec<IpNet> {
    vec!["127.0.0.0/8".parse().unwrap()]
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn hmac_hex(secret: &str, message: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
    mac.update(message.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

fn client_for(url: &Url) -> OutboundClient {
    HttpClients::new(HttpConfig::default())
        .unwrap()
        .client(
            PoolKey {
                purpose: "harness-webhook".to_owned(),
                origin: PoolKey::origin_of(url).unwrap(),
                tls: TlsProfile::Default,
                credential: None,
            },
            UrlPolicy::with_allowed(loopback()),
        )
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn keycloak_realm_is_created_and_deleted() {
    let Some(admin) =
        KeycloakAdmin::connect("harness::keycloak_realm_is_created_and_deleted").unwrap()
    else {
        return;
    };
    let realm = admin.create_realm().await.unwrap();
    realm
        .oidc_client(OidcClientSpec {
            client_id: "lgw".to_owned(),
            redirect_uri: Url::parse("http://127.0.0.1:1/cb").unwrap(),
            confidential: false,
            require_pkce: false,
        })
        .await
        .unwrap();
    realm
        .user(UserSpec {
            username: "alice".to_owned(),
            email: "alice@example.test".to_owned(),
            email_verified: true,
            password: SecretValue::new("alice-pw-1"),
            groups: vec!["staff".to_owned()],
            attributes: [("dept".to_owned(), vec!["eng".to_owned()])].into(),
        })
        .await
        .unwrap();
    let discovery = Url::parse(&format!(
        "{}/.well-known/openid-configuration",
        realm.issuer.as_str().trim_end_matches('/')
    ))
    .unwrap();
    let mut browser = Browser::new(loopback()).unwrap();
    assert_eq!(browser.get(&discovery).await.unwrap().status, 200);
    realm.delete().await.unwrap();
    assert_eq!(browser.get(&discovery).await.unwrap().status, 404);
}

#[tokio::test(flavor = "multi_thread")]
async fn browser_completes_keycloak_password_login() {
    let Some(admin) =
        KeycloakAdmin::connect("harness::browser_completes_keycloak_password_login").unwrap()
    else {
        return;
    };
    let realm = admin.create_realm().await.unwrap();
    let redirect = Url::parse("http://127.0.0.1:1/cb").unwrap();
    realm
        .oidc_client(OidcClientSpec {
            client_id: "lgw".to_owned(),
            redirect_uri: redirect.clone(),
            confidential: false,
            require_pkce: false,
        })
        .await
        .unwrap();
    let password = SecretValue::new("bob-pw-1");
    realm
        .user(UserSpec {
            username: "bob".to_owned(),
            email: "bob@example.test".to_owned(),
            email_verified: true,
            password: password.clone(),
            groups: Vec::new(),
            attributes: Default::default(),
        })
        .await
        .unwrap();
    let mut authorize = Url::parse(&format!(
        "{}/protocol/openid-connect/auth",
        realm.issuer.as_str().trim_end_matches('/')
    ))
    .unwrap();
    authorize
        .query_pairs_mut()
        .append_pair("client_id", "lgw")
        .append_pair("response_type", "code")
        .append_pair("scope", "openid")
        .append_pair("redirect_uri", redirect.as_str())
        .append_pair("state", "state-123");
    let mut browser = Browser::new(loopback()).unwrap();
    let first = browser.get(&authorize).await.unwrap();
    let login_page = browser.follow(first, |_| false).await.unwrap();
    let done = browser
        .keycloak_login(&login_page, "bob", &password)
        .await
        .unwrap();
    let location = done.location.clone().unwrap();
    assert_eq!(
        (location.scheme(), location.host_str(), location.path()),
        (redirect.scheme(), redirect.host_str(), redirect.path())
    );
    let query = location
        .query_pairs()
        .collect::<std::collections::BTreeMap<_, _>>();
    assert!(query.get("code").is_some_and(|c| !c.is_empty()));
    assert_eq!(query.get("state").map(|s| s.as_ref()), Some("state-123"));
    realm.delete().await.unwrap();
}

#[test]
fn test_keys_sign_and_verify() {
    let keys = TestKeys::load().unwrap();
    let ids = ["lic-test-a", "lic-test-b", "srl-test-a", "lic-test-revoked"];
    let embedded = TrustedKeys::embedded();
    let production_ids = embedded
        .entries()
        .map(|k| k.key_id.to_string())
        .collect::<BTreeSet<_>>();
    let production_keys = embedded
        .entries()
        .map(|k| k.public_key)
        .collect::<BTreeSet<_>>();
    let mut public_keys = BTreeSet::new();
    for id in ids {
        let signing_key = keys.signing_key(id).unwrap();
        let message = [b"litellm-rs-license/1\0".as_slice(), b"payload-bytes"].concat();
        let signature = signing_key.sign(&message);
        let verifying = signing_key.verifying_key();
        verifying.verify_strict(&message, &signature).unwrap();
        let mut altered = message.clone();
        altered[message.len() - 1] ^= 1;
        assert!(
            verifying.verify_strict(&altered, &signature).is_err(),
            "{id}"
        );
        assert!(
            public_keys.insert(verifying.to_bytes()),
            "{id} repeats a public key"
        );
        assert!(!production_ids.contains(id), "{id} is a production key id");
        assert!(!production_keys.contains(&verifying.to_bytes()), "{id}");
    }
}

async fn post_signed(
    client: &OutboundClient,
    url: &Url,
    header: &str,
    body: &str,
) -> (StatusCode, http::HeaderMap, Bytes) {
    let request = Request::builder()
        .method(Method::POST)
        .uri(url.as_str())
        .header("x-litellm-signature", header)
        .header("x-litellm-request-id", "req-1")
        .body(Bytes::from(body.to_owned()))
        .unwrap();
    let response = client.send(request).await.unwrap();
    let (status, headers) = (response.status, response.headers.clone());
    (
        status,
        headers,
        response.bytes_limited(1 << 20).await.unwrap(),
    )
}

fn request_header(secret: &str, t: u64, body: &str) -> String {
    format!("t={t}, v1={}", hmac_hex(secret, &format!("{t}.{body}")))
}

#[tokio::test(flavor = "multi_thread")]
async fn webhook_peer_checks_and_signs() {
    const SECRET: &str = "harness-peer-secret";
    const BODY: &str = r#"{"event":"auth"}"#;
    const REPLY: &str = r#"{"decision":"allow"}"#;
    let peer = WebhookPeer::start(SECRET, |_| Reply::Signed(REPLY.to_owned()))
        .await
        .unwrap();
    let url = peer.url();
    let client = client_for(&url);
    let now = now_s();

    for stale in [now - 301, now + 301] {
        let header = request_header(SECRET, stale, BODY);
        let (status, ..) = post_signed(&client, &url, &header, BODY).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "t = {stale}");
    }
    let good = request_header(SECRET, now, BODY);
    let flipped = {
        let mut s = good.clone();
        let last = if s.ends_with('0') { '1' } else { '0' };
        s.pop();
        s.push(last);
        s
    };
    let prefix_only = good[..good.len() - 32].to_owned();
    for forged in [flipped, prefix_only] {
        let (status, ..) = post_signed(&client, &url, &forged, BODY).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{forged}");
    }
    let (status, ..) = post_signed(&client, &url, &good, "{\"event\":\"other\"}").await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let inside = request_header(SECRET, now - 299, BODY);
    let (status, headers, body) = post_signed(&client, &url, &inside, BODY).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), REPLY.as_bytes());
    let signature = headers
        .get("x-litellm-signature")
        .unwrap()
        .to_str()
        .unwrap();
    let (t, v1) = signature
        .split_once(", ")
        .and_then(|(t, v)| Some((t.strip_prefix("t=")?, v.strip_prefix("v1=")?)))
        .unwrap();
    assert_eq!(v1, hmac_hex(SECRET, &format!("{t}.req-1.{REPLY}")));

    let calls = peer.calls();
    assert_eq!(
        calls.iter().map(|c| c.signature_valid).collect::<Vec<_>>(),
        [false, false, false, false, false, true]
    );
    assert!(calls.iter().all(|c| c.request_id == "req-1"));
}

mod local_site {
    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
    use url::Url;

    async fn page(
        method: Method,
        uri: Uri,
        headers: HeaderMap,
        body: Bytes,
    ) -> (StatusCode, HeaderMap, String) {
        let mut out = HeaderMap::new();
        let segments = uri.path().trim_matches('/').split('/').collect::<Vec<_>>();
        match (method.as_str(), segments.as_slice()) {
                ("GET", ["chain", n, to]) => {
                    let (n, to) = (n.parse::<u32>().unwrap_or(0), to.parse::<u32>().unwrap_or(0));
                    if n == to {
                        let cookie = headers.get(header::COOKIE).and_then(|v| v.to_str().ok());
                        return (StatusCode::OK, out, cookie.unwrap_or_default().to_owned());
                    }
                    out.insert(header::LOCATION, HeaderValue::from_str(&format!("/chain/{}/{to}", n + 1)).unwrap());
                    out.insert(header::SET_COOKIE, HeaderValue::from_str(&format!("hops={}; Path=/", n + 1)).unwrap());
                    (StatusCode::FOUND, out, String::new())
                }
                ("GET", ["login"]) => (
                    StatusCode::OK,
                    out,
                    r#"<html><!-- <form id="kc-form-login" action="/decoy"> --><script>var f = '<form id="kc-form-login" action="/decoy2">';</script>
<form id="kc-form-login" onsubmit="login.disabled = true; return true;" action="/auth?session_code=1&amp;execution=a" method="post">
<input id="username" name="username" type="text"><input id="password" name="password" type="password">
<input type="hidden" id="id-hidden-input" name="credentialId" value="cred&#x3D;1"/></form></html>"#
                        .to_owned(),
                ),
                ("POST", ["auth"]) => {
                    let fields = url::form_urlencoded::parse(&body).into_owned().collect::<Vec<_>>();
                    let get = |k: &str| fields.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).unwrap_or_default();
                    let query = uri.query().unwrap_or_default();
                    let target = Url::parse_with_params(
                        "http://127.0.0.1:1/cb",
                        [("code", format!("{}|{}|{}|{query}", get("username"), get("password"), get("credentialId"))), ("state", "s1".to_owned())],
                    )
                    .unwrap();
                    out.insert(header::LOCATION, HeaderValue::from_str(target.as_str()).unwrap());
                    (StatusCode::FOUND, out, String::new())
                }
                ("GET", ["saml"]) => (
                    StatusCode::OK,
                    out,
                    r#"<form method="POST" action="/acs"><input type="HIDDEN" name="SAMLResponse" value="PHNhbWw+&#x3D;&#x3D;"/>
<input type="hidden" name="RelayState" value='rs&amp;1'/><noscript><input type="submit" value="Submit"></noscript></form>"#
                        .to_owned(),
                ),
                _ => (StatusCode::NOT_FOUND, out, String::new()),
            }
    }

    pub async fn start() -> Url {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let app = Router::new().fallback(page);
        tokio::spawn(async move { axum::serve(listener, app).await });
        url
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn browser_follows_ten_redirects_keeps_cookies_and_submits_forms() {
    let site = local_site::start().await;
    let at = |path: &str| site.join(path).unwrap();
    let mut browser = Browser::new(loopback()).unwrap();

    let first = browser.get(&at("chain/0/10")).await.unwrap();
    assert_eq!(first.status, 302);
    let end = browser.follow(first, |_| false).await.unwrap();
    assert_eq!((end.status, end.body.as_str()), (200, "hops=10"));

    let first = browser.get(&at("chain/0/11")).await.unwrap();
    let err = browser.follow(first, |_| false).await.unwrap_err();
    assert!(err.to_string().contains("redirects"), "{err}");

    let first = browser.get(&at("chain/0/3")).await.unwrap();
    let stopped = browser
        .follow(first, |next| next.path() == "/chain/2/3")
        .await
        .unwrap();
    assert_eq!(stopped.location.unwrap().path(), "/chain/2/3");

    let login = browser.get(&at("login")).await.unwrap();
    let done = browser
        .keycloak_login(&login, "carol", &SecretValue::new("pw & 1"))
        .await
        .unwrap();
    let location = done.location.unwrap();
    let code = location
        .query_pairs()
        .find(|(k, _)| k == "code")
        .unwrap()
        .1
        .into_owned();
    assert_eq!(code, "carol|pw & 1|cred=1|session_code=1&execution=a");

    let saml = browser.get(&at("saml")).await.unwrap();
    let post = saml_post_form(&saml).unwrap();
    assert_eq!(post.acs, at("acs"));
    assert_eq!(post.saml_response, "PHNhbWw+==");
    assert_eq!(post.relay_state.as_deref(), Some("rs&1"));

    let mut walled = Browser::new(Vec::new()).unwrap();
    assert!(walled.get(&at("login")).await.is_err());
}

#[test]
fn skip_opportunistic_writes_the_fixed_reason_in_every_mode() {
    let dir = litellm_test_suite::dist_dir("harness_opportunistic").unwrap();
    let log = dir.join("opportunistic.tsv");
    std::fs::remove_file(&log).ok();
    for test in ["harness::a", "harness::b", "harness::c"] {
        live::skip_opportunistic(test, &log).unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(&log).unwrap(),
        "harness::a\tmissing: no opportunistic sample (adr_010 §2)\nharness::b\tmissing: no opportunistic sample (adr_010 §2)\nharness::c\tmissing: no opportunistic sample (adr_010 §2)\n"
    );
}

#[test]
fn record_mode_fails_like_release() {
    let dir = litellm_test_suite::dist_dir("harness_record_mode").unwrap();
    let log = dir.join("record.tsv");
    std::fs::remove_file(&log).ok();
    let err =
        live::evaluate(live::TestMode::Record, "harness::r", &["X_MISSING"], &log).unwrap_err();
    assert!(matches!(
        err,
        litellm_test_suite::SupportError::MissingLiveDependency { ref test, .. } if test == "harness::r"
    ));
    assert!(!log.exists());
}
