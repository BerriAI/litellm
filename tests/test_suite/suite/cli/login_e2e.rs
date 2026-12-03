//! The CLI login against a real `litellm-server` process (PostgreSQL, Redis, the gateway's own
//! authorization server): the browser is an HTTP client that signs in with the local password
//! account and approves the request, never a mock identity provider. The library functions of
//! the CLI run the OAuth flows; the `litellm` binary runs the commands that use the tokens.
//!
//! [`Gateway`] is also the rig of the other CLI tests that need a real management API.

use std::time::Duration;

use ed25519_dalek::pkcs8::EncodePrivateKey as _;
use litellm_cli::oauth::{self, CliAuthDiscovery, DeviceStart};
use litellm_cli::store::{CredentialStore as _, FileStore, StoredCredentials};
use litellm_client::{Client, ClientBuilder};
use litellm_test_suite::server::{ServerProcess, free_port};
use rand::RngCore as _;
use reqwest::header::SET_COOKIE;
use serde_json::{Value, json};
use serial_test::serial;
use url::Url;

use super::{Home, run_cli, stderr, stdout};
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http, with_master_key};
use crate::server::{Fixture, STARTUP, set};

const ADMIN_PASSWORD: &str = "initial-admin-password";
const SIGNING_KEY_ENV: &str = "OAUTH_SIGNING_KEY";
const FLOW_TIMEOUT: Duration = Duration::from_secs(90);

/// A running gateway with a bootstrapped administrator. `server` is declared before `fx` so that
/// the process is killed before its database is dropped.
pub(crate) struct Gateway {
    pub server: ServerProcess,
    pub fx: Fixture,
    pub base: Url,
}

/// The administrator of the tenancy a [`Gateway`] holds.
pub(crate) struct Tenancy {
    pub user_id: String,
}

impl Gateway {
    /// A gateway with the management API and the break-glass master key.
    pub(crate) async fn with_master_key(case: &str) -> Gateway {
        let fx = Fixture::new(case);
        let server = fx.spawn(case, &with_master_key(&fx), &[]);
        server.wait_ready(STARTUP).await.unwrap();
        let base = Url::parse(&server.base_url()).unwrap();
        Gateway { server, fx, base }
    }

    /// As [`Gateway::with_master_key`], and the gateway is an OAuth authorization server whose
    /// public address is the address it listens on (the CLI refuses endpoints of another origin).
    pub(crate) async fn with_authorization_server(case: &str) -> Gateway {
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
        let mut entry = toml::Table::new();
        entry.insert("kid".to_owned(), "cli-login-test".into());
        entry.insert(
            "secret_ref".to_owned(),
            format!("secret://env/{SIGNING_KEY_ENV}").into(),
        );
        set(
            &mut config,
            "oauth.signing_keys",
            toml::Value::Array(vec![toml::Value::Table(entry)]),
        );
        let mut seed = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut seed);
        let pem = ed25519_dalek::SigningKey::from_bytes(&seed)
            .to_pkcs8_pem(rsa::pkcs8::LineEnding::LF)
            .unwrap()
            .to_string();
        let mut env = fx.env();
        env.push((SIGNING_KEY_ENV, pem));
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let server =
            ServerProcess::spawn(case, &toml::to_string(&config).unwrap(), &[], &env).unwrap();
        server.wait_ready(STARTUP).await.unwrap();
        let base = Url::parse(&origin).unwrap();
        Gateway { server, fx, base }
    }

    /// One management call with the master key.
    pub(crate) async fn master(&self, method: &str, path: &str, body: &Value) -> (u16, Value) {
        let auth = format!("Bearer {MASTER}");
        let key = ulid::Ulid::new().to_string();
        let text = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        let (status, reply) = http(
            &self.server,
            method,
            path,
            &[
                ("Authorization", auth.as_str()),
                ("Content-Type", "application/json"),
                ("Idempotency-Key", key.as_str()),
            ],
            &text,
        )
        .await;
        (status, serde_json::from_str(&reply).unwrap_or(Value::Null))
    }

    /// Creates the first administrator (a local password account); until then the master key may
    /// only call `bootstrap` (design 8.1).
    pub(crate) async fn bootstrap(&self) -> Value {
        let (status, admin) = self
            .master(
                "POST",
                "/admin/v1/bootstrap",
                &json!({"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}),
            )
            .await;
        assert_eq!(status, 201, "{admin}");
        admin
    }

    /// The first administrator in a team of its own.
    pub(crate) async fn tenancy(&self) -> Tenancy {
        let admin = self.bootstrap().await;
        let (status, org) = self
            .master(
                "POST",
                "/admin/v1/organizations",
                &json!({"name": "cli-login-org"}),
            )
            .await;
        assert_eq!(status, 201, "{org}");
        let (status, team) = self
            .master(
                "POST",
                "/admin/v1/teams",
                &json!({"org_id": org["id"], "name": "cli-login-team"}),
            )
            .await;
        assert_eq!(status, 201, "{team}");
        let team_id = team["id"].as_str().unwrap().to_owned();
        let (status, member) = self
            .master(
                "POST",
                &format!("/admin/v1/teams/{team_id}/members"),
                &json!({"user_id": admin["user_id"], "role": "member"}),
            )
            .await;
        assert_eq!(status, 201, "{member}");
        Tenancy {
            user_id: admin["user_id"].as_str().unwrap().to_owned(),
        }
    }
}

fn plain_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}

fn form(pairs: &[(&str, &str)]) -> String {
    let mut out = url::form_urlencoded::Serializer::new(String::new());
    for (key, value) in pairs {
        out.append_pair(key, value);
    }
    out.finish()
}

/// The browser of a user: it keeps the cookies of the gateway and follows no redirect itself.
struct Browser {
    http: reqwest::Client,
    base: Url,
    cookies: Vec<(String, String)>,
}

impl Browser {
    fn new(base: &Url) -> Browser {
        Browser {
            http: plain_client(),
            base: base.clone(),
            cookies: Vec::new(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base.as_str().trim_end_matches('/'))
    }

    fn jar(&self) -> String {
        self.cookies
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join("; ")
    }

    fn cookie(&self, name: &str) -> String {
        self.cookies
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| panic!("the gateway set no `{name}` cookie"))
    }

    fn absorb(&mut self, response: &reqwest::Response) {
        for header in response.headers().get_all(SET_COOKIE) {
            let pair = header.to_str().unwrap().split(';').next().unwrap();
            let (name, value) = pair.split_once('=').unwrap();
            self.cookies.retain(|(n, _)| n != name);
            self.cookies.push((name.to_owned(), value.to_owned()));
        }
    }

    /// Signs in with the local password account; the status the gateway answered.
    async fn try_sign_in(&mut self, email: &str, password: &str) -> u16 {
        let response = self
            .http
            .post(self.url("/auth/v1/local/login"))
            .header("content-type", "application/json")
            .body(json!({"email": email, "password": password}).to_string())
            .send()
            .await
            .unwrap();
        self.absorb(&response);
        response.status().as_u16()
    }

    async fn sign_in(&mut self) {
        assert_eq!(self.try_sign_in(ADMIN_EMAIL, ADMIN_PASSWORD).await, 200);
    }

    /// Opens the authorization URL the CLI printed and approves it; the URL the gateway sends
    /// the browser back to (the CLI's loopback callback).
    async fn authorize(&mut self, authorize_url: &str) -> String {
        let started = self
            .http
            .get(authorize_url)
            .header("cookie", self.jar())
            .send()
            .await
            .unwrap();
        assert_eq!(started.status().as_u16(), 303, "authorize: {started:?}");
        self.absorb(&started);
        let csrf = self.cookie("litellm_csrf");
        let done = self
            .http
            .post(self.url("/authorize/complete"))
            .header("cookie", self.jar())
            .header("content-type", "application/x-www-form-urlencoded")
            .body(form(&[("csrf", csrf.as_str())]))
            .send()
            .await
            .unwrap();
        assert_eq!(done.status().as_u16(), 303, "complete: {done:?}");
        done.headers()
            .get("location")
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()
    }

    /// Answers the device verification page for `user_code`.
    async fn decide_device(&mut self, user_code: &str, decision: &str) {
        let csrf = self.cookie("litellm_csrf");
        let answered = self
            .http
            .post(self.url("/authorize/device"))
            .header("cookie", self.jar())
            .header("content-type", "application/x-www-form-urlencoded")
            .body(form(&[
                ("csrf", csrf.as_str()),
                ("user_code", user_code),
                ("decision", decision),
            ]))
            .send()
            .await
            .unwrap();
        assert_eq!(answered.status().as_u16(), 200, "device: {answered:?}");
    }
}

fn anonymous_client(gateway: &Gateway) -> Client {
    ClientBuilder::new(gateway.base.clone()).build().unwrap()
}

async fn discover(gateway: &Gateway) -> (Client, CliAuthDiscovery) {
    let client = anonymous_client(gateway);
    let discovery = oauth::discover(&client).await.unwrap();
    (client, discovery)
}

/// The browser login of `litellm login`: the user signs in and approves the request.
async fn login_pkce(gateway: &Gateway) -> StoredCredentials {
    let (client, discovery) = discover(gateway).await;
    let base = gateway.base.clone();
    let show = move |authorize_url: &str| {
        let authorize_url = authorize_url.to_owned();
        let base = base.clone();
        tokio::spawn(async move {
            let mut browser = Browser::new(&base);
            browser.sign_in().await;
            let callback = browser.authorize(&authorize_url).await;
            browser.http.get(callback).send().await.unwrap();
        });
    };
    tokio::time::timeout(
        FLOW_TIMEOUT,
        oauth::login_loopback(&client, &gateway.base, &discovery, &show),
    )
    .await
    .expect("the login finished in time")
    .unwrap()
}

/// The device login of `litellm login --device`: the user enters the code on another machine.
async fn login_device(gateway: &Gateway) -> StoredCredentials {
    let (client, discovery) = discover(gateway).await;
    let base = gateway.base.clone();
    let show = move |start: &DeviceStart| {
        let user_code = start.user_code.clone();
        let base = base.clone();
        tokio::spawn(async move {
            let mut browser = Browser::new(&base);
            browser.sign_in().await;
            browser.decide_device(&user_code, "approve").await;
        });
    };
    tokio::time::timeout(
        FLOW_TIMEOUT,
        oauth::login_device(&client, &gateway.base, &discovery, &show),
    )
    .await
    .expect("the login finished in time")
    .unwrap()
}

async fn bearer(gateway: &Gateway, method: &str, path: &str, token: &str, body: &str) -> u16 {
    let url = format!("{}{path}", gateway.base.as_str().trim_end_matches('/'));
    let client = plain_client();
    let request = match method {
        "POST" => client.post(url),
        _ => client.get(url),
    };
    request
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(body.to_owned())
        .send()
        .await
        .unwrap()
        .status()
        .as_u16()
}

async fn me_status(gateway: &Gateway, token: &str) -> u16 {
    bearer(gateway, "GET", "/admin/v1/me", token, "").await
}

/// `POST /token` with the refresh token grant: status and body.
async fn refresh_raw(gateway: &Gateway, creds: &StoredCredentials, refresh: &str) -> (u16, Value) {
    let url = format!("{}/token", gateway.base.as_str().trim_end_matches('/'));
    let response = plain_client()
        .post(url)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh),
            ("client_id", creds.client_id.as_str()),
        ]))
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = response.text().await.unwrap();
    (status, serde_json::from_str(&body).unwrap_or(Value::Null))
}

fn refresh_of(creds: &StoredCredentials) -> String {
    creds.refresh_token.as_ref().unwrap().expose().to_owned()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn pkce_login_then_whoami_then_logout_against_real_gateway() {
    let gateway = Gateway::with_authorization_server("cli_e2e_pkce").await;
    let tenancy = gateway.tenancy().await;
    let creds = login_pkce(&gateway).await;
    let access = creds.access_token.expose().to_owned();
    let refresh = refresh_of(&creds);
    let home = Home::new("cli_e2e_pkce_home");
    let store = FileStore::new(&home.config_dir());
    store.save("default", &creds).unwrap();

    let whoami = run_cli(&home, gateway.base.as_str(), &[], None, &["whoami"]).await;
    assert!(whoami.status.success(), "{}", stderr(&whoami));
    let me: Value = serde_json::from_str(&stdout(&whoami)).unwrap();
    assert_eq!(me["user_id"], json!(tenancy.user_id));
    for text in [stdout(&whoami), stderr(&whoami)] {
        assert!(!text.contains(&access) && !text.contains(&refresh));
    }

    let printed = run_cli(
        &home,
        gateway.base.as_str(),
        &[],
        None,
        &["auth", "print-token"],
    )
    .await;
    assert!(printed.status.success(), "{}", stderr(&printed));
    assert_eq!(stdout(&printed).trim(), access);
    assert!(!stdout(&printed).contains(&refresh) && !stderr(&printed).contains(&access));

    let logout = run_cli(&home, gateway.base.as_str(), &[], None, &["logout"]).await;
    assert!(logout.status.success(), "{}", stderr(&logout));
    assert!(store.load("default").unwrap().is_none());
    for text in [stdout(&logout), stderr(&logout)] {
        assert!(!text.contains(&access) && !text.contains(&refresh));
    }
    assert_eq!(
        me_status(&gateway, &access).await,
        401,
        "the logout revoked the grant, so the access token ends with it"
    );
    let (status, body) = refresh_raw(&gateway, &creds, &refresh).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (400, Some("invalid_grant"))
    );
    let after = run_cli(&home, gateway.base.as_str(), &[], None, &["whoami"]).await;
    assert_eq!(after.status.code(), Some(3), "{}", stderr(&after));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn device_flow_against_real_gateway() {
    let gateway = Gateway::with_authorization_server("cli_e2e_device").await;
    let tenancy = gateway.tenancy().await;
    let creds = login_device(&gateway).await;
    let access = creds.access_token.expose();
    assert_eq!(me_status(&gateway, access).await, 200);
    let home = Home::new("cli_e2e_device_home");
    FileStore::new(&home.config_dir())
        .save("default", &creds)
        .unwrap();
    let whoami = run_cli(&home, gateway.base.as_str(), &[], None, &["whoami"]).await;
    assert!(whoami.status.success(), "{}", stderr(&whoami));
    let me: Value = serde_json::from_str(&stdout(&whoami)).unwrap();
    assert_eq!(me["user_id"], json!(tenancy.user_id));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn refresh_token_reuse_revokes_whole_family() {
    let gateway = Gateway::with_authorization_server("cli_e2e_reuse").await;
    gateway.tenancy().await;
    let creds = login_pkce(&gateway).await;
    let first = refresh_of(&creds);
    let (status, rotated) = refresh_raw(&gateway, &creds, &first).await;
    assert_eq!(status, 200, "{rotated}");
    let second_access = rotated["access_token"].as_str().unwrap().to_owned();
    let second = rotated["refresh_token"].as_str().unwrap().to_owned();
    assert_ne!(first, second, "the refresh token rotates");
    assert_eq!(me_status(&gateway, &second_access).await, 200);

    // The retired token is presented again: a leak, so the whole family ends.
    let (status, body) = refresh_raw(&gateway, &creds, &first).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (400, Some("invalid_grant"))
    );
    let (status, body) = refresh_raw(&gateway, &creds, &second).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (400, Some("invalid_grant")),
        "the token the reuse did not touch ended with its family"
    );
    assert_eq!(me_status(&gateway, &second_access).await, 401);
    assert_eq!(me_status(&gateway, creds.access_token.expose()).await, 401);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn disabled_user_cannot_refresh_and_all_grants_fail() {
    let gateway = Gateway::with_authorization_server("cli_e2e_disabled").await;
    let tenancy = gateway.tenancy().await;
    // The gateway keeps its last platform administrator: another one is made first.
    let (status, second) = gateway
        .master(
            "POST",
            "/admin/v1/users",
            &json!({"email": "second-admin@example.test", "platform_role": "platform_admin"}),
        )
        .await;
    assert_eq!(status, 201, "{second}");
    let pkce = login_pkce(&gateway).await;
    let device = login_device(&gateway).await;
    for creds in [&pkce, &device] {
        assert_eq!(me_status(&gateway, creds.access_token.expose()).await, 200);
    }

    let (status, blocked) = gateway
        .master(
            "POST",
            &format!("/admin/v1/users/{}/block", tenancy.user_id),
            &json!({}),
        )
        .await;
    assert_eq!(status, 200, "{blocked}");

    for creds in [&pkce, &device] {
        assert_eq!(
            me_status(&gateway, creds.access_token.expose()).await,
            401,
            "the access token of a disabled user"
        );
        let (status, body) = refresh_raw(&gateway, creds, &refresh_of(creds)).await;
        assert_eq!(
            (status, body["error"].as_str()),
            (400, Some("invalid_grant")),
            "the refresh token of a disabled user"
        );
    }
    let mut browser = Browser::new(&gateway.base);
    assert_ne!(
        browser.try_sign_in(ADMIN_EMAIL, ADMIN_PASSWORD).await,
        200,
        "a disabled user cannot sign in to approve a new login"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cli_token_cannot_call_inference() {
    let gateway = Gateway::with_authorization_server("cli_e2e_inference").await;
    gateway.tenancy().await;
    let creds = login_pkce(&gateway).await;
    let access = creds.access_token.expose();
    assert_eq!(me_status(&gateway, access).await, 200);
    let chat = json!({"model": "any", "messages": [{"role": "user", "content": "hi"}]});
    for path in ["/v1/chat/completions", "/v1/models"] {
        let status = bearer(
            &gateway,
            if path == "/v1/models" { "GET" } else { "POST" },
            path,
            access,
            &chat.to_string(),
        )
        .await;
        assert!(
            matches!(status, 401 | 403),
            "{path} answered {status} to a CLI token"
        );
    }
}
