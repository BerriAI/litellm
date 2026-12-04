use std::sync::{Arc, Mutex};
use std::time::Duration;

use litellm_cli::oauth::device::{PollStep, next_step};
use litellm_cli::oauth::pkce::{Verifier, challenge_s256};
use litellm_cli::oauth::{
    AuthError, CliAuthDiscovery, aggregate_resource, check_discovery, login_device, login_loopback,
    parse_callback, refresh,
};
use litellm_cli::store::{CredentialStore, FileStore, StoredCredentials};
use litellm_test_suite::http_fixture::LocalHttp;
use litellm_util::secret::SecretValue;
use url::Url;

use super::Home;
use crate::client::fixture::{Reply, Script};

// RFC 7636 appendix B (checked 2026-12-02): this verifier has this S256 challenge.
#[test]
fn pkce_challenge_matches_rfc7636_vector() {
    let verifier = Verifier::from_text("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk");
    assert_eq!(
        challenge_s256(&verifier),
        "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    );
    assert_ne!(Verifier::generate().as_str(), Verifier::generate().as_str());
}

fn state() -> SecretValue {
    SecretValue::new("the-state")
}

#[test]
fn callback_accepts_the_code_only_with_the_right_state_and_path() {
    let good = "GET /callback?code=abc&state=the-state HTTP/1.1\r\nHost: x\r\n\r\n";
    assert_eq!(parse_callback(good, &state()).unwrap().expose(), "abc");
    let wrong_state = "GET /callback?code=abc&state=other HTTP/1.1\r\n\r\n";
    assert!(matches!(
        parse_callback(wrong_state, &state()),
        Err(AuthError::Callback(_))
    ));
    let no_state = "GET /callback?code=abc HTTP/1.1\r\n\r\n";
    assert!(parse_callback(no_state, &state()).is_err());
    let other_path = "GET /favicon.ico HTTP/1.1\r\n\r\n";
    assert!(matches!(
        parse_callback(other_path, &state()),
        Err(AuthError::UnexpectedPath)
    ));
    let denied = "GET /callback?error=access_denied&state=the-state HTTP/1.1\r\n\r\n";
    assert!(matches!(
        parse_callback(denied, &state()),
        Err(AuthError::Denied)
    ));
    let post = "POST /callback?code=abc&state=the-state HTTP/1.1\r\n\r\n";
    assert!(parse_callback(post, &state()).is_err());
}

fn discovery(methods: &[&str], version: u32) -> CliAuthDiscovery {
    CliAuthDiscovery {
        contract_version: version,
        issuer: "http://127.0.0.1".into(),
        authorization_endpoint: "http://127.0.0.1/authorize".into(),
        token_endpoint: "http://127.0.0.1/token".into(),
        device_authorization_endpoint: "http://127.0.0.1/oauth/device_authorization".into(),
        revocation_endpoint: "http://127.0.0.1/revoke".into(),
        code_challenge_methods_supported: methods.iter().map(|m| (*m).to_owned()).collect(),
    }
}

#[test]
fn discovery_without_s256_is_refused() {
    assert!(check_discovery(&discovery(&["S256"], 1)).is_ok());
    assert!(check_discovery(&discovery(&["plain"], 1)).is_err());
    assert!(check_discovery(&discovery(&[], 1)).is_err());
    assert!(check_discovery(&discovery(&["S256"], 2)).is_err());
}

#[test]
fn device_flow_handles_pending_slow_down_expired_and_denied() {
    let five = Duration::from_secs(5);
    assert_eq!(
        next_step("authorization_pending", five),
        PollStep::Wait(five)
    );
    assert_eq!(
        next_step("slow_down", five),
        PollStep::Wait(Duration::from_secs(10))
    );
    assert_eq!(next_step("expired_token", five), PollStep::Expired);
    assert_eq!(next_step("access_denied", five), PollStep::Denied);
    assert_eq!(next_step("invalid_client", five), PollStep::Fail);
}

#[test]
fn endpoints_on_another_origin_are_refused() {
    let base = Url::parse("http://127.0.0.1:4000").unwrap();
    assert_eq!(
        litellm_cli::oauth::endpoint_path(&base, "http://127.0.0.1:4000/token").unwrap(),
        "/token"
    );
    assert!(litellm_cli::oauth::endpoint_path(&base, "http://127.0.0.1:4001/token").is_err());
    assert!(litellm_cli::oauth::endpoint_path(&base, "https://evil.test/token").is_err());
}

fn gateway_discovery(origin: &str) -> CliAuthDiscovery {
    let mut found = discovery(&["S256"], 1);
    found.issuer = origin.to_owned();
    found.authorization_endpoint = format!("{origin}/authorize");
    found.token_endpoint = format!("{origin}/token");
    found.device_authorization_endpoint = format!("{origin}/oauth/device_authorization");
    found.revocation_endpoint = format!("{origin}/revoke");
    found
}

// The gateway side is a scripted HTTP peer that answers the OAuth wire format; the browser is
// played by an HTTP client that follows the redirect_uri of the authorization URL.
async fn login_with_browser(
    state_override: Option<&str>,
) -> (
    Result<StoredCredentials, AuthError>,
    Vec<String>,
    Option<String>,
) {
    let script = Script::start(|seen| match seen.target.as_str() {
        "/register" => Reply::json(201, r#"{"client_id":"cid-1"}"#),
        "/token" => Reply::json(
            200,
            r#"{"access_token":"at-1","refresh_token":"rt-1","expires_in":3600}"#,
        ),
        _ => Reply::json(404, "{}"),
    })
    .await;
    let base = script.url();
    let origin = base.as_str().trim_end_matches('/').to_owned();
    let client = script.client();
    let seen_url: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&seen_url);
    let state_override = state_override.map(str::to_owned);
    let show = move |url: &str| {
        *slot.lock().unwrap() = Some(url.to_owned());
        let url = url.to_owned();
        let state_override = state_override.clone();
        tokio::spawn(async move {
            let parsed = Url::parse(&url).unwrap();
            let pairs: std::collections::BTreeMap<_, _> =
                parsed.query_pairs().into_owned().collect();
            let state = state_override.unwrap_or_else(|| pairs["state"].clone());
            let callback = format!("{}?code=the-code&state={state}", pairs["redirect_uri"]);
            let browser = LocalHttp::new(Duration::from_secs(30)).unwrap();
            if let Err(error) = browser.get(&callback, &[]).await {
                eprintln!("test browser: {error}");
            }
        });
    };
    let result = login_loopback(&client, &base, &gateway_discovery(&origin), &show).await;
    let authorize_url = seen_url.lock().unwrap().clone();
    let bodies = script
        .seen()
        .iter()
        .map(|s| String::from_utf8_lossy(&s.body).into_owned())
        .collect();
    (result, bodies, authorize_url)
}

#[tokio::test]
async fn loopback_login_exchanges_the_code_with_the_verifier() {
    let (result, bodies, _) = login_with_browser(None).await;
    let creds = result.unwrap();
    assert_eq!(creds.access_token.expose(), "at-1");
    let token_request = bodies
        .iter()
        .find(|b| b.contains("grant_type=authorization_code"))
        .unwrap();
    assert!(token_request.contains("code=the-code") && token_request.contains("code_verifier="));
}

#[tokio::test]
async fn loopback_callback_rejects_wrong_state_and_the_login_fails() {
    let (result, bodies, _) = login_with_browser(Some("forged")).await;
    assert!(matches!(result, Err(AuthError::Callback(_))));
    assert!(
        !bodies
            .iter()
            .any(|b| b.contains("grant_type=authorization_code"))
    );
}

fn saved_creds(home: &Home) -> (FileStore, StoredCredentials) {
    let store = FileStore::new(&home.config_dir());
    let creds = StoredCredentials {
        client_id: "cid-1".into(),
        access_token: SecretValue::new("old-at"),
        refresh_token: Some(SecretValue::new("old-rt")),
        expires_at: 1,
        subject: "u1".into(),
    };
    store.save("default", &creds).unwrap();
    (store, creds)
}

#[tokio::test]
async fn refresh_persists_rotated_token_before_use() {
    let script = Script::start(|_| {
        Reply::json(
            200,
            r#"{"access_token":"new-at","refresh_token":"new-rt","expires_in":3600}"#,
        )
    })
    .await;
    let home = Home::new("cli_refresh_rotates");
    let (store, creds) = saved_creds(&home);
    let base = script.url();
    let origin = base.as_str().trim_end_matches('/').to_owned();
    let renewed = refresh(
        &script.client(),
        &base,
        &gateway_discovery(&origin),
        &store,
        "default",
        &creds,
    )
    .await
    .unwrap();
    assert_eq!(renewed.access_token.expose(), "new-at");
    let on_disk = store.load("default").unwrap().unwrap();
    assert_eq!(on_disk.refresh_token.unwrap().expose(), "new-rt");
    assert_eq!(on_disk.subject, "u1");
}

#[tokio::test]
async fn refresh_reuse_error_clears_credentials_and_exits_3() {
    let script = Script::start(|_| Reply::json(400, r#"{"error":"invalid_grant"}"#)).await;
    let home = Home::new("cli_refresh_invalid_grant");
    let (store, creds) = saved_creds(&home);
    let base = script.url();
    let origin = base.as_str().trim_end_matches('/').to_owned();
    let error = refresh(
        &script.client(),
        &base,
        &gateway_discovery(&origin),
        &store,
        "default",
        &creds,
    )
    .await
    .unwrap_err();
    assert!(matches!(error, AuthError::NotLoggedIn));
    assert!(store.load("default").unwrap().is_none());
    let cli_error = litellm_cli::exit::CliError::from(error);
    assert_eq!(cli_error.exit as u8, 3);
}

fn form_value(body: &str, key: &str) -> Option<String> {
    url::form_urlencoded::parse(body.as_bytes())
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
}

// The management API admits a CLI token only for the aggregate resource `{public_base}/mcp`
// (E-T1-6, server lane 8318a095b1), so the authorization code flow asks for it twice: in the
// authorization request and in the code exchange.
#[tokio::test]
async fn authorization_code_login_requests_the_aggregate_resource_and_admin_scopes() {
    let (result, bodies, authorize_url) = login_with_browser(None).await;
    result.unwrap();
    let authorize = Url::parse(&authorize_url.unwrap()).unwrap();
    let pairs: std::collections::BTreeMap<_, _> = authorize.query_pairs().into_owned().collect();
    let resource = pairs["resource"].clone();
    assert!(
        resource.ends_with("/mcp") && !resource.contains("//mcp"),
        "{resource}"
    );
    assert_eq!(pairs["scope"], "admin:read admin:write");
    let exchange = bodies
        .iter()
        .find(|b| b.contains("grant_type=authorization_code"))
        .unwrap();
    assert_eq!(form_value(exchange, "resource").unwrap(), resource);
}

#[tokio::test]
async fn device_login_requests_the_aggregate_resource_and_admin_scopes() {
    let script = Script::start(|seen| match seen.target.as_str() {
        "/register" => Reply::json(201, r#"{"client_id":"cid-1"}"#),
        "/oauth/device_authorization" => Reply::json(
            200,
            r#"{"device_code":"dc","user_code":"UC","verification_uri":"http://x/device","expires_in":600,"interval":0}"#,
        ),
        "/token" => Reply::json(200, r#"{"access_token":"at","expires_in":3600}"#),
        _ => Reply::json(404, "{}"),
    })
    .await;
    let base = script.url();
    let origin = base.as_str().trim_end_matches('/').to_owned();
    let found = gateway_discovery(&origin);
    login_device(&script.client(), &base, &found, &|_| {})
        .await
        .unwrap();
    let start = script
        .seen()
        .into_iter()
        .find(|s| s.target == "/oauth/device_authorization")
        .unwrap();
    let body = String::from_utf8(start.body).unwrap();
    assert_eq!(
        form_value(&body, "resource").unwrap(),
        aggregate_resource(&found)
    );
    assert_eq!(
        form_value(&body, "scope").unwrap(),
        "admin:read admin:write"
    );
}

#[test]
fn the_aggregate_resource_is_the_issuer_with_the_mcp_path() {
    let mut found = discovery(&["S256"], 1);
    found.issuer = "https://gw.example.test/".into();
    assert_eq!(aggregate_resource(&found), "https://gw.example.test/mcp");
}
