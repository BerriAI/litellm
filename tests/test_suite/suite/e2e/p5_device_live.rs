//! Personal-connection OAuth device flow against the real providers (plan P5 Task 16, E-LIVE-1;
//! the deployment-level xAI OAuth case went with ruling 47 of 2026-12-05). Each case runs the
//! device flow the management API drives (`PersonalConnector::flow`), prints the user code for a
//! person to confirm in a browser, polls until the grant, then turns the stored token into the
//! access token of one call (`PersonalConnector::exchange`). Without the variables a case is
//! skipped and recorded in `skipped.tsv`; the acceptance rows stay "implementing" until they run.

use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_infra_cloud_auth::device_flow::{
    COPILOT_TOKEN_URL, PersonalConnector, PersonalOrigins, PersonalSettings,
};
use litellm_infra_http::TlsProfile;
use litellm_ports::provider_connections::{AccessGrant, FlowPoll, FlowResume};
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use super::p5_token_live::{PROMPT, assert_answered, post_json, public_egress, send};

const CHATGPT: &str = "e2e::p5_device_live::chatgpt";
const GITHUB_COPILOT: &str = "e2e::p5_device_live::github_copilot";
const CHATGPT_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const GITHUB_TOKEN_URL: &str = "https://github.com/login/oauth/access_token";
/// The scope the reference asks GitHub for (`github_copilot/authenticator.py`).
const GITHUB_SCOPE: &str = "read:user";
/// The claim of a ChatGPT access token that carries the account (reference
/// `chatgpt/common_utils.py` `OPENAI_AUTH_CLAIM_KEY`).
const OPENAI_AUTH_CLAIM: &str = "https://api.openai.com/auth";
/// GitHub Copilot's chat endpoint and the headers its spec sends
/// (`infra-providers-compat/specs/github_copilot.toml`).
const COPILOT_CHAT_URL: &str = "https://api.githubcopilot.com/chat/completions";
const COPILOT_HEADERS: [(&str, &str); 5] = [
    ("copilot-integration-id", "vscode-chat"),
    ("editor-version", "vscode/1.95.0"),
    ("editor-plugin-version", "copilot-chat/0.26.7"),
    ("openai-intent", "conversation-panel"),
    ("x-github-api-version", "2025-04-01"),
];
/// What the provider's `slow_down` adds to the poll interval (RFC 8628 section 3.5).
const SLOW_DOWN_STEP: Duration = Duration::from_secs(5);

fn connector() -> PersonalConnector {
    let copilot = Url::parse(COPILOT_TOKEN_URL).unwrap();
    PersonalConnector::new(public_egress(), PersonalOrigins::new(&[], copilot).unwrap())
}

/// Runs the device flow of `provider` until a person confirms it, then exchanges the granted
/// token for the access token of one call.
async fn connect(case: &str, provider: &str, settings: PersonalSettings<'_>) -> AccessGrant {
    let connector = connector();
    let flow = connector.flow(provider, settings).unwrap();
    let start = flow.start().await.unwrap();
    eprintln!(
        "{case}: open {} and enter the code {}",
        start.verification_uri, start.user_code
    );
    let resume = FlowResume {
        device_code: start.device_code.clone(),
        verification_uri: start.verification_uri.clone(),
        interval_s: start.interval_s,
        expires_in_s: start.expires_in_s,
    };
    let deadline = Instant::now() + Duration::from_secs(start.expires_in_s);
    let mut interval = Duration::from_secs(start.interval_s.max(1));
    let granted = loop {
        assert!(
            Instant::now() < deadline,
            "{case}: the user code expired unconfirmed"
        );
        tokio::time::sleep(interval).await;
        match flow.poll(&resume).await.unwrap() {
            FlowPoll::Pending => {}
            FlowPoll::SlowDown => interval += SLOW_DOWN_STEP,
            FlowPoll::Granted { token, .. } => break token,
            other => panic!("{case}: the device flow ended without a grant: {other:?}"),
        }
    };
    connector
        .exchange(provider, settings, &start.host, &granted)
        .await
        .unwrap()
}

/// The claims of a JWT's payload segment.
fn jwt_claims(token: &SecretValue) -> Value {
    let payload = token.expose().split('.').nth(1).unwrap_or_default();
    let bytes = URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .unwrap_or_default();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

#[tokio::test]
async fn chatgpt() {
    let Some(env) = live::require(CHATGPT, &["LITELLM_TEST_CHATGPT_DEVICE_CLIENT_ID"]).unwrap()
    else {
        return;
    };
    let token_endpoint = Url::parse(CHATGPT_TOKEN_URL).unwrap();
    let settings = PersonalSettings {
        token_endpoint: &token_endpoint,
        client_id: &env["LITELLM_TEST_CHATGPT_DEVICE_CLIENT_ID"],
        scopes: &[],
    };
    let grant = connect(CHATGPT, "chatgpt", settings).await;
    // The refresh grant answered with an access token of a ChatGPT account: the account the
    // subscription calls are made for.
    let claims = jwt_claims(&grant.access_token);
    let account = claims
        .get(OPENAI_AUTH_CLAIM)
        .and_then(|auth| auth.get("chatgpt_account_id"))
        .and_then(Value::as_str);
    assert!(
        account.is_some_and(|account| !account.is_empty()),
        "{CHATGPT}: the access token names no ChatGPT account"
    );
}

#[tokio::test]
async fn github_copilot() {
    let Some(env) = live::require(
        GITHUB_COPILOT,
        &[
            "LITELLM_TEST_GITHUB_COPILOT_CLIENT_ID",
            "LITELLM_TEST_GITHUB_COPILOT_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let token_endpoint = Url::parse(GITHUB_TOKEN_URL).unwrap();
    let scopes = [GITHUB_SCOPE.to_owned()];
    let settings = PersonalSettings {
        token_endpoint: &token_endpoint,
        client_id: &env["LITELLM_TEST_GITHUB_COPILOT_CLIENT_ID"],
        scopes: &scopes,
    };
    let grant = connect(GITHUB_COPILOT, "github_copilot", settings).await;
    let authorization = format!("Bearer {}", grant.access_token.expose());
    let mut headers = vec![("authorization", authorization.as_str())];
    headers.extend(COPILOT_HEADERS);
    let request = post_json(
        COPILOT_CHAT_URL,
        &headers,
        &json!({
            "model": env["LITELLM_TEST_GITHUB_COPILOT_MODEL"],
            "messages": [{ "role": "user", "content": PROMPT }],
            "max_tokens": 16
        }),
    );
    let (status, reply) = send(GITHUB_COPILOT, request, TlsProfile::Default).await;
    assert_answered(GITHUB_COPILOT, status, &reply, "/choices/0/message/content");
}
