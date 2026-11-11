//! The device authorization grant, the refresh-token grant and the Copilot token exchange of
//! plan P5 Task 16. The loopback server's replies are written here and claim nothing about any
//! provider's bytes; the cases check the requests this repository builds and how it reads the
//! answers (live cases skip, E-LIVE-1).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

use litellm_infra_cloud_auth::device_flow::{
    CopilotExchangeError, CopilotTokenExchange, DeviceFlow, DeviceFlowError, OauthTokenExchange,
    PollOutcome,
};
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_http::{Egress, UrlPolicy};
use litellm_ports::credentials::{
    OauthExchangeError, OauthExchangeRequest, OauthExchanger, OauthFlow,
};
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::json;
use url::Url;

use crate::infra_providers::wire::{http as clients, loopback};

const DEVICE_CODE: &str = "dev-code-0123456789abcdef";
const USER_CODE: &str = "WDJB-MJHT";
const GITHUB_TOKEN: &str = "gho_refresh_token_0123456789";
const BODY_MARKER: &str = "BODYMARKER-9f8e7d6c";

fn local() -> TokenEgress {
    TokenEgress::new(clients(), loopback(), Egress::Direct)
}

fn url(server: &RecordingServer, path: &str) -> Url {
    Url::parse(&format!("{}{path}", server.base_url())).unwrap()
}

fn form(request: &Recorded) -> BTreeMap<String, String> {
    url::form_urlencoded::parse(&request.body)
        .into_owned()
        .collect()
}

fn flow(server: &RecordingServer) -> DeviceFlow {
    DeviceFlow::new(
        local(),
        url(server, "/device"),
        url(server, "/token"),
        "client-1".to_owned(),
        vec!["read".to_owned(), "write".to_owned()],
    )
    .unwrap()
}

fn started(interval: u64, expires_in: u64) -> Reply {
    Reply::json(
        200,
        &json!({
            "device_code": DEVICE_CODE,
            "user_code": USER_CODE,
            "verification_uri": "https://login.acme.test/device",
            "interval": interval,
            "expires_in": expires_in,
        }),
    )
}

fn pending() -> Reply {
    Reply::json(400, &json!({ "error": "authorization_pending" }))
}

#[derive(Default)]
struct Sleeps(Mutex<Vec<Duration>>);

impl Sleeps {
    async fn sleep(&self, wait: Duration) {
        self.0.lock().unwrap().push(wait);
    }

    fn seen(&self) -> Vec<Duration> {
        self.0.lock().unwrap().clone()
    }
}

fn secs(seconds: &[u64]) -> Vec<Duration> {
    seconds.iter().map(|s| Duration::from_secs(*s)).collect()
}

#[tokio::test]
async fn start_posts_the_client_and_scopes_and_reads_the_challenge() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(7, 600));

    let challenge = flow(&server).start().await.unwrap();

    assert_eq!(challenge.interval, Duration::from_secs(7));
    assert_eq!(challenge.expires_in, Duration::from_secs(600));
    assert_eq!(challenge.user_code().expose(), USER_CODE);
    assert_eq!(
        challenge.verification_uri.as_str(),
        "https://login.acme.test/device"
    );
    let requests = server.requests();
    assert_eq!(requests[0].path, "/device");
    assert_eq!(
        form(&requests[0]),
        BTreeMap::from([
            ("client_id".to_owned(), "client-1".to_owned()),
            ("scope".to_owned(), "read write".to_owned()),
        ])
    );
}

#[tokio::test]
async fn device_flow_polling_honours_interval_and_slow_down() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(7, 600));
    server.queue(pending());
    server.queue(Reply::json(400, &json!({ "error": "slow_down" })));
    server.queue(pending());
    server.queue(Reply::json(
        200,
        &json!({ "access_token": "at", "refresh_token": "rt-1" }),
    ));
    let flow = flow(&server);
    let challenge = flow.start().await.unwrap();
    let sleeps = Sleeps::default();

    let granted = flow
        .await_grant(&challenge, |wait| sleeps.sleep(wait))
        .await
        .unwrap();

    assert_eq!(granted.0.expose(), "rt-1");
    assert_eq!(sleeps.seen(), secs(&[7, 7, 12, 12]));
    let polls: Vec<_> = server.requests().into_iter().skip(1).collect();
    assert_eq!(polls.len(), 4);
    assert_eq!(
        form(&polls[0]),
        BTreeMap::from([
            (
                "grant_type".to_owned(),
                "urn:ietf:params:oauth:grant-type:device_code".to_owned()
            ),
            ("device_code".to_owned(), DEVICE_CODE.to_owned()),
            ("client_id".to_owned(), "client-1".to_owned()),
        ])
    );
}

#[tokio::test]
async fn device_flow_stops_at_expiry() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(5, 15));
    for _ in 0..3 {
        server.queue(pending());
    }
    let flow = flow(&server);
    let challenge = flow.start().await.unwrap();
    let sleeps = Sleeps::default();

    let outcome = flow
        .await_grant(&challenge, |wait| sleeps.sleep(wait))
        .await;

    assert!(matches!(outcome, Err(DeviceFlowError::Expired)));
    assert_eq!(sleeps.seen(), secs(&[5, 5, 5]));
    assert_eq!(server.requests().len(), 4);
}

#[tokio::test]
async fn a_refused_or_expired_code_ends_the_flow_at_once() {
    for (error, expected) in [
        ("access_denied", PollOutcome::Denied),
        ("expired_token", PollOutcome::Expired),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(started(5, 600));
        server.queue(Reply::json(400, &json!({ "error": error })));
        let flow = flow(&server);
        let challenge = flow.start().await.unwrap();

        assert_eq!(flow.poll(&challenge).await.unwrap(), expected);
    }
}

#[tokio::test]
async fn a_provider_without_refresh_tokens_grants_its_access_token() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(5, 600));
    server.queue(Reply::json(
        200,
        &json!({ "access_token": GITHUB_TOKEN, "token_type": "bearer" }),
    ));
    let flow = flow(&server);
    let challenge = flow.start().await.unwrap();

    let PollOutcome::Granted(token) = flow.poll(&challenge).await.unwrap() else {
        panic!("not granted");
    };

    assert_eq!(token.0.expose(), GITHUB_TOKEN);
}

#[tokio::test]
async fn an_error_in_a_200_answer_is_read_like_one_in_a_400() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(5, 600));
    server.queue(Reply::json(
        200,
        &json!({ "error": "authorization_pending" }),
    ));
    let flow = flow(&server);
    let challenge = flow.start().await.unwrap();

    assert_eq!(flow.poll(&challenge).await.unwrap(), PollOutcome::Pending);
}

#[tokio::test]
async fn an_unknown_error_or_an_unreadable_answer_fails_the_poll() {
    for reply in [
        Reply::json(400, &json!({ "error": BODY_MARKER })),
        Reply::bytes("text/html", BODY_MARKER.as_bytes()),
        Reply::json(500, &json!({})),
        Reply::json(200, &json!({ "access_token": "" })),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(started(5, 600));
        server.queue(reply);
        let flow = flow(&server);
        let challenge = flow.start().await.unwrap();

        let error = flow.poll(&challenge).await.unwrap_err();

        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(BODY_MARKER), "{shown}");
    }
}

#[tokio::test]
async fn user_code_and_device_code_never_reach_logs_or_debug() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(5, 600));
    server.queue(Reply::json(500, &json!({ "echo": DEVICE_CODE })));
    let flow = flow(&server);
    let challenge = flow.start().await.unwrap();
    let error = flow.poll(&challenge).await.unwrap_err();

    let shown = format!("{challenge:?} {flow:?} {error} {error:?}");

    for secret in [DEVICE_CODE, USER_CODE, "127.0.0.1"] {
        assert!(!shown.contains(secret), "{secret} leaked: {shown}");
    }
}

#[tokio::test]
async fn verification_uri_goes_through_url_policy() {
    for refused in [
        "javascript:alert(1)",
        "ftp://login.acme.test/device",
        "https://user:pw@login.acme.test/device",
        "not a url",
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(
            200,
            &json!({
                "device_code": DEVICE_CODE,
                "user_code": USER_CODE,
                "verification_uri": refused,
            }),
        ));

        assert!(flow(&server).start().await.is_err(), "{refused}");
    }
}

#[tokio::test]
async fn a_device_flow_cannot_be_aimed_at_a_private_endpoint() {
    let public = TokenEgress::new(clients(), UrlPolicy::public_only(), Egress::Direct);
    for endpoint in ["https://127.0.0.1/device", "http://login.acme.test/device"] {
        let built = DeviceFlow::new(
            public.clone(),
            Url::parse(endpoint).unwrap(),
            Url::parse("https://login.acme.test/token").unwrap(),
            "c".to_owned(),
            Vec::new(),
        );
        assert!(built.is_err(), "{endpoint}");
    }
}

fn copilot(server: &RecordingServer) -> CopilotTokenExchange {
    CopilotTokenExchange::new(local(), url(server, "/copilot")).unwrap()
}

#[tokio::test]
async fn copilot_token_exchange_reads_the_token_and_its_expiry_and_never_logs_either_token() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({ "token": "tid=copilot-token", "expires_at": 1_900_000_000 }),
    ));
    let exchange = copilot(&server);

    let token = exchange
        .exchange(&SecretValue::new(GITHUB_TOKEN))
        .await
        .unwrap();

    assert_eq!(token.token.expose(), "tid=copilot-token");
    assert_eq!(
        token.expires_at,
        Some(jiff::Timestamp::from_second(1_900_000_000).unwrap())
    );
    let request = &server.requests()[0];
    assert_eq!(request.method, "GET");
    assert_eq!(
        request.header("authorization"),
        Some(format!("token {GITHUB_TOKEN}").as_str())
    );
    let shown = format!("{token:?} {exchange:?}");
    for secret in [GITHUB_TOKEN, "tid=copilot-token"] {
        assert!(!shown.contains(secret), "{secret} leaked: {shown}");
    }
}

#[tokio::test]
async fn copilot_rejects_a_dead_github_token_and_reports_other_failures() {
    for status in [401, 403, 404] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(status, &json!({ "message": BODY_MARKER })));
        let outcome = copilot(&server)
            .exchange(&SecretValue::new(GITHUB_TOKEN))
            .await;
        assert!(
            matches!(outcome, Err(CopilotExchangeError::Rejected)),
            "{status}"
        );
    }
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(502, &json!({ "message": BODY_MARKER })));
    let outcome = copilot(&server)
        .exchange(&SecretValue::new(GITHUB_TOKEN))
        .await;
    let Err(CopilotExchangeError::Failed(error)) = outcome else {
        panic!("not a failure");
    };
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(BODY_MARKER) && !shown.contains(GITHUB_TOKEN));
}

fn exchanger(server: &RecordingServer) -> OauthTokenExchange {
    OauthTokenExchange::new(local(), copilot(server))
}

fn request(server: &RecordingServer, flow: OauthFlow) -> OauthExchangeRequest {
    OauthExchangeRequest {
        flow,
        token_endpoint: url(server, "/token"),
        client_id: "client-1".to_owned(),
        scopes: vec!["read".to_owned()],
        refresh_token: SecretValue::new("rt-old"),
    }
}

#[tokio::test]
async fn the_refresh_grant_sends_the_refresh_token_and_reports_a_rotation() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({ "access_token": "at-1", "expires_in": 3600, "refresh_token": "rt-new" }),
    ));
    let before = jiff::Timestamp::now();

    let exchange = exchanger(&server)
        .exchange(&request(&server, OauthFlow::Standard))
        .await
        .unwrap();

    assert_eq!(exchange.access_token.expose(), "at-1");
    assert_eq!(exchange.rotated_refresh_token.unwrap().expose(), "rt-new");
    let expires_at = exchange.expires_at.unwrap();
    assert!(expires_at >= before + Duration::from_secs(3599));
    assert!(expires_at <= jiff::Timestamp::now() + Duration::from_secs(3601));
    assert_eq!(
        form(&server.requests()[0]),
        BTreeMap::from([
            ("grant_type".to_owned(), "refresh_token".to_owned()),
            ("refresh_token".to_owned(), "rt-old".to_owned()),
            ("client_id".to_owned(), "client-1".to_owned()),
            ("scope".to_owned(), "read".to_owned()),
        ])
    );
}

#[tokio::test]
async fn an_answer_without_a_new_refresh_token_keeps_the_old_one() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({ "access_token": "at-1" })));

    let exchange = exchanger(&server)
        .exchange(&request(&server, OauthFlow::Standard))
        .await
        .unwrap();

    assert!(exchange.rotated_refresh_token.is_none());
}

#[tokio::test]
async fn invalid_grant_is_the_only_answer_that_means_the_token_is_dead() {
    for reply in [
        Reply::json(400, &json!({ "error": "invalid_grant" })),
        Reply::json(200, &json!({ "error": "invalid_grant" })),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(reply);
        let outcome = exchanger(&server)
            .exchange(&request(&server, OauthFlow::Standard))
            .await;
        assert_eq!(outcome.unwrap_err(), OauthExchangeError::InvalidGrant);
    }
    for reply in [
        Reply::json(400, &json!({ "error": "temporarily_unavailable" })),
        Reply::json(500, &json!({ "error": BODY_MARKER })),
        Reply::bytes("text/html", BODY_MARKER.as_bytes()),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(reply);
        let error = exchanger(&server)
            .exchange(&request(&server, OauthFlow::Standard))
            .await
            .unwrap_err();
        let OauthExchangeError::Unavailable(text) = &error else {
            panic!("{error:?}");
        };
        assert!(
            !text.contains(BODY_MARKER) && !text.contains("rt-old"),
            "{text}"
        );
    }
}

#[tokio::test]
async fn the_copilot_flow_exchanges_the_stored_github_token_and_never_rotates_it() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({ "token": "tid=short-lived", "expires_at": 1_900_000_000 }),
    ));

    let exchange = exchanger(&server)
        .exchange(&request(&server, OauthFlow::GithubCopilot))
        .await
        .unwrap();

    assert_eq!(exchange.access_token.expose(), "tid=short-lived");
    assert!(exchange.rotated_refresh_token.is_none());
    assert_eq!(server.requests()[0].path, "/copilot");
    assert_eq!(
        server.requests()[0].header("authorization"),
        Some("token rt-old")
    );

    let dead = RecordingServer::start().await.unwrap();
    dead.queue(Reply::json(401, &json!({})));
    let outcome = exchanger(&dead)
        .exchange(&request(&dead, OauthFlow::GithubCopilot))
        .await;
    assert_eq!(outcome.unwrap_err(), OauthExchangeError::InvalidGrant);
}

async fn challenge_for(interval: u64, expires_in: u64) -> (Duration, Duration) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(started(interval, expires_in));
    let challenge = flow(&server).start().await.unwrap();
    (challenge.interval, challenge.expires_in)
}

#[tokio::test]
async fn a_poll_interval_is_kept_within_one_to_sixty_seconds() {
    assert_eq!(challenge_for(0, 600).await.0, Duration::from_secs(1));
    assert_eq!(challenge_for(3600, 600).await.0, Duration::from_secs(60));
}

#[tokio::test]
async fn a_device_code_lifetime_is_capped_at_thirty_minutes() {
    assert_eq!(challenge_for(5, 99_999).await.1, Duration::from_secs(1800));
}

#[tokio::test]
async fn a_zero_device_code_lifetime_falls_back_to_the_default() {
    assert_eq!(challenge_for(5, 0).await.1, Duration::from_secs(900));
}

#[tokio::test]
async fn an_access_token_lifetime_the_provider_names_is_capped_at_a_day() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({ "access_token": "at-1", "expires_in": 31_536_000 }),
    ));
    let before = jiff::Timestamp::now();

    let exchange = exchanger(&server)
        .exchange(&request(&server, OauthFlow::Standard))
        .await
        .unwrap();

    let expires_at = exchange.expires_at.unwrap();
    assert!(expires_at <= jiff::Timestamp::now() + Duration::from_secs(86_401));
    assert!(expires_at >= before + Duration::from_secs(86_399));
}
