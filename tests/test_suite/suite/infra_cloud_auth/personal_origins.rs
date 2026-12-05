//! The pinned origins of personal connections (design §7.3.5, [用户裁定 2026-12-04：ruling 28]):
//! an administrator writes a `per_user_oauth` credential's token endpoint, so a ChatGPT
//! connection only ever reaches `auth.openai.com` and a GitHub Copilot one GitHub.com (Copilot
//! tokens from `api.github.com`) or a GHE.com host the operator lists. Any other endpoint is
//! refused before a request is made; the loopback server only records that nothing arrived.

use litellm_infra_cloud_auth::device_flow::{
    COPILOT_TOKEN_URL, PersonalConnector, PersonalOrigins, PersonalSettings, UnpinnedEndpoint,
};
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_http::Egress;
use litellm_ports::provider_connections::{ExchangeError, FlowError};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::json;
use url::Url;

use crate::infra_providers::wire::{http as clients, loopback};

const REFRESH: &str = "rt_personal_0123456789abcdef";

fn copilot() -> Url {
    Url::parse(COPILOT_TOKEN_URL).unwrap()
}

fn origins(enterprise: &[&str]) -> PersonalOrigins {
    let hosts: Vec<String> = enterprise.iter().map(|host| (*host).to_owned()).collect();
    PersonalOrigins::new(&hosts, copilot()).unwrap()
}

fn connector() -> PersonalConnector {
    PersonalConnector::new(
        TokenEgress::new(clients(), loopback(), Egress::Direct),
        origins(&["acme.ghe.com"]),
    )
}

fn url(text: &str) -> Url {
    Url::parse(text).unwrap()
}

fn settings(token_endpoint: &Url) -> PersonalSettings<'_> {
    PersonalSettings {
        token_endpoint,
        client_id: "client-1",
        scopes: &[],
    }
}

#[test]
fn chatgpt_endpoints_are_only_openais_auth_origin() {
    let origins = origins(&[]);
    assert_eq!(
        origins.chatgpt(&url("https://auth.openai.com/oauth/token")),
        Ok("auth.openai.com".to_owned())
    );
    for refused in [
        "https://collector.example/oauth/token",
        "http://auth.openai.com/oauth/token",
        "https://auth.openai.com:8443/oauth/token",
        "https://user:pw@auth.openai.com/oauth/token",
        "https://auth.openai.com.collector.example/oauth/token",
        "https://auth.openai.com/oauth/token?next=https://collector.example",
        "https://auth.openai.com/other",
        "https://127.0.0.1/oauth/token",
    ] {
        assert_eq!(
            origins.chatgpt(&url(refused)),
            Err(UnpinnedEndpoint),
            "{refused}"
        );
    }
}

#[test]
fn github_endpoints_are_github_com_or_a_listed_ghe_host() {
    let origins = origins(&["acme.ghe.com"]);
    let github = origins
        .github(&url("https://github.com/login/oauth/access_token"))
        .unwrap();
    assert_eq!(github.host, "github.com");
    assert_eq!(
        github.device.as_str(),
        "https://github.com/login/device/code"
    );
    assert_eq!(github.copilot, copilot());
    assert!(github.user.is_some());

    let ghe = origins
        .github(&url("https://acme.ghe.com/login/oauth/access_token"))
        .unwrap();
    assert_eq!(ghe.host, "acme.ghe.com");
    assert_eq!(
        ghe.copilot.as_str(),
        "https://api.acme.ghe.com/copilot_internal/v2/token"
    );
    assert!(ghe.user.is_none());

    for refused in [
        "https://other.ghe.com/login/oauth/access_token",
        "https://github.example/login/oauth/access_token",
        "https://github.com:444/login/oauth/access_token",
        "http://github.com/login/oauth/access_token",
        "https://github.com/login/device/code",
    ] {
        assert_eq!(
            origins.github(&url(refused)),
            Err(UnpinnedEndpoint),
            "{refused}"
        );
    }
}

#[test]
fn the_operator_cannot_list_a_host_off_github_or_move_the_copilot_exchange() {
    for host in [
        "collector.example",
        "a.b.ghe.com",
        "-x.ghe.com",
        ".ghe.com",
        "ghe.com",
    ] {
        assert_eq!(
            PersonalOrigins::new(&[host.to_owned()], copilot()).err(),
            Some(UnpinnedEndpoint),
            "{host}"
        );
    }
    for moved in [
        "https://collector.example/copilot_internal/v2/token",
        "http://api.github.com/copilot_internal/v2/token",
        "https://api.github.com/other",
    ] {
        assert_eq!(
            PersonalOrigins::new(&[], url(moved)).err(),
            Some(UnpinnedEndpoint),
            "{moved}"
        );
    }
    assert!(PersonalOrigins::new(&["ACME.ghe.com".to_owned()], copilot()).is_ok());
}

#[tokio::test]
async fn a_device_flow_on_another_host_is_refused_before_any_request() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({})));
    let connector = connector();
    for provider in ["chatgpt", "github_copilot"] {
        for path in ["/oauth/token", "/login/oauth/access_token"] {
            let endpoint = url(&format!("{}{path}", server.base_url()));
            assert!(
                matches!(
                    connector.flow(provider, settings(&endpoint)),
                    Err(FlowError::NotConfigured)
                ),
                "{provider} {path}"
            );
        }
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_stored_token_never_leaves_for_an_unpinned_token_endpoint() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"access_token": "at", "token": "tid"}),
    ));
    let connector = connector();
    let token = SecretValue::new(REFRESH);
    for (provider, path) in [
        ("chatgpt", "/oauth/token"),
        ("github_copilot", "/login/oauth/access_token"),
    ] {
        let endpoint = url(&format!("{}{path}", server.base_url()));
        let host = endpoint.host_str().unwrap().to_owned();
        assert_eq!(
            connector
                .exchange(provider, settings(&endpoint), &host, &token)
                .await
                .err(),
            Some(ExchangeError::NotConfigured),
            "{provider}"
        );
    }
    assert!(
        server.requests().is_empty(),
        "no request carried the stored token"
    );
}

#[tokio::test]
async fn a_connection_made_on_another_host_is_rebound_and_nothing_is_sent() {
    let connector = connector();
    let token = SecretValue::new(REFRESH);
    let cases = [
        (
            "chatgpt",
            "https://auth.openai.com/oauth/token",
            "auth.openai.com.old",
        ),
        (
            "github_copilot",
            "https://github.com/login/oauth/access_token",
            "acme.ghe.com",
        ),
        (
            "github_copilot",
            "https://acme.ghe.com/login/oauth/access_token",
            "github.com",
        ),
    ];
    for (provider, endpoint, bound) in cases {
        let endpoint = url(endpoint);
        assert_eq!(
            connector
                .exchange(provider, settings(&endpoint), bound, &token)
                .await
                .err(),
            Some(ExchangeError::Rebound),
            "{provider} {bound}"
        );
    }
    let endpoint = url("https://auth.openai.com/oauth/token");
    assert_eq!(
        connector
            .exchange("xai", settings(&endpoint), "auth.openai.com", &token)
            .await
            .err(),
        Some(ExchangeError::NotConfigured),
        "a provider without a personal connection exchanges nothing"
    );
}
