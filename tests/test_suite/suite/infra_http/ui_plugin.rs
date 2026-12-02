//! The egress of the UI plugin proxy over a local server: the answer and the body come through, a
//! redirect is returned and never followed, a private address is refused before any connection,
//! and an answer over the cap is refused whole.

use std::time::Duration;

use bytes::Bytes;
use ipnet::IpNet;
use litellm_infra_http::ui_plugin::HttpPluginUpstream;
use litellm_infra_http::{ClientTimeouts, HttpClients, HttpConfig, UrlPolicy};
use litellm_ports::ui_plugins::{PluginUpstream, UpstreamCall, UpstreamFault};
use litellm_test_suite::http_fixture::{BIG_BODY_LEN, HttpFixture};
use litellm_util::secret::SecretValue;
use url::Url;

fn loopback() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn upstream(policy: UrlPolicy, max_response_bytes: usize) -> HttpPluginUpstream {
    HttpPluginUpstream::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        policy,
        ClientTimeouts {
            connect: Duration::from_secs(5),
            total: Some(Duration::from_secs(10)),
        },
        max_response_bytes,
    )
}

fn call(server: &HttpFixture, method: &str, path: &str, body: &'static [u8]) -> UpstreamCall {
    UpstreamCall {
        method: method.to_owned(),
        url: Url::parse(&format!("http://127.0.0.1:{}{path}", server.port())).unwrap(),
        headers: vec![("x-plugin-trace".to_owned(), "t".to_owned())],
        bearer: Some(SecretValue::new("plugin-key".to_owned())),
        body: Bytes::from_static(body),
    }
}

#[tokio::test]
async fn the_plugins_answer_and_the_sent_body_come_through() {
    let server = HttpFixture::start(None).await.unwrap();
    let egress = upstream(loopback(), 1 << 20);
    let echoed = egress
        .call(call(&server, "POST", "/echo", b"payload"))
        .await
        .unwrap();
    assert_eq!(echoed.status, 200);
    assert_eq!(echoed.body, Bytes::from_static(b"payload"));
    let home = egress.call(call(&server, "GET", "/", b"")).await.unwrap();
    assert_eq!(home.body, Bytes::from_static(b"ok"));
}

#[tokio::test]
async fn a_redirect_is_returned_and_never_followed() {
    let elsewhere = HttpFixture::start(None).await.unwrap();
    let server = HttpFixture::start(Some(format!("http://127.0.0.1:{}/", elsewhere.port())))
        .await
        .unwrap();
    let reply = upstream(loopback(), 1 << 20)
        .call(call(&server, "GET", "/redirect", b""))
        .await
        .unwrap();
    assert_eq!(reply.status, 302);
    assert!(reply.headers.iter().any(|(name, _)| name == "location"));
    assert_eq!(
        elsewhere.connections(),
        0,
        "the redirect target was never contacted"
    );
}

#[tokio::test]
async fn a_private_address_is_refused_before_any_connection() {
    let server = HttpFixture::start(None).await.unwrap();
    let error = upstream(UrlPolicy::public_only(), 1 << 20)
        .call(call(&server, "GET", "/", b""))
        .await
        .unwrap_err();
    assert_eq!(error, UpstreamFault::Refused);
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn an_answer_over_the_cap_is_refused_whole() {
    let server = HttpFixture::start(None).await.unwrap();
    let egress = upstream(loopback(), BIG_BODY_LEN - 1);
    assert_eq!(
        egress
            .call(call(&server, "GET", "/big", b""))
            .await
            .unwrap_err(),
        UpstreamFault::TooLarge
    );
    let fits = upstream(loopback(), BIG_BODY_LEN);
    assert_eq!(
        fits.call(call(&server, "GET", "/big", b""))
            .await
            .unwrap()
            .body
            .len(),
        BIG_BODY_LEN
    );
}
