use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::http_fixture::{CHUNK_COUNT, HttpFixture, chunk};

fn client() -> OutboundClient {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    HttpClients::new(HttpConfig::default())
        .unwrap()
        .client(
            PoolKey {
                purpose: "test".to_owned(),
                origin: "http://127.0.0.1:0".to_owned(),
                tls: TlsProfile::Default,
                credential: None,
            },
            UrlPolicy::with_allowed(vec![net]),
        )
        .unwrap()
}

async fn proxy_to(fixture: &HttpFixture, fault: Fault) -> FaultProxy {
    let target = format!("127.0.0.1:{}", fixture.port()).parse().unwrap();
    FaultProxy::start(target, fault).await.unwrap()
}

fn get(proxy: &FaultProxy, path: &str) -> http::Request<Bytes> {
    http::Request::get(format!("http://{}{path}", proxy.addr()))
        .body(Bytes::new())
        .unwrap()
}

#[tokio::test]
async fn fault_proxy_cuts_after_frames() {
    let fixture = HttpFixture::start(None).await.unwrap();
    fixture.release_chunks(CHUNK_COUNT);
    let proxy = proxy_to(&fixture, Fault::CutAfterFrames(2)).await;
    let resp = client().send(get(&proxy, "/chunks")).await.unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
    let mut body = Box::pin(resp.into_stream());
    let mut received = BytesMut::new();
    let ending = loop {
        match body.next().await {
            Some(Ok(bytes)) => received.extend_from_slice(&bytes),
            Some(Err(err)) => break Some(err),
            None => break None,
        }
    };
    let expected: Vec<u8> = [chunk(0), chunk(1)].concat();
    assert_eq!(received.as_ref(), expected.as_slice());
    assert!(ending.is_some(), "a cut chunked body must end in an error");
}

#[tokio::test]
async fn capture_then_reset_records_body() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let proxy = proxy_to(&fixture, Fault::CaptureThenReset).await;
    let body = r#"{"model":"m","messages":[]}"#;
    let req = http::Request::post(format!("http://{}/v1/chat/completions", proxy.addr()))
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Bytes::from_static(body.as_bytes()))
        .unwrap();
    assert!(client().send(req).await.is_err());
    let captured = proxy.captured_requests();
    assert_eq!(captured.len(), 1);
    let text = String::from_utf8(captured[0].to_vec()).unwrap();
    assert!(
        text.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
        "{text}"
    );
    assert!(text.ends_with(&format!("\r\n\r\n{body}")), "{text}");
    assert_eq!(fixture.connections(), 0);
}

#[tokio::test]
async fn reset_on_connect_fails_the_request() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let proxy = proxy_to(&fixture, Fault::ResetOnConnect).await;
    assert!(client().send(get(&proxy, "/")).await.is_err());
    assert_eq!(fixture.connections(), 0);
}

#[tokio::test]
async fn delay_first_byte_holds_the_response() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let delay = Duration::from_millis(300);
    let proxy = proxy_to(&fixture, Fault::DelayFirstByte(delay)).await;
    let started = Instant::now();
    let resp = client().send(get(&proxy, "/")).await.unwrap();
    assert!(started.elapsed() >= delay);
    assert_eq!(
        resp.bytes_limited(64).await.unwrap(),
        Bytes::from_static(b"ok")
    );
}
