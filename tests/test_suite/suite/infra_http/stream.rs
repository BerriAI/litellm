use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, PoolKey, TlsProfile, UrlPolicy};
use litellm_test_suite::http_fixture::{CHUNK_COUNT, HttpFixture, chunk};

#[tokio::test]
async fn chunks_arrive_incrementally() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    let client = HttpClients::new(HttpConfig::default())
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
        .unwrap();
    let req = http::Request::get(format!("http://127.0.0.1:{}/chunks", fixture.port()))
        .body(Bytes::new())
        .unwrap();
    let resp = client.send(req).await.unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
    let mut body = Box::pin(resp.into_stream());
    for i in 0..CHUNK_COUNT {
        fixture.release_chunks(1);
        let got = tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap_or_else(|_| panic!("chunk {i} was not readable before the next was sent"))
            .unwrap()
            .unwrap();
        assert_eq!(got, chunk(i));
    }
    assert!(body.next().await.is_none());
}
