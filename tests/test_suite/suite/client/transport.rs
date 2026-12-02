use litellm_client::{ClientBuilder, ClientError};
use url::Url;

fn build(url: &str) -> Result<(), ClientError> {
    ClientBuilder::new(Url::parse(url).unwrap())
        .build()
        .map(|_| ())
}

// The host decision reads the literal in the URL only. `example.test` and
// `localhost.evil.test` are refused without any name lookup: the check has no resolver to call.
#[test]
fn plain_http_to_non_loopback_is_refused() {
    assert!(matches!(
        build("http://example.test"),
        Err(ClientError::InsecureTransport { host }) if host == "example.test"
    ));
    assert!(matches!(
        build("http://localhost.evil.test:1"),
        Err(ClientError::InsecureTransport { .. })
    ));
    assert!(matches!(
        build("http://10.0.0.5:4000"),
        Err(ClientError::InsecureTransport { .. })
    ));
    for allowed in [
        "http://127.0.0.1:1",
        "http://127.0.0.2:1",
        "http://[::1]:1",
        "http://localhost:1",
        "https://gateway.example.test",
    ] {
        assert!(build(allowed).is_ok(), "{allowed} must build");
    }
}

#[tokio::test]
async fn a_path_that_leaves_the_origin_is_refused_before_any_request() {
    let client = ClientBuilder::new(Url::parse("http://127.0.0.1:1").unwrap())
        .build()
        .unwrap();
    let result: Result<serde_json::Value, ClientError> = client
        .request_json(
            http::Method::GET,
            "//evil.test/x",
            None::<&()>,
            &litellm_client::WriteOptions::default(),
        )
        .await;
    assert!(matches!(result, Err(ClientError::InvalidPath(_))));
}
