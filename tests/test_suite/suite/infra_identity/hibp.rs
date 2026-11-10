//! The HIBP range lookup against a loopback endpoint: what leaves the process and how the
//! response is read (plan Task 18, D14).

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::http::{HeaderMap, StatusCode, Uri};
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::HibpClient;
use litellm_ports::identity::{BreachedPasswords, IdpError};
use litellm_util::secret::SecretValue;

/// SHA-1 of `password`: `5BAA6` + `1E4C9B93F3F0682250B6CF8331B7EE68FD8`.
const PREFIX: &str = "5BAA6";
const SUFFIX: &str = "1E4C9B93F3F0682250B6CF8331B7EE68FD8";

type Seen = Arc<Mutex<Vec<(String, Option<String>)>>>;

struct Stub {
    addr: SocketAddr,
    seen: Seen,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Stub {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn stub(status: StatusCode, body: String) -> Stub {
    let seen = Seen::default();
    let log = Arc::clone(&seen);
    let app = Router::new().fallback(move |uri: Uri, headers: HeaderMap| {
        let log = Arc::clone(&log);
        let body = body.clone();
        async move {
            let padding = headers
                .get("add-padding")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            log.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((uri.path().to_owned(), padding));
            (status, body)
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    Stub { addr, seen, task }
}

fn client(stub: &Stub) -> HibpClient {
    let loopback: IpNet = "127.0.0.0/8".parse().unwrap();
    HibpClient::with_endpoint(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        format!("http://{}/range/", stub.addr),
        UrlPolicy::with_allowed(vec![loopback]),
    )
}

fn rows(lines: &[&str]) -> String {
    lines.join("\r\n")
}

#[tokio::test]
async fn only_the_hash_prefix_is_sent_and_a_listed_suffix_is_breached() {
    let body = rows(&[
        "0018A45C4D1DEF81644B54AB7F969B88D65:0",
        &format!("{SUFFIX}:3861493"),
        "011053FD0102E94D6AE2F8B83D76FAF94F6:7",
    ]);
    let server = stub(StatusCode::OK, body).await;
    let hibp = client(&server);

    assert_eq!(
        hibp.is_breached(&SecretValue::new("password")).await,
        Ok(true)
    );

    let seen = server
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(
        seen,
        vec![(format!("/range/{PREFIX}"), Some("true".to_owned()))],
        "one request, five hex digits of the hash, padding requested"
    );
}

#[tokio::test]
async fn padding_rows_with_count_zero_are_not_a_breach() {
    let body = rows(&[
        "0018A45C4D1DEF81644B54AB7F969B88D65:2",
        &format!("{SUFFIX}:0"),
    ]);
    let server = stub(StatusCode::OK, body).await;
    assert_eq!(
        client(&server)
            .is_breached(&SecretValue::new("password"))
            .await,
        Ok(false)
    );
}

#[tokio::test]
async fn a_suffix_that_is_not_listed_is_not_a_breach() {
    let server = stub(
        StatusCode::OK,
        rows(&["0018A45C4D1DEF81644B54AB7F969B88D65:2"]),
    )
    .await;
    assert_eq!(
        client(&server)
            .is_breached(&SecretValue::new("password"))
            .await,
        Ok(false)
    );
}

#[tokio::test]
async fn an_unsuccessful_answer_or_unreachable_service_is_unavailable() {
    let server = stub(StatusCode::SERVICE_UNAVAILABLE, String::new()).await;
    assert_eq!(
        client(&server)
            .is_breached(&SecretValue::new("password"))
            .await,
        Err(IdpError::Unavailable)
    );
    let refused = client(&server);
    drop(server);
    assert_eq!(
        refused.is_breached(&SecretValue::new("password")).await,
        Err(IdpError::Unavailable)
    );
}

#[tokio::test]
async fn the_public_client_refuses_loopback_endpoints() {
    let server = stub(StatusCode::OK, rows(&[&format!("{SUFFIX}:5")])).await;
    let public = HibpClient::with_endpoint(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        format!("http://{}/range/", server.addr),
        UrlPolicy::public_only(),
    );
    assert_eq!(
        public.is_breached(&SecretValue::new("password")).await,
        Err(IdpError::Unavailable)
    );
    assert!(
        server
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    );
}
