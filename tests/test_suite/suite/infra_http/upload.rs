//! The streaming request body of the outbound client: a large upload goes through with bounded
//! buffering, a body over its cap aborts the upstream request, and a cancelled upload is cut. The
//! upstream is a raw TCP server that reads slowly and counts what reached it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_infra_http::{
    HttpClients, HttpConfig, HttpError, PoolKey, TlsProfile, UploadBody, UrlPolicy,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

const CHUNK: usize = 64 * 1024;
const MIB: u64 = 1024 * 1024;
const TERMINATOR: &[u8] = b"0\r\n\r\n";

#[derive(Default)]
struct Seen {
    produced: AtomicU64,
    consumed: AtomicU64,
    peak: AtomicU64,
    complete: AtomicBool,
    cut: AtomicBool,
}

async fn upstream(seen: Arc<Seen>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/upload", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 256 * 1024];
        let mut tail: Vec<u8> = Vec::new();
        loop {
            let read = socket.read(&mut buf).await.unwrap_or(0);
            if read == 0 {
                seen.cut.store(true, Ordering::SeqCst);
                return;
            }
            let consumed = seen
                .consumed
                .fetch_add(u64::try_from(read).unwrap(), Ordering::SeqCst)
                + u64::try_from(read).unwrap();
            let held = seen
                .produced
                .load(Ordering::SeqCst)
                .saturating_sub(consumed);
            seen.peak.fetch_max(held, Ordering::SeqCst);
            tail.extend_from_slice(&buf[..read]);
            if tail.len() > 16 {
                tail.drain(..tail.len() - 16);
            }
            if tail.ends_with(TERMINATOR) {
                seen.complete.store(true, Ordering::SeqCst);
                if socket
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok")
                    .await
                    .is_err()
                {
                    tracing::debug!("upload_test_peer_closed_before_the_answer");
                }
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    });
    url
}

fn source(
    seen: Arc<Seen>,
    chunks: u64,
    cancel_after: Option<(u64, CancellationToken)>,
) -> litellm_infra_http::UploadSource {
    futures_util::stream::unfold(0u64, move |at| {
        let seen = Arc::clone(&seen);
        let cancel_after = cancel_after.clone();
        async move {
            if at == chunks {
                return None;
            }
            if let Some((when, token)) = &cancel_after
                && at == *when
            {
                token.cancel();
            }
            seen.produced.fetch_add(CHUNK as u64, Ordering::SeqCst);
            Some((Ok(Bytes::from(vec![7u8; CHUNK])), at + 1))
        }
    })
    .boxed()
}

fn send(
    url: &str,
    body: UploadBody,
) -> impl std::future::Future<Output = Result<http::StatusCode, HttpError>> {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let client = clients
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
    let request = http::Request::post(url).body(body).unwrap();
    async move {
        client
            .send_stream(request)
            .await
            .map(|response| response.status)
    }
}

async fn settled(seen: &Seen) {
    for _ in 0..200 {
        if seen.complete.load(Ordering::SeqCst) || seen.cut.load(Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("the upstream saw neither the end nor a cut");
}

#[tokio::test]
async fn a_large_upload_streams_with_bounded_buffering() {
    let seen = Arc::new(Seen::default());
    let url = upstream(Arc::clone(&seen)).await;
    let chunks = 128 * MIB / CHUNK as u64;
    let body = UploadBody::new(
        source(Arc::clone(&seen), chunks, None),
        1024 * MIB,
        CancellationToken::new(),
    );
    let status = send(&url, body).await.unwrap();
    assert_eq!(status, 200);
    settled(&seen).await;
    assert!(seen.complete.load(Ordering::SeqCst));
    assert!(seen.consumed.load(Ordering::SeqCst) >= 128 * MIB);
    let peak = seen.peak.load(Ordering::SeqCst);
    assert!(peak < 32 * MIB, "{peak} bytes were in flight at once");
}

#[tokio::test]
async fn an_upload_over_its_cap_aborts_the_upstream_request() {
    let seen = Arc::new(Seen::default());
    let url = upstream(Arc::clone(&seen)).await;
    let chunks = 128 * MIB / CHUNK as u64;
    let body = UploadBody::new(
        source(Arc::clone(&seen), chunks, None),
        4 * MIB,
        CancellationToken::new(),
    );
    let error = send(&url, body).await.unwrap_err();
    assert!(
        matches!(error, HttpError::BodyTooLarge { max } if u64::try_from(max).unwrap() == 4 * MIB),
        "{error:?}"
    );
    settled(&seen).await;
    assert!(
        seen.cut.load(Ordering::SeqCst),
        "the upstream request was cut"
    );
    assert!(!seen.complete.load(Ordering::SeqCst));
    assert!(
        seen.produced.load(Ordering::SeqCst) < 40 * MIB,
        "the source was not drained"
    );
}

#[tokio::test]
async fn a_cancelled_upload_cuts_the_upstream_request() {
    let seen = Arc::new(Seen::default());
    let url = upstream(Arc::clone(&seen)).await;
    let chunks = 128 * MIB / CHUNK as u64;
    let cancel = CancellationToken::new();
    let body = UploadBody::new(
        source(Arc::clone(&seen), chunks, Some((20, cancel.clone()))),
        1024 * MIB,
        cancel,
    );
    let error = send(&url, body).await.unwrap_err();
    assert!(matches!(error, HttpError::Transport(_)), "{error:?}");
    settled(&seen).await;
    assert!(seen.cut.load(Ordering::SeqCst));
    assert!(!seen.complete.load(Ordering::SeqCst));
}
