//! Local HTTP server for outbound-client tests. It serves fixed bytes and a redirect only to
//! prove whether a connection arrived; it never imitates a provider response.

use std::collections::HashMap;
use std::convert::Infallible;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, Method, Request, StatusCode, header};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use bytes::Bytes;
use futures_util::stream;
use ipnet::IpNet;
use litellm_infra_http::{
    HttpClients, HttpConfig, Lookup, NameResolver, PoolKey, TlsProfile, UrlPolicy,
};
use tokio::sync::Semaphore;

use crate::SupportError;
use crate::browser::exchange;

/// Length of the `/big` response body.
pub const BIG_BODY_LEN: usize = 2048;

/// Number of chunks the `/chunks` response carries.
pub const CHUNK_COUNT: usize = 4;

/// The `i`-th chunk of `/chunks`.
pub fn chunk(i: usize) -> Bytes {
    Bytes::from(format!("chunk-{i}\n"))
}

/// An HTTP/1 server counting accepted TCP connections.
///
/// Routes: `/` → `200 ok`; `/host` → the request's `Host` header; `/big` → `BIG_BODY_LEN`
/// bytes; `POST /echo` → the request body; `/redirect` → `302` to the location given at start; `/chunks` → a chunked body of `CHUNK_COUNT` chunks, each sent only
/// after `release_chunks` allowed it.
#[derive(Debug)]
pub struct HttpFixture {
    addr: SocketAddr,
    connections: Arc<AtomicUsize>,
    chunk_gate: Arc<Semaphore>,
    task: tokio::task::JoinHandle<()>,
}

impl HttpFixture {
    /// Binds `127.0.0.1:0` and serves until dropped.
    pub async fn start(redirect_to: Option<String>) -> Result<Self, SupportError> {
        Self::start_on(IpAddr::V4(Ipv4Addr::LOCALHOST), redirect_to).await
    }

    /// Binds `ip:0` and serves until dropped.
    pub async fn start_on(ip: IpAddr, redirect_to: Option<String>) -> Result<Self, SupportError> {
        let listener = tokio::net::TcpListener::bind((ip, 0)).await?;
        let addr = listener.local_addr()?;
        let connections = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&connections);
        let location = redirect_to.unwrap_or_else(|| "/".to_owned());
        let chunk_gate = Arc::new(Semaphore::new(0));
        let gate = Arc::clone(&chunk_gate);
        let app = Router::new()
            .route("/", get(|| async { "ok" }))
            .route(
                "/host",
                get(|headers: HeaderMap| async move {
                    headers
                        .get(header::HOST)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default()
                        .to_owned()
                }),
            )
            .route("/echo", post(|body: Bytes| async move { body }))
            .route(
                "/set-cookie",
                get(|| async {
                    (
                        [
                            (header::SET_COOKIE, "sid=resp-secret-eee555"),
                            (
                                HeaderName::from_static("anthropic-organization-id"),
                                "resp-org-secret-fff666",
                            ),
                        ],
                        "ok",
                    )
                }),
            )
            .route("/big", get(|| async { vec![b'x'; BIG_BODY_LEN] }))
            .route(
                "/redirect",
                get(move || async move { (StatusCode::FOUND, [(header::LOCATION, location)]) }),
            )
            .route(
                "/chunks",
                get(move || {
                    let gate = Arc::clone(&gate);
                    async move { chunked(gate) }
                }),
            );
        let listener = listener.tap_io(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("http fixture stopped: {err}");
            }
        });
        Ok(Self {
            addr,
            connections,
            chunk_gate,
            task,
        })
    }

    /// Listening port.
    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    /// TCP connections accepted so far.
    pub fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    /// Lets `/chunks` send `n` more chunks.
    pub fn release_chunks(&self, n: usize) {
        self.chunk_gate.add_permits(n);
    }
}

/// Each chunk waits for one permit of `gate`.
fn chunked(gate: Arc<Semaphore>) -> Body {
    Body::from_stream(stream::unfold(0, move |i| {
        let gate = Arc::clone(&gate);
        async move {
            if i >= CHUNK_COUNT {
                return None;
            }
            gate.acquire().await.ok()?.forget();
            Some((Ok::<_, Infallible>(chunk(i)), i + 1))
        }
    }))
}

impl Drop for HttpFixture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Resolver answering from a fixed table (unknown names fail), standing in for DNS so tests
/// control which addresses a name resolves to.
#[derive(Debug, Clone, Default)]
pub struct StaticResolver {
    answers: HashMap<String, Vec<IpAddr>>,
}

impl StaticResolver {
    /// Table of `(name, addresses)`.
    pub fn new(entries: &[(&str, &[IpAddr])]) -> Self {
        let answers = entries
            .iter()
            .map(|(name, ips)| ((*name).to_owned(), ips.to_vec()))
            .collect();
        Self { answers }
    }
}

impl NameResolver for StaticResolver {
    fn lookup(&self, host: &str) -> Lookup {
        let answer = self.answers.get(host).cloned().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("no answer for {host}"))
        });
        Box::pin(async move { answer })
    }
}

/// Generates a self-signed RSA certificate and PKCS#8 key with the `openssl` CLI into `dir`,
/// returning `(certificate PEM, key PEM)`.
pub fn generate_identity(dir: &Path, name: &str) -> Result<(Vec<u8>, String), SupportError> {
    let cert = dir.join(format!("{name}.crt"));
    let key = dir.join(format!("{name}.key"));
    let output = Command::new("openssl")
        .args([
            "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
        ])
        .arg("-subj")
        .arg(format!("/CN={name}"))
        .arg("-keyout")
        .arg(&key)
        .arg("-out")
        .arg(&cert)
        .output()?;
    if !output.status.success() {
        return Err(SupportError::Command(format!(
            "openssl req failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok((std::fs::read(cert)?, std::fs::read_to_string(key)?))
}

/// What a [`LocalHttp`] request got back: the status, the headers and the whole body.
#[derive(Debug)]
pub struct LocalReply {
    pub status: u16,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl LocalReply {
    /// The body as text; bytes that are not UTF-8 are replaced.
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// The value of the header `name`, when it is present and text.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|value| value.to_str().ok())
    }
}

/// A client for the gateway under test, which runs on this host: it reaches the loopback
/// addresses and no other internal network, follows no redirect and reads every reply to the end.
#[derive(Clone)]
pub struct LocalHttp {
    clients: HttpClients,
}

impl LocalHttp {
    /// A client whose requests give up after `timeout`.
    pub fn new(timeout: Duration) -> Result<LocalHttp, SupportError> {
        let clients = HttpClients::new(HttpConfig {
            request_timeout: timeout,
            ..HttpConfig::default()
        })?;
        Ok(LocalHttp { clients })
    }

    /// One GET of `url` with `headers`.
    pub async fn get(
        &self,
        url: &str,
        headers: &[(&str, &str)],
    ) -> Result<LocalReply, SupportError> {
        self.send(Method::GET, url, headers, Bytes::new()).await
    }

    /// One POST of `body` to `url` with `headers`.
    pub async fn post(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        body: impl Into<Bytes>,
    ) -> Result<LocalReply, SupportError> {
        self.send(Method::POST, url, headers, body.into()).await
    }

    /// One request of `method`.
    pub async fn send(
        &self,
        method: Method,
        url: &str,
        headers: &[(&str, &str)],
        body: impl Into<Bytes>,
    ) -> Result<LocalReply, SupportError> {
        let target = url::Url::parse(url)?;
        let origin = PoolKey::origin_of(&target)
            .ok_or_else(|| SupportError::Fixture(format!("`{url}` has no host or port")))?;
        let loopback = vec![
            IpNet::from(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            IpNet::from(IpAddr::V6(Ipv6Addr::LOCALHOST)),
        ];
        let client = self.clients.client(
            PoolKey {
                purpose: "test-local".to_owned(),
                origin,
                tls: TlsProfile::Default,
                credential: None,
            },
            UrlPolicy::with_allowed(loopback),
        )?;
        let mut builder = Request::builder().method(method).uri(url);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let request = builder
            .body(body.into())
            .map_err(|error| SupportError::Fixture(format!("request to `{url}`: {error}")))?;
        let (status, headers, body) = exchange(&client, request).await?;
        Ok(LocalReply {
            status: status.as_u16(),
            headers,
            body,
        })
    }
}
