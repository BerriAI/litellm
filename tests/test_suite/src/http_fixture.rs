//! Local HTTP server for outbound-client tests. It serves fixed bytes and a redirect only to
//! prove whether a connection arrived; it never imitates a provider response.

use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::http::{StatusCode, header};
use axum::routing::get;
use axum::serve::ListenerExt;
use litellm_infra_http::{Lookup, NameResolver};

use crate::SupportError;

/// Length of the `/big` response body.
pub const BIG_BODY_LEN: usize = 2048;

/// A loopback HTTP/1 server counting accepted TCP connections.
///
/// Routes: `/` → `200 ok`; `/big` → `BIG_BODY_LEN` bytes; `/redirect` → `302` to the
/// location given at start.
#[derive(Debug)]
pub struct HttpFixture {
    addr: SocketAddr,
    connections: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl HttpFixture {
    /// Binds `127.0.0.1:0` and serves until dropped.
    pub async fn start(redirect_to: Option<String>) -> Result<Self, SupportError> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let connections = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&connections);
        let location = redirect_to.unwrap_or_else(|| "/".to_owned());
        let app = Router::new()
            .route("/", get(|| async { "ok" }))
            .route("/big", get(|| async { vec![b'x'; BIG_BODY_LEN] }))
            .route(
                "/redirect",
                get(move || async move { (StatusCode::FOUND, [(header::LOCATION, location)]) }),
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
