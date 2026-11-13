//! The transport of the dedicated metrics port (design §8.9, plan D2, D30): an accept loop that
//! serves one router over HTTP/1.1 and HTTP/2, optionally behind TLS (rustls). The routes and the
//! bearer check live in `litellm-api-http`; this module only moves bytes and never sees a token.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use hyper_util::server::graceful::{GracefulShutdown, Watcher};
use hyper_util::service::TowerToHyperService;
use litellm_util::secret::SecretValue;
use rustls::ServerConfig;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use tokio_util::sync::CancellationToken;

const ACCEPT_BACKOFF: Duration = Duration::from_millis(100);

/// Why the TLS material of the metrics port was refused. No variant carries PEM text.
#[derive(Debug, thiserror::Error)]
pub enum TlsError {
    #[error("the certificate is not a PEM certificate chain")]
    Certificate,
    #[error("the private key is not a PEM private key")]
    PrivateKey,
    #[error("the certificate and the private key cannot be used together")]
    Unusable,
}

/// A TLS acceptor built from a PEM certificate chain and a PEM private key.
#[derive(Clone)]
pub struct MetricsTls(TlsAcceptor);

impl MetricsTls {
    pub fn from_pem(cert_pem: &SecretValue, key_pem: &SecretValue) -> Result<MetricsTls, TlsError> {
        let chain = CertificateDer::pem_slice_iter(cert_pem.expose().as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| TlsError::Certificate)?;
        if chain.is_empty() {
            return Err(TlsError::Certificate);
        }
        let key = PrivateKeyDer::from_pem_slice(key_pem.expose().as_bytes())
            .map_err(|_| TlsError::PrivateKey)?;
        let config =
            ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .map_err(|_| TlsError::Unusable)?
                .with_no_client_auth()
                .with_single_cert(chain, key)
                .map_err(|_| TlsError::Unusable)?;
        Ok(MetricsTls(TlsAcceptor::from(Arc::new(config))))
    }
}

/// Timeouts of the accept loop.
#[derive(Debug, Clone, Copy)]
pub struct ServeConfig {
    /// Longest a connection may take to finish its TLS handshake and to deliver a request head.
    pub header_read_timeout: Duration,
    /// How long in-flight requests may finish once `stop` is cancelled.
    pub grace: Duration,
}

fn connection_builder(header_read_timeout: Duration) -> AutoBuilder<TokioExecutor> {
    let mut builder = AutoBuilder::new(TokioExecutor::new());
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(header_read_timeout);
    builder.http2().timer(TokioTimer::new());
    builder
}

/// Accepts connections until `stop`, then closes the listener and waits up to `cfg.grace` for
/// in-flight requests.
pub async fn serve(
    listener: TcpListener,
    router: Router,
    tls: Option<MetricsTls>,
    cfg: ServeConfig,
    stop: CancellationToken,
) {
    let graceful = GracefulShutdown::new();
    let builder = Arc::new(connection_builder(cfg.header_read_timeout));
    loop {
        let accepted = tokio::select! {
            () = stop.cancelled() => break,
            accepted = listener.accept() => accepted,
        };
        match accepted {
            Ok((stream, _peer)) => {
                let builder = Arc::clone(&builder);
                let router = router.clone();
                let tls = tls.clone();
                let watcher = graceful.watcher();
                tokio::spawn(async move {
                    match tls {
                        None => drive(&builder, router, stream, watcher).await,
                        Some(MetricsTls(acceptor)) => {
                            let handshake = acceptor.accept(stream);
                            match tokio::time::timeout(cfg.header_read_timeout, handshake).await {
                                Ok(Ok(secured)) => drive(&builder, router, secured, watcher).await,
                                Ok(Err(error)) => {
                                    tracing::debug!(%error, "metrics tls handshake failed");
                                }
                                Err(_) => tracing::debug!("metrics tls handshake timed out"),
                            }
                        }
                    }
                });
            }
            Err(error) => {
                tracing::warn!(%error, "metrics accept failed");
                tokio::time::sleep(ACCEPT_BACKOFF).await;
            }
        }
    }
    drop(listener);
    if tokio::time::timeout(cfg.grace, graceful.shutdown())
        .await
        .is_err()
    {
        tracing::warn!(grace = ?cfg.grace, "metrics_drain_timeout: in-flight scrapes were cut off");
    }
}

async fn drive<S>(builder: &AutoBuilder<TokioExecutor>, router: Router, stream: S, watcher: Watcher)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let connection =
        builder.serve_connection(TokioIo::new(stream), TowerToHyperService::new(router));
    if let Err(error) = watcher.watch(connection).await {
        tracing::debug!(%error, "metrics connection closed with an error");
    }
}
