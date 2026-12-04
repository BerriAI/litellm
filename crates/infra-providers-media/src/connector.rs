//! The TCP connector of the gRPC channel. tonic's default connector resolves names itself and
//! would reach any address; this one applies the deployment's `UrlPolicy` to the URI and to every
//! address the host resolves to, and connects only to an address that passed (the same rules as
//! the HTTP transport and the WebSocket dialer). Any refusal fails the connection closed.

use std::future::Future;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use http::Uri;
use hyper_util::rt::TokioIo;
use litellm_infra_http::{NameResolver, PolicyViolation, UrlPolicy};
use tokio::net::TcpStream;
use tower_service::Service;
use url::{Host, Url};

type BoxError = Box<dyn std::error::Error + Send + Sync>;
type Connecting = Pin<Box<dyn Future<Output = Result<TokioIo<TcpStream>, BoxError>> + Send>>;

#[derive(Clone)]
pub struct PolicyConnector {
    resolver: Arc<dyn NameResolver>,
    policy: UrlPolicy,
    connect_timeout: Duration,
}

impl PolicyConnector {
    pub fn new(
        resolver: Arc<dyn NameResolver>,
        policy: UrlPolicy,
        connect_timeout: Duration,
    ) -> PolicyConnector {
        PolicyConnector {
            resolver,
            policy,
            connect_timeout,
        }
    }

    /// The addresses of `url`'s host, every one checked against the policy.
    async fn addresses(&self, url: &Url) -> Result<Vec<IpAddr>, BoxError> {
        match url.host() {
            Some(Host::Ipv4(ip)) => Ok(vec![IpAddr::V4(ip)]),
            Some(Host::Ipv6(ip)) => Ok(vec![IpAddr::V6(ip)]),
            Some(Host::Domain(name)) => {
                let ips = self.resolver.lookup(name).await?;
                if ips.is_empty() {
                    return Err(PolicyViolation::NoAddresses.into());
                }
                for ip in &ips {
                    self.policy.check_ip(*ip)?;
                }
                Ok(ips)
            }
            None => Err(io::Error::new(io::ErrorKind::InvalidInput, "uri has no host").into()),
        }
    }

    async fn connect(&self, uri: Uri) -> Result<TokioIo<TcpStream>, BoxError> {
        let url = Url::parse(&uri.to_string())
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        self.policy.check_url(&url)?;
        let port = url
            .port_or_known_default()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "uri has no port"))?;
        let ips = self.addresses(&url).await?;
        let mut last: BoxError = io::Error::other("no address to connect to").into();
        for ip in ips {
            let attempt = tokio::time::timeout(
                self.connect_timeout,
                TcpStream::connect(SocketAddr::new(ip, port)),
            )
            .await;
            match attempt {
                Ok(Ok(stream)) => {
                    if stream.set_nodelay(true).is_err() {
                        tracing::debug!(event = "riva_connector_nodelay_unavailable");
                    }
                    return Ok(TokioIo::new(stream));
                }
                Ok(Err(error)) => last = error.into(),
                Err(elapsed) => last = elapsed.into(),
            }
        }
        Err(last)
    }
}

impl Service<Uri> for PolicyConnector {
    type Response = TokioIo<TcpStream>;
    type Error = BoxError;
    type Future = Connecting;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), BoxError>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, uri: Uri) -> Connecting {
        let connector = self.clone();
        Box::pin(async move { connector.connect(uri).await })
    }
}
