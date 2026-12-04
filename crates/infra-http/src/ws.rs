//! The WebSocket dialer (design §8.18.5, §8.18.9): the URL policy and the address check of every
//! resolution apply, the socket connects only to an address that passed, a handshake answer that
//! is not an upgrade (a redirect included) is a failure and never followed, and the handshake
//! headers belong to the gateway.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use futures_util::{SinkExt, StreamExt};
use http::header::{HeaderName, HeaderValue};
use litellm_ports::passthrough::{
    FaultKind, SocketMessage, UpstreamFault, UpstreamScope, UpstreamSocket,
};
use litellm_ports::session::{DialRequest, SocketDialer};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_rustls::TlsConnector;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{self, Message};
use url::{Host, Url};

use crate::error::{HttpError, PolicyViolation};
use crate::policy::UrlPolicy;
use crate::resolver::NameResolver;

const ALWAYS_OURS: [&str; 3] = ["host", "connection", "upgrade"];
const OURS_PREFIX: &str = "sec-websocket-";
const SUBPROTOCOL: &str = "sec-websocket-protocol";

pub struct HttpSocketDialer {
    resolver: Arc<dyn NameResolver>,
    global_policy: UrlPolicy,
    connect_timeout: Duration,
    tls: Arc<rustls::ClientConfig>,
    proxy_required: bool,
}

impl HttpSocketDialer {
    /// `global_policy` is the allowed-networks policy of the gateway-wide endpoints; an
    /// organization's endpoint always follows the public-only policy. A WebSocket connects
    /// directly, so with `proxy_required` a gateway-wide endpoint is refused instead of
    /// bypassing the proxy the operator put in the way.
    pub fn new(
        resolver: Arc<dyn NameResolver>,
        global_policy: UrlPolicy,
        connect_timeout: Duration,
        proxy_required: bool,
    ) -> Result<HttpSocketDialer, HttpError> {
        Ok(HttpSocketDialer {
            resolver,
            global_policy,
            connect_timeout,
            tls: Arc::new(tls_config()?),
            proxy_required,
        })
    }
}

/// The TLS client configuration of a socket the gateway dials itself: the platform's root
/// certificates with full certificate and host name verification.
pub fn tls_config() -> Result<rustls::ClientConfig, HttpError> {
    let loaded = rustls_native_certs::load_native_certs();
    let mut roots = rustls::RootCertStore::empty();
    let (added, _) = roots.add_parsable_certificates(loaded.certs);
    if added == 0 {
        tracing::warn!(event = "socket_dialer_no_platform_roots");
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|error| HttpError::Tls(error.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(config)
}

fn before_send(kind: FaultKind) -> UpstreamFault {
    UpstreamFault { kind, sent: false }
}

fn after_send(kind: FaultKind) -> UpstreamFault {
    UpstreamFault { kind, sent: true }
}

fn ws_fault(error: &tungstenite::Error) -> UpstreamFault {
    match error {
        tungstenite::Error::Url(_) => before_send(FaultKind::Request),
        tungstenite::Error::Http(_)
        | tungstenite::Error::HttpFormat(_)
        | tungstenite::Error::Protocol(_) => after_send(FaultKind::Request),
        _ => after_send(FaultKind::Transport),
    }
}

fn http_scheme(url: &Url) -> Result<Url, UpstreamFault> {
    let scheme = match url.scheme() {
        "ws" => "http",
        "wss" => "https",
        _ => return Err(before_send(FaultKind::Policy)),
    };
    let mut checked = url.clone();
    checked
        .set_scheme(scheme)
        .map_err(|()| before_send(FaultKind::Request))?;
    Ok(checked)
}

fn policy_fault(violation: &PolicyViolation) -> UpstreamFault {
    tracing::warn!(event = "socket_dialer_policy_refused", %violation);
    before_send(FaultKind::Policy)
}

impl HttpSocketDialer {
    async fn addresses(&self, url: &Url, policy: &UrlPolicy) -> Result<Vec<IpAddr>, UpstreamFault> {
        match url.host() {
            Some(Host::Ipv4(ip)) => Ok(vec![IpAddr::V4(ip)]),
            Some(Host::Ipv6(ip)) => Ok(vec![IpAddr::V6(ip)]),
            Some(Host::Domain(name)) => {
                let ips = self
                    .resolver
                    .lookup(name)
                    .await
                    .map_err(|_| before_send(FaultKind::Connect))?;
                if ips.is_empty() {
                    return Err(policy_fault(&PolicyViolation::NoAddresses));
                }
                for ip in &ips {
                    policy.check_ip(*ip).map_err(|v| policy_fault(&v))?;
                }
                Ok(ips)
            }
            None => Err(before_send(FaultKind::Request)),
        }
    }

    async fn tcp(&self, ips: &[IpAddr], port: u16) -> Result<TcpStream, UpstreamFault> {
        let mut last = before_send(FaultKind::Connect);
        for ip in ips {
            match timeout(
                self.connect_timeout,
                TcpStream::connect(SocketAddr::new(*ip, port)),
            )
            .await
            {
                Ok(Ok(stream)) => return Ok(stream),
                Ok(Err(_)) => last = before_send(FaultKind::Connect),
                Err(_) => last = before_send(FaultKind::Timeout),
            }
        }
        Err(last)
    }

    async fn exchange(&self, request: DialRequest) -> Result<UpstreamSocket, UpstreamFault> {
        let DialRequest {
            mut url,
            headers,
            credential_query,
            scope,
            max_message_bytes,
        } = request;
        let policy = match scope {
            UpstreamScope::Org => UrlPolicy::public_only(),
            UpstreamScope::Global if self.proxy_required => {
                tracing::warn!(event = "socket_dialer_proxy_required");
                return Err(before_send(FaultKind::Policy));
            }
            UpstreamScope::Global => self.global_policy.clone(),
        };
        policy
            .check_url(&http_scheme(&url)?)
            .map_err(|v| policy_fault(&v))?;
        if let Some((name, value)) = &credential_query {
            url.query_pairs_mut().append_pair(name, value.expose());
        }
        let port = url
            .port_or_known_default()
            .ok_or_else(|| before_send(FaultKind::Request))?;
        let ips = self.addresses(&url, &policy).await?;
        let tcp = self.tcp(&ips, port).await?;
        if tcp.set_nodelay(true).is_err() {
            tracing::debug!(event = "socket_dialer_nodelay_unavailable");
        }
        let mut handshake = url
            .as_str()
            .into_client_request()
            .map_err(|e| ws_fault(&e))?;
        let ours = |name: &str| {
            ALWAYS_OURS.contains(&name) || (name.starts_with(OURS_PREFIX) && name != SUBPROTOCOL)
        };
        for (name, value) in &headers.forwarded {
            let (Ok(name), Ok(value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            ) else {
                return Err(before_send(FaultKind::Request));
            };
            if !ours(name.as_str()) {
                handshake.headers_mut().append(name, value);
            }
        }
        for (name, value) in &headers.injected {
            let (Ok(name), Ok(mut value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value.expose()),
            ) else {
                return Err(before_send(FaultKind::Request));
            };
            value.set_sensitive(true);
            if !ours(name.as_str()) {
                handshake.headers_mut().insert(name, value);
            }
        }
        let config = WebSocketConfig::default()
            .max_message_size(Some(max_message_bytes))
            .max_frame_size(Some(max_message_bytes));
        let host = url.host_str().unwrap_or_default().to_owned();
        let secure = url.scheme() == "wss";
        timeout(self.connect_timeout, async {
            if secure {
                let name = rustls::pki_types::ServerName::try_from(host)
                    .map_err(|_| before_send(FaultKind::Request))?;
                let tls = TlsConnector::from(Arc::clone(&self.tls))
                    .connect(name, tcp)
                    .await
                    .map_err(|_| before_send(FaultKind::Connect))?;
                upgrade(handshake, tls, config).await
            } else {
                upgrade(handshake, tcp, config).await
            }
        })
        .await
        .map_err(|_| after_send(FaultKind::Timeout))?
    }
}

async fn upgrade<S>(
    handshake: tungstenite::handshake::client::Request,
    stream: S,
    config: WebSocketConfig,
) -> Result<UpstreamSocket, UpstreamFault>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (socket, _) = tokio_tungstenite::client_async_with_config(handshake, stream, Some(config))
        .await
        .map_err(|e| ws_fault(&e))?;
    let (sink, events) = socket.split();
    let sink = sink
        .sink_map_err(|e| ws_fault(&e))
        .with(|message: SocketMessage| {
            std::future::ready(Ok::<Message, UpstreamFault>(encode(message)))
        });
    let events = events
        .take_while(|message| std::future::ready(!matches!(message, Ok(Message::Close(_)))))
        .filter_map(|message| std::future::ready(decode(message)))
        .boxed();
    Ok(UpstreamSocket {
        sink: Box::pin(sink),
        events,
    })
}

fn encode(message: SocketMessage) -> Message {
    match message {
        SocketMessage::Text(text) => Message::Text(text.into()),
        SocketMessage::Binary(bytes) => Message::Binary(bytes),
    }
}

fn decode(
    message: Result<Message, tungstenite::Error>,
) -> Option<Result<SocketMessage, UpstreamFault>> {
    match message {
        Ok(Message::Text(text)) => Some(Ok(SocketMessage::Text(text.as_str().to_owned()))),
        Ok(Message::Binary(bytes)) => Some(Ok(SocketMessage::Binary(bytes))),
        Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_) | Message::Close(_)) => None,
        Err(error) => Some(Err(ws_fault(&error))),
    }
}

impl SocketDialer for HttpSocketDialer {
    fn dial(&self, request: DialRequest) -> BoxFuture<'_, Result<UpstreamSocket, UpstreamFault>> {
        Box::pin(self.exchange(request))
    }
}
