use std::{borrow::Cow, fmt, io, path::PathBuf, sync::Arc};

use tokio::time::error::Elapsed;
use tokio_tungstenite::tungstenite;

const UPSTREAM_BODY_MAX_CHARS: usize = 256;
const TRUNCATION_MARKER: &str = "... (truncated)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsSource {
    CaBundle,
    ClientIdentity,
}

#[derive(Clone, Debug, thiserror::Error)]
#[error(transparent)]
pub struct Error(Arc<Repr>);

// A streamed body the connection ended early, after the response head arrived; `expected` is
// the declared `content-length`, `None` for a chunked body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyCut {
    pub received: u64,
    pub expected: Option<u64>,
    pub reset: bool,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum Repr {
    #[error("could not read {}", path.display())]
    Read {
        path: PathBuf,
        tls_source: TlsSource,
        source: io::Error,
    },
    #[error("could not load {}", path.display())]
    InvalidPem {
        path: PathBuf,
        tls_source: TlsSource,
        source: PemFault,
    },
    #[error("could not build the HTTP client")]
    Client(#[source] reqwest::Error),
    #[error("could not build the TLS configuration")]
    TlsConfig(#[source] rustls::Error),

    #[error("request body could not be serialized")]
    RequestBody(#[source] serde_json::Error),
    #[error("invalid request")]
    Request(#[source] http::Error),
    #[error("invalid request")]
    RequestUrl(#[source] reqwest::Error),
    #[error("invalid request URL")]
    ParseUrl(#[source] url::ParseError),
    #[error("request signing failed: a streaming body cannot be signed")]
    UnsignableBody,
    #[error("request forwards a header that cannot be signed")]
    UnsignableHeader(#[source] litellm_error::Source),
    #[error("request signing failed")]
    Signature(#[source] litellm_error::Source),

    /// `origin` is the `scheme://host:port` the client could not connect to.
    #[error("could not reach the provider")]
    Connect {
        #[source]
        source: reqwest::Error,
        origin: Option<String>,
    },
    #[error("upstream network error")]
    Network(#[source] reqwest::Error),
    #[error("upstream network error")]
    BodyCut {
        #[source]
        source: reqwest::Error,
        cut: BodyCut,
    },
    #[error("upstream request timed out")]
    Timeout(#[source] reqwest::Error),
    /// No bytes arrived within the read timeout, which the caller enforces per read; `body` says
    /// the response head had already arrived.
    #[error("upstream request timed out")]
    ReadTimeout {
        #[source]
        elapsed: Elapsed,
        body: bool,
    },
    #[error("upstream request failed with status {status}: {body}")]
    Status {
        status: u16,
        body: UpstreamBody,
        headers: Vec<(String, String)>,
        stream_event: bool,
    },

    #[error("invalid WebSocket URL")]
    WebSocketUrl(#[source] url::ParseError),
    #[error("unsupported WebSocket URL scheme {0:?}")]
    WebSocketScheme(String),
    #[error("could not rewrite the WebSocket URL scheme to {0}")]
    WebSocketSchemeRewrite(&'static str),
    #[error("WebSocket handshake returned {0}")]
    Handshake(HandshakeFault),
    #[error("WebSocket connection timed out")]
    HandshakeTimeout(#[source] Elapsed),
    #[error("upstream WebSocket error")]
    WebSocket(#[source] tungstenite::Error),
    #[error("the WebSocket connection is closed")]
    WebSocketClosed,

    #[error("media URL rejected by network policy")]
    BlockedUrl,
    #[error("could not resolve the media host")]
    Resolve(#[source] io::Error),
    #[error("media download is disabled")]
    DownloadDisabled,
    #[error("media download exceeds the maximum size")]
    DownloadTooLarge,
    #[error("too many redirects while fetching media")]
    TooManyRedirects,
    #[error("media redirect is missing a Location header")]
    MissingRedirectLocation,
    #[error("invalid media redirect")]
    InvalidRedirect(#[source] RedirectFault),
    #[error("media download failed with status {0}")]
    DownloadStatus(u16),
    #[error("media download failed")]
    Download(#[source] reqwest::Error),
    #[error("media download timed out")]
    DownloadTimeout(#[source] Elapsed),
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum HandshakeFault {
    #[error("a wrong Sec-WebSocket-Accept")]
    Accept,
    #[error("an invalid Upgrade header")]
    Upgrade,
    #[error("an invalid Connection header")]
    Connection,
    #[error("an invalid subprotocol")]
    Subprotocol,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum PemFault {
    #[error("no certificates found")]
    NoCertificates,
    #[error("could not parse PEM")]
    Parse(#[from] rustls::pki_types::pem::Error),
    #[error("rustls rejected the certificate or key")]
    Rejected(#[from] rustls::Error),
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum RedirectFault {
    #[error("Location header is not valid text")]
    Location(#[from] http::header::ToStrError),
    #[error("Location is not a valid URL")]
    Url(#[from] url::ParseError),
}

impl Repr {
    pub(crate) fn download(error: reqwest::Error) -> Self {
        Self::Download(error.without_url())
    }
}

impl Error {
    pub fn upstream(status: u16, body: String) -> Self {
        Self::upstream_with_headers(status, body, Vec::new())
    }

    /// An upstream failure that keeps the provider's response headers (`retry-after`,
    /// `request-id`) for the caller.
    pub fn upstream_with_headers(
        status: u16,
        body: String,
        headers: Vec<(String, String)>,
    ) -> Self {
        Repr::Status {
            status,
            body: UpstreamBody(body),
            headers,
            stream_event: false,
        }
        .into()
    }

    /// An upstream failure the provider sent as an error event inside a response stream it had
    /// opened with a success status, kept apart from the failures a stream decoder makes up.
    pub fn upstream_stream_event(
        status: u16,
        body: String,
        headers: Vec<(String, String)>,
    ) -> Self {
        Repr::Status {
            status,
            body: UpstreamBody(body),
            headers,
            stream_event: true,
        }
        .into()
    }

    pub fn is_upstream_stream_event(&self) -> bool {
        matches!(
            &*self.0,
            Repr::Status {
                stream_event: true,
                ..
            }
        )
    }

    /// The provider's response headers on an upstream failure; empty for every other error.
    pub fn upstream_headers(&self) -> &[(String, String)] {
        match &*self.0 {
            Repr::Status { headers, .. } => headers,
            _ => &[],
        }
    }

    /// A timeout reached before the connection was established, as opposed to while reading.
    pub fn is_connect_timeout(&self) -> bool {
        matches!(&*self.0, Repr::Timeout(error) if error.is_connect())
    }

    /// A read the caller timed itself (httpx's per-read timeout) ran out.
    pub fn read_timeout(elapsed: Elapsed) -> Self {
        Repr::ReadTimeout {
            elapsed,
            body: false,
        }
        .into()
    }

    /// A read of the response body the caller timed itself ran out, after the head arrived.
    pub fn body_read_timeout(elapsed: Elapsed) -> Self {
        Repr::ReadTimeout {
            elapsed,
            body: true,
        }
        .into()
    }

    pub fn is_body_read_timeout(&self) -> bool {
        matches!(&*self.0, Repr::ReadTimeout { body: true, .. })
    }

    pub fn body_read(error: reqwest::Error, received: u64, expected: Option<u64>) -> Self {
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&error);
        let kind = std::iter::from_fn(|| {
            let current = source?;
            source = current.source();
            Some(current)
        })
        .find_map(|cause| cause.downcast_ref::<io::Error>().map(io::Error::kind));
        let reset = match kind {
            Some(io::ErrorKind::UnexpectedEof) => false,
            Some(io::ErrorKind::ConnectionReset) => true,
            _ => return error.into(),
        };
        Repr::BodyCut {
            source: error.without_url(),
            cut: BodyCut {
                received,
                expected,
                reset,
            },
        }
        .into()
    }

    /// The `scheme://host:port` a request that never connected was sent to.
    pub fn connect_origin(&self) -> Option<&str> {
        match &*self.0 {
            Repr::Connect { origin, .. } => origin.as_deref(),
            _ => None,
        }
    }

    pub fn body_cut(&self) -> Option<BodyCut> {
        match &*self.0 {
            Repr::BodyCut { cut, .. } => Some(*cut),
            _ => None,
        }
    }

    pub fn request_body(error: serde_json::Error) -> Self {
        Repr::RequestBody(error).into()
    }

    pub fn unsignable_body() -> Self {
        Repr::UnsignableBody.into()
    }

    pub fn unsignable_header(cause: impl std::error::Error + Send + Sync + 'static) -> Self {
        Repr::UnsignableHeader(litellm_error::Source::new(cause)).into()
    }

    pub fn websocket_closed() -> Self {
        Repr::WebSocketClosed.into()
    }

    pub fn signature(cause: impl std::error::Error + Send + Sync + 'static) -> Self {
        Repr::Signature(litellm_error::Source::new(cause)).into()
    }

    /// The request may have reached the provider, so retrying elsewhere could
    /// repeat a billed call.
    pub fn may_have_reached_provider(&self) -> bool {
        match &*self.0 {
            Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::Status { .. }
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_) => true,
            Repr::WebSocketClosed
            | Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::DownloadStatus(_)
            | Repr::Download(_)
            | Repr::DownloadTimeout(_) => false,
        }
    }

    pub fn is_request(&self) -> bool {
        match &*self.0 {
            Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableHeader(_)
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::BlockedUrl
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects => true,
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::UnsignableBody
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::Status { .. }
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::Resolve(_)
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::DownloadStatus(_)
            | Repr::Download(_)
            | Repr::DownloadTimeout(_) => false,
        }
    }

    pub fn is_response(&self) -> bool {
        match &*self.0 {
            Repr::MissingRedirectLocation | Repr::InvalidRedirect(_) => true,
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::Status { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::DownloadStatus(_)
            | Repr::Download(_)
            | Repr::DownloadTimeout(_) => false,
        }
    }

    pub fn is_unreachable_media(&self) -> bool {
        match &*self.0 {
            Repr::Resolve(_)
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::Download(_) => true,
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::Status { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::DownloadStatus(_)
            | Repr::DownloadTimeout(_) => false,
        }
    }

    pub fn is_connect(&self) -> bool {
        match &*self.0 {
            Repr::Connect { .. } => true,
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::Status { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::DownloadStatus(_)
            | Repr::Download(_)
            | Repr::DownloadTimeout(_) => false,
        }
    }

    pub fn is_timeout(&self) -> bool {
        match &*self.0 {
            Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::HandshakeTimeout(_)
            | Repr::DownloadTimeout(_) => true,
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Status { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::DownloadStatus(_)
            | Repr::Download(_) => false,
        }
    }

    pub fn upstream_response(&self) -> Option<(u16, &str)> {
        match &*self.0 {
            Repr::Status { status, body, .. } => Some((*status, &body.0)),
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::DownloadStatus(_)
            | Repr::Download(_)
            | Repr::DownloadTimeout(_) => None,
        }
    }

    pub fn status(&self) -> Option<u16> {
        match &*self.0 {
            Repr::Status { status, .. } | Repr::DownloadStatus(status) => Some(*status),
            Repr::Timeout(_) | Repr::ReadTimeout { .. } | Repr::DownloadTimeout(_) => Some(408),
            Repr::Read { .. }
            | Repr::InvalidPem { .. }
            | Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::Download(_) => None,
        }
    }

    pub fn tls_source(&self) -> Option<TlsSource> {
        match &*self.0 {
            Repr::Read { tls_source, .. } | Repr::InvalidPem { tls_source, .. } => {
                Some(*tls_source)
            }
            Repr::Client(_)
            | Repr::TlsConfig(_)
            | Repr::RequestBody(_)
            | Repr::Request(_)
            | Repr::RequestUrl(_)
            | Repr::ParseUrl(_)
            | Repr::UnsignableBody
            | Repr::UnsignableHeader(_)
            | Repr::Signature(_)
            | Repr::Connect { .. }
            | Repr::Network(_)
            | Repr::BodyCut { .. }
            | Repr::Timeout(_)
            | Repr::ReadTimeout { .. }
            | Repr::Status { .. }
            | Repr::WebSocketUrl(_)
            | Repr::WebSocketScheme(_)
            | Repr::WebSocketSchemeRewrite(_)
            | Repr::Handshake(_)
            | Repr::HandshakeTimeout(_)
            | Repr::WebSocket(_)
            | Repr::WebSocketClosed
            | Repr::BlockedUrl
            | Repr::Resolve(_)
            | Repr::DownloadDisabled
            | Repr::DownloadTooLarge
            | Repr::TooManyRedirects
            | Repr::MissingRedirectLocation
            | Repr::InvalidRedirect(_)
            | Repr::DownloadStatus(_)
            | Repr::Download(_)
            | Repr::DownloadTimeout(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn repr(&self) -> &Repr {
        &self.0
    }
}

pub(crate) struct UpstreamBody(String);

impl fmt::Display for UpstreamBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&truncate_body(&self.0), f)
    }
}

impl fmt::Debug for UpstreamBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&truncate_body(&self.0), f)
    }
}

fn truncate_body(body: &str) -> Cow<'_, str> {
    match body.char_indices().nth(UPSTREAM_BODY_MAX_CHARS) {
        None => Cow::Borrowed(body),
        Some((cut, _)) => Cow::Owned(format!("{}{TRUNCATION_MARKER}", &body[..cut])),
    }
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Error {}

impl From<Repr> for Error {
    fn from(repr: Repr) -> Self {
        Self(Arc::new(repr))
    }
}

impl From<reqwest::Error> for Error {
    fn from(error: reqwest::Error) -> Self {
        let origin = error.url().and_then(url_origin);
        let error = error.without_url();
        if error.is_timeout() {
            Repr::Timeout(error).into()
        } else if error.is_connect() || error.is_builder() {
            Repr::Connect {
                source: error,
                origin,
            }
            .into()
        } else {
            Repr::Network(error).into()
        }
    }
}

fn url_origin(url: &url::Url) -> Option<String> {
    Some(format!(
        "{}://{}:{}",
        url.scheme(),
        url.host_str()?,
        url.port_or_known_default()?
    ))
}

impl From<tungstenite::Error> for Error {
    fn from(error: tungstenite::Error) -> Self {
        Repr::WebSocket(error).into()
    }
}

#[cfg(test)]
mod tests {
    use litellm_error::Report;
    use rstest::rstest;

    use super::{Error, Repr, TRUNCATION_MARKER, UPSTREAM_BODY_MAX_CHARS};

    #[tokio::test]
    async fn transport_errors_remove_urls_and_keep_dispatch_context() {
        let error = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client")
            .get("http://localhost:invalid/private?api_key=secret")
            .send()
            .await
            .expect_err("invalid port");
        let error = crate::Error::from(error);
        let report = Report::new(&error).to_string();
        assert!(!error.may_have_reached_provider());
        assert!(!report.contains("secret"), "{report}");
        assert!(!report.contains("private"), "{report}");
    }

    #[tokio::test]
    async fn a_refused_connection_names_only_the_origin_it_was_sent_to() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        drop(listener);
        let error = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client")
            .post(format!(
                "http://{address}/model/private/invoke?api_key=secret"
            ))
            .send()
            .await
            .expect_err("nothing listens");

        let error = crate::Error::from(error);

        assert_eq!(
            error.connect_origin(),
            Some(format!("http://{address}").as_str())
        );
    }

    #[rstest]
    #[case::default_https_port(
        "https://bedrock-mantle.us-east-1.api.aws/v1/messages",
        "https://bedrock-mantle.us-east-1.api.aws:443"
    )]
    #[case::explicit_port("http://[::1]:8080/v1?x=1", "http://[::1]:8080")]
    fn an_origin_keeps_the_scheme_host_and_port(#[case] url: &str, #[case] origin: &str) {
        assert_eq!(
            super::url_origin(&url::Url::parse(url).unwrap()).as_deref(),
            Some(origin)
        );
    }

    #[rstest]
    #[case::unresolvable_host(Repr::Resolve(std::io::Error::other("no such host")), true)]
    #[case::redirect_without_a_location(Repr::MissingRedirectLocation, true)]
    #[case::redirect_to_an_invalid_url(
        Repr::InvalidRedirect(url::ParseError::EmptyHost.into()),
        true
    )]
    #[case::not_found(Repr::DownloadStatus(404), false)]
    #[case::blocked(Repr::BlockedUrl, false)]
    #[case::disabled(Repr::DownloadDisabled, false)]
    #[case::too_large(Repr::DownloadTooLarge, false)]
    #[case::too_many_redirects(Repr::TooManyRedirects, false)]
    fn unreachable_media_is_neither_an_answer_nor_a_refusal(
        #[case] repr: Repr,
        #[case] expected: bool,
    ) {
        assert_eq!(Error::from(repr).is_unreachable_media(), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_failed_download_is_unreachable_media_and_a_refused_provider_is_not() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        drop(listener);
        let refused = || async {
            reqwest::Client::builder()
                .no_proxy()
                .build()
                .expect("client")
                .get(format!("http://{address}/"))
                .send()
                .await
                .expect_err("nothing listens")
        };
        assert!(Error::from(Repr::download(refused().await)).is_unreachable_media());
        assert!(!Error::from(refused().await).is_unreachable_media());
    }

    fn root_cause<'a>(
        error: &'a (dyn std::error::Error + 'static),
    ) -> &'a (dyn std::error::Error + 'static) {
        error.source().map_or(error, root_cause)
    }

    #[tokio::test]
    async fn connect_failure_reports_its_root_cause_once() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        drop(listener);
        let error = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client")
            .get(format!("http://{address}/private?api_key=secret"))
            .send()
            .await
            .expect_err("nothing listens on the port");
        let error = crate::Error::from(error);
        let root_cause = root_cause(&error).to_string();
        let report = Report::new(&error).to_string();
        assert_eq!(report.matches(&root_cause).count(), 1, "{report}");
        assert!(!error.to_string().contains(&root_cause));
        assert!(error.is_connect());
        assert!(!error.is_timeout());
        assert!(!report.contains("secret"), "{report}");
        assert!(!report.contains("private"), "{report}");
    }

    #[tokio::test]
    async fn request_timeout_is_not_safe_to_retry_as_a_connect_failure() {
        use std::time::Duration;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let address = listener.local_addr().expect("address");
        let request = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client")
            .get(format!("http://{address}"))
            .timeout(Duration::from_millis(200))
            .send();
        let (response, accepted) = tokio::join!(
            request,
            tokio::time::timeout(Duration::from_secs(2), listener.accept())
        );
        let _connection = accepted
            .expect("accept deadline")
            .expect("accepted connection");
        let error = response.expect_err("server does not respond");
        assert!(error.is_timeout());
        let error = crate::Error::from(error);
        assert!(error.may_have_reached_provider());
        assert!(error.is_timeout());
        assert!(!error.is_connect());
        assert_eq!(error.status(), Some(408));
    }

    #[rstest]
    #[case::empty(String::new(), String::new())]
    #[case::short("slow down".to_owned(), "slow down".to_owned())]
    #[case::ascii_over_the_limit(
        format!("{}private-tail", "a".repeat(UPSTREAM_BODY_MAX_CHARS)),
        format!("{}{TRUNCATION_MARKER}", "a".repeat(UPSTREAM_BODY_MAX_CHARS))
    )]
    #[case::at_the_limit("\u{00e9}".repeat(UPSTREAM_BODY_MAX_CHARS), "\u{00e9}".repeat(UPSTREAM_BODY_MAX_CHARS))]
    #[case::over_the_limit(
        format!("{}private-tail", "\u{00e9}".repeat(UPSTREAM_BODY_MAX_CHARS)),
        format!("{}{TRUNCATION_MARKER}", "\u{00e9}".repeat(UPSTREAM_BODY_MAX_CHARS))
    )]
    fn upstream_preserves_the_body_and_bounds_only_diagnostics(
        #[case] body: String,
        #[case] expected: String,
    ) {
        let error = crate::Error::upstream(429, body.clone());
        let expected_message = format!("upstream request failed with status 429: {expected}");
        assert_eq!(error.to_string(), expected_message);
        assert_eq!(Report::new(&error).to_string(), expected_message);
        let debug = format!("{error:?}");
        assert!(debug.contains(&format!("{expected:?}")), "{debug}");
        assert!(!debug.contains("private-tail"), "{debug}");
        assert!(!format!("{error:#?}").contains("private-tail"));
        assert_eq!(error.upstream_response(), Some((429, body.as_str())));
        assert_eq!(error.status(), Some(429));
    }

    #[test]
    fn a_stream_error_event_reads_as_the_same_upstream_failure_and_only_it_is_marked() {
        let headers = vec![("x-amzn-requestid".to_owned(), "req-1".to_owned())];
        let body = r#"throttlingException {"message":"slow down"}"#.to_owned();
        let event = crate::Error::upstream_stream_event(429, body.clone(), headers.clone());
        let synthesized = crate::Error::upstream_with_headers(429, body.clone(), headers.clone());

        assert!(event.is_upstream_stream_event());
        assert!(!synthesized.is_upstream_stream_event());
        assert!(!crate::Error::upstream(429, body.clone()).is_upstream_stream_event());
        assert_eq!(event.to_string(), synthesized.to_string());
        assert_eq!(
            Report::new(&event).to_string(),
            Report::new(&synthesized).to_string()
        );
        assert_eq!(event.upstream_response(), Some((429, body.as_str())));
        assert_eq!(event.upstream_headers(), headers.as_slice());
        assert_eq!(event.status(), synthesized.status());
        assert_eq!(event.dispatched(), synthesized.dispatched());
        assert_eq!(event.is_response(), synthesized.is_response());
    }

    #[rstest]
    #[case::chunked("transfer-encoding: chunked\r\n\r\n5\r\nhello\r\n", None)]
    #[case::content_length("content-length: 100\r\n\r\nhello", Some(100))]
    #[tokio::test]
    async fn a_connection_that_ends_mid_body_is_a_body_cut(
        #[case] tail: &'static str,
        #[case] expected: Option<u64>,
    ) {
        use std::io::{Read as _, Write as _};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut request = [0_u8; 1024];
            let _ = stream.read(&mut request).expect("request");
            stream
                .write_all(format!("HTTP/1.1 200 OK\r\n{tail}").as_bytes())
                .expect("response");
        });
        let mut response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client")
            .get(format!("http://{address}/"))
            .send()
            .await
            .expect("head");
        server.join().expect("server");
        let mut received = 0_u64;
        let error = loop {
            match response.chunk().await {
                Ok(Some(chunk)) => received += chunk.len() as u64,
                Ok(None) => panic!("the body must end with an error"),
                Err(error) => break crate::Error::body_read(error, received, expected),
            }
        };
        assert_eq!(
            error.body_cut(),
            Some(super::BodyCut {
                received: 5,
                expected,
                reset: false,
            })
        );
        assert!(error.may_have_reached_provider());
        assert_eq!(error.to_string(), "upstream network error");
    }
}
