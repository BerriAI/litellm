//! Valkey (and Redis Stack) vector search over the Redis protocol: one `FT.SEARCH <index>
//! "*=>[KNN k @<vector field> $vec AS vector_distance]" PARAMS 2 vec <f32 little-endian bytes>
//! RETURN 2 <text field> vector_distance LIMIT 0 k DIALECT 2`, as the Python reference sends it.
//! The score of a hit is `1 - vector_distance`, the hits are ordered by it client-side (the
//! search engine refuses to sort on the KNN alias) and the document key is both the file id and
//! the file name.
//!
//! The endpoint is the deployment's `rediss://host[:port]` or `redis://host[:port]` (6379 by
//! default); the host is judged the way an HTTP host is (every IPv4 spelling normalised), every
//! address it resolves to must pass the deployment's address policy (an organization's deployment
//! reaches public addresses only), and the gateway connects to the checked address itself, so no
//! second lookup can lead elsewhere. `rediss` is TLS with the platform's roots and full
//! certificate and host name verification (no option turns it off). Plain `redis` carries the
//! password and the query vector unencrypted, so it is served only for a gateway-wide deployment
//! reaching a loopback address or a private network its policy names; an organization's
//! deployment never uses it. The credential is the server's password. Only the commands in
//! [`ALLOWED_COMMANDS`] are ever issued, and the reply is bounded while it is read: the
//! connection fails once more than [`MAX_RESPONSE_BYTES`] arrived, and a reply with more
//! documents or fields than the search asked for fails closed.

use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};
use std::time::Instant;

use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_http::ws::tls_config;
use litellm_infra_http::{PolicyViolation, UrlPolicy};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::error::transport_error;
use litellm_infra_providers_core::search_only_vector_store;
use litellm_infra_providers_core::vector_search::{
    MAX_RESPONSE_BYTES, capabilities, checked_vector, hit, malformed, max_results, misconfigured,
    named_param, only, page, reference_name, refused, search_usage, vector_required,
};
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider, ProviderId,
    ProviderResourceRef, ResolvedCredentials, UnaryResult, UpstreamError, VectorQuery,
};
use litellm_protocol::vector_stores::{SearchRequest, SearchResponse, SearchResult};
use litellm_util::secret::SecretValue;
use redis::aio::MultiplexedConnection;
use redis::{ErrorKind, RedisConnectionInfo, RedisError};
use rustls::pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use url::{Host, Url};

use crate::VectorDeps;

pub const PROVIDER_ID: &str = "valkey";
/// Deployment parameter: the hash field holding the text (default `text`).
pub const PARAM_TEXT_FIELD: &str = "valkey_text_field";
/// Deployment parameter: the vector field searched (default `embedding`).
pub const PARAM_EMBEDDING_FIELD: &str = "valkey_embedding_field";
/// The only commands the adapter issues.
pub const ALLOWED_COMMANDS: [&str; 1] = [SEARCH_COMMAND];
/// The name the password travels under in the deployment's credential.
pub const PASSWORD: &str = "password";
const SEARCH_COMMAND: &str = "FT.SEARCH";
const SCHEME: &str = "redis";
const TLS_SCHEME: &str = "rediss";
const DEFAULT_PORT: u16 = 6379;
const DEFAULT_TEXT_FIELD: &str = "text";
const DEFAULT_EMBEDDING_FIELD: &str = "embedding";
const DISTANCE_FIELD: &str = "vector_distance";
/// The fields a document of the reply carries: the text field and the distance, each a name and
/// a value.
const FIELDS_PER_DOCUMENT: usize = 4;

/// The Valkey vector store adapter.
pub struct ValkeyAdapter {
    global_policy: UrlPolicy,
    /// `None` when the TLS configuration could not be built; a `rediss` deployment is then
    /// refused.
    tls: Option<Arc<rustls::ClientConfig>>,
}

impl ValkeyAdapter {
    pub fn new(deps: &VectorDeps) -> ValkeyAdapter {
        let tls = match tls_config() {
            Ok(config) => Some(Arc::new(config)),
            Err(error) => {
                tracing::error!(%error, "valkey_tls_configuration_failed");
                None
            }
        };
        ValkeyAdapter {
            global_policy: deps.global_policy.clone(),
            tls,
        }
    }
}

/// Where the gateway connects: the checked address, and the name its certificate must carry
/// when the endpoint is `rediss`.
struct Endpoint {
    address: SocketAddr,
    tls: Option<ServerName<'static>>,
}

/// A connection stream of either kind.
trait Duplex: AsyncRead + AsyncWrite + Send + Unpin {}

impl<S: AsyncRead + AsyncWrite + Send + Unpin> Duplex for S {}

/// A stream whose reads fail once more than [`MAX_RESPONSE_BYTES`] arrived over it, so no reply
/// is ever buffered past the cap; `exceeded` tells the caller why the connection failed.
struct Capped {
    inner: Box<dyn Duplex>,
    read: usize,
    exceeded: Arc<AtomicBool>,
}

impl AsyncRead for Capped {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let this = &mut *self;
        let polled = Pin::new(&mut this.inner).poll_read(cx, buf);
        if let Poll::Ready(Ok(())) = polled {
            let arrived = buf.filled().len().saturating_sub(before);
            this.read = this.read.saturating_add(arrived);
            if this.read > MAX_RESPONSE_BYTES {
                this.exceeded.store(true, Ordering::SeqCst);
                return Poll::Ready(Err(io::Error::other("valkey reply over the size cap")));
            }
        }
        polled
    }
}

impl AsyncWrite for Capped {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// Plain TCP carries the password and the query vector unencrypted: it is allowed only for a
/// gateway-wide deployment reaching a loopback address or a private network its policy names.
fn plain_allowed(d: &DeploymentView<'_>, policy: &UrlPolicy, ip: IpAddr) -> bool {
    let ip = ip.to_canonical();
    d.row.owner_org.is_none()
        && (ip.is_loopback() || policy.allow_private.iter().any(|net| net.contains(&ip)))
}

/// The name a `rediss` server's certificate must carry: the endpoint's host name or IP.
fn server_name(judged: &Url) -> Result<ServerName<'static>, UpstreamError> {
    match judged.host() {
        Some(Host::Domain(name)) => {
            ServerName::try_from(name.to_owned()).map_err(|_| misconfigured("valkey tls host"))
        }
        Some(Host::Ipv4(ip)) => Ok(ServerName::IpAddress(IpAddr::V4(ip).into())),
        Some(Host::Ipv6(ip)) => Ok(ServerName::IpAddress(IpAddr::V6(ip).into())),
        None => Err(misconfigured("valkey tls host")),
    }
}

/// The command `name`, issued only when it is in [`ALLOWED_COMMANDS`].
fn command(name: &str) -> Result<redis::Cmd, UpstreamError> {
    if ALLOWED_COMMANDS.contains(&name) {
        Ok(redis::cmd(name))
    } else {
        tracing::error!(command = name, "valkey_command_refused");
        Err(refused())
    }
}

/// A field name that is safe inside the KNN expression: ASCII letters, digits and `_`.
fn plain_field(name: &str) -> Result<&str, UpstreamError> {
    let plain = !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    if plain {
        Ok(name)
    } else {
        Err(misconfigured("valkey field name"))
    }
}

fn policy_refused(violation: PolicyViolation) -> UpstreamError {
    tracing::warn!(%violation, "valkey_address_refused");
    transport_error(&violation.into())
}

fn unreachable() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Connection,
        ..refused()
    }
}

/// The server's password of the deployment's credential; `None` when it has none. A credential
/// of another kind is refused.
fn password_of(credentials: &ResolvedCredentials) -> Result<Option<&SecretValue>, UpstreamError> {
    match credentials {
        ResolvedCredentials::None => Ok(None),
        ResolvedCredentials::Query { name, value } if name == PASSWORD => Ok(Some(value)),
        _ => {
            tracing::error!("vector_store_credential_kind_refused");
            Err(UpstreamError {
                class: UpstreamErrorClass::Auth,
                ..refused()
            })
        }
    }
}

impl ValkeyAdapter {
    /// Where the gateway connects: the deployment's `rediss://host[:port]` or
    /// `redis://host[:port]`, every address the host resolves to checked by the deployment's
    /// address policy, the first one used. Plain `redis` is refused unless [`plain_allowed`].
    async fn endpoint(&self, d: &DeploymentView<'_>) -> Result<Endpoint, UpstreamError> {
        let base = d.base_url;
        let tls = match base.scheme() {
            TLS_SCHEME => true,
            SCHEME => false,
            _ => return Err(misconfigured("valkey endpoint")),
        };
        let bare = base.username().is_empty()
            && base.password().is_none()
            && base.query().is_none()
            && base.fragment().is_none()
            && matches!(base.path(), "" | "/");
        let host = base.host_str().filter(|_| bare);
        let Some(host) = host else {
            return Err(misconfigured("valkey endpoint"));
        };
        let port = base.port().unwrap_or(DEFAULT_PORT);
        let judged = Url::parse(&format!("http://{host}:{port}/"))
            .map_err(|_| misconfigured("valkey endpoint"))?;
        let policy = match d.row.owner_org {
            None => self.global_policy.clone(),
            Some(_) => UrlPolicy::public_only(),
        };
        policy.check_url(&judged).map_err(policy_refused)?;
        let addresses: Vec<SocketAddr> = match judged.host() {
            Some(Host::Ipv4(ip)) => vec![SocketAddr::new(IpAddr::V4(ip), port)],
            Some(Host::Ipv6(ip)) => vec![SocketAddr::new(IpAddr::V6(ip), port)],
            Some(Host::Domain(name)) => tokio::net::lookup_host((name, port))
                .await
                .map_err(|_| unreachable())?
                .collect(),
            None => Vec::new(),
        };
        for address in &addresses {
            policy.check_ip(address.ip()).map_err(policy_refused)?;
        }
        let address = addresses.first().copied().ok_or_else(unreachable)?;
        if !tls && !plain_allowed(d, &policy, address.ip()) {
            tracing::error!(
                deployment = %d.row.id,
                "valkey_plaintext_to_a_remote_address_refused"
            );
            return Err(misconfigured("valkey plaintext endpoint"));
        }
        let tls = if tls {
            Some(server_name(&judged)?)
        } else {
            None
        };
        Ok(Endpoint { address, tls })
    }

    /// The capped stream to `endpoint`: TLS with full verification for `rediss`, plain TCP
    /// otherwise.
    async fn open(
        &self,
        endpoint: Endpoint,
        exceeded: &Arc<AtomicBool>,
    ) -> Result<Capped, UpstreamError> {
        let tcp = TcpStream::connect(endpoint.address)
            .await
            .map_err(|_| unreachable())?;
        let inner: Box<dyn Duplex> = match endpoint.tls {
            None => Box::new(tcp),
            Some(name) => {
                let config = self
                    .tls
                    .clone()
                    .ok_or_else(|| misconfigured("valkey tls configuration"))?;
                let stream = TlsConnector::from(config)
                    .connect(name, tcp)
                    .await
                    .map_err(|error| {
                        tracing::warn!(%error, "valkey_tls_handshake_failed");
                        unreachable()
                    })?;
                Box::new(stream)
            }
        };
        Ok(Capped {
            inner,
            read: 0,
            exceeded: Arc::clone(exceeded),
        })
    }
}

/// A Redis failure: an authentication failure is the credential's, a failure to connect was not
/// sent, the rest happened after the command went out.
fn redis_failure(error: &RedisError, sent: bool) -> UpstreamError {
    let class = if matches!(error.kind(), ErrorKind::AuthenticationFailed) {
        UpstreamErrorClass::Auth
    } else if sent {
        UpstreamErrorClass::Server
    } else {
        UpstreamErrorClass::Connection
    };
    tracing::warn!(%error, sent, "valkey_search_failed");
    UpstreamError {
        class,
        sent,
        ..refused()
    }
}

fn text_of(value: &redis::Value) -> Option<String> {
    match value {
        redis::Value::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        redis::Value::SimpleString(text) => Some(text.clone()),
        redis::Value::VerbatimString { text, .. } => Some(text.clone()),
        _ => None,
    }
}

/// One document of the reply: its key and its returned fields.
fn document(
    key: &redis::Value,
    fields: &redis::Value,
    text_field: &str,
) -> Option<(f64, SearchResult)> {
    let key = text_of(key)?;
    let redis::Value::Array(fields) = fields else {
        return None;
    };
    if fields.len() > FIELDS_PER_DOCUMENT {
        return None;
    }
    let mut text = None;
    let mut distance = None;
    for pair in fields.chunks(2) {
        let [name, value] = pair else {
            return None;
        };
        let name = text_of(name)?;
        if name == text_field {
            text = Some(text_of(value)?);
        } else if name == DISTANCE_FIELD {
            distance = text_of(value)?.parse::<f64>().ok();
        }
    }
    let score = 1.0 - distance.filter(|distance| distance.is_finite())?;
    let found = hit(
        Some(key.clone()),
        Some(key),
        Some(score),
        Some(text.unwrap_or_default()),
        None,
    );
    Some((score, found))
}

/// The `FT.SEARCH` reply (`[total, key, [field, value, …], …]`) as a search page ordered by
/// score; any other shape, or more than the `k` documents the search asked for, fails closed.
fn answer_of(
    reply: &redis::Value,
    query: &str,
    text_field: &str,
    k: u32,
) -> Result<SearchResponse, UpstreamError> {
    let unreadable = || {
        tracing::warn!(provider = PROVIDER_ID, "vector_store_answer_unreadable");
        malformed()
    };
    let redis::Value::Array(items) = reply else {
        return Err(unreadable());
    };
    let Some((redis::Value::Int(_), documents)) = items.split_first() else {
        return Err(unreadable());
    };
    let most = usize::try_from(k).unwrap_or(usize::MAX).saturating_mul(2);
    if documents.len() > most {
        return Err(unreadable());
    }
    let mut found = Vec::new();
    for pair in documents.chunks(2) {
        let [key, fields] = pair else {
            return Err(unreadable());
        };
        let (score, result) = document(key, fields, text_field).ok_or_else(unreadable)?;
        found.push((score, result));
    }
    found.sort_by(|(a, _), (b, _)| b.total_cmp(a));
    Ok(page(
        query,
        found.into_iter().map(|(_, result)| result).collect(),
    ))
}

impl ValkeyAdapter {
    async fn search(
        &self,
        store: &ProviderResourceRef,
        call: Call<'_, VectorQuery>,
    ) -> Result<(SearchResponse, Usage), UpstreamError> {
        let index = reference_name(store)?;
        let d = call.deployment;
        let request: &SearchRequest = &call.request.request;
        only(request, &[], &[])?;
        let k = max_results(request)?;
        let vector = checked_vector(&call.request.vector)?;
        let text_field =
            plain_field(named_param(d, PARAM_TEXT_FIELD)?.unwrap_or(DEFAULT_TEXT_FIELD))?;
        let embedding_field =
            plain_field(named_param(d, PARAM_EMBEDDING_FIELD)?.unwrap_or(DEFAULT_EMBEDDING_FIELD))?;
        let password = password_of(call.credentials)?;
        let endpoint = self.endpoint(d).await?;
        let mut settings = RedisConnectionInfo::default().set_skip_set_lib_name();
        if let Some(password) = password {
            settings = settings.set_password(password.expose());
        }
        let packed: Vec<u8> = vector
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut search = command(SEARCH_COMMAND)?;
        search
            .arg(index)
            .arg(format!(
                "*=>[KNN {k} @{embedding_field} $vec AS {DISTANCE_FIELD}]"
            ))
            .arg("PARAMS")
            .arg(2)
            .arg("vec")
            .arg(packed)
            .arg("RETURN")
            .arg(2)
            .arg(text_field)
            .arg(DISTANCE_FIELD)
            .arg("LIMIT")
            .arg(0)
            .arg(k)
            .arg("DIALECT")
            .arg(2);
        let deadline = attempt_deadline(
            Instant::now(),
            call.timeouts.total_non_stream,
            call.request_budget,
        );
        let exceeded = Arc::new(AtomicBool::new(false));
        let reply = complete_by(
            async {
                let stream = self.open(endpoint, &exceeded).await?;
                let (mut connection, driver) = MultiplexedConnection::new(&settings, stream)
                    .await
                    .map_err(|error| redis_failure(&error, false))?;
                tokio::select! {
                    reply = search.query_async::<redis::Value>(&mut connection) => {
                        reply.map_err(|error| redis_failure(&error, true))
                    }
                    () = driver => Err(UpstreamError {
                        class: UpstreamErrorClass::Server,
                        sent: true,
                        ..refused()
                    }),
                }
            },
            deadline,
        )
        .await;
        let reply = reply.map_err(|error| {
            if exceeded.load(Ordering::SeqCst) {
                tracing::warn!(provider = PROVIDER_ID, "valkey_reply_over_the_size_cap");
                malformed()
            } else {
                error
            }
        })?;
        let answer = answer_of(&reply, &call.request.text, text_field, k)?;
        Ok((answer, search_usage()))
    }
}

impl Provider for ValkeyAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        capabilities()
    }

    /// The key is the server's password.
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        (!key.expose().is_empty()).then(|| ResolvedCredentials::Query {
            name: PASSWORD.to_owned(),
            value: SecretValue::new(key.expose()),
        })
    }
}

impl CostBoundProvider for ValkeyAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        crate::bound(d, req, price)
    }
}

search_only_vector_store!(ValkeyAdapter, embeds: true, required: &[], {
    fn searches_by_vector(&self) -> bool {
        true
    }

    fn search_on<'a>(
        &'a self,
        _: &'a ProviderResourceRef,
        _: Call<'a, SearchRequest>,
    ) -> UnaryResult<'a, SearchResponse> {
        vector_required()
    }

    fn search_vector_on<'a>(
        &'a self,
        store: &'a ProviderResourceRef,
        call: Call<'a, VectorQuery>,
    ) -> UnaryResult<'a, SearchResponse> {
        Box::pin(self.search(store, call))
    }
});
