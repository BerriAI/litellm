//! Pooled outbound clients keyed by purpose, origin, TLS profile, credential and policy.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::net::IpAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures_util::Stream;
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::policy::K8sEndpoint;
use litellm_util::secret::SecretValue;
use reqwest::dns::Resolve;
use sha2::{Digest, Sha256};
use url::{Host, Url};

use crate::error::{HttpError, PolicyViolation, chain_message, from_reqwest};
use crate::k8s::{HickoryResolver, K8sDiscovery, K8sObserver, PinnedResolver};
use crate::policy::UrlPolicy;
use crate::record::{
    AttemptRecording, AttemptTag, ExchangeRecorder, FrameRecorder, record_failure, tee_frames,
};
use crate::resolver::{NameResolver, PolicyLookup, PolicyResolver, SystemResolver};
use crate::upload::UploadBody;

/// Settings shared by every pooled client.
#[derive(Clone, PartialEq, Eq)]
pub struct HttpConfig {
    /// TCP + TLS connect timeout.
    pub connect_timeout: Duration,
    /// Whole-request timeout (headers and body).
    pub request_timeout: Duration,
    /// Idle pooled connections are closed after this long.
    pub pool_idle_timeout: Duration,
    /// Maximum number of cached clients (least recently used are evicted).
    pub max_clients: usize,
    /// Outbound proxy for `Egress::Configured` requests; the proxy resolves their targets (D19).
    pub proxy: Option<Url>,
    /// Whether an organization deployment may name a host-name target while a proxy is set.
    pub org_hostname_targets: OrgHostnameTargets,
    /// `User-Agent` header value.
    pub user_agent: String,
}

// Manual: the proxy prints as scheme://host:port only (no userinfo, path or query).
impl fmt::Debug for HttpConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpConfig")
            .field("connect_timeout", &self.connect_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("pool_idle_timeout", &self.pool_idle_timeout)
            .field("max_clients", &self.max_clients)
            .field("proxy", &self.proxy.as_ref().and_then(PoolKey::origin_of))
            .field("org_hostname_targets", &self.org_hostname_targets)
            .field("user_agent", &self.user_agent)
            .finish()
    }
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(600),
            pool_idle_timeout: Duration::from_secs(90),
            max_clients: 1024,
            proxy: None,
            org_hostname_targets: OrgHostnameTargets::default(),
            user_agent: concat!("litellm-rust/", env!("CARGO_PKG_VERSION")).to_owned(),
        }
    }
}

/// Organization deployments always connect directly (E-T5-2): through a proxy the address
/// checked could not be the address connected to. `Refuse` is for networks whose only way out
/// is the proxy: while a proxy is configured, an organization host-name target is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrgHostnameTargets {
    #[default]
    Direct,
    Refuse,
}

/// The route a pooled client takes out of the gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Egress {
    /// Through `HttpConfig.proxy` when one is set (gateway-wide and system traffic).
    Configured,
    /// Never through the proxy: every resolved address passes the policy and is the one
    /// connected to (organization deployments).
    Direct,
}

/// A TLS client certificate chain and key (mTLS).
#[derive(Clone)]
pub struct ClientIdentity {
    identity: reqwest::Identity,
    fingerprint: [u8; 32],
}

impl ClientIdentity {
    /// Parses a PEM certificate chain and PEM private key.
    pub fn from_pem(cert_chain_pem: &[u8], key_pem: &SecretValue) -> Result<Self, HttpError> {
        let key = key_pem.expose().as_bytes();
        let mut combined = Vec::with_capacity(cert_chain_pem.len() + key.len() + 1);
        combined.extend_from_slice(cert_chain_pem);
        combined.push(b'\n');
        combined.extend_from_slice(key);
        let identity = reqwest::Identity::from_pem(&combined)
            .map_err(|e| HttpError::Tls(chain_message(&e.without_url())))?;
        let mut hasher = Sha256::new();
        // Length prefix keeps (chain, key) pairs with a shifted boundary distinct.
        hasher.update((cert_chain_pem.len() as u64).to_be_bytes());
        hasher.update(cert_chain_pem);
        hasher.update(key);
        Ok(Self {
            identity,
            fingerprint: hasher.finalize().into(),
        })
    }

    /// sha256 over the certificate chain PEM and the key PEM, computed at construction.
    pub(crate) fn reqwest_identity(&self) -> reqwest::Identity {
        self.identity.clone()
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}

impl fmt::Debug for ClientIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientIdentity")
            .field("fingerprint", &hex::encode(self.fingerprint))
            .finish_non_exhaustive()
    }
}

/// Extra trust roots for one provider's origins, added to the platform roots.
#[derive(Clone)]
pub struct TrustRoots {
    certificates: Vec<reqwest::Certificate>,
    fingerprint: [u8; 32],
}

impl TrustRoots {
    /// Largest PEM bundle accepted.
    pub const MAX_PEM_BYTES: usize = 64 * 1024;

    /// Parses a PEM bundle of at least one certificate.
    pub fn from_pem(pem: &[u8]) -> Result<Self, HttpError> {
        if pem.len() > Self::MAX_PEM_BYTES {
            return Err(HttpError::Tls(
                "the trust root bundle is too large".to_owned(),
            ));
        }
        let certificates = reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| HttpError::Tls(chain_message(&e.without_url())))?;
        if certificates.is_empty() {
            return Err(HttpError::Tls(
                "the trust root bundle holds no certificate".to_owned(),
            ));
        }
        Ok(Self {
            certificates,
            fingerprint: Sha256::digest(pem).into(),
        })
    }
}

impl fmt::Debug for TrustRoots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrustRoots")
            .field("certificates", &self.certificates.len())
            .field("fingerprint", &hex::encode(self.fingerprint))
            .finish()
    }
}

/// TLS settings of a pooled client.
#[derive(Debug, Clone)]
pub enum TlsProfile {
    /// Platform roots, no client certificate.
    Default,
    /// Platform roots plus a client certificate.
    ClientIdentity(Arc<ClientIdentity>),
    /// Platform roots plus extra trust roots, no client certificate.
    ExtraRoots(Arc<TrustRoots>),
}

impl PartialEq for TlsProfile {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Default, Self::Default) => true,
            (Self::ClientIdentity(a), Self::ClientIdentity(b)) => a.fingerprint == b.fingerprint,
            (Self::ExtraRoots(a), Self::ExtraRoots(b)) => a.fingerprint == b.fingerprint,
            _ => false,
        }
    }
}

impl Eq for TlsProfile {}

impl Hash for TlsProfile {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Default => state.write_u8(0),
            Self::ClientIdentity(id) => {
                state.write_u8(1);
                id.fingerprint.hash(state);
            }
            Self::ExtraRoots(roots) => {
                state.write_u8(2);
                roots.fingerprint.hash(state);
            }
        }
    }
}

/// Cache key of a pooled client.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PoolKey {
    /// Caller-chosen purpose label (pools of different purposes never share connections).
    pub purpose: String,
    /// `scheme://host:port` (see `PoolKey::origin_of`).
    pub origin: String,
    /// TLS settings.
    pub tls: TlsProfile,
    /// Credential identity; when set the client only sends to `origin`.
    pub credential: Option<String>,
}

impl PoolKey {
    /// `scheme://host:port` of `url` with the scheme's default port filled in; `None` when the
    /// URL has no host or no known port.
    pub fn origin_of(url: &Url) -> Option<String> {
        let host = url.host_str()?;
        let port = url.port_or_known_default()?;
        Some(format!("{}://{host}:{port}", url.scheme()))
    }
}

/// Rejects a pool origin that is not exactly `PoolKey::origin_of` of itself (`http`/`https`,
/// lowercase, explicit port, no userinfo or path), so equal origins always compare equal.
fn check_origin(origin: &str) -> Result<(), HttpError> {
    let canonical = Url::parse(origin)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https"))
        .and_then(|url| PoolKey::origin_of(&url));
    if canonical.as_deref() == Some(origin) {
        Ok(())
    } else {
        Err(HttpError::Build(
            "pool origin must be a canonical http(s)://host:port".to_owned(),
        ))
    }
}

/// Proxy URLs may embed credentials: the error never carries the URL.
fn proxy_error(err: reqwest::Error) -> HttpError {
    HttpError::Build(chain_message(&err.without_url()))
}

/// Connect and whole-request limits of a pooled client. `total = None` leaves the request
/// unbounded, for streams the caller times itself (§8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClientTimeouts {
    pub connect: Duration,
    pub total: Option<Duration>,
}

/// Whether a pooled client keeps idle connections for the next request. `OneShot` closes every
/// connection after its response, so each request resolves, checks and connects afresh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConnectionReuse {
    Pooled,
    OneShot,
}

type CacheKey = (PoolKey, UrlPolicy, ClientTimeouts, Egress, ConnectionReuse);

const K8S_PURPOSE: &str = "k8s";

/// The pod clients of one K8s deployment, all built for `ep` and `timeouts`.
struct K8sPools {
    ep: K8sEndpoint,
    timeouts: ClientTimeouts,
    clients: HashMap<IpAddr, OutboundClient>,
}

type K8sPoolSlot = Arc<Mutex<Option<K8sPools>>>;

/// Factory and LRU cache of outbound clients; the only place reqwest clients are built.
#[derive(Clone)]
pub struct HttpClients {
    cfg: Arc<HttpConfig>,
    resolver: Arc<dyn NameResolver>,
    cache: moka::sync::Cache<CacheKey, OutboundClient>,
    k8s: K8sDiscovery,
    k8s_pools: moka::sync::Cache<DeploymentId, K8sPoolSlot>,
    recorder: Option<ExchangeRecorder>,
}

impl fmt::Debug for HttpClients {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpClients")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl HttpClients {
    /// Clients resolving names with the operating system resolver, and K8s Services with the
    /// DNS servers of `/etc/resolv.conf` (read on the first K8s lookup, never here).
    pub fn new(cfg: HttpConfig) -> Result<Self, HttpError> {
        Self::with_resolvers(
            cfg,
            Arc::new(SystemResolver),
            Arc::new(HickoryResolver::system()),
        )
    }

    /// Clients resolving every name, K8s Services included, with `resolver`; every answer
    /// still passes the policy.
    pub fn with_resolver(
        cfg: HttpConfig,
        resolver: Arc<dyn NameResolver>,
    ) -> Result<Self, HttpError> {
        Self::with_resolvers(cfg, Arc::clone(&resolver), resolver)
    }

    /// Clients resolving names with `resolver` and K8s Services with `k8s_resolver`.
    pub fn with_resolvers(
        cfg: HttpConfig,
        resolver: Arc<dyn NameResolver>,
        k8s_resolver: Arc<dyn NameResolver>,
    ) -> Result<Self, HttpError> {
        if let Some(proxy) = &cfg.proxy {
            // Proxy credentials must come from a secret reference, never from the config URL.
            if !proxy.username().is_empty() || proxy.password().is_some() {
                return Err(HttpError::Build(
                    "proxy url must not carry userinfo".to_owned(),
                ));
            }
            reqwest::Proxy::all(proxy.as_str()).map_err(proxy_error)?;
            tracing::warn!(
                "outbound proxy configured: organization deployments connect directly, not through it"
            );
        }
        let capacity = u64::try_from(cfg.max_clients)
            .map_err(|e| HttpError::Build(format!("max_clients: {e}")))?;
        let k8s_pools = moka::sync::Cache::builder()
            .max_capacity(capacity)
            .time_to_idle(cfg.pool_idle_timeout)
            .build();
        Ok(Self {
            cfg: Arc::new(cfg),
            resolver,
            cache: moka::sync::Cache::new(capacity),
            k8s: K8sDiscovery::new(k8s_resolver),
            k8s_pools,
            recorder: None,
        })
    }

    /// The same clients, with K8s discovery reporting to `observer`. Clones made before this call
    /// keep their discovery silent.
    pub fn with_k8s_observer(mut self, observer: Arc<dyn K8sObserver>) -> Self {
        self.k8s = self.k8s.with_observer(observer);
        self
    }

    /// The same clients, with provider exchanges written by `recorder` (off by default). Clones
    /// made before this call do not record.
    pub fn with_recorder(mut self, recorder: ExchangeRecorder) -> Self {
        self.recorder = Some(recorder);
        self
    }

    /// The recording of one attempt; `None` while recording is off.
    pub fn recording(&self, attempt: AttemptTag) -> Option<AttemptRecording> {
        self.recorder
            .as_ref()
            .map(|recorder| recorder.attach(attempt))
    }

    /// Name resolution under `policy` with these clients' resolver, for a connector the gateway
    /// does not build (the AWS SDK's): every address it dials passes `policy`, as for every
    /// pooled client. It resolves every name itself and never goes through the proxy.
    pub fn policy_lookup(&self, policy: UrlPolicy) -> PolicyLookup {
        PolicyLookup::new(policy, Arc::clone(&self.resolver))
    }

    /// Pod discovery and selection of K8s Service endpoints.
    pub fn k8s(&self) -> &K8sDiscovery {
        &self.k8s
    }

    /// The client of one `(deployment, pod)`: it connects only to `pod`, directly (never
    /// through the proxy), after `k8s::check_pinned` passes against the last DNS answer; the
    /// Service host name stays the URL authority, `Host` header and TLS server name. Pools of
    /// pods no longer in that answer are closed here.
    pub fn k8s_client(
        &self,
        ep: &K8sEndpoint,
        deployment: DeploymentId,
        pod: IpAddr,
        timeouts: ClientTimeouts,
    ) -> Result<OutboundClient, HttpError> {
        let slot = self.k8s_pools.get_with(deployment, K8sPoolSlot::default);
        let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if slot
            .as_ref()
            .is_some_and(|pools| pools.ep != *ep || pools.timeouts != timeouts)
        {
            *slot = None;
        }
        let pools = slot.get_or_insert_with(|| K8sPools {
            ep: ep.clone(),
            timeouts,
            clients: HashMap::new(),
        });
        let live = self.k8s.resolved(ep);
        pools.clients.retain(|ip, _| live.contains(ip));
        if let Some(client) = pools.clients.get(&pod) {
            return Ok(client.clone());
        }
        let client = self.build_k8s(ep, deployment, pod, timeouts)?;
        pools.clients.insert(pod, client.clone());
        Ok(client)
    }

    fn build_k8s(
        &self,
        ep: &K8sEndpoint,
        deployment: DeploymentId,
        pod: IpAddr,
        timeouts: ClientTimeouts,
    ) -> Result<OutboundClient, HttpError> {
        let service = ep
            .service_url()
            .map_err(|_| HttpError::Build("k8s service address is not a url".to_owned()))?;
        let key = PoolKey {
            purpose: K8S_PURPOSE.to_owned(),
            origin: PoolKey::origin_of(&service).ok_or_else(|| {
                HttpError::Build("k8s service address has no host or port".to_owned())
            })?,
            tls: TlsProfile::Default,
            credential: Some(deployment.to_string()),
        };
        check_origin(&key.origin)?;
        let resolver = PinnedResolver {
            discovery: self.k8s.clone(),
            ep: ep.clone(),
            pod,
        };
        let inner = self
            .builder(&timeouts, ConnectionReuse::Pooled, Arc::new(resolver))
            .build()
            .map_err(|e| HttpError::Build(chain_message(&e.without_url())))?;
        Ok(OutboundClient {
            inner,
            key: Arc::new(key),
            policy: Arc::new(UrlPolicy::with_allowed(ep.allowed_cidrs.clone())),
        })
    }

    /// Settings every client shares. `no_proxy` drops environment proxies: an `HTTP_PROXY`
    /// variable would otherwise route requests past the resolver check.
    fn builder<R: Resolve + 'static>(
        &self,
        timeouts: &ClientTimeouts,
        reuse: ConnectionReuse,
        resolver: Arc<R>,
    ) -> reqwest::ClientBuilder {
        let builder = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(timeouts.connect)
            .pool_idle_timeout(self.cfg.pool_idle_timeout)
            .user_agent(self.cfg.user_agent.as_str())
            .dns_resolver(resolver);
        let builder = match reuse {
            ConnectionReuse::Pooled => builder,
            ConnectionReuse::OneShot => builder.pool_max_idle_per_host(0),
        };
        match timeouts.total {
            Some(total) => builder.timeout(total),
            None => builder,
        }
    }

    /// The cached client for `(key, policy)`, built on first use.
    pub fn client(&self, key: PoolKey, policy: UrlPolicy) -> Result<OutboundClient, HttpError> {
        let timeouts = ClientTimeouts {
            connect: self.cfg.connect_timeout,
            total: Some(self.cfg.request_timeout),
        };
        self.client_with(key, policy, timeouts, Egress::Configured)
    }

    /// Like `client`, with `timeouts` instead of the configured ones and an explicit `egress`.
    pub fn client_with(
        &self,
        key: PoolKey,
        policy: UrlPolicy,
        timeouts: ClientTimeouts,
        egress: Egress,
    ) -> Result<OutboundClient, HttpError> {
        self.client_with_reuse(key, policy, timeouts, egress, ConnectionReuse::Pooled)
    }

    /// Like `client_with`, choosing whether idle connections are kept between requests.
    pub fn client_with_reuse(
        &self,
        key: PoolKey,
        policy: UrlPolicy,
        timeouts: ClientTimeouts,
        egress: Egress,
        reuse: ConnectionReuse,
    ) -> Result<OutboundClient, HttpError> {
        check_origin(&key.origin)?;
        let cache_key = (key, policy, timeouts, egress, reuse);
        self.cache
            .try_get_with_by_ref(&cache_key, || self.build(&cache_key))
            .map_err(|e| (*e).clone())
    }

    /// Whether the gateway's egress has an outbound proxy (`HttpConfig.proxy`). A connector the
    /// gateway does not build cannot go through it, so its caller refuses while one is set.
    pub fn proxy_configured(&self) -> bool {
        self.cfg.proxy.is_some()
    }

    /// The egress of an organization deployment targeting `url`: `Direct`, unless a proxy is
    /// configured with `OrgHostnameTargets::Refuse` and `url` names a host (an IP literal still
    /// goes direct after the address check).
    pub fn org_egress(&self, url: &Url) -> Result<Egress, HttpError> {
        match (&self.cfg.proxy, self.cfg.org_hostname_targets, url.host()) {
            (Some(_), OrgHostnameTargets::Refuse, Some(Host::Domain(name))) => {
                Err(PolicyViolation::HostnameBehindProxy(name.to_ascii_lowercase()).into())
            }
            _ => Ok(Egress::Direct),
        }
    }

    fn build(
        &self,
        (key, policy, timeouts, egress, reuse): &CacheKey,
    ) -> Result<OutboundClient, HttpError> {
        let cfg = &self.cfg;
        let proxy = match egress {
            Egress::Configured => cfg.proxy.as_ref(),
            Egress::Direct => None,
        };
        let proxy_host = proxy.and_then(Url::host_str).map(str::to_owned);
        let resolver = PolicyResolver::new(policy.clone(), Arc::clone(&self.resolver), proxy_host);
        let mut builder = self.builder(timeouts, *reuse, Arc::new(resolver));
        if let Some(proxy) = proxy {
            let proxy = reqwest::Proxy::all(proxy.as_str()).map_err(proxy_error)?;
            builder = builder.proxy(proxy);
        }
        match &key.tls {
            TlsProfile::Default => {}
            TlsProfile::ClientIdentity(identity) => {
                builder = builder.identity(identity.identity.clone());
            }
            TlsProfile::ExtraRoots(roots) => {
                for certificate in &roots.certificates {
                    builder = builder.add_root_certificate(certificate.clone());
                }
            }
        }
        let inner = builder
            .build()
            .map_err(|e| HttpError::Build(chain_message(&e.without_url())))?;
        Ok(OutboundClient {
            inner,
            key: Arc::new(key.clone()),
            policy: Arc::new(policy.clone()),
        })
    }
}

/// One pooled client; cheap to clone.
#[derive(Debug, Clone)]
pub struct OutboundClient {
    inner: reqwest::Client,
    key: Arc<PoolKey>,
    policy: Arc<UrlPolicy>,
}

impl OutboundClient {
    /// Sends `req` after the URL policy and origin binding pass. Redirects are returned to the
    /// caller, never followed.
    pub async fn send(&self, req: http::Request<Bytes>) -> Result<OutboundResponse, HttpError> {
        self.dispatch(req, None).await
    }

    /// Like `send` for a body that streams. The body is never held whole, it fails once it
    /// carries more than its cap (`BodyTooLarge`) and it is cut when its token is cancelled.
    pub async fn send_stream(
        &self,
        req: http::Request<UploadBody>,
    ) -> Result<OutboundResponse, HttpError> {
        let flags = req.body().flags();
        let max = usize::try_from(req.body().max()).unwrap_or(usize::MAX);
        let (parts, body) = req.into_parts();
        let req = http::Request::from_parts(parts, reqwest::Body::wrap(body));
        match self.dispatch(req, None).await {
            Err(_) if flags.exceeded.load(Ordering::SeqCst) => Err(HttpError::BodyTooLarge { max }),
            Err(_) if flags.cancelled.load(Ordering::SeqCst) => {
                Err(HttpError::Transport("upload cancelled".to_owned()))
            }
            other => other,
        }
    }

    /// Like `send`, and writes the exchange (redacted request, response head, body frames) into
    /// the recording. A recording failure fails the send.
    pub async fn send_recorded(
        &self,
        req: http::Request<Bytes>,
        recording: AttemptRecording,
    ) -> Result<OutboundResponse, HttpError> {
        self.dispatch(req, Some(recording)).await
    }

    async fn dispatch<B: Into<reqwest::Body>>(
        &self,
        req: http::Request<B>,
        recording: Option<AttemptRecording>,
    ) -> Result<OutboundResponse, HttpError> {
        // The Host header must follow the checked URL; its value is not echoed.
        if req.headers().contains_key(http::header::HOST) {
            return Err(HttpError::Request(
                "caller-supplied Host header is not allowed".to_owned(),
            ));
        }
        let req = reqwest::Request::try_from(req)
            .map_err(|e| HttpError::Request(chain_message(&e.without_url())))?;
        // The URL checked is the one reqwest sends to.
        self.policy.check_url(req.url())?;
        if self.key.credential.is_some() {
            let actual = PoolKey::origin_of(req.url()).unwrap_or_default();
            if actual != self.key.origin {
                return Err(HttpError::OriginMismatch {
                    expected: self.key.origin.clone(),
                    actual,
                });
            }
        }
        let captured = recording.as_ref().map(|recording| {
            let body = req
                .body()
                .and_then(reqwest::Body::as_bytes)
                .unwrap_or_default();
            recording.request(req.method(), req.url(), req.headers(), body)
        });
        let response = match self.inner.execute(req).await {
            Ok(response) => response,
            Err(err) => {
                if let Some((recording, captured)) = recording.zip(captured) {
                    recording
                        .no_response(captured)
                        .map_err(|e| record_failure(&e))?;
                }
                return Err(from_reqwest(err));
            }
        };
        let frames = recording
            .zip(captured)
            .map(|(recording, captured)| {
                recording.response_head(captured, response.status(), response.headers())
            })
            .transpose()
            .map_err(|e| record_failure(&e))?;
        Ok(OutboundResponse {
            status: response.status(),
            headers: response.headers().clone(),
            body: response,
            frames,
        })
    }
}

/// Response head plus an unread body.
pub struct OutboundResponse {
    /// Status code.
    pub status: http::StatusCode,
    /// Response headers.
    pub headers: http::HeaderMap,
    body: reqwest::Response,
    frames: Option<FrameRecorder>,
}

// Manual: `reqwest::Response`'s Debug prints the request URL; header values may echo it.
impl fmt::Debug for OutboundResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutboundResponse")
            .field("status", &self.status)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl OutboundResponse {
    /// The body as chunks in arrival order; a transport failure mid-body is the last item.
    pub fn into_stream(self) -> impl Stream<Item = Result<Bytes, HttpError>> + Send {
        tee_frames(crate::stream::body_chunks(self.body), self.frames)
    }

    /// Reads the whole body, failing once it exceeds `max` bytes.
    pub async fn bytes_limited(mut self, max: usize) -> Result<Bytes, HttpError> {
        let too_large = HttpError::BodyTooLarge { max };
        if let Some(len) = self.body.content_length()
            && u64::try_from(max).is_ok_and(|max| len > max)
        {
            return Err(too_large);
        }
        let mut buf = BytesMut::new();
        while let Some(chunk) = self.body.chunk().await.map_err(from_reqwest)? {
            if buf.len().saturating_add(chunk.len()) > max {
                return Err(too_large);
            }
            if let Some(frames) = self.frames.as_mut() {
                frames.push(&chunk);
            }
            buf.extend_from_slice(&chunk);
        }
        if let Some(frames) = self.frames.take() {
            frames.finish().map_err(|e| record_failure(&e))?;
        }
        Ok(buf.freeze())
    }
}
