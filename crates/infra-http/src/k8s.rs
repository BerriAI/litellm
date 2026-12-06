//! K8s Service endpoints (§8.14.1): pods found by DNS only, one picked per attempt (round robin or
//! rendezvous hashing), and the connection pinned to that pod while the Service host name stays
//! the URL authority, `Host` header and TLS server name.

use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use hickory_resolver::TokioResolver;
use hickory_resolver::config::{LookupIpStrategy, NameServerConfig, ResolverConfig};
use hickory_resolver::net::runtime::TokioRuntimeProvider;
use hickory_resolver::proto::rr::Name as DnsName;
use litellm_domain::ids::DeploymentId;
use litellm_domain::net::is_never_reachable;
use litellm_domain::router::policy::K8sEndpoint;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use tokio::sync::OnceCell;

use crate::error::{HttpError, PolicyViolation};
use crate::resolver::{Lookup, NameResolver};

const SYSTEM_RESOLV_CONF: &str = "/etc/resolv.conf";

/// The DNS resolver of K8s discovery. NXDOMAIN and NODATA answer `Ok` with no addresses: an
/// authoritative "no pods", unlike a failure. Built from `resolv.conf` on the first lookup, so
/// an unusable configuration only fails K8s lookups (each retries the build), never startup.
/// Both address families are asked for and nothing is cached: `refresh_secs`, not the DNS TTL,
/// decides freshness.
#[derive(Clone)]
pub struct HickoryResolver {
    conf: Arc<PathBuf>,
    inner: Arc<OnceCell<TokioResolver>>,
    /// Set by the first failed build: the ERROR is logged once, later failures at DEBUG.
    build_failed: Arc<AtomicBool>,
}

impl HickoryResolver {
    /// Reads the system configuration, `/etc/resolv.conf`.
    pub fn system() -> Self {
        Self::from_resolv_conf(SYSTEM_RESOLV_CONF)
    }

    /// Reads the `resolv.conf`-format file at `path`.
    pub fn from_resolv_conf(path: impl Into<PathBuf>) -> Self {
        Self {
            conf: Arc::new(path.into()),
            inner: Arc::new(OnceCell::new()),
            build_failed: Arc::new(AtomicBool::new(false)),
        }
    }

    async fn resolver(&self) -> io::Result<&TokioResolver> {
        self.inner
            .get_or_try_init(|| build_resolver(&self.conf))
            .await
            .inspect_err(|err| {
                let conf = self.conf.display();
                if self.build_failed.swap(true, Ordering::Relaxed) {
                    tracing::debug!(%conf, "k8s dns resolver still unavailable: {err}");
                } else {
                    tracing::error!(%conf, "k8s dns resolver unavailable: {err}");
                }
            })
    }
}

async fn build_resolver(conf: &Path) -> io::Result<TokioResolver> {
    let data = tokio::fs::read(conf).await?;
    let parsed = resolv_conf::Config::parse(&data).map_err(io::Error::other)?;
    let mut builder = TokioResolver::builder_with_config(
        resolver_config(&parsed)?,
        TokioRuntimeProvider::default(),
    );
    let opts = builder.options_mut();
    opts.ndots = usize::try_from(parsed.ndots).map_err(io::Error::other)?;
    opts.timeout = Duration::from_secs(u64::from(parsed.timeout));
    opts.attempts = usize::try_from(parsed.attempts).map_err(io::Error::other)?;
    opts.edns0 = parsed.edns0;
    opts.ip_strategy = LookupIpStrategy::Ipv4AndIpv6;
    opts.cache_size = 0;
    builder.build().map_err(io::Error::other)
}

/// The servers and names of a parsed `resolv.conf`, read as glibc reads them: each name server over
/// UDP and TCP on port 53, the domain (else the host name's suffix) and the last `search` or
/// `domain` list; a file that names no server is an error. Its `ndots`, `timeout`, `attempts` and
/// `edns0` options are the resolver options `build_resolver` sets. hickory 0.26 no longer offers
/// its own parser on Apple targets, so the gateway reads the file itself on every target.
fn resolver_config(parsed: &resolv_conf::Config) -> io::Result<ResolverConfig> {
    let name_servers: Vec<NameServerConfig> = parsed
        .nameservers
        .iter()
        .map(|ip| NameServerConfig::udp_and_tcp(ip.into()))
        .collect();
    if name_servers.is_empty() {
        return Err(io::Error::other("the resolv.conf names no nameserver"));
    }
    // A host name the system accepts may still not be a valid DNS name: then there is no domain.
    let domain = parsed
        .get_system_domain()
        .and_then(|domain| DnsName::from_str(&domain).ok());
    let search = parsed
        .get_last_search_or_domain()
        .filter(|domain| domain.as_str() != "--")
        .map(|domain| DnsName::from_str_relaxed(domain).map_err(io::Error::other))
        .collect::<io::Result<Vec<DnsName>>>()?;
    Ok(ResolverConfig::from_parts(domain, search, name_servers))
}

impl NameResolver for HickoryResolver {
    fn lookup(&self, host: &str) -> Lookup {
        let this = self.clone();
        let host = host.to_owned();
        Box::pin(async move {
            match this.resolver().await?.lookup_ip(host.as_str()).await {
                Ok(found) => Ok(found.into_iter().collect()),
                Err(e) if e.is_nx_domain() || e.is_no_records_found() => Ok(Vec::new()),
                Err(e) => Err(io::Error::other(e.to_string())),
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ServiceKey {
    host: String,
    port: u16,
}

impl ServiceKey {
    fn of(ep: &K8sEndpoint) -> Self {
        Self {
            host: ep.service_host.clone(),
            port: ep.port.get(),
        }
    }
}

#[derive(Debug)]
struct Resolved {
    /// Sorted and deduplicated; `None` until a lookup succeeded.
    ips: Option<Vec<IpAddr>>,
    refreshed_at: Option<Instant>,
    last_used: Instant,
    idle_evict: Duration,
}

#[derive(Debug)]
struct ServiceEntry {
    /// Held by the one task looking the Service up.
    refresh: tokio::sync::Mutex<()>,
    state: Mutex<Resolved>,
}

impl ServiceEntry {
    fn state(&self) -> MutexGuard<'_, Resolved> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn fresh(&self, refresh: Duration, now: Instant) -> Option<Vec<IpAddr>> {
        let state = self.state();
        let refreshed_at = state.refreshed_at?;
        let fresh = now.saturating_duration_since(refreshed_at) < refresh;
        fresh.then(|| state.ips.clone()).flatten()
    }

    fn cached(&self) -> Option<Vec<IpAddr>> {
        self.state().ips.clone()
    }
}

#[derive(Debug, Default)]
struct Inner {
    entries: Mutex<HashMap<ServiceKey, Arc<ServiceEntry>>>,
    cursors: Mutex<HashMap<DeploymentId, usize>>,
}

/// Receives what discovery learns, for metrics (`lgw_k8s_pods`, `lgw_k8s_dns_errors_total`).
pub trait K8sObserver: Send + Sync {
    /// A lookup for `deployment` succeeded and found `n` pods (zero is an authoritative answer).
    fn pods(&self, deployment: &str, n: u32);

    /// A lookup failed without an authoritative answer: a timeout, SERVFAIL or an unusable
    /// resolver configuration.
    fn dns_error(&self);
}

/// DNS pod discovery and pod selection, shared by every K8s deployment of the instance.
#[derive(Clone)]
pub struct K8sDiscovery {
    resolver: Arc<dyn NameResolver>,
    inner: Arc<Inner>,
    observer: Option<Arc<dyn K8sObserver>>,
}

impl std::fmt::Debug for K8sDiscovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("K8sDiscovery").finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl K8sDiscovery {
    pub fn new(resolver: Arc<dyn NameResolver>) -> Self {
        Self {
            resolver,
            inner: Arc::default(),
            observer: None,
        }
    }

    /// The same discovery, reporting to `observer`.
    pub fn with_observer(mut self, observer: Arc<dyn K8sObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// The Service's pods, sorted. Looked up again once `refresh_secs` passed, by one task per
    /// Service while the others keep the previous set. An empty answer (NXDOMAIN/NODATA) is an
    /// empty set; a failure or a lookup slower than `dns_timeout_ms` keeps the previous set,
    /// and is an error when there is none. The observer hears of each lookup made for
    /// `deployment`.
    pub async fn pods(
        &self,
        deployment: DeploymentId,
        ep: &K8sEndpoint,
    ) -> Result<Vec<IpAddr>, HttpError> {
        self.lookup(deployment, ep, false).await
    }

    /// [`K8sDiscovery::pods`] that looks up again whatever the age of the set (an operator's
    /// question, `GET /deployments/{id}/k8s-pods`); the answer is kept for the router like any
    /// other lookup.
    pub async fn fresh_pods(
        &self,
        deployment: DeploymentId,
        ep: &K8sEndpoint,
    ) -> Result<Vec<IpAddr>, HttpError> {
        self.lookup(deployment, ep, true).await
    }

    async fn lookup(
        &self,
        deployment: DeploymentId,
        ep: &K8sEndpoint,
        force: bool,
    ) -> Result<Vec<IpAddr>, HttpError> {
        let entry = self.entry(ep);
        let refresh = Duration::from_secs(u64::from(ep.refresh_secs.get()));
        if !force && let Some(ips) = entry.fresh(refresh, Instant::now()) {
            return Ok(ips);
        }
        let _refreshing = match (entry.cached(), entry.refresh.try_lock(), force) {
            (_, Ok(guard), _) => guard,
            (Some(stale), Err(_), false) => return Ok(stale),
            (_, Err(_), _) => entry.refresh.lock().await,
        };
        if !force && let Some(ips) = entry.fresh(refresh, Instant::now()) {
            return Ok(ips);
        }
        let timeout = Duration::from_millis(u64::from(ep.dns_timeout_ms.get()));
        let answer = tokio::time::timeout(timeout, self.resolver.lookup(&ep.service_host)).await;
        let mut state = entry.state();
        state.refreshed_at = Some(Instant::now());
        match answer {
            Ok(Ok(mut ips)) => {
                ips.sort_unstable();
                ips.dedup();
                state.ips = Some(ips.clone());
                if let Some(observer) = &self.observer {
                    let pods = u32::try_from(ips.len()).unwrap_or(u32::MAX);
                    observer.pods(&deployment.to_string(), pods);
                }
                Ok(ips)
            }
            Ok(Err(err)) => {
                self.dns_error();
                keep_previous(&mut state, ep, &err.to_string())
            }
            Err(_) => {
                self.dns_error();
                keep_previous(&mut state, ep, "lookup timed out")
            }
        }
    }

    fn dns_error(&self) {
        if let Some(observer) = &self.observer {
            observer.dns_error();
        }
    }

    /// The pod of one attempt. With a session: rendezvous ranking, `attempt_index`-th pod
    /// (wrapping). Without: the deployment's round-robin cursor, which survives set changes.
    pub fn select(
        &self,
        deployment: DeploymentId,
        pods: &[IpAddr],
        session: Option<&str>,
        attempt_index: u16,
    ) -> Option<IpAddr> {
        let n = pods.len();
        if n == 0 {
            return None;
        }
        match session {
            Some(session) => rendezvous_rank(session, pods)
                .get(usize::from(attempt_index) % n)
                .copied(),
            None => {
                let mut cursors = lock(&self.inner.cursors);
                let cursor = cursors.entry(deployment).or_default();
                let pick = pods.get(*cursor % n).copied();
                *cursor = cursor.wrapping_add(1);
                pick
            }
        }
    }

    /// The set of the last lookup, without looking up again.
    pub(crate) fn resolved(&self, ep: &K8sEndpoint) -> Vec<IpAddr> {
        lock(&self.inner.entries)
            .get(&ServiceKey::of(ep))
            .and_then(|entry| entry.cached())
            .unwrap_or_default()
    }

    /// The Service's entry, created on first use; entries idle longer than their
    /// `idle_evict_secs` are dropped first.
    fn entry(&self, ep: &K8sEndpoint) -> Arc<ServiceEntry> {
        let now = Instant::now();
        let idle_evict = Duration::from_secs(u64::from(ep.idle_evict_secs.get()));
        let mut entries = lock(&self.inner.entries);
        entries.retain(|_, entry| {
            let state = entry.state();
            now.saturating_duration_since(state.last_used) < state.idle_evict
        });
        let entry = entries.entry(ServiceKey::of(ep)).or_insert_with(|| {
            Arc::new(ServiceEntry {
                refresh: tokio::sync::Mutex::new(()),
                state: Mutex::new(Resolved {
                    ips: None,
                    refreshed_at: None,
                    last_used: now,
                    idle_evict,
                }),
            })
        });
        {
            let mut state = entry.state();
            state.last_used = now;
            state.idle_evict = idle_evict;
        }
        Arc::clone(entry)
    }
}

fn keep_previous(
    state: &mut Resolved,
    ep: &K8sEndpoint,
    reason: &str,
) -> Result<Vec<IpAddr>, HttpError> {
    tracing::warn!(
        service_host = %ep.service_host,
        port = ep.port.get(),
        kept_previous = state.ips.is_some(),
        "k8s service dns lookup failed: {reason}"
    );
    state.ips.clone().ok_or_else(|| {
        HttpError::Connect(format!(
            "k8s service {} dns lookup failed: {reason}",
            ep.service_host
        ))
    })
}

/// `ips` ranked by blake2b-64(`session || 0x00 || ip`) read as a big-endian `u64`, highest
/// first (§8.14.1).
pub fn rendezvous_rank(session: &str, ips: &[IpAddr]) -> Vec<IpAddr> {
    let mut scored: Vec<(u64, IpAddr)> = ips
        .iter()
        .map(|ip| {
            let digest = Blake2b::<U8>::new()
                .chain_update(session.as_bytes())
                .chain_update([0u8])
                .chain_update(ip.to_string().as_bytes())
                .finalize();
            (u64::from_be_bytes(digest.into()), *ip)
        })
        .collect();
    scored.sort_unstable_by(|a, b| b.cmp(a));
    scored.into_iter().map(|(_, ip)| ip).collect()
}

/// The K8s exception to `UrlPolicy`: a pod address is reachable only when it is above the
/// `litellm_domain::net::is_never_reachable` floor, lies in the endpoint's `allowed_cidrs`, and
/// is in the set DNS returned for the Service.
pub fn check_pinned(
    ip: IpAddr,
    ep: &K8sEndpoint,
    resolved: &[IpAddr],
) -> Result<(), PolicyViolation> {
    let ip = ip.to_canonical();
    if is_never_reachable(ip) {
        return Err(PolicyViolation::PodDenied(ip));
    }
    if !ep.allowed_cidrs.iter().any(|net| net.contains(&ip)) {
        return Err(PolicyViolation::PodOutsideCidrs(ip));
    }
    if !resolved.iter().any(|r| r.to_canonical() == ip) {
        return Err(PolicyViolation::PodNotResolved(ip));
    }
    Ok(())
}

/// reqwest resolver of one `(deployment, pod)` client: the Service name resolves to the pinned
/// pod alone, checked at every connect against the discovery's current set (no second lookup).
pub(crate) struct PinnedResolver {
    pub(crate) discovery: K8sDiscovery,
    pub(crate) ep: K8sEndpoint,
    pub(crate) pod: IpAddr,
}

impl Resolve for PinnedResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let checked = if name.as_str().eq_ignore_ascii_case(&self.ep.service_host) {
            let resolved = self.discovery.resolved(&self.ep);
            check_pinned(self.pod, &self.ep, &resolved)
        } else {
            Err(PolicyViolation::DeniedHost(
                name.as_str().to_ascii_lowercase(),
            ))
        };
        let pod = self.pod;
        Box::pin(async move {
            checked?;
            let addrs: Addrs = Box::new(std::iter::once(SocketAddr::new(pod, 0)));
            Ok(addrs)
        })
    }
}
