//! K8s Service endpoints (§8.14.1): pods found by DNS only, one picked per attempt (round robin or
//! rendezvous hashing), and the connection pinned to that pod while the Service host name stays
//! the URL authority, `Host` header and TLS server name.

use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use hickory_resolver::TokioResolver;
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::policy::K8sEndpoint;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};

use crate::error::{HttpError, PolicyViolation};
use crate::resolver::{Lookup, NameResolver};

/// Cloud metadata endpoints outside link-local (link-local is refused whole): AWS IMDS over
/// IPv6 and Alibaba Cloud.
const METADATA: [IpAddr; 2] = [
    IpAddr::V6(Ipv6Addr::new(0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x254)),
    IpAddr::V4(Ipv4Addr::new(100, 100, 100, 200)),
];

/// The DNS resolver of K8s discovery. NXDOMAIN and NODATA answer `Ok` with no addresses: an
/// authoritative "no pods", unlike a failure.
#[derive(Clone)]
pub struct HickoryResolver {
    inner: TokioResolver,
}

impl HickoryResolver {
    /// Reads the system resolver configuration (`/etc/resolv.conf`).
    pub fn from_system_conf() -> Result<Self, HttpError> {
        let builder = TokioResolver::builder_tokio()
            .map_err(|e| HttpError::Build(format!("k8s dns resolver: {e}")))?;
        Ok(Self {
            inner: builder.build(),
        })
    }
}

impl NameResolver for HickoryResolver {
    fn lookup(&self, host: &str) -> Lookup {
        let inner = self.inner.clone();
        let host = host.to_owned();
        Box::pin(async move {
            match inner.lookup_ip(host.as_str()).await {
                Ok(found) => Ok(found.iter().collect()),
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

/// DNS pod discovery and pod selection, shared by every K8s deployment of the instance.
#[derive(Clone)]
pub struct K8sDiscovery {
    resolver: Arc<dyn NameResolver>,
    inner: Arc<Inner>,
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
        }
    }

    /// The Service's pods, sorted. Looked up again once `refresh_secs` passed, by one task per
    /// Service while the others keep the previous set. An empty answer (NXDOMAIN/NODATA) is an
    /// empty set; a failure or a lookup slower than `dns_timeout_ms` keeps the previous set,
    /// and is an error when there is none.
    pub async fn pods(&self, ep: &K8sEndpoint) -> Result<Vec<IpAddr>, HttpError> {
        let entry = self.entry(ep);
        let refresh = Duration::from_secs(u64::from(ep.refresh_secs.get()));
        if let Some(ips) = entry.fresh(refresh, Instant::now()) {
            return Ok(ips);
        }
        let _refreshing = match (entry.cached(), entry.refresh.try_lock()) {
            (_, Ok(guard)) => guard,
            (Some(stale), Err(_)) => return Ok(stale),
            (None, Err(_)) => entry.refresh.lock().await,
        };
        if let Some(ips) = entry.fresh(refresh, Instant::now()) {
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
                Ok(ips)
            }
            Ok(Err(err)) => keep_previous(&mut state, ep, &err.to_string()),
            Err(_) => keep_previous(&mut state, ep, "lookup timed out"),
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

/// The K8s exception to `UrlPolicy`: a pod address is reachable only when it is none of
/// loopback, unspecified, link-local or a cloud metadata address, lies in the endpoint's
/// `allowed_cidrs`, and is in the set DNS returned for the Service.
pub fn check_pinned(
    ip: IpAddr,
    ep: &K8sEndpoint,
    resolved: &[IpAddr],
) -> Result<(), PolicyViolation> {
    let ip = ip.to_canonical();
    let link_local = match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => v6.is_unicast_link_local(),
    };
    if ip.is_loopback() || ip.is_unspecified() || link_local || METADATA.contains(&ip) {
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
