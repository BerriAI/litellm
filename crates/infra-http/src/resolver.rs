//! Name resolution with the policy applied to every resolved address.

use std::fmt;
use std::future::Future;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;

use reqwest::dns::{Addrs, Name, Resolve, Resolving};

use crate::error::PolicyViolation;
use crate::policy::UrlPolicy;

/// Future returned by `NameResolver::lookup`.
pub type Lookup = Pin<Box<dyn Future<Output = io::Result<Vec<IpAddr>>> + Send>>;

/// Why a policy-checked resolution failed: the `PolicyViolation` or the resolver's `io::Error`,
/// boxed as itself so that a caller can tell them apart.
pub type ResolveError = Box<dyn std::error::Error + Send + Sync>;

/// Source of host-name answers. `PolicyResolver` checks whatever it returns, so a resolver
/// can never widen what the policy permits.
pub trait NameResolver: Send + Sync + 'static {
    /// Every address `host` resolves to.
    fn lookup(&self, host: &str) -> Lookup;
}

/// The operating system resolver (`getaddrinfo`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemResolver;

impl NameResolver for SystemResolver {
    fn lookup(&self, host: &str) -> Lookup {
        let host = host.to_owned();
        Box::pin(async move {
            let addrs = tokio::net::lookup_host((host.as_str(), 0)).await?;
            Ok(addrs.map(|addr| addr.ip()).collect())
        })
    }
}

/// Every address `host` resolves to through `inner`; when `checked`, the host name and each
/// address pass `policy`, and one violating answer refuses the whole name (a connector may try
/// any of them).
async fn checked_lookup(
    policy: &UrlPolicy,
    inner: &dyn NameResolver,
    host: &str,
    checked: bool,
) -> Result<Vec<IpAddr>, ResolveError> {
    if checked {
        policy.check_host_name(host)?;
    }
    let ips = inner.lookup(host).await?;
    if ips.is_empty() {
        return Err(PolicyViolation::NoAddresses.into());
    }
    if checked {
        for ip in &ips {
            policy.check_ip(*ip)?;
        }
    }
    Ok(ips)
}

/// reqwest resolver of one pooled client. The connector connects only to the addresses this
/// returns, so the addresses checked here are exactly the addresses the socket reaches.
pub(crate) struct PolicyResolver {
    policy: UrlPolicy,
    inner: Arc<dyn NameResolver>,
    /// Host of the configured outbound proxy: the only name resolved when a proxy is set; the
    /// proxy itself resolves request targets (D19), so its own address is not policy-checked.
    proxy_host: Option<String>,
}

impl PolicyResolver {
    pub(crate) fn new(
        policy: UrlPolicy,
        inner: Arc<dyn NameResolver>,
        proxy_host: Option<String>,
    ) -> Self {
        Self {
            policy,
            inner,
            proxy_host,
        }
    }
}

impl Resolve for PolicyResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_owned();
        let policy = self.policy.clone();
        let checked = self.proxy_host.as_deref() != Some(host.as_str());
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            let ips = checked_lookup(&policy, &*inner, &host, checked).await?;
            let addrs: Addrs = Box::new(ips.into_iter().map(|ip| SocketAddr::new(ip, 0)));
            Ok(addrs)
        })
    }
}

/// The resolver of a connector the gateway does not build itself (the AWS SDK's HTTP/2 client
/// of the Bedrock bidirectional stream): the check of every pooled client, so every address the
/// connector dials passed `policy`. It never goes through the outbound proxy, so every name is
/// checked.
#[derive(Clone)]
pub struct PolicyLookup {
    policy: UrlPolicy,
    inner: Arc<dyn NameResolver>,
}

impl PolicyLookup {
    pub(crate) fn new(policy: UrlPolicy, inner: Arc<dyn NameResolver>) -> Self {
        Self { policy, inner }
    }

    /// Every address `host` resolves to, each one allowed by the policy; one that is not
    /// refuses the whole name.
    pub fn resolve(
        &self,
        host: &str,
    ) -> impl Future<Output = Result<Vec<IpAddr>, ResolveError>> + Send + 'static {
        let policy = self.policy.clone();
        let inner = Arc::clone(&self.inner);
        let host = host.to_owned();
        async move { checked_lookup(&policy, &*inner, &host, true).await }
    }
}

impl fmt::Debug for PolicyLookup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PolicyLookup")
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}
