//! Error types of the outbound client.

use std::error::Error as StdError;
use std::net::IpAddr;

/// Why `UrlPolicy` refused a URL or a resolved address.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyViolation {
    /// Only `http` and `https` are allowed.
    #[error("url scheme `{0}` is not allowed")]
    Scheme(String),
    /// URLs carrying `user:password@` are refused (credentials travel in headers only).
    #[error("url userinfo is not allowed")]
    Userinfo,
    /// The address is internal and not in the policy's allow-list.
    #[error("address {0} is internal and not allowed")]
    PrivateAddress(IpAddr),
    /// The host name is on the deny list (cloud metadata names).
    #[error("host `{0}` is denied")]
    DeniedHost(String),
    /// The host resolved to no addresses.
    #[error("host resolved to no addresses")]
    NoAddresses,
    /// An organization host-name target while `OrgHostnameTargets::Refuse` and a proxy are set.
    #[error("host `{0}` must not be reached directly while an outbound proxy is required")]
    HostnameBehindProxy(String),
    /// A K8s pod address that is loopback, unspecified, link-local or cloud metadata.
    #[error("pod address {0} is never reachable")]
    PodDenied(IpAddr),
    /// A K8s pod address outside the endpoint's `allowed_cidrs`.
    #[error("pod address {0} is outside the endpoint's allowed networks")]
    PodOutsideCidrs(IpAddr),
    /// A K8s pod address the Service name did not resolve to.
    #[error("pod address {0} is not among the service's resolved addresses")]
    PodNotResolved(IpAddr),
    /// A K8s Service endpoint on an organization's deployment (global deployments only).
    #[error("k8s service endpoints are limited to global deployments")]
    K8sNotGlobal,
}

/// Errors of `HttpClients` and `OutboundClient`.
#[derive(Debug, Clone, thiserror::Error)]
pub enum HttpError {
    /// The URL or a resolved address violates the policy; nothing was sent.
    #[error("url policy violation: {0}")]
    Policy(#[from] PolicyViolation),
    /// A credential-bound client was asked to send to another origin; nothing was sent.
    #[error("credential-bound client for `{expected}` refused origin `{actual}`")]
    OriginMismatch {
        /// Origin the client is bound to.
        expected: String,
        /// Origin of the refused request.
        actual: String,
    },
    /// Request timeout after the connection was established (a connect timeout is `Connect`).
    #[error("request timed out")]
    Timeout,
    /// Connection could not be established.
    #[error("connect failed: {0}")]
    Connect(String),
    /// Response body exceeds the caller's limit.
    #[error("response body exceeds {max} bytes")]
    BodyTooLarge {
        /// The limit.
        max: usize,
    },
    /// Invalid TLS material.
    #[error("tls error: {0}")]
    Tls(String),
    /// Client construction failed.
    #[error("client build failed: {0}")]
    Build(String),
    /// The request itself is malformed (URI not absolute, unparsable).
    #[error("invalid request: {0}")]
    Request(String),
    /// Transport failure after the connection was established (reset, protocol error).
    #[error("transport error: {0}")]
    Transport(String),
}

/// `err` followed by its `source()` chain, joined with `: `.
pub(crate) fn chain_message(err: &(dyn StdError + 'static)) -> String {
    let mut msg = err.to_string();
    let mut cur = err.source();
    while let Some(e) = cur {
        msg.push_str(": ");
        msg.push_str(&e.to_string());
        cur = e.source();
    }
    msg
}

/// Maps a reqwest error; a `PolicyViolation` raised by the resolver anywhere in the source
/// chain wins over the transport classification. The URL is stripped first.
pub(crate) fn from_reqwest(err: reqwest::Error) -> HttpError {
    // The request URL may carry userinfo, query secrets or a fragment: never in an error.
    let err = err.without_url();
    let mut cur: Option<&(dyn StdError + 'static)> = Some(&err);
    while let Some(e) = cur {
        if let Some(violation) = e.downcast_ref::<PolicyViolation>() {
            return HttpError::Policy(violation.clone());
        }
        cur = e.source();
    }
    // A connect timeout is also a timeout; it is reported as `Connect` because nothing was sent.
    if err.is_connect() {
        HttpError::Connect(chain_message(&err))
    } else if err.is_timeout() {
        HttpError::Timeout
    } else if err.is_builder() {
        HttpError::Request(chain_message(&err))
    } else {
        HttpError::Transport(chain_message(&err))
    }
}
