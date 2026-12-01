//! Redirect URI rules for downstream clients (design §8.10.12).

use std::net::{Ipv4Addr, Ipv6Addr};

use url::{Host, Url};

const MAX_REDIRECT_LEN: usize = 2_048;

/// `host[:port]` or `*.suffix[:port]` of a trusted https origin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginPattern {
    wildcard: bool,
    host: String,
    port: u16,
}

impl OriginPattern {
    pub fn parse(raw: &str) -> Option<OriginPattern> {
        let (wildcard, rest) = match raw.strip_prefix("*.") {
            Some(rest) => (true, rest),
            None => (false, raw),
        };
        let url = Url::parse(&format!("https://{rest}/")).ok()?;
        let plain_host = url.username().is_empty()
            && url.password().is_none()
            && url.path() == "/"
            && url.query().is_none()
            && !rest.contains(['/', '@', '?', '#', '*']);
        let Host::Domain(host) = url.host()? else {
            return None;
        };
        let port = url.port_or_known_default()?;
        (plain_host && (!wildcard || host.contains('.'))).then(|| OriginPattern {
            wildcard,
            host: host.to_owned(),
            port,
        })
    }

    fn matches(&self, host: &str, port: u16) -> bool {
        if port != self.port {
            return false;
        }
        if !self.wildcard {
            return host == self.host;
        }
        host.strip_suffix(self.host.as_str())
            .and_then(|head| head.strip_suffix('.'))
            .is_some_and(|label| !label.is_empty())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedirectPolicy {
    pub gateway_origin: Url,
    pub trusted_https: Vec<OriginPattern>,
    pub native_callbacks: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RedirectInvalid {
    #[error("the redirect uri is malformed")]
    Malformed,
    #[error("the redirect uri must not carry a fragment")]
    Fragment,
    #[error("the redirect uri must not carry userinfo")]
    UserInfo,
    #[error("the redirect uri has no host")]
    MissingHost,
    #[error("the redirect uri contains a backslash")]
    Backslash,
}

pub fn validate_shape(uri: &str) -> Result<Url, RedirectInvalid> {
    if uri.is_empty() || uri.len() > MAX_REDIRECT_LEN {
        return Err(RedirectInvalid::Malformed);
    }
    if uri.contains('\\') {
        return Err(RedirectInvalid::Backslash);
    }
    if uri.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(RedirectInvalid::Malformed);
    }
    let url = Url::parse(uri).map_err(|_| RedirectInvalid::Malformed)?;
    if url.fragment().is_some() {
        return Err(RedirectInvalid::Fragment);
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(RedirectInvalid::UserInfo);
    }
    if url.host().is_none() {
        return Err(RedirectInvalid::MissingHost);
    }
    Ok(url)
}

/// Whether `url` is an http(s) URL on a loopback host, on any port.
pub fn is_loopback(url: &Url) -> bool {
    matches!(url.scheme(), "http" | "https")
        && match url.host() {
            Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
            Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
            Some(Host::Domain(name)) => name == "localhost",
            None => false,
        }
}

fn trusted_https(policy: &RedirectPolicy, url: &Url) -> bool {
    let (Some(Host::Domain(host)), Some(port)) = (url.host(), url.port_or_known_default()) else {
        return false;
    };
    url.scheme() == "https" && policy.trusted_https.iter().any(|p| p.matches(host, port))
}

/// Same origin as the gateway, loopback on any port, a trusted https origin, or a configured
/// native callback (byte-equal to the configured string).
pub fn is_trusted(policy: &RedirectPolicy, raw: &str, url: &Url) -> bool {
    url.origin() == policy.gateway_origin.origin()
        || is_loopback(url)
        || trusted_https(policy, url)
        || policy.native_callbacks.iter().any(|native| native == raw)
}

/// Authorization and token steps compare against the registered values byte for byte.
pub fn exact_match(registered: &[String], presented: &str) -> bool {
    registered
        .iter()
        .any(|r| r.as_bytes() == presented.as_bytes())
}
