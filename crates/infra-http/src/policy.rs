//! `UrlPolicy`: which URLs and addresses outbound requests may reach (D20).

use std::net::IpAddr;

use ipnet::IpNet;
use litellm_domain::net::{is_internal_ip, is_never_reachable};
use url::{Host, Url};

use crate::error::PolicyViolation;

const ALLOWED_SCHEMES: [&str; 2] = ["http", "https"];

/// Cloud metadata host names (D20); compared lowercased without a trailing dot.
const DENIED_HOSTS: [&str; 3] = ["metadata.google.internal", "metadata", "instance-data"];

/// Outbound destination policy. Internal addresses (`litellm_domain::net::is_internal_ip`) are
/// refused unless covered by `allow_private`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct UrlPolicy {
    /// Internal networks this policy explicitly permits.
    pub allow_private: Vec<IpNet>,
}

impl UrlPolicy {
    /// Refuses every internal address.
    pub fn public_only() -> Self {
        Self::default()
    }

    /// Permits the listed internal networks (and nothing else internal). Link-local, cloud
    /// metadata, multicast and unspecified addresses stay refused whatever the list says.
    pub fn with_allowed(nets: Vec<IpNet>) -> Self {
        Self {
            allow_private: nets,
        }
    }

    /// Checks one address. IPv4-mapped IPv6 is judged (and reported) as its IPv4 form, so an
    /// IPv4 allow-list entry covers both spellings.
    pub fn check_ip(&self, ip: IpAddr) -> Result<(), PolicyViolation> {
        let ip = ip.to_canonical();
        let floor = is_never_reachable(ip) && !ip.is_loopback();
        let allowed = self.allow_private.iter().any(|net| net.contains(&ip)) && !floor;
        if !is_internal_ip(ip) || allowed {
            Ok(())
        } else {
            Err(PolicyViolation::PrivateAddress(ip))
        }
    }

    /// Checks scheme, userinfo, IP-literal host and denied host names. `url::Url` parses hosts
    /// of special schemes per WHATWG, so decimal, hex, octal and shortened IPv4 spellings arrive
    /// here as `Host::Ipv4`. Domain names are checked again, per resolved address, at connect.
    pub fn check_url(&self, url: &Url) -> Result<(), PolicyViolation> {
        let scheme = url.scheme();
        if !ALLOWED_SCHEMES.contains(&scheme) {
            return Err(PolicyViolation::Scheme(scheme.to_owned()));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(PolicyViolation::Userinfo);
        }
        match url.host() {
            Some(Host::Ipv4(v4)) => self.check_ip(IpAddr::V4(v4)),
            Some(Host::Ipv6(v6)) => self.check_ip(IpAddr::V6(v6)),
            Some(Host::Domain(name)) => self.check_host_name(name),
            None => Err(PolicyViolation::DeniedHost(String::new())),
        }
    }

    /// Checks a host name against the deny list.
    pub(crate) fn check_host_name(&self, name: &str) -> Result<(), PolicyViolation> {
        let name = name.trim_end_matches('.').to_ascii_lowercase();
        if DENIED_HOSTS.contains(&name.as_str()) {
            Err(PolicyViolation::DeniedHost(name))
        } else {
            Ok(())
        }
    }
}
