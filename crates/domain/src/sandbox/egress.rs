//! Egress allowlist of one runner instance: default deny, exact host and port, and a floor of
//! addresses no spec can lift (the same set `UrlPolicy` refuses, design §8.10.13).

use std::net::IpAddr;

use crate::mcp::stdio::EgressTarget;
use crate::net::{is_internal_ip, is_never_reachable};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EgressPolicy {
    allowed: Vec<(String, u16)>,
}

fn canonical_host(host: &str) -> String {
    host.trim_end_matches('.').to_ascii_lowercase()
}

pub fn ip_always_denied(ip: IpAddr) -> bool {
    is_internal_ip(ip) || is_never_reachable(ip)
}

impl EgressPolicy {
    /// The spec's targets plus the ones the runner adds itself. A target that is an address in
    /// the always-denied set is dropped, whatever the spec says.
    pub fn new(spec: &[EgressTarget], runner_added: &[EgressTarget]) -> EgressPolicy {
        let allowed = spec
            .iter()
            .chain(runner_added)
            .filter(|t| {
                let host = canonical_host(&t.host);
                let bare = host.trim_start_matches('[').trim_end_matches(']');
                t.port != 0 && !bare.parse::<IpAddr>().is_ok_and(ip_always_denied)
            })
            .map(|t| (canonical_host(&t.host), t.port))
            .collect();
        EgressPolicy { allowed }
    }

    pub fn is_empty(&self) -> bool {
        self.allowed.is_empty()
    }

    pub fn targets(&self) -> &[(String, u16)] {
        &self.allowed
    }

    pub fn allows(&self, host: &str, port: u16) -> bool {
        let host = canonical_host(host);
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        if bare.parse::<IpAddr>().is_ok_and(ip_always_denied) {
            return false;
        }
        self.allowed
            .iter()
            .any(|(allowed_host, allowed_port)| *allowed_host == host && *allowed_port == port)
    }
}
