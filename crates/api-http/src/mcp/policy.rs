//! What the bootstrap configuration decides about downstream MCP traffic: which hosts and origins
//! may reach the routes, which protocol versions are served, which capabilities are switched off
//! and how large a message may be (design §8.10.5).

use std::collections::BTreeSet;

use http::HeaderMap;
use http::header::{HOST, ORIGIN};
use http::uri::Authority;
use url::Url;

/// The protocol versions the gateway knows how to serve.
pub const KNOWN_VERSIONS: [&str; 5] = [
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
    "2026-07-28",
];

/// An allowlist of `Host` authorities and browser `Origin`s. Both lists are allowlists: an empty
/// one admits nothing, so a gateway without them configured refuses browsers and rebinding
/// attacks alike rather than trusting whoever connects.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostOriginPolicy {
    /// `host` (any port) or `host:port`, compared case-insensitively.
    pub allowed_hosts: Vec<String>,
    /// `scheme://host` or `scheme://host:port`, compared per RFC 6454. A request without an
    /// `Origin` header (not a browser) is not subject to this list.
    pub allowed_origins: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginRefusal {
    Host,
    Origin,
}

impl HostOriginPolicy {
    /// Checks the `Host` header and, for HTTP/2, the authority of the request target: every one
    /// that is present must be allowed, and one of them must be present.
    pub fn check(
        &self,
        headers: &HeaderMap,
        authority: Option<&Authority>,
    ) -> Result<(), OriginRefusal> {
        let header = match headers.get(HOST) {
            Some(value) => Some(value.to_str().map_err(|_| OriginRefusal::Host)?),
            None => None,
        };
        let declared = [header, authority.map(Authority::as_str)];
        if declared.iter().all(Option::is_none)
            || declared
                .iter()
                .flatten()
                .any(|host| !self.host_allowed(host))
        {
            return Err(OriginRefusal::Host);
        }
        let mut origins = headers.get_all(ORIGIN).iter();
        match (origins.next(), origins.next()) {
            (None, _) => Ok(()),
            (Some(value), None) => {
                let origin = value.to_str().map_err(|_| OriginRefusal::Origin)?;
                if self.origin_allowed(origin) {
                    Ok(())
                } else {
                    Err(OriginRefusal::Origin)
                }
            }
            (Some(_), Some(_)) => Err(OriginRefusal::Origin),
        }
    }

    fn host_allowed(&self, authority: &str) -> bool {
        let Some((host, port)) = split_authority(authority) else {
            return false;
        };
        self.allowed_hosts.iter().any(|entry| {
            let Some((allowed_host, allowed_port)) = split_authority(entry) else {
                return false;
            };
            allowed_host == host && (allowed_port.is_none() || allowed_port == port)
        })
    }

    /// Whether `origin` is exactly one of the allowed origins (RFC 6454: scheme, host and port
    /// with the scheme's default port filled in).
    pub fn origin_allowed(&self, origin: &str) -> bool {
        let Some(wanted) = origin_triple(origin) else {
            return false;
        };
        self.allowed_origins
            .iter()
            .filter_map(|allowed| origin_triple(allowed))
            .any(|allowed| allowed == wanted)
    }
}

type HostPort = (String, Option<u16>);

/// A lowercase host and optional port. IPv6 literals keep their brackets.
fn split_authority(authority: &str) -> Option<HostPort> {
    if authority.is_empty() || authority.contains(['/', '@', '?', '#', ' ']) {
        return None;
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let (inner, tail) = rest.split_once(']')?;
        let port = match tail {
            "" => None,
            tail => Some(tail.strip_prefix(':')?.parse::<u16>().ok()?),
        };
        (format!("[{inner}]"), port)
    } else {
        match authority.split_once(':') {
            None => (authority.to_owned(), None),
            Some((host, port)) => (host.to_owned(), Some(port.parse::<u16>().ok()?)),
        }
    };
    if host.is_empty() {
        return None;
    }
    Some((host.to_ascii_lowercase(), port))
}

fn origin_triple(origin: &str) -> Option<(String, String, u16)> {
    let url = Url::parse(origin).ok()?;
    let bare_path = matches!(url.path(), "" | "/");
    if !bare_path || url.query().is_some() || url.fragment().is_some() {
        return None;
    }
    let host = url.host_str()?.to_ascii_lowercase();
    let port = url.port_or_known_default()?;
    Some((url.scheme().to_ascii_lowercase(), host, port))
}

/// The capabilities an operator can switch off for every client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Capability {
    Tools,
    Prompts,
    Resources,
    Completions,
}

impl Capability {
    pub fn from_name(name: &str) -> Option<Capability> {
        match name {
            "tools" => Some(Capability::Tools),
            "prompts" => Some(Capability::Prompts),
            "resources" => Some(Capability::Resources),
            "completions" => Some(Capability::Completions),
            _ => None,
        }
    }
}

/// The versions the gateway announces and the capabilities it hides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolPolicy {
    pub versions: BTreeSet<String>,
    pub disabled_capabilities: BTreeSet<Capability>,
}

impl Default for ProtocolPolicy {
    fn default() -> ProtocolPolicy {
        ProtocolPolicy {
            versions: KNOWN_VERSIONS.iter().map(|v| (*v).to_owned()).collect(),
            disabled_capabilities: BTreeSet::new(),
        }
    }
}

/// The three downstream transports of the interoperability matrix (design §8.10.5, plan P7 OD-9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownstreamTransport {
    StatefulStreamable,
    StatelessStreamable,
    LegacySse,
}

/// The valid cells of OD-9 as `[stateful streamable, stateless streamable, legacy HTTP+SSE]` per
/// version. 2024-11-05 defines only HTTP+SSE; 2025-03-26 to 2025-11-25 allow all three (legacy SSE
/// for backward compatibility); 2026-07-28 removed sessions and `/mcp/sse` (design §8.10.5:
/// "`/mcp/sse` 拒绝 `2026-07-28`", "2026-07-28 客户端默认无状态"), so it is valid on stateless
/// streamable HTTP only.
const VERSION_TRANSPORTS: [(&str, [bool; 3]); 5] = [
    ("2024-11-05", [false, false, true]),
    ("2025-03-26", [true, true, true]),
    ("2025-06-18", [true, true, true]),
    ("2025-11-25", [true, true, true]),
    ("2026-07-28", [false, true, false]),
];

impl ProtocolPolicy {
    /// Whether `version` may be spoken over `transport`. A version outside the table is left to
    /// the `serves` check and to rmcp's negotiation.
    pub fn transport_allows(&self, version: &str, transport: DownstreamTransport) -> bool {
        let index = match transport {
            DownstreamTransport::StatefulStreamable => 0,
            DownstreamTransport::StatelessStreamable => 1,
            DownstreamTransport::LegacySse => 2,
        };
        VERSION_TRANSPORTS
            .iter()
            .find(|(known, _)| *known == version)
            .is_none_or(|(_, cells)| cells.get(index).copied().unwrap_or(false))
    }

    pub fn serves(&self, version: &str) -> bool {
        self.versions.contains(version)
    }

    pub fn enabled(&self, capability: Capability) -> bool {
        !self.disabled_capabilities.contains(&capability)
    }
}

/// Size limits of downstream traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpLimits {
    /// The largest accepted request body; a larger one is refused with 413.
    pub max_message_bytes: usize,
    /// The largest SSE event a legacy SSE stream writes.
    pub max_sse_event_bytes: usize,
}
