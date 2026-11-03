//! The request context of every API request (design §8.21.9, D4, R-5): the client IP through
//! the configured trusted proxies, and the identity headers only a trusted proxy may set.

use std::collections::BTreeMap;
use std::net::SocketAddr;

use http::HeaderMap;
use http::request::Parts;
use ipnet::IpNet;
use litellm_app::auth::RequestContext;
use litellm_domain::net::{client_ip, is_trusted_proxy};

const X_FORWARDED_FOR: &str = "x-forwarded-for";

/// `[server.trusted_proxies]` of the bootstrap configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedProxies {
    pub cidrs: Vec<IpNet>,
    /// How many `X-Forwarded-For` entries are read from the right (1–8).
    pub xff_hops: u8,
}

/// The context of the request in `parts` from TCP `peer`, matched to `route`. The webhook headers
/// are collected from any peer, the identity headers only from a trusted one. A value of
/// `X-Forwarded-For` that is not visible ASCII counts as an unparsable entry.
pub fn request_context(
    parts: &Parts,
    peer: SocketAddr,
    tp: &TrustedProxies,
    route: &str,
    identity_header_names: &[String],
    webhook_header_names: &[String],
) -> RequestContext {
    let peer = peer.ip().to_canonical();
    let xff: Vec<&str> = parts
        .headers
        .get_all(X_FORWARDED_FOR)
        .iter()
        .map(|v| v.to_str().unwrap_or(""))
        .collect();
    let trusted_peer = is_trusted_proxy(peer, &tp.cidrs);
    RequestContext {
        peer,
        client_ip: client_ip(peer, &xff, &tp.cidrs, tp.xff_hops),
        method: parts.method.to_string(),
        route: route.to_owned(),
        trusted_peer,
        identity_headers: if trusted_peer {
            single_valued_headers(&parts.headers, identity_header_names)
        } else {
            BTreeMap::new()
        },
        webhook_headers: single_valued_headers(&parts.headers, webhook_header_names),
    }
}

/// The configured headers sent exactly once with a visible-ASCII value; a header sent twice is
/// ambiguous and left out.
fn single_valued_headers(headers: &HeaderMap, names: &[String]) -> BTreeMap<String, String> {
    names
        .iter()
        .map(|name| name.to_ascii_lowercase())
        .filter_map(|name| {
            let mut values = headers.get_all(name.as_str()).iter();
            match (values.next(), values.next()) {
                (Some(value), None) => {
                    let value = value.to_str().ok()?.to_owned();
                    Some((name, value))
                }
                _ => None,
            }
        })
        .collect()
}
