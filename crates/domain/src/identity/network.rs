//! Client IP allowlist layers and route ACLs (§8.21.9, §8.17.4 `key_route_acl`).

use std::net::IpAddr;

use ipnet::IpNet;

/// The allowlist of each layer; `None` is an unconfigured layer, `Some(vec![])` denies everything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CidrLayers {
    pub platform: Option<Vec<IpNet>>,
    pub org: Option<Vec<IpNet>>,
    pub key: Option<Vec<IpNet>>,
    pub scim_token: Option<Vec<IpNet>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum DeniedLayer {
    #[error("client ip is outside the platform allowlist")]
    Platform,
    #[error("client ip is outside the organization allowlist")]
    Org,
    #[error("client ip is outside the key allowlist")]
    Key,
    #[error("client ip is outside the scim token allowlist")]
    ScimToken,
}

/// Every configured layer must contain `ip` (the layers intersect); the first failing layer in
/// platform, org, key, SCIM token order is reported. An IPv4-mapped IPv6 address is judged as its
/// IPv4 address, the form `net::client_ip` resolves to.
pub fn allowed(ip: IpAddr, layers: &CidrLayers) -> Result<(), DeniedLayer> {
    let ip = ip.to_canonical();
    [
        (&layers.platform, DeniedLayer::Platform),
        (&layers.org, DeniedLayer::Org),
        (&layers.key, DeniedLayer::Key),
        (&layers.scim_token, DeniedLayer::ScimToken),
    ]
    .into_iter()
    .try_for_each(|(nets, layer)| match nets {
        Some(nets) if !nets.iter().any(|net| net.contains(&ip)) => Err(layer),
        _ => Ok(()),
    })
}

/// No ACL allows every route. Otherwise a canonical `route` must equal an entry or fall under an
/// entry `P/*` (`P` itself or anything below `P/`); an empty ACL allows nothing.
pub fn route_allowed(route: &str, acl: Option<&[String]>) -> bool {
    acl.is_none_or(|acl| {
        route_canonical(route) && acl.iter().any(|pattern| matches(route, pattern))
    })
}

pub const HARNESS_CHAT: &str = "/harness/v1/chat/completions";
pub const HARNESS_COMPLETIONS: &str = "/harness/v1/completions";
pub const HARNESS_MESSAGES: &str = "/harness/v1/messages";
pub const HARNESS_COUNT_TOKENS: &str = "/harness/v1/messages/count_tokens";
pub const HARNESS_RESPONSES: &str = "/harness/v1/responses";
pub const HARNESS_EMBEDDINGS: &str = "/harness/v1/embeddings";
pub const HARNESS_MODELS: &str = "/harness/v1/models";
pub const HARNESS_MODEL: &str = "/harness/v1/models/{id}";

/// The routes a harness session key may call: the inference routes mounted under `/harness/v1`.
pub const HARNESS_INFERENCE_ROUTES: [&str; 8] = [
    HARNESS_CHAT,
    HARNESS_COMPLETIONS,
    HARNESS_MESSAGES,
    HARNESS_COUNT_TOKENS,
    HARNESS_RESPONSES,
    HARNESS_EMBEDDINGS,
    HARNESS_MODELS,
    HARNESS_MODEL,
];

/// A harness session key may call only [`HARNESS_INFERENCE_ROUTES`], and only a harness session key
/// may call anything under `/harness/v1`.
pub fn harness_route_permitted(route: &str, session_key: bool) -> bool {
    if session_key {
        return HARNESS_INFERENCE_ROUTES.contains(&route);
    }
    route != "/harness/v1" && !route.starts_with("/harness/v1/")
}

/// Whether the caller may use `route`: a route listed in `admin_only_routes` needs a key with an
/// `admin:*` scope. While the list is non-empty a non-canonical route counts as listed.
pub fn admin_route_permitted(
    route: &str,
    admin_only_routes: &[String],
    key_has_admin_scope: bool,
) -> bool {
    key_has_admin_scope
        || admin_only_routes.is_empty()
        || (route_canonical(route)
            && !admin_only_routes
                .iter()
                .any(|pattern| matches(route, pattern)))
}

/// Whether every network of `requested` lies inside some network of `allowed_by` (same family, a
/// prefix no longer than the containing one): a new key's allowlist may not exceed its issuer's.
pub fn cidrs_within(requested: &[IpNet], allowed_by: &[IpNet]) -> bool {
    requested
        .iter()
        .all(|net| allowed_by.iter().any(|outer| outer.contains(net)))
}

/// Whether every route `pattern` matches also matches some entry of `allowed_by` (both valid
/// patterns): a new key's route ACL may not exceed the one of the key that creates it.
pub fn route_pattern_within(pattern: &str, allowed_by: &[String]) -> bool {
    allowed_by
        .iter()
        .any(|outer| match pattern.strip_suffix("/*") {
            None => matches(pattern, outer),
            Some(inner) => outer.ends_with("/*") && matches(inner, outer),
        })
}

/// Write-time check for every allowlist entry: a network inside the IPv4-mapped block
/// `::ffff:0:0/96` could never match, because client addresses are judged in their IPv4 form.
pub fn allowlist_entry_valid(net: &IpNet) -> bool {
    match net {
        IpNet::V4(_) => true,
        IpNet::V6(v6) => v6.prefix_len() < 96 || v6.network().to_ipv4_mapped().is_none(),
    }
}

/// Write-time check for route ACL and admin-only entries: a canonical path, optionally followed by
/// `/*`, or just `/*`. Anything else (`/v1/chat*`, `/a/../b`, a trailing slash) matches no route.
pub fn route_pattern_valid(pattern: &str) -> bool {
    match pattern.strip_suffix("/*") {
        Some(prefix) => prefix.is_empty() || (prefix != "/" && route_canonical(prefix)),
        None => route_canonical(pattern),
    }
}

fn matches(route: &str, pattern: &str) -> bool {
    match pattern.strip_suffix("/*") {
        Some(prefix) => {
            route == prefix
                || route
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('/'))
        }
        None => route == pattern,
    }
}

/// A request path that names exactly one route: `/` or `/`-separated non-empty segments that are
/// not `.`/`..` and carry no percent escape, backslash, query, fragment, wildcard or non-graphic
/// byte, so no decoding or normalization downstream can make it name another route.
pub fn route_canonical(route: &str) -> bool {
    route
        .strip_prefix('/')
        .is_some_and(|rest| rest.is_empty() || rest.split('/').all(plain_segment))
}

fn plain_segment(segment: &str) -> bool {
    !matches!(segment, "" | "." | "..")
        && segment
            .bytes()
            .all(|b| b.is_ascii_graphic() && !matches!(b, b'%' | b'\\' | b'?' | b'#' | b'*'))
}
