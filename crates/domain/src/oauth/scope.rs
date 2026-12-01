//! Token scopes, minimization and audiences (design §8.10.12, OD-7).

use std::str::FromStr;

use url::Url;

use super::client::ClientKind;
use crate::ids::McpServerId;
use crate::mcp::name::Prefix;
use crate::mcp::session::RouteScope;

const UPSTREAM_PREFIX: &str = "litellm:mcp_scope:";
const BYOK_PREFIX: &str = "mcp:byok:";

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OAuthScope {
    Mcp,
    AdminRead,
    AdminWrite,
    LitellmMcp,
    LitellmLlm,
    McpByok(McpServerId),
    UpstreamIncremental(McpServerId, String),
}

impl OAuthScope {
    pub fn wire(&self) -> String {
        match self {
            OAuthScope::Mcp => "mcp".to_owned(),
            OAuthScope::AdminRead => "admin:read".to_owned(),
            OAuthScope::AdminWrite => "admin:write".to_owned(),
            OAuthScope::LitellmMcp => "litellm:mcp".to_owned(),
            OAuthScope::LitellmLlm => "litellm:llm".to_owned(),
            OAuthScope::McpByok(server) => format!("{BYOK_PREFIX}{server}"),
            OAuthScope::UpstreamIncremental(server, scope) => {
                format!("{UPSTREAM_PREFIX}{server}:{scope}")
            }
        }
    }

    pub fn is_admin(&self) -> bool {
        matches!(self, OAuthScope::AdminRead | OAuthScope::AdminWrite)
    }
}

impl FromStr for OAuthScope {
    type Err = ();

    fn from_str(raw: &str) -> Result<OAuthScope, ()> {
        match raw {
            "mcp" => return Ok(OAuthScope::Mcp),
            "admin:read" => return Ok(OAuthScope::AdminRead),
            "admin:write" => return Ok(OAuthScope::AdminWrite),
            "litellm:mcp" => return Ok(OAuthScope::LitellmMcp),
            "litellm:llm" => return Ok(OAuthScope::LitellmLlm),
            _ => {}
        }
        if let Some(server) = raw.strip_prefix(BYOK_PREFIX) {
            return server.parse().map(OAuthScope::McpByok).map_err(|_| ());
        }
        let rest = raw.strip_prefix(UPSTREAM_PREFIX).ok_or(())?;
        let (server, scope) = rest.split_once(':').ok_or(())?;
        let server = server.parse().map_err(|_| ())?;
        (!scope.is_empty() && !scope.contains(char::is_whitespace))
            .then(|| OAuthScope::UpstreamIncremental(server, scope.to_owned()))
            .ok_or(())
    }
}

/// The scopes a token may carry: only requested ones the user may hold, in request order and
/// without repeats. Nothing is ever added, an MCP client never gets an admin scope, and an empty
/// request means plain `mcp`.
pub fn minimize(
    requested: &[OAuthScope],
    client_kind: ClientKind,
    user_allowed: &[OAuthScope],
) -> Vec<OAuthScope> {
    let default = [OAuthScope::Mcp];
    let requested: &[OAuthScope] = if requested.is_empty() {
        &default
    } else {
        requested
    };
    let mut granted: Vec<OAuthScope> = Vec::new();
    for scope in requested {
        let barred = match client_kind {
            ClientKind::Public => scope.is_admin(),
        };
        if !barred && user_allowed.contains(scope) && !granted.contains(scope) {
            granted.push(scope.clone());
        }
    }
    granted
}

/// What a command line client may hold: `mcp` and the two admin scopes, nothing else. Like
/// [`minimize`] it only keeps requested scopes the user may hold, in request order and without
/// repeats, and it never adds one. A token of this kind cannot reach inference: `litellm:llm` and
/// the upstream scopes are not on the list.
pub fn minimize_cli(requested: &[OAuthScope], user_allowed: &[OAuthScope]) -> Vec<OAuthScope> {
    let mut granted: Vec<OAuthScope> = Vec::new();
    for scope in requested {
        let cli_scope = matches!(
            scope,
            OAuthScope::Mcp | OAuthScope::AdminRead | OAuthScope::AdminWrite
        );
        if cli_scope && user_allowed.contains(scope) && !granted.contains(scope) {
            granted.push(scope.clone());
        }
    }
    granted
}

/// The scope name the gateway shows a client for one upstream server's incremental scope.
pub fn encode_upstream(server_prefix: &Prefix, scope: &str) -> String {
    format!("{UPSTREAM_PREFIX}{}:{scope}", server_prefix.as_str())
}

fn resource(route: &RouteScope, public_base: &Url) -> String {
    let base = public_base.as_str().trim_end_matches('/');
    match route {
        RouteScope::Aggregate | RouteScope::Proxy => format!("{base}/mcp"),
        RouteScope::Server(name) => format!("{base}/{name}/mcp"),
        RouteScope::Toolset(name) => format!("{base}/toolset/{name}/mcp"),
    }
}

/// The canonical resource URL of a route. The proxy route belongs to the aggregate resource.
pub fn audience_for(route: &RouteScope, public_base: &Url) -> Option<Url> {
    Url::parse(&resource(route, public_base)).ok()
}

/// OD-7: exact match, except that an aggregate token may be used on routes that only narrow.
pub fn audience_ok(aud: &Url, route: &RouteScope, public_base: &Url) -> bool {
    let narrowing = matches!(route, RouteScope::Server(_) | RouteScope::Toolset(_));
    let exact = audience_for(route, public_base).as_ref() == Some(aud);
    exact || (narrowing && audience_for(&RouteScope::Aggregate, public_base).as_ref() == Some(aud))
}
