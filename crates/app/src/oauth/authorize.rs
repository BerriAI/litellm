//! The authorization endpoint, the connection page flow and the authorization code (design
//! §8.10.12 "聚合授权流程", RFC 6749 §4.1, RFC 7636, RFC 8707, RFC 9207).
//!
//! `/authorize` demands S256 PKCE and a gateway login session, then parks a connection flow: a
//! sealed record in `FlowStore` that only the browser holding the handle cookie can reach and only
//! its user may use. The user connects the upstream servers that need a per-user authorization
//! (every upstream `state` is a random handle bound to this flow and used once), picks a team and
//! completes, which issues a single use authorization code bound to the client, the exact redirect
//! URI, the PKCE challenge, the user, the team and the resource. Nothing is redirected to a URI the
//! client did not register: an unknown client or redirect URI is an error page, never a redirect.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::{McpServerId, TeamId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::client::ClientKind;
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::pkce::valid_challenge_method;
use litellm_domain::oauth::redirect::{exact_match, is_loopback};
use litellm_domain::oauth::scope::{OAuthScope, audience_for, minimize, minimize_cli};
use litellm_ports::clock::{Clock, SecretRng};
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use url::Url;

use super::registration::{ClientRecord, ClientResolver};
use super::{
    OAuthConfig, OAuthError, OAuthErrorKind, Sealer, SharedKeys, random_token, sha256_hex,
};
use crate::config::SnapshotHandle;

/// Upstream servers a connection flow tracks at once; a flow that asks for more is refused.
const MAX_PENDING_UPSTREAM: usize = 32;
const CHALLENGE_LEN: usize = 43;
pub(crate) const CODE_AAD_PREFIX: &str = "lgw-oauth-code-v1|";
const FLOW_AAD_PREFIX: &str = "lgw-oauth-flow-v1|";

/// A team the user may authorize for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamChoice {
    pub id: TeamId,
    pub name: String,
}

pub trait UserTeams: Send + Sync {
    fn teams(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Vec<TeamChoice>, OAuthError>> + Send;
}

/// Which authorization server speaks for a resource, as its protected resource metadata says
/// (RFC 9728).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceAuth {
    /// The aggregate, a toolset, or a server whose clients authenticate to the gateway: the
    /// gateway's own authorization server.
    Gateway,
    /// A server with its own per-server authorization server at `{base}/{server}`, relayed by
    /// the gateway.
    Relay,
    /// A server whose clients authorize at the upstream: its own protected resource document is
    /// fetched from `metadata` and relayed. `org` is the owner whose outbound policy applies, a
    /// global server uses the platform's.
    Passthrough {
        metadata: Url,
        org: Option<litellm_domain::ids::OrgId>,
    },
}

/// Which resources exist: an authorization is only for a route the gateway serves.
pub trait ResourceDirectory: Send + Sync {
    /// Whether `scope` is served to a signed in user who is a member of `teams`: a platform
    /// resource, or one of an organization one of the teams belongs to. A resource the user cannot
    /// see answers like a name nobody uses, so a user of another organization learns nothing about
    /// the names of an organization's private resources.
    fn exists(&self, scope: &RouteScope, teams: &[TeamId]) -> bool;

    /// Whether `scope` may be shown to an anonymous caller. A resource of an organization is not:
    /// answering differently for its name would tell anyone that the name is in use.
    fn public(&self, scope: &RouteScope) -> bool;

    /// How `scope` authorizes; only asked for a resource that exists.
    fn auth(&self, scope: &RouteScope) -> ResourceAuth;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UpstreamAuthError {
    #[error("the server is not one the user may authorize")]
    Unknown,
    #[error("the upstream authorization failed")]
    Failed,
    #[error("the upstream authorization is unavailable")]
    Unavailable,
    #[error("the upstream refused the authorization it was asked to continue")]
    Revoked,
}

/// The tokens an upstream issued to a bridged authorization.
#[derive(Debug, Clone)]
pub struct BridgedGrant {
    pub access: SecretValue,
    pub refresh: Option<SecretValue>,
    pub expires_at: jiff::Timestamp,
    pub scopes: Vec<String>,
}

/// A server of the requested scope that needs the user's own upstream authorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectServer {
    pub id: McpServerId,
    pub name: String,
    pub connected: bool,
}

/// The upstream half of the connection page: which servers need the user, how to send the user to
/// one's authorization server, and how to finish. The implementation owns the upstream state
/// record and PKCE verifier; the flow only remembers which state belongs to which server.
pub trait UpstreamAuthorizer: Send + Sync {
    fn pending(
        &self,
        user: UserId,
        scope: &RouteScope,
    ) -> impl Future<Output = Result<Vec<ConnectServer>, UpstreamAuthError>> + Send;

    /// The upstream authorization URL for `server`, whose redirect URI is `redirect`.
    fn start(
        &self,
        user: UserId,
        server: McpServerId,
        redirect: &Url,
    ) -> impl Future<Output = Result<Url, UpstreamAuthError>> + Send;

    fn complete(
        &self,
        user: UserId,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> impl Future<Output = Result<(), UpstreamAuthError>> + Send;

    /// The server called `name` when the gateway brokers its authorization for `user`: a server
    /// that delegates its OAuth to the gateway's bridge and that `user` may use.
    fn bridged(
        &self,
        user: UserId,
        name: &str,
    ) -> impl Future<Output = Result<Option<McpServerId>, UpstreamAuthError>> + Send;

    /// Redeems an upstream code for the tokens of a bridged authorization, which nothing stores.
    fn redeem(
        &self,
        user: UserId,
        server: McpServerId,
        code: &str,
        state: &str,
        issuer: Option<&str>,
    ) -> impl Future<Output = Result<BridgedGrant, UpstreamAuthError>> + Send;

    /// Renews a bridged authorization with the refresh token its holder presents. `user` is
    /// resolved again first, so a user that is gone renews nothing.
    fn renew(
        &self,
        user: UserId,
        server: McpServerId,
        refresh: &SecretValue,
    ) -> impl Future<Output = Result<BridgedGrant, UpstreamAuthError>> + Send;

    /// Whether the client the gateway shares with every caller of the platform server `name` at
    /// its upstream is confidential. A server with no registered client, or an unknown name, is
    /// not.
    fn confidential_client(
        &self,
        name: &str,
    ) -> impl Future<Output = Result<bool, UpstreamAuthError>> + Send;
}

/// The parameters of `GET /authorize`; `route` is the route the request arrived on.
#[derive(Debug, Clone)]
pub struct AuthorizeRequest {
    pub response_type: Option<String>,
    pub client_id: Option<String>,
    pub redirect_uri: Option<String>,
    pub state: Option<String>,
    pub code_challenge: Option<String>,
    pub code_challenge_method: Option<String>,
    pub scope: Option<String>,
    pub resource: Option<String>,
    pub route: RouteScope,
    /// The team a bridged authorization is made for (the bridge flow has no connect page to pick
    /// one on); ignored by the aggregate flow, which picks the team when it completes.
    pub team: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthorizeFailure {
    /// The client or the redirect URI cannot be trusted: an error page, never a redirect.
    Page(OAuthError),
    /// The request is understood: the error goes back to the registered redirect URI.
    Redirect(String),
}

pub enum AuthorizeStep {
    /// No gateway session: the browser logs in and comes back.
    NeedsLogin,
    /// The server is bridged: the browser goes to the upstream's authorization page, and the
    /// gateway's callback brings it back.
    Upstream { to: Url },
    /// The connection flow is parked under this handle.
    Flow { handle: SecretValue },
}

/// What the connection page shows. No secret: the handle stays in the cookie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowView {
    pub client_name: String,
    pub redirect_uri: String,
    pub scopes: Vec<String>,
    pub servers: Vec<ConnectServer>,
    pub teams: Vec<TeamChoice>,
}

#[derive(Serialize, Deserialize)]
struct FlowRecord {
    grant_kind: String,
    user: String,
    client_wire: String,
    client_name: String,
    redirect_uri: String,
    state: Option<String>,
    challenge: String,
    scopes: Vec<String>,
    audience: String,
    route_kind: String,
    route_name: Option<String>,
    created_at: i64,
    connected: BTreeSet<String>,
    /// Upstream `state` handle to the server it was started for.
    pending: BTreeMap<String, String>,
}

/// What an authorization code stands for. Sealed in `FlowStore`; read once.
#[derive(Serialize, Deserialize)]
pub(crate) struct CodeRecord {
    pub(crate) grant_kind: String,
    pub(crate) client_wire: String,
    pub(crate) redirect_uri: String,
    pub(crate) challenge: String,
    pub(crate) user: String,
    pub(crate) team: String,
    pub(crate) scopes: Vec<String>,
    pub(crate) audience: String,
    pub(crate) expires_at: i64,
}

fn route_of(kind: &str, name: Option<&str>) -> Option<RouteScope> {
    match (kind, name) {
        ("aggregate", _) => Some(RouteScope::Aggregate),
        ("proxy", _) => Some(RouteScope::Proxy),
        ("server", Some(name)) => Some(RouteScope::Server(name.to_owned())),
        ("toolset", Some(name)) => Some(RouteScope::Toolset(name.to_owned())),
        _ => None,
    }
}

fn route_parts(scope: &RouteScope) -> (&'static str, Option<&str>) {
    match scope {
        RouteScope::Aggregate => ("aggregate", None),
        RouteScope::Proxy => ("proxy", None),
        RouteScope::Server(name) => ("server", Some(name.as_str())),
        RouteScope::Toolset(name) => ("toolset", Some(name.as_str())),
    }
}

fn is_name(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 64
        && raw
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
}

/// The route a `resource` indicator names (RFC 8707): an absolute URL under the external base with
/// no query, fragment or userinfo, whose path is one of the gateway's MCP routes.
pub fn resource_route(resource: &str, cfg: &OAuthConfig) -> Result<RouteScope, OAuthError> {
    let invalid = || {
        OAuthError::new(
            OAuthErrorKind::InvalidTarget,
            "the resource is not served here",
        )
    };
    let url = Url::parse(resource).map_err(|_| invalid())?;
    let base = &cfg.public_base;
    if url.origin() != base.origin()
        || url.fragment().is_some()
        || url.query().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(invalid());
    }
    let prefix = base.path().trim_end_matches('/');
    let path = url.path().strip_prefix(prefix).ok_or_else(invalid)?;
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    match segments.as_slice() {
        ["mcp"] => Ok(RouteScope::Aggregate),
        [name, "mcp"] if is_name(name) && *name != "toolset" => {
            Ok(RouteScope::Server((*name).to_owned()))
        }
        ["toolset", name, "mcp"] if is_name(name) => Ok(RouteScope::Toolset((*name).to_owned())),
        _ => Err(invalid()),
    }
}

pub(crate) fn challenge_ok(challenge: &str) -> bool {
    challenge.len() == CHALLENGE_LEN
        && challenge
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

/// The registered client of an authorization request when its redirect URI is one it registered,
/// byte for byte. Anything else is an error page: nothing is redirected to an unverified URI.
pub(crate) async fn trusted_client<C: ClientResolver>(
    clients: &C,
    req: &AuthorizeRequest,
) -> Result<ClientRecord, AuthorizeFailure> {
    let client_id = req.client_id.as_deref().ok_or_else(|| {
        AuthorizeFailure::Page(OAuthError::invalid_request("client_id is required"))
    })?;
    let client = clients
        .resolve(client_id)
        .await
        .map_err(AuthorizeFailure::Page)?;
    let redirect = req.redirect_uri.as_deref().ok_or_else(|| {
        AuthorizeFailure::Page(OAuthError::invalid_request("redirect_uri is required"))
    })?;
    if !exact_match(&client.redirect_uris, redirect) {
        return Err(AuthorizeFailure::Page(OAuthError::new(
            OAuthErrorKind::InvalidRedirectUri,
            "the redirect uri is not registered for this client",
        )));
    }
    Ok(client)
}

/// An error for the client's verified redirect URI (RFC 6749 §4.1.2.1, RFC 9207 `iss`).
pub(crate) fn redirect_failure(
    issuer: &str,
    redirect: &str,
    state: Option<&str>,
    error: &OAuthError,
) -> AuthorizeFailure {
    let mut pairs = vec![
        ("error", error.kind.code()),
        ("error_description", error.description),
    ];
    if let Some(state) = state {
        pairs.push(("state", state));
    }
    pairs.push(("iss", issuer));
    match redirect_with(redirect, &pairs) {
        Some(to) => AuthorizeFailure::Redirect(to),
        None => AuthorizeFailure::Page(error.clone()),
    }
}

pub(crate) fn redirect_with(uri: &str, pairs: &[(&str, &str)]) -> Option<String> {
    let mut url = Url::parse(uri).ok()?;
    url.query_pairs_mut().extend_pairs(pairs.iter().copied());
    Some(url.to_string())
}

pub struct AuthorizeService<C, F, T, U, D> {
    clients: Arc<C>,
    flows: F,
    teams: T,
    upstream: U,
    resources: D,
    sealer: Sealer<SharedKeys>,
    rng: Arc<dyn SecretRng>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

impl<C, F, T, U, D> AuthorizeService<C, F, T, U, D>
where
    C: ClientResolver,
    F: FlowStore,
    T: UserTeams,
    U: UpstreamAuthorizer,
    D: ResourceDirectory,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clients: Arc<C>,
        flows: F,
        teams: T,
        upstream: U,
        resources: D,
        keys: SharedKeys,
        rng: Arc<dyn SecretRng>,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> AuthorizeService<C, F, T, U, D> {
        AuthorizeService {
            clients,
            flows,
            teams,
            upstream,
            resources,
            sealer: Sealer::new(keys, SubkeyPurpose::OAuthFlow),
            rng,
            clock,
            cfg,
        }
    }

    /// The scopes a gateway user may be granted through the browser flow.
    fn user_scopes() -> [OAuthScope; 2] {
        [OAuthScope::Mcp, OAuthScope::LitellmMcp]
    }

    /// Validates the request and, for a logged in user, parks the connection flow.
    pub async fn start(
        &self,
        req: AuthorizeRequest,
        user: Option<UserId>,
    ) -> Result<AuthorizeStep, AuthorizeFailure> {
        let client = self.trusted_client(&req).await?;
        let redirect = req.redirect_uri.clone().ok_or_else(|| {
            AuthorizeFailure::Page(OAuthError::invalid_request("redirect_uri is required"))
        })?;
        let fail = |error: OAuthError| self.failure(&redirect, req.state.as_deref(), &error);
        if req.response_type.as_deref() != Some("code") {
            return Err(fail(OAuthError::new(
                OAuthErrorKind::UnauthorizedClient,
                "only the code response type is supported",
            )));
        }
        let challenge = req
            .code_challenge
            .clone()
            .filter(|c| challenge_ok(c))
            .ok_or_else(|| {
                fail(OAuthError::invalid_request(
                    "a S256 code_challenge is required",
                ))
            })?;
        if !req
            .code_challenge_method
            .as_deref()
            .is_some_and(valid_challenge_method)
        {
            return Err(fail(OAuthError::invalid_request(
                "code_challenge_method must be S256",
            )));
        }
        let route = self.route(&req).map_err(&fail)?;
        let (scopes, kind) = self
            .scopes(req.scope.as_deref(), &redirect)
            .map_err(&fail)?;
        let audience = audience_for(&route, &self.cfg.public_base)
            .ok_or_else(|| fail(OAuthError::server_error()))?;
        let Some(user) = user else {
            return Ok(AuthorizeStep::NeedsLogin);
        };
        let teams: Vec<TeamId> = self
            .teams
            .teams(user)
            .await
            .map_err(&fail)?
            .into_iter()
            .map(|team| team.id)
            .collect();
        self.require_served(&route, &teams).map_err(&fail)?;
        let (route_kind, name) = route_parts(&route);
        let record = FlowRecord {
            grant_kind: kind.name().to_owned(),
            user: user.to_string(),
            client_wire: client.wire_id.clone(),
            client_name: client
                .name
                .clone()
                .unwrap_or_else(|| client.wire_id.clone()),
            redirect_uri: redirect.clone(),
            state: req.state.clone(),
            challenge,
            scopes: scopes.iter().map(OAuthScope::wire).collect(),
            audience: audience.to_string(),
            route_kind: route_kind.to_owned(),
            route_name: name.map(str::to_owned),
            created_at: self.clock.now().as_second(),
            connected: BTreeSet::new(),
            pending: BTreeMap::new(),
        };
        let handle = SecretValue::new(random_token(self.rng.as_ref()));
        self.park(&handle, &record, self.cfg.flow_ttl)
            .await
            .map_err(&fail)?;
        tracing::info!(event = "oauth_authorize_started", user = %user, client = %client.wire_id);
        Ok(AuthorizeStep::Flow { handle })
    }

    async fn trusted_client(
        &self,
        req: &AuthorizeRequest,
    ) -> Result<ClientRecord, AuthorizeFailure> {
        trusted_client(self.clients.as_ref(), req).await
    }

    fn failure(&self, redirect: &str, state: Option<&str>, error: &OAuthError) -> AuthorizeFailure {
        redirect_failure(&self.cfg.issuer(), redirect, state, error)
    }

    /// The route the request authorizes: the `resource` indicator when present, else the route the
    /// request arrived on. The two must agree.
    fn route(&self, req: &AuthorizeRequest) -> Result<RouteScope, OAuthError> {
        let route = match req.resource.as_deref() {
            Some(resource) => {
                let named = resource_route(resource, &self.cfg)?;
                let arrived = matches!(req.route, RouteScope::Server(_));
                if arrived && named != req.route {
                    return Err(OAuthError::new(
                        OAuthErrorKind::InvalidTarget,
                        "the resource does not match the authorization route",
                    ));
                }
                named
            }
            None => req.route.clone(),
        };
        Ok(route)
    }

    /// Refuses a route no resource serves to this user. Only a signed in user is told: an
    /// anonymous caller is sent to the login for any name, in use or not, and a signed in user is
    /// refused the same way for a resource of another organization as for a name nobody uses, so
    /// the answer does not tell whether the name of an organization's resource is taken. The check
    /// is made when the user comes back signed in.
    fn require_served(&self, route: &RouteScope, teams: &[TeamId]) -> Result<(), OAuthError> {
        if self.resources.exists(route, teams) {
            Ok(())
        } else {
            Err(OAuthError::new(
                OAuthErrorKind::InvalidTarget,
                "the resource is not served here",
            ))
        }
    }

    /// The scopes of the grant and its kind. A request for an administration scope is a command
    /// line login: it is only served for a loopback redirect, and the token then holds `mcp` and
    /// the admin scopes at most. Any other request is an MCP client and never gets an admin scope.
    fn scopes(
        &self,
        requested: Option<&str>,
        redirect: &str,
    ) -> Result<(BTreeSet<OAuthScope>, GrantKind), OAuthError> {
        let parsed = requested
            .unwrap_or_default()
            .split_whitespace()
            .map(|raw| {
                OAuthScope::from_str(raw)
                    .map_err(|()| OAuthError::new(OAuthErrorKind::InvalidScope, "an unknown scope"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (granted, kind) = if parsed.iter().any(OAuthScope::is_admin) {
            let loopback = Url::parse(redirect).is_ok_and(|url| is_loopback(&url));
            if !loopback {
                return Err(OAuthError::new(
                    OAuthErrorKind::InvalidScope,
                    "administration scopes are only granted to a loopback redirect",
                ));
            }
            (minimize_cli(&parsed, &Self::cli_scopes()), GrantKind::Cli)
        } else {
            (
                minimize(&parsed, ClientKind::Public, &Self::user_scopes()),
                GrantKind::Mcp,
            )
        };
        if granted.is_empty() {
            return Err(OAuthError::new(
                OAuthErrorKind::InvalidScope,
                "none of the requested scopes may be granted",
            ));
        }
        Ok((granted.into_iter().collect(), kind))
    }

    fn cli_scopes() -> [OAuthScope; 3] {
        [
            OAuthScope::Mcp,
            OAuthScope::AdminRead,
            OAuthScope::AdminWrite,
        ]
    }

    fn key(handle: &SecretValue) -> String {
        sha256_hex(handle.expose())
    }

    fn aad(key: &str) -> Vec<u8> {
        format!("{FLOW_AAD_PREFIX}{key}").into_bytes()
    }

    async fn park(
        &self,
        handle: &SecretValue,
        record: &FlowRecord,
        ttl: Duration,
    ) -> Result<(), OAuthError> {
        let key = Self::key(handle);
        let plain = serde_json::to_vec(record).map_err(|_| OAuthError::server_error())?;
        let sealed = self.sealer.seal(&Self::aad(&key), &plain)?;
        self.flows
            .put(FlowKind::OAuthFlow, &key, &sealed, ttl)
            .await
            .map_err(|_| OAuthError::unavailable())
    }

    /// The flow under `handle`, if it belongs to `user`. A handle of someone else's flow is as
    /// absent as an unknown one.
    async fn load(
        &self,
        handle: &SecretValue,
        user: UserId,
        consume: bool,
    ) -> Result<(FlowRecord, Duration), OAuthError> {
        let key = Self::key(handle);
        let ended = || OAuthError::access_denied("the authorization flow has ended");
        let sealed = self
            .flows
            .peek(FlowKind::OAuthFlow, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(ended)?;
        let seen = self.read_flow(&key, &sealed, user)?;
        if !consume {
            return Ok(seen);
        }
        // Only the owner burns the flow: another user's attempt was refused above and left it. The
        // taken value is read again, so the flow that is consumed is the one that was checked.
        let taken = self
            .flows
            .take(FlowKind::OAuthFlow, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(ended)?;
        self.read_flow(&key, &taken, user)
    }

    /// The flow a sealed value holds, if it belongs to `user` and has not outlived its time to live.
    fn read_flow(
        &self,
        key: &str,
        sealed: &[u8],
        user: UserId,
    ) -> Result<(FlowRecord, Duration), OAuthError> {
        let plain = self
            .sealer
            .open(&Self::aad(key), sealed)?
            .ok_or_else(|| OAuthError::access_denied("the authorization flow has ended"))?;
        let record: FlowRecord = serde_json::from_slice(&plain)
            .map_err(|_| OAuthError::access_denied("the authorization flow has ended"))?;
        if record.user != user.to_string() {
            return Err(OAuthError::access_denied(
                "the authorization flow has ended",
            ));
        }
        let elapsed = self
            .clock
            .now()
            .as_second()
            .saturating_sub(record.created_at);
        let remaining = self
            .cfg
            .flow_ttl
            .saturating_sub(Duration::from_secs(u64::try_from(elapsed).unwrap_or(0)));
        if remaining.is_zero() {
            return Err(OAuthError::access_denied(
                "the authorization flow has ended",
            ));
        }
        Ok((record, remaining))
    }

    fn scope_of(record: &FlowRecord) -> Result<RouteScope, OAuthError> {
        route_of(&record.route_kind, record.route_name.as_deref())
            .ok_or_else(OAuthError::server_error)
    }

    /// The connection page of the flow.
    pub async fn flow_page(
        &self,
        handle: &SecretValue,
        user: UserId,
    ) -> Result<FlowView, OAuthError> {
        let (record, _) = self.load(handle, user, false).await?;
        let scope = Self::scope_of(&record)?;
        let mut servers = self
            .upstream
            .pending(user, &scope)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        for server in &mut servers {
            server.connected |= record.connected.contains(&server.id.to_string());
        }
        let teams = self.teams.teams(user).await?;
        Ok(FlowView {
            client_name: record.client_name,
            redirect_uri: record.redirect_uri,
            scopes: record.scopes,
            servers,
            teams,
        })
    }

    /// The team a bridged authorization is made for: the one the request named, which has to be
    /// one of the user's teams, or none when it named none (the envelope then serves the user's
    /// only team, as an identity without a team claim does).
    pub async fn named_team(
        &self,
        user: UserId,
        named: Option<&str>,
    ) -> Result<Option<TeamId>, OAuthError> {
        let Some(named) = named else {
            return Ok(None);
        };
        let team: TeamId = named
            .parse()
            .map_err(|_| OAuthError::invalid_request("`team` is not a team id"))?;
        let teams = self.teams.teams(user).await?;
        if teams.iter().any(|choice| choice.id == team) {
            Ok(Some(team))
        } else {
            Err(OAuthError::access_denied(
                "the team is not one of the user's",
            ))
        }
    }

    /// Starts the upstream authorization of one server of the flow. Only a server the user needs
    /// to authorize for this flow's resource can be started, and the upstream `state` it returns is
    /// bound to this flow.
    pub async fn connect(
        &self,
        handle: &SecretValue,
        user: UserId,
        server: McpServerId,
    ) -> Result<Url, OAuthError> {
        let (mut record, remaining) = self.load(handle, user, false).await?;
        let scope = Self::scope_of(&record)?;
        let pending = self
            .upstream
            .pending(user, &scope)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        if !pending.iter().any(|candidate| candidate.id == server) {
            return Err(OAuthError::access_denied(
                "the server cannot be connected here",
            ));
        }
        if record.pending.len() >= MAX_PENDING_UPSTREAM {
            return Err(OAuthError::invalid_request(
                "too many upstream authorizations are open",
            ));
        }
        let redirect =
            Url::parse(&self.cfg.callback_url()).map_err(|_| OAuthError::server_error())?;
        let url =
            self.upstream
                .start(user, server, &redirect)
                .await
                .map_err(|error| match error {
                    UpstreamAuthError::Unknown => {
                        OAuthError::access_denied("the server cannot be connected here")
                    }
                    UpstreamAuthError::Failed | UpstreamAuthError::Revoked => {
                        OAuthError::access_denied("the upstream authorization could not start")
                    }
                    UpstreamAuthError::Unavailable => OAuthError::unavailable(),
                })?;
        let state = url
            .query_pairs()
            .find(|(name, _)| name == "state")
            .map(|(_, value)| value.into_owned())
            .ok_or_else(OAuthError::server_error)?;
        record.pending.insert(state, server.to_string());
        self.park(handle, &record, remaining).await?;
        Ok(url)
    }

    /// The upstream redirect back to `/callback`: `state` must be a handle this flow started and
    /// has not used, so another session's flow, a replay and a forged callback are all refused.
    pub async fn upstream_callback(
        &self,
        handle: &SecretValue,
        user: UserId,
        result: UpstreamResult<'_>,
    ) -> Result<(), OAuthError> {
        let (mut record, remaining) = self.load(handle, user, false).await?;
        let state = match &result {
            UpstreamResult::Code { state, .. } | UpstreamResult::Denied { state } => *state,
        };
        let server = record
            .pending
            .remove(state)
            .ok_or_else(|| OAuthError::invalid_request("the state does not belong to this flow"))?;
        let server_id: McpServerId = server.parse().map_err(|_| OAuthError::server_error())?;
        match result {
            UpstreamResult::Code {
                code,
                state,
                issuer,
            } => {
                self.upstream
                    .complete(user, server_id, code, state, issuer)
                    .await
                    .map_err(|error| match error {
                        UpstreamAuthError::Unavailable => OAuthError::unavailable(),
                        UpstreamAuthError::Unknown
                        | UpstreamAuthError::Failed
                        | UpstreamAuthError::Revoked => {
                            OAuthError::access_denied("the upstream authorization failed")
                        }
                    })?;
                record.connected.insert(server);
            }
            UpstreamResult::Denied { .. } => {}
        }
        self.park(handle, &record, remaining).await
    }

    /// Ends the flow and issues the authorization code. The flow is consumed first, so a second
    /// completion of the same flow finds nothing.
    pub async fn complete(
        &self,
        handle: &SecretValue,
        user: UserId,
        team_choice: Option<TeamId>,
    ) -> Result<String, OAuthError> {
        let (record, _) = self.load(handle, user, true).await?;
        let teams = self.teams.teams(user).await?;
        let team = match (team_choice, teams.as_slice()) {
            (Some(choice), _) if teams.iter().any(|team| team.id == choice) => choice,
            (Some(_), _) => {
                return Err(OAuthError::access_denied(
                    "the team is not one of the user's",
                ));
            }
            (None, [only]) => only.id,
            (None, []) => return Err(OAuthError::access_denied("the user belongs to no team")),
            (None, _) => return Err(OAuthError::invalid_request("a team must be chosen")),
        };
        let now = self.clock.now().as_second();
        let ttl = self.cfg.code_ttl;
        let code = random_token(self.rng.as_ref());
        let body = CodeRecord {
            grant_kind: record.grant_kind,
            client_wire: record.client_wire,
            redirect_uri: record.redirect_uri.clone(),
            challenge: record.challenge,
            user: record.user,
            team: team.to_string(),
            scopes: record.scopes,
            audience: record.audience,
            expires_at: now.saturating_add(i64::try_from(ttl.as_secs()).unwrap_or(0)),
        };
        let key = sha256_hex(&code);
        let plain = serde_json::to_vec(&body).map_err(|_| OAuthError::server_error())?;
        let sealed = self
            .sealer
            .seal(format!("{CODE_AAD_PREFIX}{key}").as_bytes(), &plain)?;
        self.flows
            .put(FlowKind::OAuthCode, &key, &sealed, ttl)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        let issuer = self.cfg.issuer();
        let mut pairs = vec![("code", code.as_str()), ("iss", issuer.as_str())];
        if let Some(state) = record.state.as_deref() {
            pairs.push(("state", state));
        }
        let to =
            redirect_with(&record.redirect_uri, &pairs).ok_or_else(OAuthError::server_error)?;
        tracing::info!(event = "oauth_authorization_code_issued", %user, client = %body.client_wire);
        Ok(to)
    }
}

/// The result of one upstream authorization as the redirect back to `/callback` reports it.
#[derive(Debug, Clone, Copy)]
pub enum UpstreamResult<'a> {
    Code {
        code: &'a str,
        state: &'a str,
        issuer: Option<&'a str>,
    },
    Denied {
        state: &'a str,
    },
}

/// The resources the authorization server serves, read from the configuration snapshot: the
/// aggregate, and every active server by its name. A server that delegates its OAuth to the
/// gateway's bridge is relayed per server, one that passes the client through serves the
/// upstream's own protected resource document (RFC 9728, path appended to the origin).
#[derive(Clone)]
pub struct SnapshotResources(pub SnapshotHandle);

impl SnapshotResources {
    /// The organizations the teams belong to.
    fn orgs_of(&self, teams: &[litellm_domain::ids::TeamId]) -> Vec<litellm_domain::ids::OrgId> {
        let snapshot = self.0.load();
        snapshot
            .orgs
            .iter()
            .filter(|(_, org)| org.teams.iter().any(|team| teams.contains(&team.id)))
            .map(|(id, _)| *id)
            .collect()
    }

    /// The active server called `name`: of the platform, and of the organizations in `orgs`.
    fn server(
        &self,
        name: &str,
        orgs: &[litellm_domain::ids::OrgId],
    ) -> Option<litellm_ports::config::McpServerRow> {
        let snapshot = self.0.load();
        let owned = snapshot
            .orgs
            .iter()
            .filter(|(id, _)| orgs.contains(id))
            .flat_map(|(_, org)| org.mcp.servers.iter());
        owned
            .chain(snapshot.global.mcp.servers.iter())
            .find(|row| {
                row.def.name == name
                    && row.def.approval_status
                        == litellm_domain::mcp::server::ApprovalStatus::Active
            })
            .cloned()
    }

    /// Whether a toolset called `name` exists: one of the platform, and of the organizations in
    /// `orgs`.
    fn toolset(&self, name: &str, orgs: &[litellm_domain::ids::OrgId]) -> bool {
        let snapshot = self.0.load();
        let owned = snapshot
            .orgs
            .iter()
            .filter(|(id, _)| orgs.contains(id))
            .flat_map(|(_, org)| org.mcp.toolsets.iter());
        owned
            .chain(snapshot.global.mcp.toolsets.iter())
            .any(|row| row.name == name)
    }

    fn served(
        &self,
        scope: &litellm_domain::mcp::session::RouteScope,
        orgs: &[litellm_domain::ids::OrgId],
    ) -> bool {
        match scope {
            RouteScope::Aggregate | RouteScope::Proxy => true,
            RouteScope::Server(name) => self.server(name, orgs).is_some(),
            RouteScope::Toolset(name) => self.toolset(name, orgs),
        }
    }
}

impl ResourceDirectory for SnapshotResources {
    fn exists(
        &self,
        scope: &litellm_domain::mcp::session::RouteScope,
        teams: &[litellm_domain::ids::TeamId],
    ) -> bool {
        self.served(scope, &self.orgs_of(teams))
    }

    fn public(&self, scope: &litellm_domain::mcp::session::RouteScope) -> bool {
        self.served(scope, &[])
    }

    fn auth(&self, scope: &litellm_domain::mcp::session::RouteScope) -> ResourceAuth {
        let RouteScope::Server(name) = scope else {
            return ResourceAuth::Gateway;
        };
        let Some(row) = self.server(name, &[]) else {
            return ResourceAuth::Gateway;
        };
        match &row.def.auth {
            UpstreamAuth::OauthDelegate { .. } => ResourceAuth::Relay,
            UpstreamAuth::OauthPassthrough => row
                .def
                .url
                .as_ref()
                .map(|url| {
                    let mut metadata = url.clone();
                    metadata.set_path(&format!(
                        "/.well-known/oauth-protected-resource{}",
                        url.path()
                    ));
                    metadata.set_query(None);
                    metadata.set_fragment(None);
                    metadata
                })
                .map_or(ResourceAuth::Gateway, |metadata| {
                    ResourceAuth::Passthrough {
                        metadata,
                        org: row.def.owner_org,
                    }
                }),
            _ => ResourceAuth::Gateway,
        }
    }
}
