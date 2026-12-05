//! MCP authorization (design §8.10.7): what a principal may reach, recomputed at every request.
//!
//! The resource visibility, the organization, team and project permission layers come from the
//! configuration snapshot. The layers of the key, the user, the end user and the agent are read
//! from the database at every request, so a revoked permission applies to a live session at its
//! next request. Nothing here is cached.

use std::collections::BTreeSet;
use std::net::IpAddr;

use http::{HeaderMap, HeaderName};
use ipnet::IpNet;
use litellm_domain::authz::AuthMethod;
use litellm_domain::ids::{
    AgentId, EndUserId, McpServerId, McpToolsetId, OrgId, ProjectId, TeamId,
};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::exposure::{
    ClientAllowlist, ClientDenied, client_allowed, visible_by_network,
};
use litellm_domain::mcp::permission::{Effective, Layer, McpPermissionSet, effective};
use litellm_domain::mcp::server::{ApprovalStatus, Visibility};
use litellm_domain::mcp::session::RouteScope;
use litellm_ports::config::{Grantee, McpGrantTarget, McpServerRow, McpToolsetRow};
use litellm_ports::mcp::{McpPermissionRepo, PermissionSubject};

use super::McpPrincipal;
use super::catalog::names_match;
use crate::auth::{Principal, RequestContext};
use crate::config::{Snapshot, SnapshotHandle};
use crate::identity::api_auth::McpAuthenticated;

const X_MCP_SERVERS: HeaderName = HeaderName::from_static("x-mcp-servers");

/// Which servers a `member` sees in the management API (`mcp.user_management_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManagementMode {
    Restricted,
    ViewAll,
}

#[derive(Debug, Clone)]
pub struct McpAuthzConfig {
    pub internal_cidrs: Vec<IpNet>,
    pub allowlist: ClientAllowlist,
    pub client_header: HeaderName,
    pub management_mode: ManagementMode,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpDenied {
    #[error("the route scope does not exist or is not granted")]
    UnknownScope,
    #[error(transparent)]
    Client(#[from] ClientDenied),
    #[error("the agent has no permission row")]
    UnknownAgent,
    #[error("authorization data is unavailable")]
    Unavailable,
}

/// What an MCP request presents to authorization besides the principal. `headers` are the
/// downstream headers: only `x-mcp-servers` and the configured client header are read, and the
/// toolset scope comes from the route alone. `jwt_client_id` is the client id claim of a JWT
/// caller, which never takes the client from a header.
#[derive(Debug, Clone, Copy)]
pub struct McpRequest<'a> {
    pub ctx: &'a RequestContext,
    pub scope: &'a RouteScope,
    pub headers: &'a HeaderMap,
    pub agent: Option<AgentId>,
    pub end_user: Option<EndUserId>,
    pub jwt_client_id: Option<&'a str>,
}

/// A call to a `true_passthrough` server without a gateway credential: nobody to bill, so the
/// call is limited by its client IP and has no price.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassthroughAccess {
    pub server: McpServerId,
    pub limit_by: IpAddr,
}

pub struct McpAuthorizer<R> {
    snapshot: SnapshotHandle,
    repo: R,
    cfg: McpAuthzConfig,
}

struct Visible<'a> {
    servers: Vec<&'a McpServerRow>,
    toolsets: Vec<&'a McpToolsetRow>,
}

impl Visible<'_> {
    fn server_ids(&self) -> BTreeSet<McpServerId> {
        self.servers.iter().map(|row| row.id).collect()
    }
}

fn covers(grantee: &Grantee, principal: &Principal) -> bool {
    covers_scope(
        grantee,
        principal.org,
        Some(principal.team),
        principal.project,
    )
}

/// Whether a grant to `grantee` reaches a scope of `org` (and `team`, `project`): the one grantee
/// predicate of key visibility and of stored agent definitions (§8.23.7.1). A scope with no team
/// (an organization-wide owner) is reached by organization grants only.
fn covers_scope(
    grantee: &Grantee,
    org: OrgId,
    team: Option<TeamId>,
    project: Option<ProjectId>,
) -> bool {
    match grantee {
        Grantee::Org(granted) => *granted == org,
        Grantee::Team(granted) => team == Some(*granted),
        Grantee::Project(granted) => project == Some(*granted),
    }
}

fn is_passthrough(row: &McpServerRow) -> bool {
    matches!(row.def.auth, UpstreamAuth::TruePassthrough)
}

fn configured_layer(grantee: &Grantee, principal: &Principal) -> Option<Layer> {
    covers(grantee, principal).then_some(match grantee {
        Grantee::Org(_) => Layer::Org,
        Grantee::Team(_) => Layer::Team,
        Grantee::Project(_) => Layer::Project,
    })
}

fn stored_layer(subject: &PermissionSubject) -> Layer {
    match subject {
        PermissionSubject::Key(_) => Layer::Key,
        PermissionSubject::User(_) => Layer::User,
        PermissionSubject::EndUser(_) => Layer::EndUser,
        PermissionSubject::Agent(_) => Layer::Agent,
    }
}

fn visible<'a>(
    snapshot: &'a Snapshot,
    principal: &Principal,
    client_ip: IpAddr,
    internal_cidrs: &[IpNet],
) -> Visible<'a> {
    let org = snapshot.orgs.get(&principal.org);
    let grants = org
        .map(|config| config.mcp.grants.as_slice())
        .unwrap_or_default();
    let granted = |target: McpGrantTarget| {
        grants
            .iter()
            .any(|grant| grant.target == target && covers(&grant.grantee, principal))
    };
    let owned_toolsets = org
        .map(|config| config.mcp.toolsets.as_slice())
        .unwrap_or_default()
        .iter()
        .filter(|row| row.owner_org == Some(principal.org));
    let global_toolsets = snapshot
        .global
        .mcp
        .toolsets
        .iter()
        .filter(|row| row.owner_org.is_none() && granted(McpGrantTarget::Toolset(row.id)));
    Visible {
        servers: scope_servers(
            snapshot,
            principal.org,
            Some(principal.team),
            principal.project,
        )
        .filter(|row| visible_by_network(row.def.network_exposure, client_ip, internal_cidrs))
        .collect(),
        toolsets: owned_toolsets.chain(global_toolsets).collect(),
    }
}

/// The active servers a scope of `org` (and `team`, `project`) sees before the network filter:
/// the organization's own servers, then the gateway-wide servers visible to every key or granted
/// to the scope. The network filter is per request and stays with [`visible`].
fn scope_servers<'a>(
    snapshot: &'a Snapshot,
    org: OrgId,
    team: Option<TeamId>,
    project: Option<ProjectId>,
) -> impl Iterator<Item = &'a McpServerRow> {
    let config = snapshot.orgs.get(&org);
    let grants = config
        .map(|config| config.mcp.grants.as_slice())
        .unwrap_or_default();
    let owned = config
        .map(|config| config.mcp.servers.as_slice())
        .unwrap_or_default()
        .iter()
        .filter(move |row| row.def.owner_org == Some(org));
    let global = snapshot.global.mcp.servers.iter().filter(move |row| {
        row.def.owner_org.is_none()
            && (row.def.visibility == Visibility::AllKeys
                || grants.iter().any(|grant| {
                    grant.target == McpGrantTarget::Server(row.id)
                        && covers_scope(&grant.grantee, org, team, project)
                }))
    });
    owned
        .chain(global)
        .filter(|row| row.def.approval_status == ApprovalStatus::Active)
}

/// The server `id` when a scope of `org` (and `team`) reaches it (§8.23.7.1): the same predicate
/// as a key's visibility, so a stored agent definition never names a server its owner or its
/// caller would not see. A deleted, pending or ungranted server is none. The per-request network
/// filter still applies when the caller's tool loop expands the server.
pub fn reachable_server(
    snapshot: &Snapshot,
    org: OrgId,
    team: Option<TeamId>,
    project: Option<ProjectId>,
    id: McpServerId,
) -> Option<&McpServerRow> {
    scope_servers(snapshot, org, team, project).find(|row| row.id == id)
}

/// [`reachable_server`] for a gateway-wide owner: an active gateway-wide server. Whether a caller
/// reaches it is judged again, under the caller, at the call.
pub fn reachable_global_server(snapshot: &Snapshot, id: McpServerId) -> Option<&McpServerRow> {
    snapshot.global.mcp.servers.iter().find(|row| {
        row.id == id
            && row.def.owner_org.is_none()
            && row.def.approval_status == ApprovalStatus::Active
    })
}

fn requested_servers(headers: &HeaderMap) -> Option<Vec<String>> {
    let names: Vec<String> = headers
        .get_all(&X_MCP_SERVERS)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect();
    (!names.is_empty()).then_some(names)
}

impl<R: McpPermissionRepo> McpAuthorizer<R> {
    pub fn new(snapshot: SnapshotHandle, repo: R, cfg: McpAuthzConfig) -> McpAuthorizer<R> {
        McpAuthorizer {
            snapshot,
            repo,
            cfg,
        }
    }

    /// The authenticated caller together with what it may reach on this request.
    pub async fn authorize(
        &self,
        authenticated: McpAuthenticated,
        request: &McpRequest<'_>,
    ) -> Result<McpPrincipal, McpDenied> {
        let access = self.effective(&authenticated.principal, request).await?;
        Ok(McpPrincipal {
            principal: authenticated.principal,
            access,
            upstream_credential: authenticated.upstream_credential,
            consumed: authenticated.consumed,
            headers: request.headers.clone(),
            client_ip: Some(request.ctx.client_ip),
            agent: request.agent,
        })
    }

    /// The servers, toolsets and tools `principal` may reach on `request`. The resource
    /// visibility is intersected with every permission layer. `x-mcp-servers` and the route
    /// scope only narrow the result.
    pub async fn effective(
        &self,
        principal: &Principal,
        request: &McpRequest<'_>,
    ) -> Result<Effective, McpDenied> {
        self.check_client(principal, request)?;
        let snapshot = self.snapshot.load();
        let visible = visible(
            &snapshot,
            principal,
            request.ctx.client_ip,
            &self.cfg.internal_cidrs,
        );
        let layers = self.layers(&snapshot, principal, request).await?;
        let mut access = effective(&visible.server_ids(), &layers);
        let visible_toolsets: BTreeSet<McpToolsetId> =
            visible.toolsets.iter().map(|row| row.id).collect();
        access.toolsets = Some(match access.toolsets.take() {
            None => visible_toolsets,
            Some(allowed) => allowed.intersection(&visible_toolsets).copied().collect(),
        });
        if let Some(names) = requested_servers(request.headers) {
            access.servers = visible
                .servers
                .iter()
                .filter(|row| {
                    access.servers.contains(&row.id)
                        && names.iter().any(|name| names_match(row, name))
                })
                .map(|row| row.id)
                .collect();
        }
        match request.scope {
            RouteScope::Server(name) => {
                let reachable = visible
                    .servers
                    .iter()
                    .any(|row| access.servers.contains(&row.id) && names_match(row, name));
                if !reachable {
                    return Err(McpDenied::UnknownScope);
                }
            }
            RouteScope::Toolset(name) => {
                let granted = access.toolsets.as_ref();
                let found = visible.toolsets.iter().any(|row| {
                    &row.name == name && granted.is_some_and(|ids| ids.contains(&row.id))
                });
                if !found {
                    return Err(McpDenied::UnknownScope);
                }
                drop_passthrough(&mut access, &visible);
            }
            RouteScope::Aggregate | RouteScope::Proxy => drop_passthrough(&mut access, &visible),
        }
        Ok(access)
    }

    /// The one server a server route names among those `access` reaches. `None` for any other
    /// route, a name no reachable server answers to, and a name several answer to: a credential
    /// that is good for one server only is then refused rather than guessed at.
    pub fn sole_server(
        &self,
        principal: &Principal,
        access: &Effective,
        request: &McpRequest<'_>,
    ) -> Option<McpServerId> {
        let RouteScope::Server(name) = request.scope else {
            return None;
        };
        let snapshot = self.snapshot.load();
        let visible = visible(
            &snapshot,
            principal,
            request.ctx.client_ip,
            &self.cfg.internal_cidrs,
        );
        let mut named = visible
            .servers
            .iter()
            .filter(|row| access.servers.contains(&row.id) && names_match(row, name))
            .map(|row| row.id);
        let first = named.next()?;
        named.next().is_none().then_some(first)
    }

    /// The call to a `true_passthrough` server of a caller that presents no gateway credential.
    /// Only a global server addressed by its own route qualifies, and only for a client its
    /// network exposure admits.
    pub fn passthrough(
        &self,
        ctx: &RequestContext,
        scope: &RouteScope,
    ) -> Result<PassthroughAccess, McpDenied> {
        let RouteScope::Server(name) = scope else {
            return Err(McpDenied::UnknownScope);
        };
        let snapshot = self.snapshot.load();
        snapshot
            .global
            .mcp
            .servers
            .iter()
            .find(|row| {
                row.def.owner_org.is_none()
                    && is_passthrough(row)
                    && row.def.approval_status == ApprovalStatus::Active
                    && names_match(row, name)
                    && visible_by_network(
                        row.def.network_exposure,
                        ctx.client_ip,
                        &self.cfg.internal_cidrs,
                    )
            })
            .map(|row| PassthroughAccess {
                server: row.id,
                limit_by: ctx.client_ip,
            })
            .ok_or(McpDenied::UnknownScope)
    }

    /// The servers the management API lists for a `member` (`mcp.user_management_mode`):
    /// the ones the member can use, or every server its organization can see.
    pub fn management_servers(
        &self,
        principal: &Principal,
        client_ip: IpAddr,
        access: &Effective,
    ) -> BTreeSet<McpServerId> {
        match self.cfg.management_mode {
            ManagementMode::Restricted => access.servers.clone(),
            ManagementMode::ViewAll => {
                let snapshot = self.snapshot.load();
                visible(&snapshot, principal, client_ip, &self.cfg.internal_cidrs).server_ids()
            }
        }
    }

    fn check_client(
        &self,
        principal: &Principal,
        request: &McpRequest<'_>,
    ) -> Result<(), ClientDenied> {
        let identified = match principal.via {
            AuthMethod::Jwt { .. } | AuthMethod::GatewayOAuth { .. } => request.jwt_client_id,
            AuthMethod::VirtualKey
            | AuthMethod::BridgeEnvelope { .. }
            | AuthMethod::System
            | AuthMethod::Introspection { .. }
            | AuthMethod::Webhook { .. }
            | AuthMethod::TrustedHeader { .. } => request
                .headers
                .get(&self.cfg.client_header)
                .and_then(|value| value.to_str().ok()),
        };
        client_allowed(&self.cfg.allowlist, identified)
    }

    async fn layers(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        request: &McpRequest<'_>,
    ) -> Result<Vec<(Layer, McpPermissionSet)>, McpDenied> {
        let configured = snapshot
            .orgs
            .get(&principal.org)
            .map(|config| config.mcp.permissions.as_slice())
            .unwrap_or_default()
            .iter()
            .filter_map(|row| {
                configured_layer(&row.grantee, principal)
                    .map(|layer| (layer, row.permissions.clone()))
            });
        let user = principal
            .key
            .is_none()
            .then_some(principal.user)
            .flatten()
            .map(PermissionSubject::User);
        let subjects: Vec<PermissionSubject> = principal
            .key
            .map(PermissionSubject::Key)
            .into_iter()
            .chain(user)
            .chain(request.end_user.map(PermissionSubject::EndUser))
            .chain(request.agent.map(PermissionSubject::Agent))
            .collect();
        let mut rows = if subjects.is_empty() {
            Default::default()
        } else {
            self.repo
                .subject_permissions(&subjects)
                .await
                .map_err(|error| {
                    tracing::error!(%error, "mcp_permission_read_failed");
                    McpDenied::Unavailable
                })?
        };
        if let Some(agent) = request.agent
            && !rows.contains_key(&PermissionSubject::Agent(agent))
        {
            return Err(McpDenied::UnknownAgent);
        }
        let stored = subjects.iter().map(|subject| {
            (
                stored_layer(subject),
                rows.remove(subject).unwrap_or_default(),
            )
        });
        Ok(configured.chain(stored).collect())
    }
}

fn drop_passthrough(access: &mut Effective, visible: &Visible<'_>) {
    for row in visible.servers.iter().filter(|row| is_passthrough(row)) {
        access.servers.remove(&row.id);
    }
}
