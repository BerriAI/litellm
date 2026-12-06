//! MCP servers, toolsets, grants, permissions and prices: the snapshot section and the server
//! writes (design §8.10.4, §8.12, plan P7 Task 8).
//!
//! Writes bump the revision of the scope that owns the row in the same transaction, so the
//! snapshot reloads. Health writes never bump it.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use litellm_domain::ids::{
    AgentId, ApiKeyId, CredentialId, EndUserId, GrantId, McpOpenapiSpecId, McpServerId,
    McpStdioSpecId, McpToolId, McpToolsetId, ModelGroupId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::permission::{McpPermissionSet, ToolsetDef, TriState};
use litellm_domain::mcp::pin::{PinnedCatalog, ToolDef};
use litellm_domain::mcp::price::{DEFAULT_PRICE_TOOL, PriceKey, ToolPrice};
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, ProtocolVersion, UpstreamTransport,
    Visibility,
};
use litellm_domain::mcp::variable::{McpVariable, VarScope};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::event::UsageEvent;
use litellm_ports::config::{
    ConfigScope, Grantee, LinkedOAuthClient, McpConfig, McpGrantRow, McpGrantTarget,
    McpPermissionRow, McpServerRow, McpToolOverrides, McpToolsetRow, ServerFeatures, SnapshotError,
};
use litellm_ports::mcp::{
    CatalogAlert, CatalogRepoError, McpCatalogRepo, McpPermissionRepo, PermissionRepoError,
    PermissionSubject, ToolIdentity, ToolUsageEmitter, ToolUsageError,
};
use litellm_ports::mcp_catalog::ToolPolicy;
use serde::Deserialize;
use sqlx::{PgConnection, PgPool};
use url::Url;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::revision::{self, RevisionError};

const OWNER_NAME_INDEX: &str = "mcp_servers_owner_name_live";
const SHORT_PREFIX_INDEX: &str = "mcp_servers_short_prefix_live";

fn decode(table: &'static str, id: Uuid, reason: impl std::fmt::Display) -> SnapshotError {
    SnapshotError::Decode {
        table,
        id: from_uuid(id).to_string(),
        reason: reason.to_string(),
    }
}

fn snapshot_db(e: impl std::fmt::Display) -> SnapshotError {
    SnapshotError::Db(e.to_string())
}

fn org_of(id: Uuid) -> OrgId {
    OrgId::new(from_uuid(id))
}

fn unsigned(table: &'static str, id: Uuid, value: i64) -> Result<u64, SnapshotError> {
    u64::try_from(value).map_err(|_| decode(table, id, format!("version {value}")))
}

/// What the snapshot carries per scope: everything the scope owns or is granted.
pub(crate) struct McpSections {
    pub global: McpConfig,
    pub orgs: BTreeMap<OrgId, McpConfig>,
}

struct ServerRecord {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    alias: Option<String>,
    short_prefix: Option<String>,
    transport: String,
    url: Option<String>,
    protocol_version: String,
    stdio_spec_id: Option<Uuid>,
    openapi_spec_id: Option<Uuid>,
    auth: serde_json::Value,
    credential_id: Option<Uuid>,
    variables: serde_json::Value,
    variables_credential_id: Option<Uuid>,
    linked_client_id: Option<String>,
    linked_client_method: Option<String>,
    linked_client_credential_id: Option<Uuid>,
    allow_caller_credential_override: bool,
    static_headers: serde_json::Value,
    forward_headers: Vec<String>,
    visibility: String,
    network_exposure: String,
    approval_status: String,
    allowed_tools: Vec<String>,
    disallowed_tools: Vec<String>,
    allowed_params: serde_json::Value,
    tool_display_names: serde_json::Value,
    tool_descriptions: serde_json::Value,
    disabled_capabilities: Vec<String>,
    timeout_ms: i32,
    rpm: Option<i32>,
    max_concurrent_requests: Option<i32>,
    allow_sampling: bool,
    allow_elicitation: bool,
    sampling_default_model_group_id: Option<Uuid>,
    retry_read_only: bool,
    version: i64,
    default_price: Option<rust_decimal::Decimal>,
}

fn parse_name<T: std::str::FromStr>(
    id: Uuid,
    field: &str,
    value: &str,
) -> Result<T, SnapshotError> {
    value
        .parse()
        .map_err(|_| decode("mcp_servers", id, format!("{field} `{value}`")))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VariableRecord {
    name: String,
    scope: String,
    secret: bool,
    #[serde(default)]
    description: Option<String>,
}

fn variables_of(id: Uuid, raw: serde_json::Value) -> Result<Vec<McpVariable>, SnapshotError> {
    let records: Vec<VariableRecord> =
        serde_json::from_value(raw).map_err(|_| decode("mcp_servers", id, "variables"))?;
    records
        .into_iter()
        .map(|record| {
            Ok(McpVariable {
                scope: parse_name::<VarScope>(id, "variables.scope", &record.scope)?,
                name: record.name,
                secret: record.secret,
                description: record.description,
            })
        })
        .collect()
}

fn server_row(r: ServerRecord) -> Result<McpServerRow, SnapshotError> {
    let protocol = match r.protocol_version.as_str() {
        "auto" => ProtocolPin::Auto,
        other => ProtocolPin::Fixed(parse_name::<ProtocolVersion>(
            r.id,
            "protocol_version",
            other,
        )?),
    };
    let url = r
        .url
        .as_deref()
        .map(Url::parse)
        .transpose()
        .map_err(|_| decode("mcp_servers", r.id, "url"))?;
    let auth = UpstreamAuth::from_json(&r.auth)
        .map_err(|e| decode("mcp_servers", r.id, format!("auth: {e}")))?;
    let static_headers: BTreeMap<String, String> = serde_json::from_value(r.static_headers)
        .map_err(|_| decode("mcp_servers", r.id, "static_headers"))?;
    let allowed_params: BTreeMap<String, Vec<String>> = serde_json::from_value(r.allowed_params)
        .map_err(|_| decode("mcp_servers", r.id, "allowed_params"))?;
    let display_names: BTreeMap<String, String> = serde_json::from_value(r.tool_display_names)
        .map_err(|_| decode("mcp_servers", r.id, "tool_display_names"))?;
    let descriptions: BTreeMap<String, String> = serde_json::from_value(r.tool_descriptions)
        .map_err(|_| decode("mcp_servers", r.id, "tool_descriptions"))?;
    let timeout_ms =
        u64::try_from(r.timeout_ms).map_err(|_| decode("mcp_servers", r.id, "timeout_ms"))?;
    let rpm = r
        .rpm
        .map(u64::try_from)
        .transpose()
        .map_err(|_| decode("mcp_servers", r.id, "rpm"))?;
    let max_concurrent_requests = r
        .max_concurrent_requests
        .map(u32::try_from)
        .transpose()
        .map_err(|_| decode("mcp_servers", r.id, "max_concurrent_requests"))?;
    let variables = variables_of(r.id, r.variables)?;
    let oauth_client = match (r.linked_client_id, r.linked_client_method) {
        (Some(client_id), Some(method)) => Some(LinkedOAuthClient {
            client_id,
            auth_method: ClientAuthMethod::named(&method)
                .ok_or_else(|| decode("mcp_servers", r.id, "linked client method"))?,
            credential_id: r
                .linked_client_credential_id
                .map(|id| CredentialId::new(from_uuid(id))),
        }),
        _ => None,
    };
    let default_price = r.default_price.map(Money::new);
    if default_price.is_none() {
        // A server stored before every server had to state its default price (ruling 108): each
        // read says so; a call of a tool without its own price row is refused with price_missing.
        tracing::warn!(server = %r.id, "mcp_server_price_unstated");
    }
    Ok(McpServerRow {
        id: McpServerId::new(from_uuid(r.id)),
        def: McpServerDef {
            owner_org: r.owner_org.map(org_of),
            name: r.name,
            alias: r.alias,
            short_prefix: r.short_prefix,
            transport: parse_name::<UpstreamTransport>(r.id, "transport", &r.transport)?,
            url,
            protocol,
            stdio_spec: r.stdio_spec_id.map(|id| McpStdioSpecId::new(from_uuid(id))),
            openapi_spec: r
                .openapi_spec_id
                .map(|id| McpOpenapiSpecId::new(from_uuid(id))),
            auth,
            static_headers,
            forward_headers: r.forward_headers,
            visibility: parse_name::<Visibility>(r.id, "visibility", &r.visibility)?,
            network_exposure: parse_name::<NetworkExposure>(
                r.id,
                "network_exposure",
                &r.network_exposure,
            )?,
            approval_status: parse_name::<ApprovalStatus>(
                r.id,
                "approval_status",
                &r.approval_status,
            )?,
        },
        credential_id: r.credential_id.map(|id| CredentialId::new(from_uuid(id))),
        variables_credential_id: r
            .variables_credential_id
            .map(|id| CredentialId::new(from_uuid(id))),
        oauth_client,
        variables,
        allow_caller_credential_override: r.allow_caller_credential_override,
        filter: ServerFilter {
            allowed_tools: r.allowed_tools,
            disallowed_tools: r.disallowed_tools,
            allowed_params,
            display_names,
            descriptions,
        },
        prompts_enabled: !r.disabled_capabilities.iter().any(|c| c == "prompts"),
        resources_enabled: !r.disabled_capabilities.iter().any(|c| c == "resources"),
        timeout: Duration::from_millis(timeout_ms),
        rpm,
        max_concurrent_requests,
        features: ServerFeatures {
            allow_sampling: r.allow_sampling,
            allow_elicitation: r.allow_elicitation,
            sampling_default_model_group: r
                .sampling_default_model_group_id
                .map(|id| ModelGroupId::new(from_uuid(id))),
            retry_read_only: r.retry_read_only,
        },
        version: unsigned("mcp_servers", r.id, r.version)?,
        default_price,
    })
}

/// A `client_credentials` server that authenticates with `private_key_jwt` or `none` serves only
/// with a linked client of that method: a key credential for `private_key_jwt`, none for `none`.
/// The snapshot drops a server without one, so the configuration fault shows when the
/// configuration loads rather than as an internal error on a call. Only the snapshot applies it:
/// a management read shows such a server so that it can be repaired.
fn linked_client_ready(row: McpServerRow) -> Result<McpServerRow, SnapshotError> {
    let Some((method, _)) = row.def.auth.linked_client() else {
        return Ok(row);
    };
    let ready = row.oauth_client.as_ref().is_some_and(|client| {
        client.auth_method == method
            && client.credential_id.is_some() == (method == ClientAuthMethod::PrivateKeyJwt)
    });
    if ready {
        Ok(row)
    } else {
        Err(SnapshotError::Decode {
            table: "mcp_servers",
            id: row.id.to_string(),
            reason: "the client_credentials server has no linked client of its auth method"
                .to_owned(),
        })
    }
}

/// Drops an entry that does not decode, so that one bad row leaves its server unavailable
/// instead of stopping the whole snapshot.
fn isolate<T>(kind: &'static str, entry: Result<T, SnapshotError>) -> Option<T> {
    entry
        .inspect_err(|error| tracing::error!(%error, kind, "config_entry_isolated"))
        .ok()
}

async fn fetch_servers(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<McpServerRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        ServerRecord,
        "SELECT id, owner_org, name, alias, short_prefix, transport, url, protocol_version,
                stdio_spec_id, openapi_spec_id, auth, credential_id, variables,
                variables_credential_id,
                (SELECT c.client_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_id,
                (SELECT c.token_endpoint_auth_method FROM mcp_oauth_clients c
                  WHERE c.id = oauth_client_id) AS linked_client_method,
                (SELECT c.credential_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_credential_id,
                allow_caller_credential_override, static_headers, forward_headers,
                visibility, network_exposure, approval_status, allowed_tools,
                disallowed_tools, allowed_params, tool_display_names, tool_descriptions,
                disabled_capabilities, timeout_ms, rpm, max_concurrent_requests, allow_sampling,
                allow_elicitation, sampling_default_model_group_id, retry_read_only, version,
                (SELECT p.unit_price FROM mcp_tool_prices p
                  WHERE p.server_id = mcp_servers.id AND p.tool_name = '*') AS default_price
           FROM mcp_servers
          WHERE deleted_at IS NULL AND ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2))
          ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    Ok(rows
        .into_iter()
        .filter_map(|r| isolate("mcp_server", server_row(r).and_then(linked_client_ready)))
        .collect())
}

async fn fetch_toolsets(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<McpToolsetRow>, SnapshotError> {
    let sets = sqlx::query!(
        "SELECT id, owner_org, name, version FROM mcp_toolsets
          WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(snapshot_db)?;
    let ids: Vec<Uuid> = sets.iter().map(|s| s.id).collect();
    let members = sqlx::query!(
        "SELECT t.toolset_id, t.server_id, t.tool_name FROM mcp_toolset_tools t
           JOIN mcp_servers s ON s.id = t.server_id AND s.deleted_at IS NULL
          WHERE t.toolset_id = ANY($1) ORDER BY t.toolset_id, t.server_id, t.tool_name",
        &ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    let mut tools: BTreeMap<Uuid, ToolsetDef> = BTreeMap::new();
    for m in members {
        tools
            .entry(m.toolset_id)
            .or_default()
            .tools
            .entry(McpServerId::new(from_uuid(m.server_id)))
            .or_default()
            .insert(m.tool_name);
    }
    sets.into_iter()
        .map(|s| {
            Ok(McpToolsetRow {
                id: McpToolsetId::new(from_uuid(s.id)),
                owner_org: s.owner_org.map(org_of),
                name: s.name,
                tools: tools.remove(&s.id).unwrap_or_default(),
                version: unsigned("mcp_toolsets", s.id, s.version)?,
            })
        })
        .collect()
}

async fn fetch_tool_policies(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<(Option<OrgId>, McpServerId, String, ToolPolicy)>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT m.server_id, m.tool_name, p.policy, s.owner_org
           FROM tool_policies p
           JOIN tools t ON t.id = p.tool_id
           JOIN mcp_tools m ON m.id = t.mcp_tool_id
           JOIN mcp_servers s ON s.id = m.server_id AND s.deleted_at IS NULL
          WHERE (s.owner_org IS NULL AND $1::boolean) OR s.owner_org = ANY($2)
          ORDER BY m.server_id, m.tool_name",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    rows.into_iter()
        .map(|r| {
            let policy = ToolPolicy::parse(&r.policy).ok_or_else(|| {
                decode("tool_policies", r.server_id, format!("policy {}", r.policy))
            })?;
            Ok((
                r.owner_org.map(org_of),
                McpServerId::new(from_uuid(r.server_id)),
                r.tool_name,
                policy,
            ))
        })
        .collect()
}

async fn fetch_tool_overrides(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<Vec<OverrideRow>, SnapshotError> {
    let rows = sqlx::query!(
        r#"SELECT m.server_id, m.tool_name, o.key_id, o.team_id, o.policy,
                  COALESCE(k.org_id, tm.org_id) AS "org_id!"
             FROM tool_policy_overrides o
             JOIN tools t ON t.id = o.tool_id
             JOIN mcp_tools m ON m.id = t.mcp_tool_id
             LEFT JOIN api_keys k ON k.id = o.key_id
             LEFT JOIN teams tm ON tm.id = o.team_id
            WHERE COALESCE(k.org_id, tm.org_id) = ANY($1)
            ORDER BY m.server_id, m.tool_name, o.id"#,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    rows.into_iter()
        .map(|r| {
            let policy = ToolPolicy::parse(&r.policy).ok_or_else(|| {
                decode(
                    "tool_policy_overrides",
                    r.server_id,
                    format!("policy {}", r.policy),
                )
            })?;
            Ok((
                org_of(r.org_id),
                McpServerId::new(from_uuid(r.server_id)),
                r.tool_name,
                r.key_id.map(|id| ApiKeyId::new(from_uuid(id))),
                r.team_id.map(|id| TeamId::new(from_uuid(id))),
                policy,
            ))
        })
        .collect()
}

async fn fetch_prices(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<(Option<OrgId>, ToolPrice)>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT p.server_id, p.tool_name, p.unit_price, s.owner_org
           FROM mcp_tool_prices p
           JOIN mcp_servers s ON s.id = p.server_id AND s.deleted_at IS NULL
          WHERE (s.owner_org IS NULL AND $1::boolean) OR s.owner_org = ANY($2)
          ORDER BY p.server_id, p.tool_name",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    Ok(rows
        .into_iter()
        .map(|r| {
            let tool = if r.tool_name == "*" {
                PriceKey::Star
            } else {
                PriceKey::Exact(r.tool_name)
            };
            (
                r.owner_org.map(org_of),
                ToolPrice {
                    server: McpServerId::new(from_uuid(r.server_id)),
                    tool,
                    unit: Money::new(r.unit_price),
                },
            )
        })
        .collect())
}

fn grantee_of(
    table: &'static str,
    id: Uuid,
    org: Option<Uuid>,
    team: Option<Uuid>,
    project: Option<Uuid>,
) -> Result<Grantee, SnapshotError> {
    match (org, team, project) {
        (Some(o), None, None) => Ok(Grantee::Org(org_of(o))),
        (None, Some(t), None) => Ok(Grantee::Team(TeamId::new(from_uuid(t)))),
        (None, None, Some(p)) => Ok(Grantee::Project(ProjectId::new(from_uuid(p)))),
        _ => Err(decode(table, id, "not exactly one grantee")),
    }
}

async fn fetch_grants(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<McpGrantRow>>, SnapshotError> {
    let rows = sqlx::query!(
        r#"SELECT g.id, COALESCE(g.mcp_server_id, m.mcp_server_id) AS server_id, g.mcp_toolset_id,
                  g.org_id, g.team_id, g.project_id,
                  COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!"
             FROM grants g
             LEFT JOIN teams t ON t.id = g.team_id
             LEFT JOIN projects p ON p.id = g.project_id
             LEFT JOIN access_groups ag ON ag.id = g.access_group_id
             LEFT JOIN access_group_members m
               ON m.access_group_id = g.access_group_id AND m.mcp_server_id IS NOT NULL
             LEFT JOIN mcp_servers s ON s.id = COALESCE(g.mcp_server_id, m.mcp_server_id)
             LEFT JOIN mcp_toolsets ts ON ts.id = g.mcp_toolset_id
            WHERE (g.mcp_server_id IS NOT NULL OR g.mcp_toolset_id IS NOT NULL
                   OR m.mcp_server_id IS NOT NULL)
              AND (ag.owner_org IS NULL OR ag.owner_org = COALESCE(g.org_id, t.org_id, p.org_id))
              AND COALESCE(g.org_id, t.org_id, p.org_id) = ANY($1)
              AND t.deleted_at IS NULL AND p.deleted_at IS NULL AND s.deleted_at IS NULL
              AND (s.owner_org IS NULL OR s.owner_org = COALESCE(g.org_id, t.org_id, p.org_id))
              AND (ts.owner_org IS NULL OR ts.owner_org = COALESCE(g.org_id, t.org_id, p.org_id))
            ORDER BY g.id, m.mcp_server_id"#,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    let mut out: BTreeMap<OrgId, Vec<McpGrantRow>> = BTreeMap::new();
    for r in rows {
        let target = match (r.server_id, r.mcp_toolset_id) {
            (Some(s), None) => McpGrantTarget::Server(McpServerId::new(from_uuid(s))),
            (None, Some(t)) => McpGrantTarget::Toolset(McpToolsetId::new(from_uuid(t))),
            _ => return Err(decode("grants", r.id, "not exactly one mcp resource")),
        };
        out.entry(org_of(r.grantee_org))
            .or_default()
            .push(McpGrantRow {
                id: GrantId::new(from_uuid(r.id)),
                target,
                grantee: grantee_of("grants", r.id, r.org_id, r.team_id, r.project_id)?,
            });
    }
    Ok(out)
}

#[derive(Deserialize)]
struct BlockedTool {
    server: McpServerId,
    tool: String,
}

fn non_empty<T: Ord>(ids: Vec<Uuid>, make: impl Fn(Uuid) -> T) -> Option<BTreeSet<T>> {
    (!ids.is_empty()).then(|| ids.into_iter().map(make).collect())
}

pub(crate) fn permission_set(
    id: Uuid,
    servers: Vec<Uuid>,
    toolsets: Vec<Uuid>,
    tool_allow: serde_json::Value,
    tool_block: serde_json::Value,
    tool_search: Option<bool>,
) -> Result<McpPermissionSet, SnapshotError> {
    let allow: BTreeMap<McpServerId, BTreeSet<String>> = serde_json::from_value(tool_allow)
        .map_err(|_| decode("mcp_permissions", id, "tool_allow"))?;
    let block: Vec<BlockedTool> = serde_json::from_value(tool_block)
        .map_err(|_| decode("mcp_permissions", id, "tool_block"))?;
    Ok(McpPermissionSet {
        servers: non_empty(servers, |u| McpServerId::new(from_uuid(u))),
        toolsets: non_empty(toolsets, |u| McpToolsetId::new(from_uuid(u))),
        tool_allow: (!allow.is_empty()).then_some(allow),
        tool_block: block.into_iter().map(|b| (b.server, b.tool)).collect(),
        tool_search: match tool_search {
            None => TriState::Inherit,
            Some(true) => TriState::On,
            Some(false) => TriState::Off,
        },
    })
}

async fn fetch_permissions(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<McpPermissionRow>>, SnapshotError> {
    let rows = sqlx::query!(
        r#"SELECT mp.id, mp.subject_kind, mp.subject_id, mp.servers, mp.toolsets, mp.tool_allow,
                  mp.tool_block, mp.tool_search_enabled, mp.version,
                  COALESCE(o.id, t.org_id, p.org_id) AS "subject_org!"
             FROM mcp_permissions mp
             LEFT JOIN organizations o
               ON mp.subject_kind = 'org' AND o.id = mp.subject_id AND o.deleted_at IS NULL
             LEFT JOIN teams t
               ON mp.subject_kind = 'team' AND t.id = mp.subject_id AND t.deleted_at IS NULL
             LEFT JOIN projects p
               ON mp.subject_kind = 'project' AND p.id = mp.subject_id AND p.deleted_at IS NULL
            WHERE COALESCE(o.id, t.org_id, p.org_id) = ANY($1)
            ORDER BY mp.id"#,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    let mut out: BTreeMap<OrgId, Vec<McpPermissionRow>> = BTreeMap::new();
    for r in rows {
        let grantee = match r.subject_kind.as_str() {
            "org" => Grantee::Org(org_of(r.subject_id)),
            "team" => Grantee::Team(TeamId::new(from_uuid(r.subject_id))),
            "project" => Grantee::Project(ProjectId::new(from_uuid(r.subject_id))),
            _ => continue,
        };
        out.entry(org_of(r.subject_org))
            .or_default()
            .push(McpPermissionRow {
                grantee,
                permissions: permission_set(
                    r.id,
                    r.servers,
                    r.toolsets,
                    r.tool_allow,
                    r.tool_block,
                    r.tool_search_enabled,
                )?,
                version: unsigned("mcp_permissions", r.id, r.version)?,
            });
    }
    Ok(out)
}

/// The MCP sections of the global scope (when `want_global`) and of each requested organization.
/// One override row: the organization of its key or team, the tool, and the policy.
type OverrideRow = (
    OrgId,
    McpServerId,
    String,
    Option<ApiKeyId>,
    Option<TeamId>,
    ToolPolicy,
);

/// The overrides of the keys and teams of `org`, by (server, tool).
fn tool_overrides_of(
    rows: &[OverrideRow],
    org: OrgId,
) -> BTreeMap<(McpServerId, String), McpToolOverrides> {
    let mut out: BTreeMap<(McpServerId, String), McpToolOverrides> = BTreeMap::new();
    for (owner, server, tool, key, team, policy) in rows {
        if *owner != org {
            continue;
        }
        let entry = out.entry((*server, tool.clone())).or_default();
        if let Some(key) = key {
            entry.keys.insert(*key, *policy);
        }
        if let Some(team) = team {
            entry.teams.insert(*team, *policy);
        }
    }
    out
}

pub(crate) async fn fetch_mcp(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[OrgId],
) -> Result<McpSections, SnapshotError> {
    let uuids: Vec<Uuid> = org_ids.iter().map(|o| to_uuid(o.ulid())).collect();
    let servers = fetch_servers(conn, want_global, &uuids).await?;
    let toolsets = fetch_toolsets(conn, want_global, &uuids).await?;
    let prices = fetch_prices(conn, want_global, &uuids).await?;
    let policies = fetch_tool_policies(conn, want_global, &uuids).await?;
    let overrides = fetch_tool_overrides(conn, &uuids).await?;
    let mut grants = fetch_grants(conn, &uuids).await?;
    let mut permissions = fetch_permissions(conn, &uuids).await?;
    let section = |owner: Option<OrgId>| McpConfig {
        servers: servers
            .iter()
            .filter(|s| s.def.owner_org == owner)
            .cloned()
            .collect(),
        toolsets: toolsets
            .iter()
            .filter(|t| t.owner_org == owner)
            .cloned()
            .collect(),
        prices: prices
            .iter()
            .filter(|(o, _)| *o == owner)
            .map(|(_, p)| p.clone())
            .collect(),
        tool_policies: policies
            .iter()
            .filter(|(o, ..)| *o == owner)
            .map(|(_, server, tool, policy)| ((*server, tool.clone()), *policy))
            .collect(),
        tool_overrides: BTreeMap::new(),
        grants: Vec::new(),
        permissions: Vec::new(),
    };
    let orgs = org_ids
        .iter()
        .map(|id| {
            (
                *id,
                McpConfig {
                    tool_overrides: tool_overrides_of(&overrides, *id),
                    grants: grants.remove(id).unwrap_or_default(),
                    permissions: permissions.remove(id).unwrap_or_default(),
                    ..section(Some(*id))
                },
            )
        })
        .collect();
    Ok(McpSections {
        global: section(None),
        orgs,
    })
}

pub use litellm_ports::mcp_server_ops::{HealthErrorClass, HealthStatus};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpRepoError {
    #[error("a live server with this name already exists in the same owner scope")]
    NameTaken,
    #[error("another live server already uses this short prefix")]
    PrefixTaken,
    #[error("the server does not exist")]
    UnknownServer,
    #[error("database error: {0}")]
    Db(String),
}

impl From<RevisionError> for McpRepoError {
    fn from(e: RevisionError) -> McpRepoError {
        McpRepoError::Db(e.to_string())
    }
}

fn repo_db(e: sqlx::Error) -> McpRepoError {
    McpRepoError::Db(e.to_string())
}

fn insert_error(e: sqlx::Error) -> McpRepoError {
    let constraint = e
        .as_database_error()
        .and_then(|d| d.constraint())
        .map(str::to_owned)
        .unwrap_or_default();
    match constraint.as_str() {
        OWNER_NAME_INDEX => McpRepoError::NameTaken,
        SHORT_PREFIX_INDEX => McpRepoError::PrefixTaken,
        _ => repo_db(e),
    }
}

pub(crate) fn scope_of(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

/// Server rows through the admin pool.
#[derive(Debug, Clone)]
pub struct McpRepo {
    pool: PgPool,
}

impl McpRepo {
    pub fn new(pools: &PgPools) -> McpRepo {
        McpRepo {
            pool: pools.admin().clone(),
        }
    }

    /// Inserts a server with its default per-call price (its `*` price row, ruling 108) and bumps
    /// the revision of its owner scope in the same transaction.
    pub async fn insert_server(
        &self,
        id: McpServerId,
        def: &McpServerDef,
        default_price: Money,
        created_by: Option<UserId>,
    ) -> Result<(), McpRepoError> {
        let mut tx = self.pool.begin().await.map_err(repo_db)?;
        insert_row(&mut tx, id, def, created_by).await?;
        crate::mcp_catalog::put_price_row(&mut tx, id, DEFAULT_PRICE_TOOL, default_price)
            .await
            .map_err(repo_db)?;
        revision::bump(&mut tx, &scope_of(def.owner_org)).await?;
        tx.commit().await.map_err(repo_db)?;
        Ok(())
    }

    /// Records the outcome of a health probe. Health is not configuration: no revision bump.
    pub async fn record_health(
        &self,
        server: McpServerId,
        status: HealthStatus,
        error_class: Option<HealthErrorClass>,
        checked_by_instance: &str,
    ) -> Result<(), McpRepoError> {
        record_health_row(&self.pool, server, status, error_class, checked_by_instance).await
    }
}

/// Inserts one server row inside the caller's transaction.
pub(crate) async fn insert_row(
    tx: &mut PgConnection,
    id: McpServerId,
    def: &McpServerDef,
    created_by: Option<UserId>,
) -> Result<(), McpRepoError> {
    let auth = serde_json::to_value(&def.auth).map_err(|e| McpRepoError::Db(e.to_string()))?;
    let headers =
        serde_json::to_value(&def.static_headers).map_err(|e| McpRepoError::Db(e.to_string()))?;
    let protocol = match def.protocol {
        ProtocolPin::Auto => "auto",
        ProtocolPin::Fixed(version) => version.name(),
    };
    {
        sqlx::query!(
            "INSERT INTO mcp_servers
                (id, owner_org, name, alias, short_prefix, transport, url, protocol_version,
                 stdio_spec_id, openapi_spec_id, auth, static_headers, forward_headers,
                 visibility, network_exposure, approval_status, created_by_user_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17)",
            to_uuid(id.ulid()),
            def.owner_org.map(|org| to_uuid(org.ulid())),
            def.name,
            def.alias.as_deref(),
            def.short_prefix.as_deref(),
            def.transport.name(),
            def.url.as_ref().map(Url::as_str),
            protocol,
            def.stdio_spec.map(|spec| to_uuid(spec.ulid())),
            def.openapi_spec.map(|spec| to_uuid(spec.ulid())),
            auth,
            headers,
            &def.forward_headers,
            def.visibility.name(),
            def.network_exposure.name(),
            def.approval_status.name(),
            created_by.map(|user| to_uuid(user.ulid()))
        )
        .execute(&mut *tx)
        .await
        .map_err(insert_error)?;
    }
    Ok(())
}

pub(crate) async fn record_health_row(
    pool: &PgPool,
    server: McpServerId,
    status: HealthStatus,
    error_class: Option<HealthErrorClass>,
    checked_by_instance: &str,
) -> Result<(), McpRepoError> {
    {
        let written = sqlx::query!(
            "INSERT INTO mcp_server_health (server_id, status, checked_at, error_class, checked_by_instance)
             SELECT id, $2, now(), $3, $4 FROM mcp_servers WHERE id = $1 AND deleted_at IS NULL
             ON CONFLICT (server_id) DO UPDATE
                SET status = EXCLUDED.status, checked_at = EXCLUDED.checked_at,
                    error_class = EXCLUDED.error_class,
                    checked_by_instance = EXCLUDED.checked_by_instance",
            to_uuid(server.ulid()),
            status.name(),
            error_class.map(HealthErrorClass::name),
            checked_by_instance
        )
        .execute(pool)
        .await
        .map_err(repo_db)?;
        if written.rows_affected() == 0 {
            return Err(McpRepoError::UnknownServer);
        }
    }
    Ok(())
}

fn catalog_db(e: sqlx::Error) -> CatalogRepoError {
    CatalogRepoError::Db(e.to_string())
}

impl McpCatalogRepo for McpRepo {
    async fn pinned(&self, server: McpServerId) -> Result<Option<PinnedCatalog>, CatalogRepoError> {
        let rows = sqlx::query!(
            "SELECT tool_name, description, input_schema FROM mcp_pinned_catalogs
              WHERE server_id = $1",
            to_uuid(server.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(catalog_db)?;
        if rows.is_empty() {
            return Ok(None);
        }
        let tools = rows
            .into_iter()
            .map(|row| {
                let def = ToolDef {
                    name: row.tool_name.clone(),
                    description: row.description,
                    input_schema: row.input_schema,
                    read_only: false,
                };
                (row.tool_name, def)
            })
            .collect();
        Ok(Some(PinnedCatalog { tools }))
    }

    async fn record_tools(
        &self,
        server: McpServerId,
        tools: &[ToolIdentity],
    ) -> Result<(), CatalogRepoError> {
        let ids: Vec<Uuid> = tools.iter().map(|t| to_uuid(t.id.ulid())).collect();
        let names: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        let hashes: Vec<String> = tools.iter().map(|t| t.description_hash.clone()).collect();
        sqlx::query!(
            "INSERT INTO mcp_tools (id, server_id, tool_name, last_description_hash)
             SELECT t.id, $1, t.tool_name, t.description_hash
               FROM UNNEST($2::uuid[], $3::text[], $4::text[]) AS t(id, tool_name, description_hash)
             ON CONFLICT (server_id, tool_name) DO UPDATE
                SET last_seen_at = now(), last_description_hash = EXCLUDED.last_description_hash",
            to_uuid(server.ulid()),
            &ids,
            &names,
            &hashes
        )
        .execute(&self.pool)
        .await
        .map_err(catalog_db)?;
        Ok(())
    }

    async fn tool_id(
        &self,
        server: McpServerId,
        tool_name: &str,
    ) -> Result<Option<McpToolId>, CatalogRepoError> {
        let id = sqlx::query_scalar!(
            "SELECT id FROM mcp_tools WHERE server_id = $1 AND tool_name = $2",
            to_uuid(server.ulid()),
            tool_name
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(catalog_db)?;
        Ok(id.map(|id| McpToolId::new(from_uuid(id))))
    }

    async fn record_alert(&self, alert: &CatalogAlert) -> Result<bool, CatalogRepoError> {
        let inserted = sqlx::query_scalar!(
            "INSERT INTO event_outbox (event_id, kind, org_id, metadata, dedup_key)
             VALUES ($1, 'mcp', $2, $3, $4)
             ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING
             RETURNING event_id",
            to_uuid(alert.event_id.ulid()),
            alert.org.map(|org| to_uuid(org.ulid())),
            alert.metadata,
            alert.dedup_key
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(catalog_db)?;
        Ok(inserted.is_some())
    }
}

fn subject_columns(subject: &PermissionSubject) -> (&'static str, Uuid) {
    match subject {
        PermissionSubject::Key(id) => ("key", to_uuid(id.ulid())),
        PermissionSubject::User(id) => ("user", to_uuid(id.ulid())),
        PermissionSubject::EndUser(id) => ("end_user", to_uuid(id.ulid())),
        PermissionSubject::Agent(id) => ("agent", to_uuid(id.ulid())),
    }
}

fn subject_of(kind: &str, id: Uuid) -> Option<PermissionSubject> {
    let ulid = from_uuid(id);
    match kind {
        "key" => Some(PermissionSubject::Key(ApiKeyId::new(ulid))),
        "user" => Some(PermissionSubject::User(UserId::new(ulid))),
        "end_user" => Some(PermissionSubject::EndUser(EndUserId::new(ulid))),
        "agent" => Some(PermissionSubject::Agent(AgentId::new(ulid))),
        _ => None,
    }
}

impl McpPermissionRepo for McpRepo {
    async fn subject_permissions(
        &self,
        subjects: &[PermissionSubject],
    ) -> Result<BTreeMap<PermissionSubject, McpPermissionSet>, PermissionRepoError> {
        let (kinds, ids): (Vec<String>, Vec<Uuid>) = subjects
            .iter()
            .map(subject_columns)
            .map(|(kind, id)| (kind.to_owned(), id))
            .unzip();
        let rows = sqlx::query!(
            r#"SELECT mp.id, mp.subject_kind, mp.subject_id, mp.servers, mp.toolsets,
                      mp.tool_allow, mp.tool_block, mp.tool_search_enabled
                 FROM mcp_permissions mp
                 JOIN UNNEST($1::text[], $2::uuid[]) AS s(kind, id)
                   ON mp.subject_kind = s.kind AND mp.subject_id = s.id"#,
            &kinds,
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|e| PermissionRepoError::Db(e.to_string()))?;
        rows.into_iter()
            .filter_map(|r| {
                let subject = subject_of(&r.subject_kind, r.subject_id)?;
                let set = permission_set(
                    r.id,
                    r.servers,
                    r.toolsets,
                    r.tool_allow,
                    r.tool_block,
                    r.tool_search_enabled,
                )
                .map_err(|e| PermissionRepoError::Db(e.to_string()));
                Some(set.map(|set| (subject, set)))
            })
            .collect()
    }
}

/// The usage events of free tool calls (their price an explicit 0.0, §8.10.16), written on the
/// request path through the admission pool.
#[derive(Debug, Clone)]
pub struct McpUsageOutbox {
    pool: PgPool,
}

impl McpUsageOutbox {
    pub fn new(pools: &PgPools) -> McpUsageOutbox {
        McpUsageOutbox {
            pool: pools.admission().clone(),
        }
    }
}

impl ToolUsageEmitter for McpUsageOutbox {
    async fn emit(&self, event: &UsageEvent) -> Result<(), ToolUsageError> {
        if event.cost != Money::ZERO || !matches!(event.resource, ResourceRef::McpTool(_)) {
            return Err(ToolUsageError::NotAFreeToolEvent);
        }
        let metadata =
            serde_json::to_value(event).map_err(|e| ToolUsageError::Db(e.to_string()))?;
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
             VALUES ($1, 'usage', $2, $3, $4)
             ON CONFLICT (event_id) DO NOTHING",
            to_uuid(event.event_id.ulid()),
            to_uuid(event.org.ulid()),
            to_uuid(event.team.ulid()),
            metadata
        )
        .execute(&self.pool)
        .await
        .map_err(|e| ToolUsageError::Db(e.to_string()))?;
        Ok(())
    }
}

/// One live server by id, decoded as the snapshot decodes it.
pub(crate) async fn fetch_server(
    conn: &mut PgConnection,
    id: McpServerId,
) -> Result<Option<McpServerRow>, SnapshotError> {
    let row = sqlx::query_as!(
        ServerRecord,
        "SELECT id, owner_org, name, alias, short_prefix, transport, url, protocol_version,
                stdio_spec_id, openapi_spec_id, auth, credential_id, variables,
                variables_credential_id,
                (SELECT c.client_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_id,
                (SELECT c.token_endpoint_auth_method FROM mcp_oauth_clients c
                  WHERE c.id = oauth_client_id) AS linked_client_method,
                (SELECT c.credential_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_credential_id,
                allow_caller_credential_override, static_headers, forward_headers,
                visibility, network_exposure, approval_status, allowed_tools,
                disallowed_tools, allowed_params, tool_display_names, tool_descriptions,
                disabled_capabilities, timeout_ms, rpm, max_concurrent_requests, allow_sampling,
                allow_elicitation, sampling_default_model_group_id, retry_read_only, version,
                (SELECT p.unit_price FROM mcp_tool_prices p
                  WHERE p.server_id = mcp_servers.id AND p.tool_name = '*') AS default_price
           FROM mcp_servers
          WHERE deleted_at IS NULL AND id = $1",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(snapshot_db)?;
    row.map(server_row).transpose()
}

/// The live servers one owner scope holds (`None` is the global scope), whatever their approval
/// status. A row that does not decode fails the read: a management view must not hide a server.
pub(crate) async fn fetch_scope_servers(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
) -> Result<Vec<McpServerRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        ServerRecord,
        "SELECT id, owner_org, name, alias, short_prefix, transport, url, protocol_version,
                stdio_spec_id, openapi_spec_id, auth, credential_id, variables,
                variables_credential_id,
                (SELECT c.client_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_id,
                (SELECT c.token_endpoint_auth_method FROM mcp_oauth_clients c
                  WHERE c.id = oauth_client_id) AS linked_client_method,
                (SELECT c.credential_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_credential_id,
                allow_caller_credential_override, static_headers, forward_headers,
                visibility, network_exposure, approval_status, allowed_tools,
                disallowed_tools, allowed_params, tool_display_names, tool_descriptions,
                disabled_capabilities, timeout_ms, rpm, max_concurrent_requests, allow_sampling,
                allow_elicitation, sampling_default_model_group_id, retry_read_only, version,
                (SELECT p.unit_price FROM mcp_tool_prices p
                  WHERE p.server_id = mcp_servers.id AND p.tool_name = '*') AS default_price
           FROM mcp_servers
          WHERE deleted_at IS NULL AND owner_org IS NOT DISTINCT FROM $1
          ORDER BY name, id",
        owner.map(|org| to_uuid(org.ulid()))
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    rows.into_iter().map(server_row).collect()
}

/// The live servers of an administrator's visible scope, whatever their approval status: every
/// server for `all` (a platform reader, ruling 81), the servers of `orgs` otherwise; `narrow`
/// keeps one organization's. Same decoding rule as [`fetch_scope_servers`].
pub(crate) async fn fetch_visible_servers(
    conn: &mut PgConnection,
    all: bool,
    orgs: &[Uuid],
    narrow: Option<OrgId>,
) -> Result<Vec<McpServerRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        ServerRecord,
        "SELECT id, owner_org, name, alias, short_prefix, transport, url, protocol_version,
                stdio_spec_id, openapi_spec_id, auth, credential_id, variables,
                variables_credential_id,
                (SELECT c.client_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_id,
                (SELECT c.token_endpoint_auth_method FROM mcp_oauth_clients c
                  WHERE c.id = oauth_client_id) AS linked_client_method,
                (SELECT c.credential_id FROM mcp_oauth_clients c WHERE c.id = oauth_client_id)
                    AS linked_client_credential_id,
                allow_caller_credential_override, static_headers, forward_headers,
                visibility, network_exposure, approval_status, allowed_tools,
                disallowed_tools, allowed_params, tool_display_names, tool_descriptions,
                disabled_capabilities, timeout_ms, rpm, max_concurrent_requests, allow_sampling,
                allow_elicitation, sampling_default_model_group_id, retry_read_only, version,
                (SELECT p.unit_price FROM mcp_tool_prices p
                  WHERE p.server_id = mcp_servers.id AND p.tool_name = '*') AS default_price
           FROM mcp_servers
          WHERE deleted_at IS NULL AND ($1 OR owner_org = ANY($2))
            AND ($3::uuid IS NULL OR owner_org = $3)
          ORDER BY name, id",
        all,
        orgs,
        narrow.map(|org| to_uuid(org.ulid()))
    )
    .fetch_all(conn)
    .await
    .map_err(snapshot_db)?;
    rows.into_iter().map(server_row).collect()
}
