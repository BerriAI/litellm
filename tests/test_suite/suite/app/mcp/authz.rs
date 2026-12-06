use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_app::auth::{Principal, RequestContext};
use litellm_app::identity::api_auth::McpAuthenticated;
use litellm_app::mcp::authz::{
    ManagementMode, McpAuthorizer, McpAuthzConfig, McpDenied, McpRequest, PassthroughAccess,
};
use litellm_domain::authz::{AuthMethod, Role, RoleGrant, RoleScope};
use litellm_domain::ids::{
    AgentId, ApiKeyId, EndUserId, IdentityProviderId, McpServerId, McpToolsetId, OrgId, TeamId,
    UserId,
};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::exposure::{AllowedClient, ClientAllowlist, ClientDenied};
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::permission::{Effective, McpPermissionSet, ToolsetDef, TriState};
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::session::RouteScope;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::mcp::McpRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::config::{
    Grantee, McpGrantRow, McpGrantTarget, McpPermissionRow, McpServerRow, McpToolsetRow,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use crate::app::router::fixture::World;

const INTERNAL: [u8; 4] = [10, 1, 1, 1];
const EXTERNAL: [u8; 4] = [203, 0, 113, 9];

fn ctx(client: [u8; 4]) -> RequestContext {
    RequestContext {
        peer: IpAddr::from(client),
        client_ip: IpAddr::from(client),
        method: "POST".to_owned(),
        route: "/mcp".to_owned(),
        trusted_peer: false,
        identity_headers: BTreeMap::new(),
        webhook_headers: BTreeMap::new(),
    }
}

fn row(name: &str, tweak: impl FnOnce(&mut McpServerDef)) -> McpServerRow {
    let mut def = McpServerDef {
        owner_org: None,
        name: name.to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(Url::parse("https://mcp.example.test/rpc").unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    };
    tweak(&mut def);
    McpServerRow {
        id: McpServerId::new(Ulid::new()),
        def,
        credential_id: None,
        variables_credential_id: None,
        oauth_client: None,
        variables: Vec::new(),
        allow_caller_credential_override: false,
        filter: ServerFilter::default(),
        prompts_enabled: true,
        resources_enabled: true,
        timeout: Duration::from_secs(5),
        rpm: None,
        max_concurrent_requests: None,
        features: Default::default(),
        version: 1,
        default_price: Some(litellm_domain::money::Money::ZERO),
    }
}

fn toolset(name: &str, owner_org: Option<OrgId>, members: &[&McpServerRow]) -> McpToolsetRow {
    McpToolsetRow {
        id: McpToolsetId::new(Ulid::new()),
        owner_org,
        name: name.to_owned(),
        tools: ToolsetDef {
            tools: members
                .iter()
                .map(|server| (server.id, BTreeSet::from(["t".to_owned()])))
                .collect(),
        },
        version: 1,
    }
}

fn grant(target: McpGrantTarget, grantee: Grantee) -> McpGrantRow {
    McpGrantRow {
        id: litellm_domain::ids::GrantId::new(Ulid::new()),
        target,
        grantee,
    }
}

fn permission(grantee: Grantee, permissions: McpPermissionSet) -> McpPermissionRow {
    McpPermissionRow {
        grantee,
        permissions,
        version: 1,
    }
}

fn servers_only(ids: &[McpServerId]) -> McpPermissionSet {
    McpPermissionSet {
        servers: Some(ids.iter().copied().collect()),
        ..McpPermissionSet::default()
    }
}

fn ids(rows: &[&McpServerRow]) -> BTreeSet<McpServerId> {
    rows.iter().map(|row| row.id).collect()
}

fn config() -> McpAuthzConfig {
    McpAuthzConfig {
        internal_cidrs: vec!["10.0.0.0/8".parse().unwrap()],
        allowlist: ClientAllowlist::default(),
        client_header: HeaderName::from_static("x-mcp-client-id"),
        management_mode: ManagementMode::Restricted,
    }
}

/// Writes (or replaces) the stored permission row of one subject (`kind` is the `subject_kind`).
pub(super) async fn put_permissions(
    pool: &PgPool,
    kind: &str,
    subject: Ulid,
    permissions: &McpPermissionSet,
) {
    let servers: Vec<_> = permissions
        .servers
        .iter()
        .flatten()
        .map(|id| to_uuid(id.ulid()))
        .collect();
    let toolsets: Vec<_> = permissions
        .toolsets
        .iter()
        .flatten()
        .map(|id| to_uuid(id.ulid()))
        .collect();
    let blocked: Vec<_> = permissions
        .tool_block
        .iter()
        .map(|(server, tool)| serde_json::json!({"server": server, "tool": tool}))
        .collect();
    sqlx::query!(
        "INSERT INTO mcp_permissions (id, subject_kind, subject_id, servers, toolsets, tool_block)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (subject_kind, subject_id) DO UPDATE
                SET servers = EXCLUDED.servers, toolsets = EXCLUDED.toolsets,
                    tool_block = EXCLUDED.tool_block, version = mcp_permissions.version + 1",
        to_uuid(Ulid::new()),
        kind,
        to_uuid(subject),
        &servers,
        &toolsets,
        serde_json::Value::Array(blocked),
    )
    .execute(pool)
    .await
    .unwrap();
}

struct Rig {
    authz: McpAuthorizer<McpRepo>,
    principal: Principal,
    pool: PgPool,
    pools: PgPools,
    _db: TestDb,
}

impl Rig {
    async fn new(case: &str, world: World) -> Rig {
        Rig::with(case, world, config()).await
    }

    async fn with(case: &str, world: World, cfg: McpAuthzConfig) -> Rig {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-authz".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let handle = world.publish().await;
        Rig {
            authz: McpAuthorizer::new(handle, McpRepo::new(&pools), cfg),
            principal: world.principal(),
            pool,
            pools,
            _db: db,
        }
    }

    fn keyed(&self) -> Principal {
        Principal {
            key: Some(ApiKeyId::new(Ulid::new())),
            ..self.principal.clone()
        }
    }

    async fn effective(
        &self,
        principal: &Principal,
        scope: &RouteScope,
    ) -> Result<Effective, McpDenied> {
        self.effective_in(principal, scope, &ctx(INTERNAL), &HeaderMap::new())
            .await
    }

    async fn effective_in(
        &self,
        principal: &Principal,
        scope: &RouteScope,
        ctx: &RequestContext,
        headers: &HeaderMap,
    ) -> Result<Effective, McpDenied> {
        self.authz
            .effective(principal, &request(ctx, scope, headers))
            .await
    }

    async fn servers(&self, principal: &Principal) -> BTreeSet<McpServerId> {
        self.effective(principal, &RouteScope::Aggregate)
            .await
            .unwrap()
            .servers
    }

    async fn put(&self, kind: &str, subject: Ulid, permissions: &McpPermissionSet) {
        put_permissions(&self.pool, kind, subject, permissions).await;
    }

    async fn remove(&self, kind: &str, subject: Ulid) {
        sqlx::query!(
            "DELETE FROM mcp_permissions WHERE subject_kind = $1 AND subject_id = $2",
            kind,
            to_uuid(subject),
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn request<'a>(
    ctx: &'a RequestContext,
    scope: &'a RouteScope,
    headers: &'a HeaderMap,
) -> McpRequest<'a> {
    McpRequest {
        ctx,
        scope,
        headers,
        agent: None,
        end_user: None,
        jwt_client_id: None,
    }
}

fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    pairs
        .iter()
        .map(|(name, value)| {
            (
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            )
        })
        .collect()
}

fn key_of(principal: &Principal) -> Ulid {
    principal.key.unwrap().ulid()
}

#[tokio::test]
async fn effective_access_is_recomputed_per_request_not_cached() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    let rig = Rig::new("authz_recompute", world).await;
    let principal = rig.keyed();

    assert_eq!(rig.servers(&principal).await, ids(&[&a, &b]));
    rig.put("key", key_of(&principal), &servers_only(&[a.id]))
        .await;
    assert_eq!(rig.servers(&principal).await, ids(&[&a]));
    rig.put("key", key_of(&principal), &servers_only(&[b.id]))
        .await;
    assert_eq!(rig.servers(&principal).await, ids(&[&b]));
    rig.remove("key", key_of(&principal)).await;
    assert_eq!(rig.servers(&principal).await, ids(&[&a, &b]));
    rig.close().await;
}

#[tokio::test]
async fn revocation_applies_to_live_session() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let ts = toolset("ts", None, &[&a, &b]);
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    world.mcp_global.toolsets = vec![ts.clone()];
    world.mcp_org.grants = vec![grant(
        McpGrantTarget::Toolset(ts.id),
        Grantee::Org(world.org),
    )];
    let rig = Rig::new("authz_revoke", world).await;
    let principal = rig.keyed();
    let scope = RouteScope::Toolset("ts".to_owned());

    let before = rig.effective(&principal, &scope).await.unwrap();
    assert_eq!(before.servers, ids(&[&a, &b]));
    assert!(before.tool_block.is_empty());

    rig.put(
        "key",
        key_of(&principal),
        &McpPermissionSet {
            tool_block: BTreeSet::from([(a.id, "danger".to_owned())]),
            toolsets: Some(BTreeSet::from([McpToolsetId::new(Ulid::new())])),
            ..McpPermissionSet::default()
        },
    )
    .await;
    let after = rig
        .effective(&principal, &RouteScope::Aggregate)
        .await
        .unwrap();
    assert!(after.tool_block.contains(&(a.id, "danger".to_owned())));
    assert_eq!(
        rig.effective(&principal, &scope).await,
        Err(McpDenied::UnknownScope)
    );
    rig.close().await;
}

#[tokio::test]
async fn x_mcp_servers_header_can_only_narrow() {
    let (a, b, c) = (row("a", |_| {}), row("b", |_| {}), row("c", |_| {}));
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone(), c.clone()];
    let rig = Rig::new("authz_header_narrow", world).await;
    let principal = rig.keyed();
    rig.put("key", key_of(&principal), &servers_only(&[a.id, b.id]))
        .await;
    let ask = |value: &'static str| {
        let headers = headers(&[("x-mcp-servers", value)]);
        let rig = &rig;
        let principal = &principal;
        async move {
            rig.effective_in(principal, &RouteScope::Aggregate, &ctx(INTERNAL), &headers)
                .await
                .unwrap()
                .servers
        }
    };

    assert_eq!(rig.servers(&principal).await, ids(&[&a, &b]));
    assert_eq!(ask("b").await, ids(&[&b]));
    assert_eq!(ask("b, c").await, ids(&[&b]));
    assert_eq!(ask("c").await, BTreeSet::new());
    assert_eq!(ask("nonexistent").await, BTreeSet::new());
    assert_eq!(ask(" a ,b,").await, ids(&[&a, &b]));
    rig.close().await;
}

#[tokio::test]
async fn forged_toolset_header_is_dropped() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let granted = toolset("granted", None, &[&a]);
    let ungranted = toolset("ungranted", None, &[&b]);
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    world.mcp_global.toolsets = vec![granted.clone(), ungranted.clone()];
    world.mcp_org.grants = vec![grant(
        McpGrantTarget::Toolset(granted.id),
        Grantee::Org(world.org),
    )];
    let rig = Rig::new("authz_forged_toolset", world).await;
    let principal = rig.keyed();
    rig.put(
        "key",
        key_of(&principal),
        &McpPermissionSet {
            toolsets: Some(BTreeSet::from([granted.id, ungranted.id])),
            ..McpPermissionSet::default()
        },
    )
    .await;
    let forged = headers(&[
        ("x-mcp-toolset-id", &ungranted.id.to_string()),
        ("x-mcp-toolset", "ungranted"),
    ]);

    let aggregate = rig
        .effective_in(&principal, &RouteScope::Aggregate, &ctx(INTERNAL), &forged)
        .await
        .unwrap();
    assert_eq!(aggregate.servers, ids(&[&a, &b]));
    assert_eq!(aggregate.toolsets, Some(BTreeSet::from([granted.id])));
    assert_eq!(
        rig.effective_in(
            &principal,
            &RouteScope::Toolset("ungranted".to_owned()),
            &ctx(INTERNAL),
            &forged
        )
        .await,
        Err(McpDenied::UnknownScope)
    );
    let scoped = rig
        .effective(&principal, &RouteScope::Toolset("granted".to_owned()))
        .await
        .unwrap();
    assert_eq!(scoped.toolsets, Some(BTreeSet::from([granted.id])));
    rig.close().await;
}

fn xff_context(peer: [u8; 4], forwarded: &str) -> RequestContext {
    let parts = http::Request::builder()
        .uri("/mcp")
        .header("x-forwarded-for", forwarded)
        .body(())
        .unwrap()
        .into_parts()
        .0;
    request_context(
        &parts,
        SocketAddr::from((peer, 51_000)),
        &TrustedProxies {
            cidrs: vec!["198.51.100.0/24".parse().unwrap()],
            xff_hops: 1,
        },
        "/mcp",
        &[],
        &[],
    )
}

#[tokio::test]
async fn internal_only_server_hidden_without_trusted_proxy_xff_trust() {
    let public = row("public", |_| {});
    let internal = row("internal", |d| {
        d.network_exposure = NetworkExposure::InternalOnly
    });
    let mut world = World::new();
    world.mcp_global.servers = vec![public.clone(), internal.clone()];
    let rig = Rig::new("authz_internal_only", world).await;
    let principal = rig.keyed();
    let aggregate = RouteScope::Aggregate;
    let no_headers = HeaderMap::new();
    let seen = |context: RequestContext| {
        let rig = &rig;
        let principal = &principal;
        let aggregate = &aggregate;
        let no_headers = &no_headers;
        async move {
            rig.effective_in(principal, aggregate, &context, no_headers)
                .await
                .unwrap()
                .servers
        }
    };

    assert_eq!(seen(ctx(INTERNAL)).await, ids(&[&public, &internal]));
    assert_eq!(seen(ctx(EXTERNAL)).await, ids(&[&public]));
    let spoofed = xff_context([203, 0, 113, 50], "10.9.9.9");
    assert_eq!(spoofed.client_ip, IpAddr::from([203, 0, 113, 50]));
    assert_eq!(seen(spoofed).await, ids(&[&public]));
    let relayed = xff_context([198, 51, 100, 7], "10.9.9.9");
    assert_eq!(relayed.client_ip, IpAddr::from([10, 9, 9, 9]));
    assert_eq!(seen(relayed).await, ids(&[&public, &internal]));
    assert_eq!(
        rig.effective_in(
            &principal,
            &RouteScope::Server("internal".to_owned()),
            &ctx(EXTERNAL),
            &no_headers
        )
        .await,
        Err(McpDenied::UnknownScope)
    );
    rig.close().await;
}

#[tokio::test]
async fn org_private_server_never_visible_across_orgs() {
    let other_org = OrgId::new(Ulid::new());
    let mut world = World::new();
    let own = row("own", |d| {
        d.owner_org = Some(world.org);
        d.visibility = Visibility::Granted;
    });
    let foreign = row("foreign", |d| d.owner_org = Some(other_org));
    let misfiled = row("misfiled", |d| d.owner_org = Some(other_org));
    let shared = row("shared", |_| {});
    world.mcp_org.servers = vec![own.clone(), misfiled.clone()];
    world.mcp_global.servers = vec![foreign.clone(), shared.clone()];
    let rig = Rig::new("authz_org_private", world).await;
    let principal = rig.keyed();

    assert_eq!(rig.servers(&principal).await, ids(&[&own, &shared]));
    let stranger = Principal {
        org: other_org,
        team: TeamId::new(Ulid::new()),
        ..principal.clone()
    };
    assert_eq!(rig.servers(&stranger).await, ids(&[&shared]));
    assert_eq!(
        rig.effective(&stranger, &RouteScope::Server("own".to_owned()))
            .await,
        Err(McpDenied::UnknownScope)
    );
    rig.close().await;
}

#[tokio::test]
async fn platform_admin_does_not_see_org_private_through_mcp_data_plane() {
    let mut world = World::new();
    let private = row("private", |d| {
        d.owner_org = Some(world.org);
        d.visibility = Visibility::Granted;
    });
    let ungranted = row("ungranted", |d| d.visibility = Visibility::Granted);
    world.mcp_org.servers = vec![private.clone()];
    world.mcp_global.servers = vec![ungranted.clone()];
    let rig = Rig::new("authz_platform_admin", world).await;
    let admin = Principal {
        org: OrgId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        subject: litellm_domain::authz::Subject {
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
            ..rig.principal.subject.clone()
        },
        ..rig.keyed()
    };

    assert_eq!(rig.servers(&admin).await, BTreeSet::new());
    rig.close().await;
}

#[tokio::test]
async fn true_passthrough_without_key_is_ip_limited_and_unpriced() {
    let passthrough = row("pt", |d| d.auth = UpstreamAuth::TruePassthrough);
    let plain = row("plain", |_| {});
    let internal = row("pt-internal", |d| {
        d.auth = UpstreamAuth::TruePassthrough;
        d.network_exposure = NetworkExposure::InternalOnly;
    });
    let mut owned = row("pt-owned", |d| d.auth = UpstreamAuth::TruePassthrough);
    let mut world = World::new();
    owned.def.owner_org = Some(world.org);
    world.mcp_org.servers = vec![owned.clone()];
    world.mcp_global.servers = vec![passthrough.clone(), plain.clone(), internal.clone()];
    let rig = Rig::new("authz_passthrough", world).await;
    let server = |name: &str| RouteScope::Server(name.to_owned());

    assert_eq!(
        rig.authz.passthrough(&ctx(EXTERNAL), &server("pt")),
        Ok(PassthroughAccess {
            server: passthrough.id,
            limit_by: IpAddr::from(EXTERNAL)
        })
    );
    for refused in [
        (EXTERNAL, server("plain")),
        (EXTERNAL, server("pt-owned")),
        (EXTERNAL, server("missing")),
        (EXTERNAL, server("pt-internal")),
        (EXTERNAL, RouteScope::Aggregate),
        (EXTERNAL, RouteScope::Toolset("pt".to_owned())),
    ] {
        assert_eq!(
            rig.authz.passthrough(&ctx(refused.0), &refused.1),
            Err(McpDenied::UnknownScope),
            "{:?}",
            refused.1
        );
    }
    assert!(
        rig.authz
            .passthrough(&ctx(INTERNAL), &server("pt-internal"))
            .is_ok()
    );

    let principal = rig.keyed();
    let aggregate = rig.servers(&principal).await;
    assert!(!aggregate.contains(&passthrough.id) && aggregate.contains(&plain.id));
    let direct = rig.effective(&principal, &server("pt")).await.unwrap();
    assert!(direct.servers.contains(&passthrough.id));
    rig.close().await;
}

#[tokio::test]
async fn agent_subject_without_agent_row_is_denied() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    let rig = Rig::new("authz_agent", world).await;
    let principal = rig.principal.clone();
    let agent = AgentId::new(Ulid::new());
    let aggregate = RouteScope::Aggregate;
    let (ctx, no_headers) = (ctx(INTERNAL), HeaderMap::new());
    let as_agent = McpRequest {
        agent: Some(agent),
        ..request(&ctx, &aggregate, &no_headers)
    };

    assert_eq!(
        rig.authz.effective(&principal, &as_agent).await,
        Err(McpDenied::UnknownAgent)
    );
    rig.put("agent", agent.ulid(), &servers_only(&[a.id])).await;
    assert_eq!(
        rig.authz
            .effective(&principal, &as_agent)
            .await
            .unwrap()
            .servers,
        ids(&[&a])
    );
    let keyed = rig.keyed();
    assert_eq!(
        rig.authz
            .effective(&keyed, &as_agent)
            .await
            .unwrap()
            .servers,
        ids(&[&a])
    );
    rig.remove("agent", agent.ulid()).await;
    assert_eq!(
        rig.authz.effective(&keyed, &as_agent).await,
        Err(McpDenied::UnknownAgent)
    );
    rig.close().await;
}

#[tokio::test]
async fn permission_layers_intersect_and_user_layer_applies_only_without_a_key() {
    let (a, b, c, d) = (
        row("a", |_| {}),
        row("b", |_| {}),
        row("c", |_| {}),
        row("d", |_| {}),
    );
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone(), c.clone(), d.clone()];
    world.mcp_org.permissions = vec![
        permission(Grantee::Org(world.org), servers_only(&[a.id, b.id, c.id])),
        permission(
            Grantee::Team(world.team),
            McpPermissionSet {
                servers: Some(BTreeSet::from([b.id, c.id])),
                tool_block: BTreeSet::from([(b.id, "from-team".to_owned())]),
                ..McpPermissionSet::default()
            },
        ),
        permission(
            Grantee::Team(TeamId::new(Ulid::new())),
            servers_only(&[d.id]),
        ),
    ];
    let rig = Rig::new("authz_layers", world).await;
    let keyed = rig.keyed();
    let user = UserId::new(Ulid::new());
    let keyed = Principal {
        user: Some(user),
        ..keyed
    };
    rig.put(
        "key",
        key_of(&keyed),
        &McpPermissionSet {
            servers: Some(BTreeSet::from([c.id, d.id])),
            tool_block: BTreeSet::from([(c.id, "from-key".to_owned())]),
            ..McpPermissionSet::default()
        },
    )
    .await;
    rig.put("user", user.ulid(), &servers_only(&[b.id])).await;

    let with_key = rig.effective(&keyed, &RouteScope::Aggregate).await.unwrap();
    assert_eq!(with_key.servers, ids(&[&c]));
    assert_eq!(
        with_key.tool_block,
        BTreeSet::from([
            (b.id, "from-team".to_owned()),
            (c.id, "from-key".to_owned())
        ])
    );

    let keyless = Principal {
        key: None,
        ..keyed.clone()
    };
    assert_eq!(rig.servers(&keyless).await, ids(&[&b]));

    let end_user = EndUserId::new(Ulid::new());
    rig.put("end_user", end_user.ulid(), &servers_only(&[a.id]))
        .await;
    let aggregate = RouteScope::Aggregate;
    let (context, no_headers) = (ctx(INTERNAL), HeaderMap::new());
    let narrowed = rig
        .authz
        .effective(
            &keyed,
            &McpRequest {
                end_user: Some(end_user),
                ..request(&context, &aggregate, &no_headers)
            },
        )
        .await
        .unwrap();
    assert_eq!(narrowed.servers, BTreeSet::new());
    rig.close().await;
}

#[tokio::test]
async fn global_server_needs_a_covering_grant_unless_visible_to_all_keys() {
    let world_ids = World::new();
    let (org, team) = (world_ids.org, world_ids.team);
    let granted_org = row("org-granted", |d| d.visibility = Visibility::Granted);
    let granted_team = row("team-granted", |d| d.visibility = Visibility::Granted);
    let other_team = row("other-team", |d| d.visibility = Visibility::Granted);
    let nobody = row("nobody", |d| d.visibility = Visibility::Granted);
    let everyone = row("everyone", |_| {});
    let disabled = row("disabled", |d| d.approval_status = ApprovalStatus::Disabled);
    let pending = row("pending", |d| {
        d.approval_status = ApprovalStatus::PendingReview
    });
    let mut world = world_ids;
    world.mcp_global.servers = vec![
        granted_org.clone(),
        granted_team.clone(),
        other_team.clone(),
        nobody.clone(),
        everyone.clone(),
        disabled.clone(),
        pending.clone(),
    ];
    world.mcp_org.grants = vec![
        grant(McpGrantTarget::Server(granted_org.id), Grantee::Org(org)),
        grant(McpGrantTarget::Server(granted_team.id), Grantee::Team(team)),
        grant(
            McpGrantTarget::Server(other_team.id),
            Grantee::Team(TeamId::new(Ulid::new())),
        ),
        grant(McpGrantTarget::Server(disabled.id), Grantee::Org(org)),
        grant(McpGrantTarget::Server(pending.id), Grantee::Org(org)),
    ];
    let rig = Rig::new("authz_grants", world).await;

    assert_eq!(
        rig.servers(&rig.keyed()).await,
        ids(&[&granted_org, &granted_team, &everyone])
    );
    rig.close().await;
}

#[tokio::test]
async fn client_allowlist_header_is_for_non_jwt_callers_only() {
    let mut cfg = config();
    cfg.allowlist = ClientAllowlist {
        enabled: true,
        allowed: vec![AllowedClient {
            alias: "ide".to_owned(),
            value: "ide-1".to_owned(),
        }],
    };
    let rig = Rig::with("authz_clients", World::new(), cfg).await;
    let key_caller = rig.keyed();
    let jwt_caller = Principal {
        via: AuthMethod::Jwt {
            provider: IdentityProviderId::new(Ulid::new()),
        },
        ..rig.keyed()
    };
    let aggregate = RouteScope::Aggregate;
    let context = ctx(INTERNAL);
    let verdict = |principal: &Principal, pairs: &[(&str, &str)], claim: Option<&str>| {
        let map = headers(pairs);
        let authz = &rig.authz;
        let aggregate = &aggregate;
        let context = &context;
        let principal = principal.clone();
        let claim = claim.map(str::to_owned);
        async move {
            authz
                .effective(
                    &principal,
                    &McpRequest {
                        jwt_client_id: claim.as_deref(),
                        ..request(context, aggregate, &map)
                    },
                )
                .await
                .map(|_| ())
        }
    };

    assert_eq!(
        verdict(&key_caller, &[], None).await,
        Err(McpDenied::Client(ClientDenied::Unidentified))
    );
    assert_eq!(
        verdict(&key_caller, &[("x-mcp-client-id", "other")], None).await,
        Err(McpDenied::Client(ClientDenied::NotAllowed))
    );
    assert_eq!(
        verdict(&key_caller, &[("x-mcp-client-id", "ide-1")], None).await,
        Ok(())
    );
    assert_eq!(
        verdict(&jwt_caller, &[("x-mcp-client-id", "ide-1")], None).await,
        Err(McpDenied::Client(ClientDenied::Unidentified))
    );
    assert_eq!(
        verdict(&jwt_caller, &[("x-mcp-client-id", "ide-1")], Some("other")).await,
        Err(McpDenied::Client(ClientDenied::NotAllowed))
    );
    assert_eq!(
        verdict(&jwt_caller, &[("x-mcp-client-id", "other")], Some("ide-1")).await,
        Ok(())
    );
    rig.close().await;
}

#[tokio::test]
async fn management_view_follows_the_configured_mode() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    let restricted = Rig::new("authz_mgmt_restricted", world).await;
    let principal = restricted.keyed();
    restricted
        .put("key", key_of(&principal), &servers_only(&[a.id]))
        .await;
    let access = restricted
        .effective(&principal, &RouteScope::Aggregate)
        .await
        .unwrap();
    let ip = IpAddr::from(INTERNAL);
    assert_eq!(
        restricted.authz.management_servers(&principal, ip, &access),
        ids(&[&a])
    );
    restricted.close().await;

    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    let mut cfg = config();
    cfg.management_mode = ManagementMode::ViewAll;
    let view_all = Rig::with("authz_mgmt_view_all", world, cfg).await;
    assert_eq!(
        view_all
            .authz
            .management_servers(&view_all.principal, ip, &access),
        ids(&[&a, &b])
    );
    view_all.close().await;
}

#[tokio::test]
async fn unreadable_permission_rows_deny_instead_of_widening() {
    let a = row("a", |_| {});
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone()];
    let rig = Rig::new("authz_pg_down", world).await;
    let principal = rig.keyed();
    rig.pools.close().await.unwrap();

    assert_eq!(
        rig.effective(&principal, &RouteScope::Aggregate).await,
        Err(McpDenied::Unavailable)
    );
    rig.pool.close().await;
}

#[tokio::test]
async fn authorize_carries_the_credential_and_consumed_headers() {
    let a = row("a", |_| {});
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone()];
    let rig = Rig::new("authz_authorize", world).await;
    let consumed = HashSet::from([HeaderName::from_static("x-litellm-api-key")]);
    let authenticated = McpAuthenticated {
        principal: Arc::new(rig.keyed()),
        upstream_credential: Some(SecretValue::new("upstream")),
        consumed: consumed.clone(),
        client_id: None,
    };
    let aggregate = RouteScope::Aggregate;
    let (context, no_headers) = (ctx(INTERNAL), HeaderMap::new());

    let granted = rig
        .authz
        .authorize(authenticated, &request(&context, &aggregate, &no_headers))
        .await
        .unwrap();
    assert_eq!(granted.access.servers, ids(&[&a]));
    assert_eq!(granted.consumed, consumed);
    assert_eq!(
        granted
            .upstream_credential
            .as_ref()
            .map(SecretValue::expose),
        Some("upstream")
    );
    assert_eq!(granted.access.tool_search, TriState::Inherit);
    assert_eq!(granted.agent, None, "no agent session, no agent");
    rig.close().await;
}

#[tokio::test]
async fn authorize_carries_the_agent_whose_layer_it_applied_and_ignores_agent_headers() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    let rig = Rig::new("authz_authorize_agent", world).await;
    let agent = AgentId::new(Ulid::new());
    let forged = AgentId::new(Ulid::new());
    rig.put("agent", agent.ulid(), &servers_only(&[a.id])).await;
    let authenticated = || McpAuthenticated {
        principal: Arc::new(rig.keyed()),
        upstream_credential: None,
        consumed: HashSet::new(),
        client_id: None,
    };
    let aggregate = RouteScope::Aggregate;
    let context = ctx(INTERNAL);
    let forged = forged.to_string();
    let hostile = headers(&[
        ("x-litellm-agent-id", forged.as_str()),
        ("x-agent-id", forged.as_str()),
    ]);

    let as_agent = McpRequest {
        agent: Some(agent),
        ..request(&context, &aggregate, &hostile)
    };
    let granted = rig
        .authz
        .authorize(authenticated(), &as_agent)
        .await
        .unwrap();
    assert_eq!(granted.agent, Some(agent));
    assert_eq!(
        granted.access.servers,
        ids(&[&a]),
        "the agent layer applied"
    );

    let granted = rig
        .authz
        .authorize(authenticated(), &request(&context, &aggregate, &hostile))
        .await
        .unwrap();
    assert_eq!(granted.agent, None, "a header never names the agent");
    rig.close().await;
}

#[tokio::test]
async fn toolset_scope_route_requires_a_toolset_grant() {
    let (a, b) = (row("a", |_| {}), row("b", |_| {}));
    let ungranted = toolset("ungranted", None, &[&a]);
    let elsewhere = toolset("elsewhere", None, &[&a]);
    let granted = toolset("granted", None, &[&b]);
    let mut world = World::new();
    world.mcp_global.servers = vec![a.clone(), b.clone()];
    world.mcp_global.toolsets = vec![ungranted.clone(), elsewhere.clone(), granted.clone()];
    world.mcp_org.grants = vec![
        grant(
            McpGrantTarget::Toolset(elsewhere.id),
            Grantee::Org(OrgId::new(Ulid::new())),
        ),
        grant(McpGrantTarget::Toolset(granted.id), Grantee::Org(world.org)),
    ];
    let rig = Rig::new("authz_toolset_grant_required", world).await;
    let principal = rig.keyed();

    for name in ["ungranted", "elsewhere", "missing"] {
        assert_eq!(
            rig.effective(&principal, &RouteScope::Toolset(name.to_owned()))
                .await,
            Err(McpDenied::UnknownScope),
            "{name}"
        );
    }
    let scoped = rig
        .effective(&principal, &RouteScope::Toolset("granted".to_owned()))
        .await
        .unwrap();
    assert_eq!(scoped.toolsets, Some(BTreeSet::from([granted.id])));
    rig.close().await;
}
