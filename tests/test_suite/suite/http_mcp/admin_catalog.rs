//! Access management of the MCP gateway over real PostgreSQL (plan P7 Task 31): toolsets, access
//! groups, grants, permission rows, tool prices and the tool registry with its policies. The real
//! use cases and repository sit behind the real routes; an authority maps a header to the roles
//! of the caller.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use http::request::Parts;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::{mcp_catalog, mcp_servers, mcp_toolsets, tools};
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::admin::Actor;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::request_logs::{
    BodyView, ErasureRequest, ListRequest, LogCursor, LogDetail, LogPage, RequestLogAdmin,
    RequestLogFlows,
};
use litellm_app::mcp::access::GrantService;
use litellm_app::mcp::permissions::{PermissionService, ToolPriceService};
use litellm_app::mcp::servers::ServerService;
use litellm_app::mcp::tool_registry::ToolRegistryService;
use litellm_app::mcp::toolsets::ToolsetService;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::price::price_for;
use litellm_domain::money::Money;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_toolsets::PgMcpToolsetRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::request_log::PgRequestLogQuery;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::config::{Grantee, McpGrantTarget, SnapshotSource};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use tower::ServiceExt;
use ulid::Ulid;

/// Maps the `x-actor` header to the roles of the caller: `platform`, `org:<id>` (organization
/// administrator), `team:<id>` (team administrator) or `member-team:<id>` (a member of the team).
#[derive(Clone)]
struct Actors(TrustedProxies);

impl AdminAuthority for Actors {
    async fn authenticate(&self, parts: &Parts) -> Result<AdminCaller, AdminError> {
        let peer = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|connected| connected.0)
            .unwrap();
        let user = parts
            .headers
            .get("x-user")
            .and_then(|v| v.to_str().ok())
            .and_then(|raw| raw.parse::<UserId>().ok())
            .unwrap();
        let actor = parts
            .headers
            .get("x-actor")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let grant = if actor == "platform" {
            RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }
        } else if let Some(org) = actor.strip_prefix("org:") {
            RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(org.parse().unwrap()),
            }
        } else if let Some(team) = actor.strip_prefix("member-team:") {
            RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(team.parse().unwrap()),
            }
        } else if let Some(team) = actor.strip_prefix("team:") {
            RoleGrant {
                role: Role::TeamAdmin,
                scope: RoleScope::Team(team.parse().unwrap()),
            }
        } else {
            RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(TeamId::new(Ulid::new())),
            }
        };
        Ok(AdminCaller {
            actor: Actor {
                subject: Subject {
                    caller: Caller::Session { user },
                    grants: vec![grant],
                },
                audit_id: "suite".to_owned(),
            },
            ctx: request_context(
                parts,
                peer,
                &self.0,
                "/admin/v1/network/client-ip",
                &[],
                &[],
            ),
        })
    }
}

struct World {
    app: Router,
    pool: PgPool,
    pools: PgPools,
    url: String,
    _db: TestDb,
    org_a: OrgId,
    org_b: OrgId,
    team_a1: TeamId,
    team_a2: TeamId,
    team_b1: TeamId,
    key_a1: ApiKeyId,
    admin: UserId,
    /// How many times the tool logs route reached the request log.
    log_reads: Arc<AtomicUsize>,
}

/// The real request log use case, counting the reads that reach it.
struct CountingLogs<L> {
    inner: L,
    reads: Arc<AtomicUsize>,
}

impl<L: RequestLogFlows> RequestLogFlows for CountingLogs<L> {
    async fn list(&self, actor: &Actor, req: ListRequest) -> Result<LogPage, AdminFailure> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.list(actor, req).await
    }

    async fn get(&self, actor: &Actor, request_id: &str) -> Result<LogDetail, AdminFailure> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get(actor, request_id).await
    }

    async fn body(&self, actor: &Actor, request_id: &str) -> Result<BodyView, AdminFailure> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.body(actor, request_id).await
    }

    async fn session(
        &self,
        actor: &Actor,
        session_id: &str,
        from: Option<jiff::Timestamp>,
        to: Option<jiff::Timestamp>,
        cursor: Option<LogCursor>,
        limit: u32,
    ) -> Result<LogPage, AdminFailure> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner
            .session(actor, session_id, from, to, cursor, limit)
            .await
    }

    async fn erase(
        &self,
        actor: &Actor,
        key: &str,
        req: ErasureRequest,
    ) -> Result<ulid::Ulid, AdminFailure> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.erase(actor, key, req).await
    }
}

async fn world(case: &str) -> World {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-mcp-catalog".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let admin = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, 'admin@example.test')",
        to_uuid(admin.ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let mut orgs = Vec::new();
    for name in ["alpha", "beta"] {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&pool)
        .await
        .unwrap();
        orgs.push(OrgId::new(id));
    }
    let mut teams = Vec::new();
    for (org, name) in [(orgs[0], "one"), (orgs[0], "two"), (orgs[1], "three")] {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
            to_uuid(id),
            to_uuid(org.ulid()),
            name
        )
        .execute(&pool)
        .await
        .unwrap();
        teams.push(TeamId::new(id));
    }
    // The key belongs to another user than the caller, so no self-service right applies to it.
    let owner = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, 'owner.test')",
        to_uuid(owner.ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let key = ApiKeyId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id, key_hash, key_prefix,
                               issued_at, lineage_root_id)
         SELECT $1, t.org_id, t.id, 'active', $3, $4, 'abcd1234', now(), $1
           FROM teams t WHERE t.id = $2",
        to_uuid(key.ulid()),
        to_uuid(teams[0].ulid()),
        to_uuid(owner.ulid()),
        Sha256::digest(key.to_string()).to_vec()
    )
    .execute(&pool)
    .await
    .unwrap();
    let proxies = TrustedProxies {
        cidrs: Vec::new(),
        xff_hops: 1,
    };
    let edge = PublicEdge {
        trusted_proxies: proxies.clone(),
        cookies: CookieConfig {
            secure: false,
            domain: None,
        },
    };
    let auth = Actors(proxies);
    let repo = || PgMcpCatalogRepo::new(&pools);
    let log_reads = Arc::new(AtomicUsize::new(0));
    let app = mcp_servers::router(
        auth.clone(),
        Arc::new(ServerService::new(PgMcpServerRepo::new(&pools), UlidGen)),
        edge.clone(),
    )
    .merge(mcp_toolsets::router(
        auth.clone(),
        Arc::new(ToolsetService::new(PgMcpToolsetRepo::new(&pools), UlidGen)),
        edge.clone(),
    ))
    .merge(mcp_catalog::grants_router(
        auth.clone(),
        Arc::new(GrantService::new(repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(mcp_catalog::permissions_router(
        auth.clone(),
        Arc::new(PermissionService::new(repo(), repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(mcp_catalog::tool_prices_router(
        auth.clone(),
        Arc::new(ToolPriceService::new(repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(tools::router(
        auth.clone(),
        Arc::new(ToolRegistryService::new(repo(), repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(tools::logs_router(
        auth,
        Arc::new(ToolRegistryService::new(repo(), repo(), UlidGen)),
        Arc::new(CountingLogs {
            inner: RequestLogAdmin::new(
                PgRequestLogQuery::new(&pools, Duration::from_secs(10)),
                Arc::new(NoBodies),
                UlidGen,
                SystemClock,
            ),
            reads: Arc::clone(&log_reads),
        }),
        edge,
    ));
    World {
        app,
        pool,
        pools,
        url: db.url(),
        _db: db,
        org_a: orgs[0],
        org_b: orgs[1],
        team_a1: teams[0],
        team_a2: teams[1],
        team_b1: teams[2],
        key_a1: key,
        admin,
        log_reads,
    }
}

impl World {
    async fn req(
        &self,
        method: &str,
        path: &str,
        actor: &str,
        if_match: Option<u64>,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("host", "gateway.test")
            .header("x-actor", actor)
            .header("x-user", self.admin.to_string());
        if let Some(version) = if_match {
            builder = builder.header("if-match", version.to_string());
        }
        let body = match body {
            Some(body) => {
                builder = builder.header("content-type", "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let mut request = builder.body(body).unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([10, 0, 0, 1], 50_000))));
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn call(
        &self,
        method: &str,
        path: &str,
        actor: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        self.req(method, path, actor, None, body).await
    }

    fn org_admin(&self, org: OrgId) -> String {
        format!("org:{org}")
    }

    fn team_admin(&self, team: TeamId) -> String {
        format!("team:{team}")
    }

    async fn server(&self, name: &str, org: Option<OrgId>) -> String {
        let actor = org.map_or("platform".to_owned(), |org| self.org_admin(org));
        let (status, body) = self
            .call(
                "POST",
                "/admin/v1/mcp-servers",
                &actor,
                Some(json!({
                    "owner_org": org.map(|org| org.to_string()),
                    "name": name,
                    "transport": "http",
                    "url": "https://mcp.example.com/mcp",
                    "auth": {"kind": "none"},
                    "default_cost_per_query": "0",
                })),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        body["id"].as_str().unwrap().to_owned()
    }

    /// An access group holding `servers`; groups are managed with the tenancy objects, so the
    /// grant routes under test meet them as rows.
    async fn group(&self, owner: Option<OrgId>, name: &str, servers: &[&str]) -> String {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO access_groups (id, owner_org, name) VALUES ($1, $2, $3)",
            to_uuid(id),
            owner.map(|org| to_uuid(org.ulid())),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        for server in servers {
            sqlx::query!(
                "INSERT INTO access_group_members (id, access_group_id, mcp_server_id)
                 VALUES (gen_random_uuid(), $1, $2)",
                to_uuid(id),
                to_uuid(server.parse::<Ulid>().unwrap())
            )
            .execute(&self.pool)
            .await
            .unwrap();
        }
        id.to_string()
    }

    async fn seen_tool(&self, server: &str, name: &str) -> Ulid {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, $3)",
            to_uuid(id),
            to_uuid(server.parse::<Ulid>().unwrap()),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    /// The registry id of the tool called `name`, found as `actor` (the platform sees all).
    async fn tool_id(&self, name: &str) -> String {
        let (status, listed) = self
            .call(
                "GET",
                &format!("/admin/v1/tools?name={name}"),
                "platform",
                None,
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{listed}");
        listed["items"][0]["id"].as_str().unwrap().to_owned()
    }

    async fn revision(&self, org: OrgId) -> i64 {
        sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id = $1",
            to_uuid(org.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn snapshot_source(w: &World) -> PgSnapshotSource {
    PgSnapshotSource::new(
        &w.pools,
        SecretValue::new(w.url.clone()),
        format!("litellm-test-listen-{}", Ulid::new()),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn toolset_org_private_cannot_include_invisible_server() {
    let w = world("http_mcp_catalog_toolset").await;
    let global = w.server("global_one", None).await;
    let beta_private = w.server("beta_private", Some(w.org_b)).await;
    let body = |server: &str| json!({"owner_org": w.org_a.to_string(), "name": "set", "tools": {server: ["search"]}});
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            &w.org_admin(w.org_a),
            Some(body(&beta_private)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "unknown_server");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            &w.org_admin(w.org_a),
            Some(body(&global)),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn access_group_mcp_members_grant_server_access_to_team() {
    let w = world("http_mcp_catalog_group").await;
    let global = w.server("global_one", None).await;
    let private = w.server("alpha_private", Some(w.org_a)).await;

    let group_id = w.group(None, "shared", &[&global]).await;
    let own_id = w.group(Some(w.org_a), "own", &[&private]).await;

    // Granting the global group to a team gives that team the group's servers in the snapshot.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            &w.org_admin(w.org_a),
            Some(json!({"access_group_id": group_id, "team_id": w.team_a1.to_string()})),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "an org admin cannot grant a global group"
    );
    let (status, grant) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            "platform",
            Some(json!({"access_group_id": group_id, "team_id": w.team_a1.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{grant}");
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            &w.org_admin(w.org_a),
            Some(json!({"access_group_id": own_id, "org_id": w.org_a.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    // An organization's own group cannot be granted to another organization's team.
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            &w.org_admin(w.org_a),
            Some(json!({"access_group_id": own_id, "team_id": w.team_b1.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "out_of_scope");

    let snapshot = snapshot_source(&w).load_full().await.unwrap();
    let granted: Vec<(McpGrantTarget, Grantee)> = snapshot.orgs[&w.org_a]
        .mcp
        .grants
        .iter()
        .map(|g| (g.target, g.grantee))
        .collect();
    let global_id: McpServerId = global.parse().unwrap();
    let private_id: McpServerId = private.parse().unwrap();
    assert!(
        granted.contains(&(McpGrantTarget::Server(global_id), Grantee::Team(w.team_a1))),
        "{granted:?}"
    );
    assert!(
        granted.contains(&(McpGrantTarget::Server(private_id), Grantee::Org(w.org_a))),
        "{granted:?}"
    );
    assert!(snapshot.orgs[&w.org_b].mcp.grants.is_empty());

    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn grant_resource_columns_exactly_one_target() {
    let w = world("http_mcp_catalog_grant_shape").await;
    let global = w.server("global_one", None).await;
    let group = w.group(None, "g", &[]).await;
    let team = w.team_a1.to_string();
    let two_resources = json!({
        "mcp_server_id": global, "access_group_id": group, "team_id": team,
    });
    let no_resource = json!({"team_id": team});
    let two_grantees = json!({
        "mcp_server_id": global, "team_id": team, "org_id": w.org_a.to_string(),
    });
    let no_grantee = json!({"mcp_server_id": global});
    for body in [two_resources, no_resource, two_grantees, no_grantee] {
        let (status, reply) = w
            .call(
                "POST",
                "/admin/v1/mcp-grants",
                "platform",
                Some(body.clone()),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} {reply}");
    }
    let unknown_resource = json!({"mcp_server_id": Ulid::new().to_string(), "team_id": team});
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            "platform",
            Some(unknown_resource),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let unknown_grantee = json!({"mcp_server_id": global, "team_id": Ulid::new().to_string()});
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            "platform",
            Some(unknown_grantee),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    let one = json!({"mcp_server_id": global, "team_id": team});
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-grants",
            "platform",
            Some(one.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let (status, _) = w
        .call("POST", "/admin/v1/mcp-grants", "platform", Some(one))
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "the same grant twice");

    // A list without a narrowing returns the caller's visible grants (I44): every grant for the
    // platform, the organization's own for its administrator, none of another organization's.
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-grants", "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-grants", &w.org_admin(w.org_a), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-grants", &w.org_admin(w.org_b), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert!(
        listed["items"].as_array().unwrap().is_empty(),
        "org B never lists org A's grant: {listed}"
    );
    let (status, listed) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-grants?org_id={}", w.org_a),
            &w.org_admin(w.org_a),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-grants?org_id={}", w.org_a),
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // Revoking is the platform's for a global resource, and the audit trail records both writes.
    let path = format!("/admin/v1/mcp-grants/{}", created["id"].as_str().unwrap());
    let (status, _) = w.call("DELETE", &path, &w.org_admin(w.org_a), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "not readable, so as absent");
    let (status, _) = w.call("DELETE", &path, "platform", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let actions: Vec<String> =
        sqlx::query_scalar!("SELECT action FROM audit_log WHERE target_kind = 'grant' ORDER BY at")
            .fetch_all(&w.pool)
            .await
            .unwrap();
    assert_eq!(actions, ["mcp_grant.create", "mcp_grant.delete"]);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn permissions_can_only_narrow_to_the_upper_layer() {
    let w = world("http_mcp_catalog_narrow").await;
    let one = w.server("alpha_one", Some(w.org_a)).await;
    let two = w.server("alpha_two", Some(w.org_a)).await;
    let beta = w.server("beta_one", Some(w.org_b)).await;
    let org = format!("/admin/v1/mcp-permissions/org/{}", w.org_a);
    let team = format!("/admin/v1/mcp-permissions/team/{}", w.team_a1);
    let admin = w.org_admin(w.org_a);

    let (status, row) = w
        .call(
            "PUT",
            &org,
            &admin,
            Some(json!({"servers": [one], "tool_search": false})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{row}");
    assert_eq!(row["version"], 1);

    // A team may not list a server its organization's row leaves out, nor switch tool search on
    // under an organization that switched it off.
    let (status, reply) = w
        .call("PUT", &team, &admin, Some(json!({"servers": [one, two]})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "widens_upper_layer");
    let (status, reply) = w
        .call("PUT", &team, &admin, Some(json!({"tool_search": true})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    let (status, reply) = w
        .call(
            "PUT",
            &team,
            &admin,
            Some(json!({"tool_allow": {two.clone(): ["x"]}})),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::UNPROCESSABLE_ENTITY,
        "a tool of a server outside the org list: {reply}"
    );
    // Narrowing, and inheriting, are allowed.
    let (status, reply) = w
        .call(
            "PUT",
            &team,
            &admin,
            Some(json!({"servers": [one], "tool_allow": {one.clone(): ["read"]}, "tool_block": [{"server": one, "tool": "drop"}]})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let (status, read) = w.call("GET", &team, &admin, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(read["servers"], json!([one]));
    assert_eq!(read["tool_allow"], json!({one.clone(): ["read"]}));
    assert_eq!(read["tool_block"], json!([{"server": one, "tool": "drop"}]));

    // The row exists, so it is replaced at a version, never created again.
    let (status, reply) = w
        .call("PUT", &org, &admin, Some(json!({"servers": [one]})))
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{reply}");
    // A server another organization owns is not listable at all.
    let (status, reply) = w
        .req(
            "PUT",
            &org,
            &admin,
            Some(1),
            Some(json!({"servers": [beta]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "unknown_server");

    // The organization row cannot be widened under an existing team row either way round: the
    // team row only nests inside what the organization row allows at write time.
    let (status, replaced) = w
        .req(
            "PUT",
            &org,
            &admin,
            Some(1),
            Some(json!({"servers": [one, two], "tool_search": false})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{replaced}");
    assert_eq!(replaced["version"], 2);
    let (status, _) = w
        .req(
            "PUT",
            &org,
            &admin,
            Some(1),
            Some(json!({"servers": [one]})),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "a stale version");

    // A team administrator holds no right over permission rows, and is told nothing of them.
    let (status, _) = w
        .call(
            "PUT",
            &team,
            &w.team_admin(w.team_a1),
            Some(json!({"servers": [one]})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // Another organization's administrator cannot see the row.
    let (status, _) = w.call("GET", &org, &w.org_admin(w.org_b), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = w.call("DELETE", &team, &admin, None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = w.call("GET", &team, &admin, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn key_permissions_writable_only_by_roles_that_manage_the_key() {
    let w = world("http_mcp_catalog_key_permissions").await;
    let one = w.server("alpha_one", Some(w.org_a)).await;
    let key = format!("/admin/v1/mcp-permissions/key/{}", w.key_a1);
    let body = json!({"servers": [one]});
    // The administrator of another team does not manage this key.
    let (status, _) = w
        .call("PUT", &key, &w.team_admin(w.team_a2), Some(body.clone()))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A caller with no administrative role cannot either.
    let (status, _) = w.call("PUT", &key, "member", Some(body.clone())).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // The key's team administrator and its organization administrator do.
    let (status, reply) = w
        .call("PUT", &key, &w.team_admin(w.team_a1), Some(body.clone()))
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let (status, _) = w
        .req(
            "PUT",
            &key,
            &w.org_admin(w.org_a),
            Some(1),
            Some(body.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    // Another organization's administrator does not.
    let (status, _) = w.call("DELETE", &key, &w.org_admin(w.org_b), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A key that does not exist has no row to write.
    let (status, _) = w
        .call(
            "PUT",
            &format!("/admin/v1/mcp-permissions/key/{}", Ulid::new()),
            "platform",
            Some(body),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_price_write_bumps_the_scope_revision_and_reaches_the_snapshot() {
    let w = world("http_mcp_catalog_price").await;
    let private = w.server("alpha_private", Some(w.org_a)).await;
    let before = w.revision(w.org_a).await;
    let price =
        |tool: &str, unit: &str| json!({"server_id": private, "tool": tool, "unit_price": unit});
    let (status, row) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_a),
            Some(price("search", "0.0125")),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["unit_price"], "0.0125");
    assert!(
        w.revision(w.org_a).await > before,
        "the new price is a new configuration version"
    );
    let (status, _) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_a),
            Some(price("*", "0.5")),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let snapshot = snapshot_source(&w).load_full().await.unwrap();
    assert_eq!(snapshot.orgs[&w.org_a].mcp.prices.len(), 2);

    let (status, _) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_a),
            Some(price("search", "-1")),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_a),
            Some(price("search", "free")),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_b),
            Some(price("search", "9")),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "another organization's server"
    );
    let list = format!("/admin/v1/mcp-tool-prices?server_id={private}");
    let (status, listed) = w.call("GET", &list, &w.org_admin(w.org_a), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["items"].as_array().unwrap().len(), 2);
    let delete = format!("/admin/v1/mcp-tool-prices?server_id={private}&tool=search");
    let (status, _) = w.call("DELETE", &delete, &w.org_admin(w.org_a), None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = w.call("DELETE", &delete, &w.org_admin(w.org_a), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A server's default price is replaced, never removed (coordinator ruling 108).
    let default = format!("/admin/v1/mcp-tool-prices?server_id={private}&tool=*");
    let (status, refused) = w
        .call("DELETE", &default, &w.org_admin(w.org_a), None)
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    assert_eq!(refused["error"]["code"], "in_use");
    let actions: Vec<String> = sqlx::query_scalar!(
        "SELECT action FROM audit_log WHERE action LIKE 'mcp_tool_price.%' ORDER BY at"
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert_eq!(
        actions,
        [
            "mcp_tool_price.put",
            "mcp_tool_price.put",
            "mcp_tool_price.delete"
        ]
    );
    w.close().await;
}

/// Ruling 116: a member's submission states its default price only as a proposal. The reviewing
/// organization administrator changes it with `mcp-tool-prices` before approving; the approval body
/// is unchanged, and the approved server is priced (and its calls admitted and settled, through
/// `price_for` over the snapshot, `app::mcp::call`) at the changed price, never the proposed one.
#[tokio::test(flavor = "multi_thread")]
async fn a_reviewer_changes_a_proposed_price_before_approval_and_the_approved_server_is_priced_at_the_change()
 {
    let w = world("http_mcp_catalog_reviewed_price").await;
    let member = format!("member-team:{}", w.team_a1);
    let (status, submitted) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &member,
            Some(json!({
                "owner_org": w.org_a.to_string(),
                "name": "proposed",
                "transport": "http",
                "url": "https://mcp.example.org/mcp",
                "auth": {"kind": "none"},
                "default_cost_per_query": "0.001",
            })),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{submitted}");
    assert_eq!(submitted["approval_status"], "pending_review");
    let id = submitted["id"].as_str().unwrap().to_owned();
    let server: McpServerId = id.parse().unwrap();
    let pending = snapshot_source(&w).load_full().await.unwrap();
    assert!(
        pending.orgs[&w.org_a]
            .mcp
            .servers
            .iter()
            .all(|row| row.id != server),
        "a pending server is not served"
    );

    // The member who proposed the price cannot change it.
    let changed = json!({"server_id": id, "tool": "*", "unit_price": "0.25"});
    let (status, _) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &member,
            Some(changed.clone()),
        )
        .await;
    assert!(
        matches!(status, StatusCode::FORBIDDEN | StatusCode::NOT_FOUND),
        "a member cannot price the server: {status}"
    );
    let (status, row) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_a),
            Some(changed),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["unit_price"], "0.25");

    let approve = format!("/admin/v1/mcp-server-submissions/{id}/approve");
    let (status, approved) = w
        .call("POST", &approve, &w.org_admin(w.org_a), Some(json!({})))
        .await;
    assert_eq!(status, StatusCode::OK, "{approved}");
    assert_eq!(approved["approval_status"], "active");

    let stored: Vec<String> = sqlx::query_scalar!(
        r#"SELECT unit_price::text AS "unit_price!" FROM mcp_tool_prices
            WHERE server_id = $1 AND tool_name = '*'"#,
        to_uuid(server.ulid())
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert_eq!(stored.len(), 1, "one default price row");
    assert_eq!(
        stored[0].parse::<rust_decimal::Decimal>().unwrap(),
        "0.25".parse::<rust_decimal::Decimal>().unwrap()
    );
    let served = snapshot_source(&w).load_full().await.unwrap();
    let config = &served.orgs[&w.org_a].mcp;
    assert!(
        config.servers.iter().any(|row| row.id == server),
        "the approved server is served"
    );
    assert_eq!(
        price_for(&config.prices, server, "search"),
        Ok(Money::new("0.25".parse().unwrap())),
        "a call of the approved server is priced at the reviewer's price"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn org_admin_cannot_price_global_servers() {
    let w = world("http_mcp_catalog_global_price").await;
    let global = w.server("global_one", None).await;
    let body = json!({"server_id": global, "tool": "search", "unit_price": "1"});
    let (status, _) = w
        .call(
            "PUT",
            "/admin/v1/mcp-tool-prices",
            &w.org_admin(w.org_a),
            Some(body.clone()),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "a global server is not the organization's to price"
    );
    let (status, _) = w
        .call("PUT", "/admin/v1/mcp-tool-prices", "platform", Some(body))
        .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = w
        .call(
            "DELETE",
            &format!("/admin/v1/mcp-tool-prices?server_id={global}&tool=search"),
            &w.org_admin(w.org_a),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let priced: i64 = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_tool_prices"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    // The server's own default price row (ruling 108) and the platform's `search` price.
    assert_eq!(priced, 2, "the refused writes changed nothing");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_policy_allow_deny_require_approval_roundtrip_and_override_per_key_and_team() {
    let w = world("http_mcp_catalog_policy").await;
    let global = w.server("global_one", None).await;
    let private = w.server("alpha_private", Some(w.org_a)).await;
    w.seen_tool(&global, "search").await;
    w.seen_tool(&private, "write").await;
    let search = w.tool_id("search").await;
    let write = w.tool_id("write").await;
    let policy = |id: &str| format!("/admin/v1/tools/{id}/policy");

    // Every policy value round-trips; the first write needs no version, the next needs it.
    let (status, row) = w
        .call(
            "PUT",
            &policy(&search),
            "platform",
            Some(json!({"policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{row}");
    let (status, _) = w
        .call(
            "PUT",
            &policy(&search),
            "platform",
            Some(json!({"policy": "allow"})),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "the policy exists, so a version is needed"
    );
    let (status, row) = w
        .req(
            "PUT",
            &policy(&search),
            "platform",
            Some(1),
            Some(json!({"policy": "require_approval"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["version"], 2);
    let (status, _) = w
        .req(
            "PUT",
            &policy(&search),
            "platform",
            Some(1),
            Some(json!({"policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "a stale version");
    let (status, read) = w.call("GET", &policy(&search), "platform", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(read["policy"], "require_approval");
    let (status, _) = w
        .req(
            "PUT",
            &policy(&search),
            "platform",
            Some(2),
            Some(json!({"policy": "maybe"})),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // A global tool's policy is the platform's; an organization's own tool's is its administrators'.
    let (status, _) = w
        .call(
            "PUT",
            &policy(&search),
            &w.org_admin(w.org_a),
            Some(json!({"policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = w
        .call(
            "PUT",
            &policy(&write),
            &w.org_admin(w.org_a),
            Some(json!({"policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, _) = w
        .call(
            "PUT",
            &policy(&write),
            &w.org_admin(w.org_b),
            Some(json!({"policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Overrides per key and per team are upserts of one row each.
    let overrides = format!("/admin/v1/tools/{search}/overrides");
    let (status, first) = w
        .call(
            "POST",
            &overrides,
            "platform",
            Some(json!({"key_id": w.key_a1.to_string(), "policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{first}");
    let (status, again) = w
        .call(
            "POST",
            &overrides,
            "platform",
            Some(json!({"key_id": w.key_a1.to_string(), "policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(again["id"], first["id"]);
    assert_eq!(again["version"], 2);
    let (status, team_row) = w
        .call(
            "POST",
            &overrides,
            "platform",
            Some(json!({"team_id": w.team_a1.to_string(), "policy": "require_approval"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{team_row}");
    let (status, bad) = w
        .call("POST", &overrides, "platform", Some(json!({"team_id": w.team_a1.to_string(), "key_id": w.key_a1.to_string(), "policy": "allow"})))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
    let (status, detail) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{search}"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["overrides"].as_array().unwrap().len(), 2);
    assert_eq!(detail["policy"]["policy"], "require_approval");
    // An organization's own tool is overridden for that organization's keys and teams only.
    let write_overrides = format!("/admin/v1/tools/{write}/overrides");
    let (status, reply) = w
        .call(
            "POST",
            &write_overrides,
            "platform",
            Some(json!({"team_id": w.team_b1.to_string(), "policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    let (status, _) = w
        .call(
            "DELETE",
            &format!("{overrides}/{}", first["id"].as_str().unwrap()),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = w
        .call(
            "DELETE",
            &format!("{overrides}/{}", first["id"].as_str().unwrap()),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn team_override_is_confined_to_own_team() {
    let w = world("http_mcp_catalog_team_override").await;
    let global = w.server("global_one", None).await;
    w.seen_tool(&global, "search").await;
    let search = w.tool_id("search").await;
    let overrides = format!("/admin/v1/tools/{search}/overrides");
    let own = json!({"team_id": w.team_a1.to_string(), "policy": "deny"});
    let other = json!({"team_id": w.team_a2.to_string(), "policy": "deny"});
    let elsewhere = json!({"team_id": w.team_b1.to_string(), "policy": "deny"});
    let admin = w.team_admin(w.team_a1);
    let (status, reply) = w.call("POST", &overrides, &admin, Some(own)).await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let (status, _) = w.call("POST", &overrides, &admin, Some(other)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = w.call("POST", &overrides, &admin, Some(elsewhere)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // The same holds for a key of another team, and for deleting.
    let key_of_a1 = json!({"key_id": w.key_a1.to_string(), "policy": "allow"});
    let (status, _) = w
        .call(
            "POST",
            &overrides,
            &w.team_admin(w.team_a2),
            Some(key_of_a1),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = w
        .call(
            "DELETE",
            &format!("{overrides}/{}", reply["id"].as_str().unwrap()),
            &w.team_admin(w.team_a2),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = w
        .call(
            "DELETE",
            &format!("{overrides}/{}", reply["id"].as_str().unwrap()),
            &admin,
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    // A team administrator does not set the tool's own policy.
    let (status, _) = w
        .call(
            "PUT",
            &format!("/admin/v1/tools/{search}/policy"),
            &admin,
            Some(json!({"policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn team_admin_reads_its_organizations_tools_with_only_its_own_team_overrides() {
    let w = world("http_mcp_catalog_team_tools").await;
    let global = w.server("global_one", None).await;
    let alpha = w.server("alpha_private", Some(w.org_a)).await;
    let beta = w.server("beta_private", Some(w.org_b)).await;
    w.seen_tool(&global, "g_tool").await;
    w.seen_tool(&alpha, "a_tool").await;
    w.seen_tool(&beta, "b_tool").await;
    let a_tool = w.tool_id("a_tool").await;
    let b_tool = w.tool_id("b_tool").await;
    let g_tool = w.tool_id("g_tool").await;
    let overrides = format!("/admin/v1/tools/{a_tool}/overrides");
    for body in [
        json!({"team_id": w.team_a1.to_string(), "policy": "deny"}),
        json!({"team_id": w.team_a2.to_string(), "policy": "allow"}),
        json!({"key_id": w.key_a1.to_string(), "policy": "require_approval"}),
    ] {
        let (status, reply) = w.call("POST", &overrides, "platform", Some(body)).await;
        assert_eq!(status, StatusCode::CREATED, "{reply}");
    }
    let admin = w.team_admin(w.team_a1);
    // The list holds its organization's tools only, filtered in the query.
    let (status, listed) = w.call("GET", "/admin/v1/tools", &admin, None).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    let names: Vec<&str> = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["a_tool"]);
    // The detail carries its own team's overrides (the team's and its key's), not another team's.
    let (status, detail) = w
        .call("GET", &format!("/admin/v1/tools/{a_tool}"), &admin, None)
        .await;
    assert_eq!(status, StatusCode::OK, "{detail}");
    let shown = detail["overrides"].as_array().unwrap();
    assert_eq!(shown.len(), 2, "{detail}");
    assert!(
        shown
            .iter()
            .all(|row| row["target"]["id"] != w.team_a2.to_string()),
        "{detail}"
    );
    // Another organization's tool and a global tool are absent; the spend and the tool's own
    // policy stay with the organization.
    for path in [
        format!("/admin/v1/tools/{b_tool}"),
        format!("/admin/v1/tools/{g_tool}"),
        format!("/admin/v1/tools/{a_tool}/spend"),
    ] {
        let (status, _) = w.call("GET", &path, &admin, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
    }
    let (status, _) = w
        .call(
            "PUT",
            &format!("/admin/v1/tools/{a_tool}/policy"),
            &admin,
            Some(json!({"policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // An override on another organization's tool is refused as absent, for a team admin and an
    // org admin alike.
    let (status, _) = w
        .call(
            "POST",
            &format!("/admin/v1/tools/{b_tool}/overrides"),
            &admin,
            Some(json!({"team_id": w.team_a1.to_string(), "policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = w
        .call(
            "POST",
            &format!("/admin/v1/tools/{b_tool}/overrides"),
            &w.org_admin(w.org_a),
            Some(json!({"team_id": w.team_a1.to_string(), "policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // The org admin of the tool's organization sees every override of it.
    let (status, detail) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}"),
            &w.org_admin(w.org_a),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["overrides"].as_array().unwrap().len(), 3);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_tools_listing_shows_only_principal_visible_tools() {
    let w = world("http_mcp_catalog_visible_tools").await;
    let global = w.server("global_one", None).await;
    let alpha = w.server("alpha_private", Some(w.org_a)).await;
    let beta = w.server("beta_private", Some(w.org_b)).await;
    w.seen_tool(&global, "g_tool").await;
    w.seen_tool(&alpha, "a_tool").await;
    w.seen_tool(&beta, "b_tool").await;
    let names = |body: &Value| -> Vec<String> {
        let mut names: Vec<String> = body["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect();
        names.sort();
        names
    };
    let (status, all) = w.call("GET", "/admin/v1/mcp-tools", "platform", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(names(&all), ["a_tool", "b_tool", "g_tool"]);
    let (_, mine) = w
        .call("GET", "/admin/v1/mcp-tools", &w.org_admin(w.org_a), None)
        .await;
    assert_eq!(names(&mine), ["a_tool"]);
    let (_, none) = w
        .call("GET", "/admin/v1/mcp-tools", &w.team_admin(w.team_a1), None)
        .await;
    assert_eq!(names(&none), Vec::<String>::new());
    // The registry lists the same tools under the same visibility.
    let (_, registry) = w
        .call("GET", "/admin/v1/tools", &w.org_admin(w.org_b), None)
        .await;
    assert_eq!(names(&registry), ["b_tool"]);
    // Another organization's tool is absent from the list (filtered in the query) and 404 on get.
    let (_, every) = w.call("GET", "/admin/v1/tools", "platform", None).await;
    let a_tool = every["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "a_tool")
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}"),
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_management_legacy_route_parity() {
    let w = world("http_mcp_catalog_tool_parity").await;
    let global = w.server("global_one", None).await;
    let tool = w.seen_tool(&global, "search").await;
    // list (`/tool/list`) and by name (`/tool/{name}`)
    let (status, listed) = w.call("GET", "/admin/v1/tools", "platform", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    assert_eq!(listed["items"][0]["kind"], "mcp");
    let (_, by_name) = w
        .call("GET", "/admin/v1/tools?name=search", "platform", None)
        .await;
    assert_eq!(by_name["items"].as_array().unwrap().len(), 1);
    let (_, missing) = w
        .call("GET", "/admin/v1/tools?name=absent", "platform", None)
        .await;
    assert_eq!(missing["items"].as_array().unwrap().len(), 0);
    let id = listed["items"][0]["id"].as_str().unwrap().to_owned();
    // policy (`/tool/policy`) and its options (`/tool/policy/options`)
    let (status, options) = w
        .call("GET", "/admin/v1/tools/policy-options", "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        options["options"],
        json!(["allow", "deny", "require_approval"])
    );
    let (status, _) = w
        .call(
            "PUT",
            &format!("/admin/v1/tools/{id}/policy"),
            "platform",
            Some(json!({"policy": "deny"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    // detail (`/tool/{name}/detail`)
    let (status, detail) = w
        .call("GET", &format!("/admin/v1/tools/{id}"), "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["policy"]["policy"], "deny");
    assert_eq!(detail["server_id"], global);
    // spend (`/tool/{name}/spend`) reads the one-row-per-operation rollups only
    for (scope, cost, requests) in [("org_team", "0.5", 3_i64), ("key", "0.5", 3)] {
        sqlx::query!(
            "INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start,
                                        resource_kind, resource_id, provider, cost, requests)
             VALUES ($1, 'scope', 'month', DATE '2026-12-01', 'mcp_tool', $2, 'mcp', $3::text::numeric, $4)",
            scope,
            to_uuid(tool),
            cost,
            requests
        )
        .execute(&w.pool)
        .await
        .unwrap();
    }
    let (status, spend) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{id}/spend"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{spend}");
    assert_eq!(spend["requests"], 3);
    assert_eq!(spend["cost"].as_str().unwrap().parse::<f64>().unwrap(), 0.5);
    // logs (`/tool/{name}/logs`): a tool nobody called has an empty page, a tool the caller cannot
    // read has no logs to read
    let logs_path = format!("/admin/v1/tools/{id}/logs?{}", window());
    let (status, logs) = w.call("GET", &logs_path, "platform", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(logs["items"], json!([]));
    let (status, _) = w.call("GET", &logs_path, &w.org_admin(w.org_a), None).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "a tool the caller cannot read has no logs to read"
    );
    // overrides delete (`/tool/{name}/overrides` DELETE)
    let (status, created) = w
        .call(
            "POST",
            &format!("/admin/v1/tools/{id}/overrides"),
            "platform",
            Some(json!({"key_id": w.key_a1.to_string(), "policy": "allow"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, listed) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{id}/overrides"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    let (status, _) = w
        .call(
            "DELETE",
            &format!(
                "/admin/v1/tools/{id}/overrides/{}",
                created["id"].as_str().unwrap()
            ),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn toolset_legacy_route_parity() {
    let w = world("http_mcp_catalog_toolset_parity").await;
    let global = w.server("global_one", None).await;
    w.seen_tool(&global, "search").await;
    // `/v1/mcp/toolset*`: create, list, read, replace and delete a toolset.
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            "platform",
            Some(json!({"name": "set", "tools": {global.clone(): ["search"]}})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let path = format!("/admin/v1/mcp-toolsets/{}", created["id"].as_str().unwrap());
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-toolsets", "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    let (status, _) = w
        .req(
            "PUT",
            &path,
            "platform",
            Some(created["version"].as_u64().unwrap()),
            Some(json!({"tools": {}})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    // `/v1/mcp/tools`: the tools the caller sees.
    let (status, tools) = w.call("GET", "/admin/v1/mcp-tools", "platform", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tools["items"].as_array().unwrap().len(), 1);
    let (status, _) = w.call("DELETE", &path, "platform", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    w.close().await;
}

fn window() -> String {
    let now = jiff::Timestamp::now();
    let from = now
        .checked_sub(jiff::SignedDuration::from_hours(24))
        .unwrap();
    let to = now
        .checked_add(jiff::SignedDuration::from_hours(24))
        .unwrap();
    format!("from={from}&to={to}")
}

/// Stores nothing readable: the tool log route never opens a body.
struct NoBodies;

impl litellm_ports::blob::ChunkSealer for NoBodies {
    fn seal<'a>(
        &'a self,
        _: TeamId,
        _: &'a [u8],
        plain: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(std::future::ready(Ok(plain.to_vec())))
    }

    fn open<'a>(
        &'a self,
        _: TeamId,
        _: &'a [u8],
        sealed: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(std::future::ready(Ok(sealed.to_vec())))
    }
}

impl World {
    async fn tool_call_log(&self, org: OrgId, server: &str, tool: &str) -> String {
        let request_id = format!("req_{}", Ulid::new());
        sqlx::query!(
            "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome,
                                       http_status, org_id, mcp_server_id, tool_name)
             VALUES ($1, now(), 'mcp', 'mcp_tools_call', 'success', 200, $2, $3, $4)",
            request_id,
            to_uuid(org.ulid()),
            to_uuid(server.parse::<Ulid>().unwrap()),
            tool
        )
        .execute(&self.pool)
        .await
        .unwrap();
        request_id
    }
}

fn request_ids(page: &Value) -> Vec<String> {
    page["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["request_id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_logs_return_that_tools_calls_inside_the_visible_scope_and_the_window() {
    let w = world("http_mcp_catalog_tool_logs").await;
    let alpha = w.server("alpha_private", Some(w.org_a)).await;
    let beta = w.server("beta_private", Some(w.org_b)).await;
    w.seen_tool(&alpha, "search").await;
    w.seen_tool(&alpha, "other").await;
    w.seen_tool(&beta, "search").await;
    let mine = w.tool_call_log(w.org_a, &alpha, "search").await;
    let _other_tool = w.tool_call_log(w.org_a, &alpha, "other").await;
    let _foreign = w.tool_call_log(w.org_b, &beta, "search").await;
    // A call of the same tool name on the same server that another organization logged is not a call
    // of this organization's tool, even to a caller that sees every organization.
    let _crossed = w.tool_call_log(w.org_b, &alpha, "search").await;
    let tool_of = |tools: Value| -> String { tools["items"][0]["id"].as_str().unwrap().to_owned() };
    let (_, a_tools) = w
        .call(
            "GET",
            "/admin/v1/tools?name=search",
            &w.org_admin(w.org_a),
            None,
        )
        .await;
    let a_tool = tool_of(a_tools);
    let (_, b_tools) = w
        .call(
            "GET",
            "/admin/v1/tools?name=search",
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    let b_tool = tool_of(b_tools);
    // A real row comes back, and only the calls of that tool on that server.
    let (status, page) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}/logs?{}", window()),
            &w.org_admin(w.org_a),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{page}");
    assert_eq!(request_ids(&page), std::slice::from_ref(&mine));
    assert_eq!(page["items"][0]["tool_name"], "search");
    let (status, wide) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}/logs?{}", window()),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{wide}");
    assert_eq!(request_ids(&wide), std::slice::from_ref(&mine));
    // Another organization's administrator cannot read the tool, so it has no logs to read, and
    // its own tool of the same name shows only its own calls.
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}/logs?{}", window()),
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (_, theirs) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{b_tool}/logs?{}", window()),
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    assert_eq!(request_ids(&theirs).len(), 1);
    assert!(!request_ids(&theirs).contains(&mine));
    // A team administrator holds no read on the logs of the organization: nothing, never a row.
    let (status, page) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}/logs?{}", window()),
            &w.team_admin(w.team_a2),
            None,
        )
        .await;
    assert!(
        status == StatusCode::NOT_FOUND || request_ids(&page).is_empty(),
        "{status} {page}"
    );
    // The window is required and at most 31 days.
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}/logs"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let now = jiff::Timestamp::now();
    let from = now
        .checked_sub(jiff::SignedDuration::from_hours(24 * 32))
        .unwrap();
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{a_tool}/logs?from={from}&to={now}"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_logs_refuse_a_tool_the_caller_cannot_read_before_any_log_is_read() {
    let w = world("http_mcp_catalog_tool_logs_refusal").await;
    let alpha = w.server("alpha_private", Some(w.org_a)).await;
    w.seen_tool(&alpha, "search").await;
    w.tool_call_log(w.org_a, &alpha, "search").await;
    let (_, tools) = w
        .call(
            "GET",
            "/admin/v1/tools?name=search",
            &w.org_admin(w.org_a),
            None,
        )
        .await;
    let a_tool = tools["items"][0]["id"].as_str().unwrap().to_owned();
    let path = format!("/admin/v1/tools/{a_tool}/logs?{}", window());

    // Another organization's administrator is refused at the tool, so the request log is never
    // asked: no row and no read.
    let (status, body) = w.call("GET", &path, &w.org_admin(w.org_b), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(body["items"].is_null(), "no rows: {body}");
    assert_eq!(
        w.log_reads.load(Ordering::SeqCst),
        0,
        "the log was read for a tool the caller cannot read"
    );
    // A tool id that does not exist is refused the same way.
    let missing = litellm_domain::ids::ToolId::new(Ulid::new());
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/tools/{missing}/logs?{}", window()),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(w.log_reads.load(Ordering::SeqCst), 0);

    // The owner reads it, and that one read is counted.
    let (status, page) = w.call("GET", &path, &w.org_admin(w.org_a), None).await;
    assert_eq!(status, StatusCode::OK, "{page}");
    assert_eq!(w.log_reads.load(Ordering::SeqCst), 1);
    w.close().await;
}

/// The catalog routes of the management API over the services of `base`: toolsets, grants,
/// permissions, tool prices and the MCP settings of the platform and of an organization.
pub(crate) fn routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    base: &crate::http_identity::Base,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let repo = || PgMcpCatalogRepo::new(&base.pools);
    let settings = Arc::new(litellm_app::mcp::settings::SettingsService::new(
        litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo::new(&base.pools),
        UlidGen,
    ));
    mcp_toolsets::router(
        auth.clone(),
        Arc::new(ToolsetService::new(
            PgMcpToolsetRepo::new(&base.pools),
            UlidGen,
        )),
        edge.clone(),
    )
    .merge(mcp_catalog::grants_router(
        auth.clone(),
        Arc::new(GrantService::new(repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(mcp_catalog::permissions_router(
        auth.clone(),
        Arc::new(PermissionService::new(repo(), repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(mcp_catalog::tool_prices_router(
        auth.clone(),
        Arc::new(ToolPriceService::new(repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(tools::router(
        auth.clone(),
        Arc::new(ToolRegistryService::new(repo(), repo(), UlidGen)),
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_settings::router(
        auth.clone(),
        Arc::clone(&settings),
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_settings::sections_router(
        auth, settings, edge,
    ))
}
