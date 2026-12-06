//! `/admin/v1/mcp-servers` and `/admin/v1/mcp-server-submissions` over real PostgreSQL (plan P7
//! Task 30): the real use case and repository behind the real routes, with an authority that maps
//! a header to the roles of the caller.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::admin::mcp_servers::router;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::UlidGen;
use litellm_app::mcp::servers::ServerService;
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tower::ServiceExt;
use ulid::Ulid;

use super::admin::MasterOnly;

struct World {
    app: Router,
    toolsets: Router,
    pool: PgPool,
    pools: PgPools,
    _db: TestDb,
    org_a: OrgId,
    org_b: OrgId,
    team_a: TeamId,
    admin: UserId,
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
        application_name: "litellm-test-mcp-servers".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let mut orgs = Vec::new();
    for name in ["alpha", "beta"] {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            litellm_infra_postgres::ids::to_uuid(id),
            name
        )
        .execute(&pool)
        .await
        .unwrap();
        orgs.push(OrgId::new(id));
    }
    let team_a = TeamId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'team-a')",
        litellm_infra_postgres::ids::to_uuid(team_a.ulid()),
        litellm_infra_postgres::ids::to_uuid(orgs[0].ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let admin = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, 'admin@example.test')",
        litellm_infra_postgres::ids::to_uuid(admin.ulid())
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
    let app = router(
        MasterOnly(proxies.clone()),
        Arc::new(ServerService::new(PgMcpServerRepo::new(&pools), UlidGen)),
        edge.clone(),
    );
    let toolsets = litellm_api_http::admin::mcp_toolsets::router(
        MasterOnly(proxies),
        Arc::new(litellm_app::mcp::toolsets::ToolsetService::new(
            litellm_infra_postgres::mcp_toolsets::PgMcpToolsetRepo::new(&pools),
            UlidGen,
        )),
        edge,
    );
    World {
        app,
        toolsets,
        pool,
        pools,
        _db: db,
        org_a: orgs[0],
        org_b: orgs[1],
        team_a,
        admin,
    }
}

impl World {
    async fn call(
        &self,
        method: &str,
        path: &str,
        actor: &str,
        extra: &[(&str, String)],
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("host", "gateway.test")
            .header("x-actor", actor)
            .header("x-user", self.admin.to_string());
        for (name, value) in extra {
            builder = builder.header(*name, value);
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
        let target = if path.starts_with("/admin/v1/mcp-toolsets") {
            &self.toolsets
        } else {
            &self.app
        };
        let response = target.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    fn org_admin(&self, org: OrgId) -> String {
        format!("org:{org}")
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn server(name: &str, org: Option<OrgId>, url: &str) -> Value {
    json!({
        "owner_org": org.map(|org| org.to_string()),
        "name": name,
        "transport": "http",
        "url": url,
        "auth": {"kind": "none"},
        "static_headers": {"x-team": "canary-header-value-7f3a"},
        "default_cost_per_query": "0",
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn server_crud_rbac_global_vs_org_private() {
    let w = world("http_mcp_servers_crud").await;
    // A global server is the platform administrator's; an organization administrator cannot.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &w.org_admin(w.org_a),
            &[],
            Some(server("global_one", None, "https://mcp.example.com/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            &[],
            Some(server("global_one", None, "https://mcp.example.com/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert!(
        !created.to_string().contains("canary-header-value-7f3a"),
        "header values are not shown: {created}"
    );
    assert_eq!(created["static_header_names"], json!(["x-team"]));
    let global_id = created["id"].as_str().unwrap().to_owned();

    // An organization administrator creates an organization server and reads only their own.
    let (status, mine) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &w.org_admin(w.org_a),
            &[],
            Some(server(
                "org_one",
                Some(w.org_a),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{mine}");
    let mine_id = mine["id"].as_str().unwrap().to_owned();
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &w.org_admin(w.org_a),
            &[],
            Some(server(
                "org_two",
                Some(w.org_b),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "another organization's scope"
    );
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{mine_id}"),
            &w.org_admin(w.org_b),
            &[],
            None,
        )
        .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "an unreadable server is as absent as a missing one"
    );
    let (status, listed) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers?org_id={}", w.org_a),
            &w.org_admin(w.org_a),
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["items"].as_array().unwrap().len(), 1);
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers?org_id={}", w.org_b),
            &w.org_admin(w.org_a),
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // Names are unique in their scope.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            &[],
            Some(server("global_one", None, "https://other.example.com/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Update needs the version last read.
    let path = format!("/admin/v1/mcp-servers/{global_id}");
    let body = server("global_one", None, "https://mcp2.example.com/mcp");
    let (status, _) = w
        .call("PUT", &path, "platform", &[], Some(body.clone()))
        .await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    let version = created["version"].as_u64().unwrap().to_string();
    let (status, updated) = w
        .call(
            "PUT",
            &path,
            "platform",
            &[("if-match", version.clone())],
            Some(body.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["url"], "https://mcp2.example.com/mcp");
    let (status, _) = w
        .call(
            "PUT",
            &path,
            "platform",
            &[("if-match", version)],
            Some(body),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "a stale version");

    // Delete, then the server is gone, and the audit trail has the writes.
    let (status, _) = w.call("DELETE", &path, "platform", &[], None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = w.call("GET", &path, "platform", &[], None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let actions: Vec<String> = sqlx::query_scalar!(
        "SELECT action FROM audit_log WHERE target_kind = 'mcp_server' ORDER BY id"
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert!(
        actions.iter().any(|a| a == "mcp_server.create"),
        "{actions:?}"
    );
    assert!(
        actions.iter().any(|a| a == "mcp_server.update"),
        "{actions:?}"
    );
    assert!(
        actions.iter().any(|a| a == "mcp_server.delete"),
        "{actions:?}"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn org_private_server_with_internal_url_is_rejected_global_allows_explicit_platform_admin_override()
 {
    let w = world("http_mcp_servers_internal").await;
    let (status, body) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &w.org_admin(w.org_a),
            &[],
            Some(server(
                "org_internal",
                Some(w.org_a),
                "http://127.0.0.1:9000/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    let (status, body) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            &[],
            Some(server("global_internal", None, "http://127.0.0.1:9000/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn auth_variant_and_credential_kind_mismatch_is_422() {
    let w = world("http_mcp_servers_auth").await;
    // A static credential needs a stored credential; without one the write is refused rather than
    // stored half configured.
    let mut body = server("needs_credential", None, "https://mcp.example.com/mcp");
    body["auth"] = json!({"kind": "static", "scheme": "bearer", "header_name": null});
    let (status, reply) = w
        .call("POST", "/admin/v1/mcp-servers", "platform", &[], Some(body))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    // A secret-named key anywhere in the auth document is refused.
    let mut smuggled = server("smuggled", None, "https://mcp.example.com/mcp");
    smuggled["auth"] = json!({"kind": "none", "client_secret": "s3cret"});
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            &[],
            Some(smuggled),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert!(!reply.to_string().contains("s3cret"));
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn submission_goes_pending_review_invisible_and_member_cannot_review() {
    let w = world("http_mcp_servers_submission").await;
    let member = format!("member-team:{}", w.team_a);
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &member,
            &[],
            Some(server(
                "proposed",
                Some(w.org_a),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    assert_eq!(reply["approval_status"], "pending_review");
    let id = reply["id"].as_str().unwrap().to_owned();
    // A submission carries no stdio, and goes to the submitter's own organization only.
    let mut stdio = server("proposed_stdio", Some(w.org_a), "https://x.example.org/mcp");
    stdio["transport"] = json!("stdio");
    stdio["url"] = Value::Null;
    stdio["stdio_spec_id"] = json!(Ulid::new().to_string());
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &member,
            &[],
            Some(stdio),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &member,
            &[],
            Some(server(
                "elsewhere",
                Some(w.org_b),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // The stored status is pending and the snapshot's active filter does not see it.
    let status: String =
        sqlx::query_scalar!("SELECT approval_status FROM mcp_servers WHERE name = 'proposed'")
            .fetch_one(&w.pool)
            .await
            .unwrap();
    assert_eq!(status, "pending_review");
    // A member cannot decide.
    let approve = format!("/admin/v1/mcp-server-submissions/{id}/approve");
    let (code, _) = w
        .call("POST", &approve, &member, &[], Some(json!({})))
        .await;
    assert!(
        matches!(code, StatusCode::NOT_FOUND | StatusCode::FORBIDDEN),
        "a member cannot decide: {code}"
    );
    // The organization administrator rejects, then approves the same submission.
    let reject = format!("/admin/v1/mcp-server-submissions/{id}/reject");
    let admin = w.org_admin(w.org_a);
    let (code, body) = w
        .call(
            "POST",
            &reject,
            &admin,
            &[],
            Some(json!({"notes": "not now"})),
        )
        .await;
    assert_eq!(code, StatusCode::OK, "{body}");
    assert_eq!(body["approval_status"], "rejected");
    let (code, _) = w.call("POST", &reject, &admin, &[], Some(json!({}))).await;
    assert_eq!(
        code,
        StatusCode::CONFLICT,
        "a rejected submission is not rejected twice"
    );
    let (code, body) = w.call("POST", &approve, &admin, &[], Some(json!({}))).await;
    assert_eq!(code, StatusCode::OK, "{body}");
    assert_eq!(body["approval_status"], "active");
    let (code, _) = w.call("POST", &approve, &admin, &[], Some(json!({}))).await;
    assert_eq!(
        code,
        StatusCode::CONFLICT,
        "an active server is not approved again"
    );
    w.close().await;
}

impl World {
    async fn add_server(&self, actor: &str, name: &str, org: Option<OrgId>) -> String {
        let (status, body) = self
            .call(
                "POST",
                "/admin/v1/mcp-servers",
                actor,
                &[],
                Some(server(name, org, "https://mcp.example.com/mcp")),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        body["id"].as_str().unwrap().to_owned()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn toolset_org_private_cannot_include_invisible_server() {
    let w = world("http_mcp_toolsets_visibility").await;
    let global = w.add_server("platform", "shared", None).await;
    let own = w
        .add_server(&w.org_admin(w.org_a), "own", Some(w.org_a))
        .await;
    let foreign = w
        .add_server(&w.org_admin(w.org_b), "foreign", Some(w.org_b))
        .await;
    let admin_a = w.org_admin(w.org_a);
    let toolset = |name: &str, org: Option<OrgId>, server: &str| {
        json!({
            "owner_org": org.map(|org| org.to_string()),
            "name": name,
            "tools": {server: ["echo"]},
        })
    };
    // An organization toolset may list global servers and its own, not another organization's.
    for (name, server) in [("ok_global", &global), ("ok_own", &own)] {
        let (status, body) = w
            .call(
                "POST",
                "/admin/v1/mcp-toolsets",
                &admin_a,
                &[],
                Some(toolset(name, Some(w.org_a), server)),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
    }
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            &admin_a,
            &[],
            Some(toolset("bad_foreign", Some(w.org_a), &foreign)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    // A global toolset lists global servers only.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            "platform",
            &[],
            Some(toolset("global_with_org_server", None, &own)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    // An organization administrator cannot write a global toolset.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            &admin_a,
            &[],
            Some(toolset("global_by_org_admin", None, &global)),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn toolset_replace_needs_the_version_and_every_write_is_audited() {
    let w = world("http_mcp_toolsets_crud").await;
    let global = w.add_server("platform", "shared", None).await;
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            "platform",
            &[],
            Some(json!({"name": "kit", "tools": {global.clone(): ["a"]}})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let id = created["id"].as_str().unwrap().to_owned();
    let path = format!("/admin/v1/mcp-toolsets/{id}");
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-toolsets",
            "platform",
            &[],
            Some(json!({"name": "kit", "tools": {}})),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "names are unique in their scope"
    );
    let body = json!({"tools": {global.clone(): ["a", "b"]}});
    let (status, _) = w
        .call("PUT", &path, "platform", &[], Some(body.clone()))
        .await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    let version = created["version"].as_u64().unwrap().to_string();
    let (status, updated) = w
        .call(
            "PUT",
            &path,
            "platform",
            &[("if-match", version.clone())],
            Some(body.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["tools"][&global], json!(["a", "b"]));
    let (status, _) = w
        .call(
            "PUT",
            &path,
            "platform",
            &[("if-match", version)],
            Some(body),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "a stale version");
    let (status, _) = w.call("GET", &path, &w.org_admin(w.org_a), &[], None).await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "a global toolset is not an org admin's to read by id"
    );
    let (status, _) = w.call("DELETE", &path, "platform", &[], None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let actions: Vec<String> =
        sqlx::query_scalar!("SELECT action FROM audit_log WHERE target_kind = 'mcp_toolset'")
            .fetch_all(&w.pool)
            .await
            .unwrap();
    for expected in [
        "mcp_toolset.create",
        "mcp_toolset.update",
        "mcp_toolset.delete",
    ] {
        assert!(
            actions.iter().any(|a| a == expected),
            "{expected}: {actions:?}"
        );
    }
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_team_role_in_another_organization_does_not_allow_a_submission() {
    let w = world("http_mcp_servers_submission_other_org").await;
    let team_b = TeamId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'team-b')",
        litellm_infra_postgres::ids::to_uuid(team_b.ulid()),
        litellm_infra_postgres::ids::to_uuid(w.org_b.ulid())
    )
    .execute(&w.pool)
    .await
    .unwrap();
    let outsider = format!("member-team:{team_b}");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &outsider,
            &[],
            Some(server(
                "intruder",
                Some(w.org_a),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{reply}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_team_administrator_submits_through_a_team_of_the_organization_only() {
    let w = world("http_mcp_servers_submission_team_admin").await;
    let team_b = TeamId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'team-b')",
        litellm_infra_postgres::ids::to_uuid(team_b.ulid()),
        litellm_infra_postgres::ids::to_uuid(w.org_b.ulid())
    )
    .execute(&w.pool)
    .await
    .unwrap();
    let submit = |actor: String, name: &'static str| {
        let w = &w;
        async move {
            w.call(
                "POST",
                "/admin/v1/mcp-server-submissions",
                &actor,
                &[],
                Some(server(name, Some(w.org_a), "https://mcp.example.org/mcp")),
            )
            .await
        }
    };
    let (status, reply) = submit(format!("team-admin:{}", w.team_a), "by_team_admin").await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    assert_eq!(reply["approval_status"], "pending_review");
    let (status, reply) = submit(format!("team-admin:{team_b}"), "by_outsider").await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{reply}");
}

async fn model_group(w: &World, owner: Option<OrgId>, name: &str) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
        litellm_infra_postgres::ids::to_uuid(id),
        owner.map(|org| litellm_infra_postgres::ids::to_uuid(org.ulid())),
        name
    )
    .execute(&w.pool)
    .await
    .unwrap();
    id
}

#[tokio::test(flavor = "multi_thread")]
async fn server_settings_are_written_by_an_update_and_the_default_group_must_be_usable_by_the_owner()
 {
    let w = world("http_mcp_servers_settings").await;
    let admin = w.org_admin(w.org_a);
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &admin,
            &[],
            Some(server(
                "tuned",
                Some(w.org_a),
                "https://mcp.example.com/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    // Everything is off or at the default until an administrator turns it on.
    assert_eq!(created["allow_sampling"], false);
    assert_eq!(created["allow_elicitation"], false);
    assert_eq!(created["retry_read_only"], false);
    assert_eq!(created["timeout_ms"], 60_000);
    assert_eq!(created["rpm"], Value::Null);
    let id = created["id"].as_str().unwrap().to_owned();
    let path = format!("/admin/v1/mcp-servers/{id}");
    let with = |settings: Value| {
        let mut body = server("tuned", Some(w.org_a), "https://mcp.example.com/mcp");
        body["settings"] = settings;
        body
    };
    let put = async |version: &Value, body: Value| {
        let if_match = [("if-match", version.as_u64().unwrap().to_string())];
        w.call("PUT", &path, &admin, &if_match, Some(body)).await
    };

    let (status, row) = put(
        &created["version"],
        with(
            json!({"allow_sampling": true, "timeout_ms": 5000, "rpm": 10, "retry_read_only": true}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(
        (
            row["allow_sampling"].clone(),
            row["timeout_ms"].clone(),
            row["rpm"].clone()
        ),
        (json!(true), json!(5000), json!(10))
    );
    assert_eq!(row["retry_read_only"], true);
    // An absent field keeps its value; a null limit removes it.
    let (status, row) = put(&row["version"], with(json!({"rpm": null}))).await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["rpm"], Value::Null);
    assert_eq!(row["allow_sampling"], true);
    assert_eq!(row["timeout_ms"], 5000);
    // An update without settings changes none of them.
    let (status, row) = put(
        &row["version"],
        server("tuned", Some(w.org_a), "https://mcp.example.com/mcp"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["allow_sampling"], true);
    assert_eq!(row["timeout_ms"], 5000);

    // Values the server could not run with are refused.
    for bad in [
        json!({"timeout_ms": 0}),
        json!({"timeout_ms": 4_000_000_000_u64}),
        json!({"rpm": 0}),
        json!({"max_concurrent_requests": 0}),
    ] {
        let (status, refused) = put(&row["version"], with(bad.clone())).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}: {refused}");
    }

    // The default model group has to be one the owner can use.
    let global = model_group(&w, None, "global-sampler").await;
    let foreign = model_group(&w, Some(w.org_b), "beta-sampler").await;
    let own = model_group(&w, Some(w.org_a), "alpha-sampler").await;
    for unusable in [global, foreign] {
        let (status, refused) = put(
            &row["version"],
            with(json!({"sampling_default_model_group": unusable.to_string()})),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{refused}");
        assert_eq!(refused["error"]["code"], "invalid_server_settings");
    }
    let (status, row) = put(
        &row["version"],
        with(json!({"sampling_default_model_group": own.to_string()})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["sampling_default_model_group"], own.to_string());
    // A global group becomes usable once it is granted to the organization.
    sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        litellm_infra_postgres::ids::to_uuid(Ulid::new()),
        litellm_infra_postgres::ids::to_uuid(global),
        litellm_infra_postgres::ids::to_uuid(w.org_a.ulid()),
        litellm_infra_postgres::ids::to_uuid(w.admin.ulid())
    )
    .execute(&w.pool)
    .await
    .unwrap();
    let (status, row) = put(
        &row["version"],
        with(json!({"sampling_default_model_group": global.to_string()})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    let (status, row) = put(
        &row["version"],
        with(json!({"sampling_default_model_group": null})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["sampling_default_model_group"], Value::Null);

    // Settings belong to an update: a create that carries them is refused.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &admin,
            &[],
            Some(with(json!({"allow_sampling": true}))),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_review_list_shows_pending_submissions_to_the_organization_administrator_only() {
    let w = world("http_mcp_servers_review_list").await;
    let member = format!("member-team:{}", w.team_a);
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &member,
            &[],
            Some(server(
                "awaiting",
                Some(w.org_a),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let id = reply["id"].as_str().unwrap().to_owned();
    let list = format!("/admin/v1/mcp-servers?org_id={}", w.org_a);
    let (status, listed) = w.call("GET", &list, &w.org_admin(w.org_a), &[], None).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    let pending: Vec<&Value> = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["approval_status"] == "pending_review")
        .collect();
    assert_eq!(pending.len(), 1, "{listed}");
    assert_eq!(pending[0]["id"], id);
    assert_eq!(pending[0]["name"], "awaiting");
    // Another organization's administrator has no view of it, by list or by read.
    let (status, _) = w.call("GET", &list, &w.org_admin(w.org_b), &[], None).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{id}"),
            &w.org_admin(w.org_b),
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A decision takes it out of the pending set.
    let (status, _) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-server-submissions/{id}/approve"),
            &w.org_admin(w.org_a),
            &[],
            Some(json!({})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let (_, listed) = w.call("GET", &list, &w.org_admin(w.org_a), &[], None).await;
    assert!(
        listed["items"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item["approval_status"] != "pending_review"),
        "{listed}"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_platform_can_create_a_stdio_server_and_only_as_a_global_one() {
    let w = world("http_mcp_servers_stdio_global").await;
    let stdio = |owner: Option<OrgId>| {
        let mut body = server("stdio_one", owner, "https://x.example.org/mcp");
        body["transport"] = json!("stdio");
        body["url"] = Value::Null;
        body["stdio_spec_id"] = json!(Ulid::new().to_string());
        body
    };
    // An organization administrator's own organization is not a place for a process on the
    // platform's runner: the definition itself is refused, by the domain rule.
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &w.org_admin(w.org_a),
            &[],
            Some(stdio(Some(w.org_a))),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert!(
        reply.to_string().contains("a stdio server must be global"),
        "{reply}"
    );
    // A global one is the platform administrator's.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &w.org_admin(w.org_a),
            &[],
            Some(stdio(None)),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // The platform administrator is held to the same rule for an organization's server.
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            &[],
            Some(stdio(Some(w.org_a))),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert!(
        reply.to_string().contains("a stdio server must be global"),
        "{reply}"
    );
    let stored = sqlx::query_scalar!("SELECT count(*) FROM mcp_servers WHERE name = 'stdio_one'")
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(stored, Some(0), "no refused definition is stored");
    w.close().await;
}

/// Coordinator ruling 108 of 2026-12-06: a create or a submission states the server's default
/// per-call price (its `*` price row); one without it, or with a negative or non-decimal one, is
/// refused naming the field and stores nothing, and an explicit `"0"` is a free server. A server
/// stored without one reads as `price_unstated` until an update states a price.
#[tokio::test(flavor = "multi_thread")]
async fn a_server_without_a_default_price_is_refused_naming_the_field_and_an_explicit_zero_is_free()
{
    let w = world("http_mcp_servers_default_price").await;
    let admin = w.org_admin(w.org_a);
    let url = "https://mcp.example.com/mcp";
    let mut unstated = server("unpriced", Some(w.org_a), url);
    unstated
        .as_object_mut()
        .unwrap()
        .remove("default_cost_per_query");
    let mut negative = server("unpriced", Some(w.org_a), url);
    negative["default_cost_per_query"] = json!("-0.01");
    let mut not_decimal = server("unpriced", Some(w.org_a), url);
    not_decimal["default_cost_per_query"] = json!("free");
    for (path, actor) in [
        ("/admin/v1/mcp-servers", admin.as_str()),
        ("/admin/v1/mcp-server-submissions", "platform"),
    ] {
        for body in [&unstated, &negative, &not_decimal] {
            let (status, refused) = w.call("POST", path, actor, &[], Some(body.clone())).await;
            assert_eq!(
                status,
                StatusCode::UNPROCESSABLE_ENTITY,
                "{path} {body}: {refused}"
            );
            assert_eq!(refused["error"]["code"], "invalid_server_settings");
            assert_eq!(
                refused["error"]["details"]["field"], "default_cost_per_query",
                "{refused}"
            );
        }
    }
    let stored = sqlx::query_scalar!("SELECT count(*) FROM mcp_servers WHERE name = 'unpriced'")
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(stored, Some(0), "no refused server is stored");

    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &admin,
            &[],
            Some(server("free_one", Some(w.org_a), url)),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["default_cost_per_query"], "0");
    assert_eq!(created["price_unstated"], false);
    let id = created["id"].as_str().unwrap().to_owned();
    let path = format!("/admin/v1/mcp-servers/{id}");

    // A server stored before the rule (no `*` row) reads as unstated; an update without a price
    // keeps it so, an update with one states it.
    sqlx::query!(
        "DELETE FROM mcp_tool_prices WHERE server_id = $1 AND tool_name = '*'",
        litellm_infra_postgres::ids::to_uuid(id.parse::<Ulid>().unwrap())
    )
    .execute(&w.pool)
    .await
    .unwrap();
    let (status, row) = w.call("GET", &path, &admin, &[], None).await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["price_unstated"], true);
    assert_eq!(row["default_cost_per_query"], Value::Null);
    let put = async |version: &Value, body: Value| {
        let if_match = [("if-match", version.as_u64().unwrap().to_string())];
        w.call("PUT", &path, &admin, &if_match, Some(body)).await
    };
    let (status, row) = put(&row["version"], unstated_update(&w, url)).await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["price_unstated"], true);
    let mut priced = server("free_one", Some(w.org_a), url);
    priced["default_cost_per_query"] = json!("0.05");
    let (status, row) = put(&row["version"], priced).await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["default_cost_per_query"], "0.05");
    assert_eq!(row["price_unstated"], false);
    w.close().await;
}

/// The body of an update of `free_one` that states no default price.
fn unstated_update(w: &World, url: &str) -> Value {
    let mut body = server("free_one", Some(w.org_a), url);
    body.as_object_mut()
        .unwrap()
        .remove("default_cost_per_query");
    body
}

fn listed_ids(listed: &Value) -> Vec<String> {
    let mut ids: Vec<String> = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap().to_owned())
        .collect();
    ids.sort();
    ids
}

async fn created_server(w: &World, actor: &str, name: &str, org: Option<OrgId>) -> String {
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            actor,
            &[],
            Some(server(name, org, "https://mcp.example.org/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    created["id"].as_str().unwrap().to_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_org_admin_lists_its_org_servers_without_org_id_and_never_another_orgs() {
    let w = world("http_mcp_servers_visible_scope").await;
    created_server(&w, "platform", "global_one", None).await;
    let mine = created_server(&w, &w.org_admin(w.org_a), "org_a_one", Some(w.org_a)).await;
    let theirs = created_server(&w, &w.org_admin(w.org_b), "org_b_one", Some(w.org_b)).await;
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-servers", &w.org_admin(w.org_a), &[], None)
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(
        listed_ids(&listed),
        [mine.clone()],
        "org A lists its own servers without naming them, not the global or org B's"
    );
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{theirs}"),
            &w.org_admin(w.org_a),
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "org B's server is 404 on get");
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers?org_id={}", w.org_b),
            &w.org_admin(w.org_a),
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "naming org B never widens");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_platform_viewer_list_includes_org_rows_like_get() {
    let w = world("http_mcp_servers_platform_list").await;
    let global = created_server(&w, "platform", "global_one", None).await;
    let mine = created_server(&w, &w.org_admin(w.org_a), "org_a_one", Some(w.org_a)).await;
    let theirs = created_server(&w, &w.org_admin(w.org_b), "org_b_one", Some(w.org_b)).await;
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-servers", "platform-viewer", &[], None)
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    let mut all = vec![global, mine.clone(), theirs];
    all.sort();
    assert_eq!(listed_ids(&listed), all, "ruling 81: global and every org's rows");
    for id in &all {
        let (status, _) = w
            .call(
                "GET",
                &format!("/admin/v1/mcp-servers/{id}"),
                "platform-viewer",
                &[],
                None,
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{id}");
    }
    let (status, narrowed) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers?org_id={}", w.org_a),
            "platform-viewer",
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed_ids(&narrowed), [mine], "org_id narrows inside the scope");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_org_admin_lists_its_toolsets_without_org_id_and_another_orgs_toolset_is_404() {
    let w = world("http_mcp_toolsets_visible_scope").await;
    let mut ids = Vec::new();
    for org in [w.org_a, w.org_b] {
        let (status, created) = w
            .call(
                "POST",
                "/admin/v1/mcp-toolsets",
                &w.org_admin(org),
                &[],
                Some(json!({"owner_org": org.to_string(), "name": "set", "tools": {}})),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        ids.push(created["id"].as_str().unwrap().to_owned());
    }
    let (status, listed) = w
        .call("GET", "/admin/v1/mcp-toolsets", &w.org_admin(w.org_a), &[], None)
        .await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(listed_ids(&listed), [ids[0].clone()]);
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-toolsets/{}", ids[1]),
            &w.org_admin(w.org_a),
            &[],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}
