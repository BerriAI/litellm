//! `/admin/v1/mcp-stdio-specs` and `/admin/v1/sandbox-instances` (plan P7 Task 36): the HTTP edge
//! over the real services on real PostgreSQL. The authority is a fixed actor; what is checked is
//! who may write, that versions never change, and that a forced recycle goes through the runner.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use http::{Method, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::mcp_stdio;
use litellm_app::UlidGen;
use litellm_app::mcp::sandbox_instances::SandboxInstanceService;
use litellm_app::mcp::stdio_specs::{StdioSpecLimits, StdioSpecService};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{InstanceId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::stdio::Resources;
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::sandbox::spec::InstanceKey;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::mcp_stdio_specs::PgStdioSpecRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::sandbox_view::SandboxInstancesView;
use litellm_ports::sandbox::{
    BridgeEndpoint, EnsureRequest, EnsureResponse, InstanceInfo, RunnerError, SandboxRunner,
};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use super::{Req, body_json, ctx, edge};
use crate::support::bounded;

#[derive(Clone)]
struct Fixed(Actor);

impl AdminAuthority for Fixed {
    async fn authenticate(&self, _: &http::request::Parts) -> Result<AdminCaller, AdminError> {
        Ok(AdminCaller {
            actor: self.0.clone(),
            ctx: ctx(),
        })
    }
}

#[derive(Clone, Default)]
pub(super) struct FakeRunner {
    live: Arc<Mutex<Vec<(InstanceId, OrgId)>>>,
    deleted: Arc<Mutex<Vec<InstanceId>>>,
    down: Arc<Mutex<bool>>,
}

impl FakeRunner {
    /// Makes the runner report `instance` of `org` as live, so that a forced recycle finds it.
    pub(super) fn push_live(&self, instance: InstanceId, org: OrgId) {
        lock(&self.live).push((instance, org));
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl SandboxRunner for FakeRunner {
    async fn ensure(&self, _: &EnsureRequest) -> Result<EnsureResponse, RunnerError> {
        Err(RunnerError::Rejected("not used".to_owned()))
    }

    async fn delete_instance(&self, instance: &InstanceId) -> Result<(), RunnerError> {
        if *lock(&self.down) {
            return Err(RunnerError::Unavailable);
        }
        lock(&self.deleted).push(*instance);
        Ok(())
    }

    async fn list_instances(&self, org: Option<OrgId>) -> Result<Vec<InstanceInfo>, RunnerError> {
        if *lock(&self.down) {
            return Err(RunnerError::Unavailable);
        }
        Ok(lock(&self.live)
            .iter()
            .filter(|(_, owner)| Some(*owner) == org)
            .map(|(id, owner)| InstanceInfo {
                instance_id: *id,
                key: InstanceKey {
                    server: McpServerId::new(Ulid::nil()),
                    spec_version: 1,
                    isolation_key: "shared".to_owned(),
                    env_fingerprint: [0; 32],
                },
                org: *owner,
                state: InstanceState::Running,
            })
            .collect())
    }

    async fn bridge_client(&self, _: &InstanceId) -> Result<BridgeEndpoint, RunnerError> {
        Err(RunnerError::Rejected("not used".to_owned()))
    }
}

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
    runner: FakeRunner,
    org_admin: axum::Router,
    platform: axum::Router,
}

fn actor(user: Ulid, grant: RoleGrant) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(user),
            },
            grants: vec![grant],
        },
        audit_id: "test".to_owned(),
    }
}

fn limits() -> StdioSpecLimits {
    StdioSpecLimits {
        allowed_commands: vec!["npx".to_owned()],
        max_resources: Resources {
            cpu_millis: 2_000,
            memory_mib: 1_024,
            pids: 256,
            tmp_disk_mib: 1_024,
            max_lifetime: Duration::from_secs(86_400),
            idle_ttl: Duration::from_secs(3_600),
        },
    }
}

/// The stdio spec and sandbox instance routes of the management API over the services of `base`,
/// with `runner` the fake that lists the instances a test made live.
pub(super) fn routes<Au: AdminAuthority>(
    base: &super::Base,
    auth: Au,
    edge: litellm_api_http::session::PublicEdge,
    runner: FakeRunner,
) -> axum::Router {
    mcp_stdio::specs_router(
        auth.clone(),
        Arc::new(StdioSpecService::new(
            PgStdioSpecRepo::new(&base.pools),
            UlidGen,
            limits(),
        )),
        edge.clone(),
    )
    .merge(mcp_stdio::instances_router(
        auth,
        Arc::new(SandboxInstanceService::new(
            SandboxInstancesView::new(&base.pools),
            runner,
            PgAuditSink::new(&base.pools),
            UlidGen,
        )),
        edge,
    ))
}

fn router(actor: Actor, pools: &PgPools, runner: &FakeRunner) -> axum::Router {
    let specs = StdioSpecService::new(PgStdioSpecRepo::new(pools), UlidGen, limits());
    let instances = SandboxInstanceService::new(
        SandboxInstancesView::new(pools),
        runner.clone(),
        PgAuditSink::new(pools),
        UlidGen,
    );
    let authority = Fixed(actor);
    mcp_stdio::specs_router(authority.clone(), Arc::new(specs), edge(&[], false, None)).merge(
        mcp_stdio::instances_router(authority, Arc::new(instances), edge(&[], false, None)),
    )
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-mcp-stdio-http".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let runner = FakeRunner::default();
    let org_admin = router(
        actor(
            ids.user,
            RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(OrgId::new(ids.org)),
            },
        ),
        &pools,
        &runner,
    );
    let platform = router(
        actor(
            ids.user,
            RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            },
        ),
        &pools,
        &runner,
    );
    Env {
        _db: db,
        pool,
        pools,
        ids,
        runner,
        org_admin,
        platform,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn spec_body(name: &str) -> Value {
    json!({
        "name": name,
        "runtime": {"kind": "package", "ecosystem": "npm", "package": "@scope/files-mcp",
                    "exact_version": "1.2.3", "integrity": "sha512-AAAA"},
        "command": "npx",
        "args": ["-y", "@scope/files-mcp"],
        "env": [{"kind": "literal", "name": "LOG_LEVEL", "value": "info"}],
        "variables": {},
        "isolation": "shared",
        "resources": {"cpu_millis": 500, "memory_mib": 256, "pids": 64, "tmp_disk_mib": 128,
                      "max_lifetime_secs": 3600, "idle_ttl_secs": 600},
        "egress": [{"host": "api.example.com", "port": 443}],
    })
}

async fn code_of(reply: axum::response::Response) -> String {
    body_json(reply).await["error"]["code"]
        .as_str()
        .unwrap()
        .to_owned()
}

async fn audit_count(pool: &PgPool, action: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "count!" FROM audit_log WHERE action = $1"#,
        action
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stdio_spec_write_is_platform_admin_only_and_immutable_versioned() {
    bounded(async {
        let env = env("mcp_stdio_specs_http").await;

        let denied = Req::post("/admin/v1/mcp-stdio-specs")
            .json(&spec_body("files"))
            .send(&env.org_admin)
            .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);
        let denied_read = Req::get("/admin/v1/mcp-stdio-specs")
            .send(&env.org_admin)
            .await;
        assert_eq!(denied_read.status(), StatusCode::FORBIDDEN);
        assert_eq!(audit_count(&env.pool, "mcp_stdio_spec.create").await, 0);

        let first = Req::post("/admin/v1/mcp-stdio-specs")
            .json(&spec_body("files"))
            .send(&env.platform)
            .await;
        assert_eq!(first.status(), StatusCode::CREATED);
        let first = body_json(first).await;
        assert_eq!(first["version"], 1);
        assert_eq!(first["spec"]["version"], 1);
        assert_eq!(first["deprecated_at"], Value::Null);

        let mut changed = spec_body("files");
        changed["args"] = json!(["-y", "@scope/files-mcp", "--readonly"]);
        let second = Req::post("/admin/v1/mcp-stdio-specs")
            .json(&changed)
            .send(&env.platform)
            .await;
        assert_eq!(second.status(), StatusCode::CREATED);
        let second = body_json(second).await;
        assert_eq!(second["version"], 2);
        assert_eq!(second["spec"]["version"], 2);
        assert_ne!(second["id"], first["id"]);

        let id1 = first["id"].as_str().unwrap();
        let again = body_json(
            Req::get(&format!("/admin/v1/mcp-stdio-specs/{id1}"))
                .send(&env.platform)
                .await,
        )
        .await;
        assert_eq!(again["spec"]["args"], json!(["-y", "@scope/files-mcp"]));

        let listed = body_json(
            Req::get("/admin/v1/mcp-stdio-specs")
                .send(&env.platform)
                .await,
        )
        .await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 2);

        let mut with_version = spec_body("files");
        with_version["version"] = json!(7);
        let versioned = Req::post("/admin/v1/mcp-stdio-specs")
            .json(&with_version)
            .send(&env.platform)
            .await;
        assert_eq!(versioned.status(), StatusCode::BAD_REQUEST);

        let mut bad_command = spec_body("other");
        bad_command["command"] = json!("bash");
        let refused = Req::post("/admin/v1/mcp-stdio-specs")
            .json(&bad_command)
            .send(&env.platform)
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code_of(refused).await, "invalid_spec");

        let mut too_big = spec_body("big");
        too_big["resources"]["memory_mib"] = json!(4096);
        let refused = Req::post("/admin/v1/mcp-stdio-specs")
            .json(&too_big)
            .send(&env.platform)
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);

        let deprecate = |router: axum::Router| {
            let uri = format!("/admin/v1/mcp-stdio-specs/{id1}/deprecate");
            async move { Req::post(&uri).send(&router).await }
        };
        assert_eq!(
            deprecate(env.org_admin.clone()).await.status(),
            StatusCode::FORBIDDEN
        );
        let done = deprecate(env.platform.clone()).await;
        assert_eq!(done.status(), StatusCode::OK);
        let stamp = body_json(done).await["deprecated_at"].clone();
        assert!(stamp.is_string());
        let repeat = body_json(deprecate(env.platform.clone()).await).await;
        assert_eq!(repeat["deprecated_at"], stamp);

        let missing = Req::get(&format!("/admin/v1/mcp-stdio-specs/{}", Ulid::new()))
            .send(&env.platform)
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        assert_eq!(audit_count(&env.pool, "mcp_stdio_spec.create").await, 2);
        assert_eq!(audit_count(&env.pool, "mcp_stdio_spec.deprecate").await, 2);
        env.close().await;
    })
    .await;
}

pub(super) async fn insert_instance(pool: &PgPool, org: Ulid, user: Ulid) -> InstanceId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO sandbox.instances
           (id, server_id, org_id, user_id, spec_version, isolation_key, env_fingerprint, state,
            backend, expires_at)
         VALUES ($1, $2, $3, $4, 1, $5, $6, 'running', 'local', now() + interval '1 hour')",
        litellm_infra_postgres::ids::to_uuid(id),
        litellm_infra_postgres::ids::to_uuid(Ulid::new()),
        litellm_infra_postgres::ids::to_uuid(org),
        litellm_infra_postgres::ids::to_uuid(user),
        format!("user:{user}"),
        vec![7u8; 32],
    )
    .execute(pool)
    .await
    .unwrap();
    InstanceId::new(id)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sandbox_instances_listing_is_read_only_view_and_force_recycle_goes_through_runner() {
    bounded(async {
        let env = env("sandbox_instances_http").await;
        let org = OrgId::new(env.ids.org);
        let instance = insert_instance(&env.pool, env.ids.org, env.ids.user).await;
        lock(&env.runner.live).push((instance, org));

        let denied = Req::get("/admin/v1/sandbox-instances")
            .send(&env.org_admin)
            .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);
        let denied_recycle = Req::new(
            Method::DELETE,
            &format!("/admin/v1/sandbox-instances/{instance}"),
        )
        .send(&env.org_admin)
        .await;
        assert_eq!(denied_recycle.status(), StatusCode::FORBIDDEN);
        assert!(lock(&env.runner.deleted).is_empty());

        let listed = body_json(
            Req::get("/admin/v1/sandbox-instances")
                .send(&env.platform)
                .await,
        )
        .await;
        let items = listed["items"].as_array().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["id"], instance.to_string());
        assert_eq!(items[0]["state"], "running");
        assert_eq!(items[0]["isolation"], "user");
        assert!(items[0].get("isolation_key").is_none());

        let other = body_json(
            Req::get(&format!(
                "/admin/v1/sandbox-instances?org_id={}",
                Ulid::new()
            ))
            .send(&env.platform)
            .await,
        )
        .await;
        assert!(other["items"].as_array().unwrap().is_empty());

        let gone = insert_instance(&env.pool, env.ids.org, env.ids.user).await;
        let not_live = Req::new(
            Method::DELETE,
            &format!("/admin/v1/sandbox-instances/{gone}"),
        )
        .send(&env.platform)
        .await;
        assert_eq!(not_live.status(), StatusCode::NOT_FOUND);
        assert!(lock(&env.runner.deleted).is_empty());

        let unknown = Req::new(
            Method::DELETE,
            &format!("/admin/v1/sandbox-instances/{}", Ulid::new()),
        )
        .send(&env.platform)
        .await;
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
        assert!(lock(&env.runner.deleted).is_empty());

        *lock(&env.runner.down) = true;
        let down = Req::new(
            Method::DELETE,
            &format!("/admin/v1/sandbox-instances/{instance}"),
        )
        .send(&env.platform)
        .await;
        assert_eq!(down.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(code_of(down).await, "stdio_runner_unavailable");
        *lock(&env.runner.down) = false;

        let recycled = Req::new(
            Method::DELETE,
            &format!("/admin/v1/sandbox-instances/{instance}"),
        )
        .send(&env.platform)
        .await;
        assert_eq!(recycled.status(), StatusCode::NO_CONTENT);
        assert_eq!(*lock(&env.runner.deleted), vec![instance]);
        assert_eq!(audit_count(&env.pool, "sandbox_instance.recycle").await, 1);
        env.close().await;
    })
    .await;
}
