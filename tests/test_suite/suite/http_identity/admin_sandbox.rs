//! `/admin/v1/sandbox-profiles` and `/admin/v1/sandbox-tools` (plan P9 Task 20): the HTTP edge over
//! the real service on real PostgreSQL. The authority is a fixed actor; what is checked is request
//! parsing, preconditions, error mapping and what a reply shows.

use std::sync::Arc;
use std::time::Duration;

use http::{Method, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::sandbox;
use litellm_app::UlidGen;
use litellm_app::sandbox::SandboxProfileService;
use litellm_app::sandbox::session::DEFAULT_SESSION_TTL;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, UserId};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use super::{Base, Req, body_json, ctx, edge};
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

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
    admin: axum::Router,
    platform: axum::Router,
}

/// The sandbox profile and tool routes over the services of `base`.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    auth: Au,
    edge: litellm_api_http::session::PublicEdge,
) -> axum::Router {
    let service = SandboxProfileService::new(
        PgSandboxProfileRepo::new(&base.pools),
        UlidGen,
        DEFAULT_SESSION_TTL,
    );
    sandbox::router(auth, Arc::new(service), edge)
}

fn router(user: Ulid, grant: RoleGrant, pools: &PgPools) -> axum::Router {
    let actor = Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(user),
            },
            grants: vec![grant],
        },
        audit_id: "test".to_owned(),
    };
    let service =
        SandboxProfileService::new(PgSandboxProfileRepo::new(pools), UlidGen, DEFAULT_SESSION_TTL);
    sandbox::router(Fixed(actor), Arc::new(service), edge(&[], false, None))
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
        application_name: "litellm-test-sandbox-http".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let admin = router(
        ids.user,
        RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(OrgId::new(ids.org)),
        },
        &pools,
    );
    let platform = router(
        ids.user,
        RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        },
        &pools,
    );
    Env {
        _db: db,
        pool,
        pools,
        ids,
        admin,
        platform,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn profile_body(name: &str) -> Value {
    json!({
        "name": name,
        "backend": "kubernetes",
        "image": format!("sha256:{}", "ab".repeat(32)),
        "cpu": 4,
        "memory_mib": 8192,
        "max_session_seconds": 7200,
        "max_turn_seconds": 600,
        "egress_policy": {"mode": "allowlist", "targets": [{"host": "api.example.com", "port": 443}]},
        "allowed_harnesses": ["claude_code", "codex"],
        "price_per_second": "0.001",
        "price_per_session": "0",
    })
}

async fn code_of(reply: axum::response::Response) -> String {
    body_json(reply).await["error"]["code"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn profiles_are_registered_granted_derived_and_shown() {
    bounded(async {
        let env = env("sandbox_http_profiles").await;
        let org = OrgId::new(env.ids.org);

        let denied = Req::post("/admin/v1/sandbox-profiles")
            .json(&profile_body("mine"))
            .send(&env.admin)
            .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);

        let created = Req::post("/admin/v1/sandbox-profiles")
            .json(&profile_body("shared"))
            .send(&env.platform)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created = body_json(created).await;
        let id = created["id"].as_str().unwrap().to_owned();
        assert_eq!(created["owner_org_id"], Value::Null);
        assert_eq!(created["cpu"], "4");
        assert_eq!(created["price_per_second"], "0.001");
        assert_eq!(created["price_per_session"], "0");
        assert!(created.get("price_unstated").is_none(), "no row is unpriced (ruling 121)");
        assert_eq!(created["allowed_harnesses"], json!(["claude_code", "codex"]));
        assert_eq!(created["version"], 1);

        let hidden = Req::get(&format!("/admin/v1/sandbox-profiles/{id}"))
            .send(&env.admin)
            .await;
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);

        let grant = Req::post(&format!("/admin/v1/sandbox-profiles/{id}/grants"))
            .json(&json!({"kind": "org", "id": org}))
            .send(&env.platform)
            .await;
        assert_eq!(grant.status(), StatusCode::CREATED);
        let grant_id = body_json(grant).await["id"].as_str().unwrap().to_owned();
        let shown = Req::get(&format!("/admin/v1/sandbox-profiles/{id}"))
            .send(&env.admin)
            .await;
        assert_eq!(shown.status(), StatusCode::OK);
        let listed = body_json(Req::get("/admin/v1/sandbox-profiles").send(&env.admin).await).await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);

        let loose = Req::post("/admin/v1/sandbox-profiles")
            .json(&json!({"name": "loose", "owner_org_id": org, "parent_profile_id": id, "cpu": 8,
                          "price_per_second": "0.001", "price_per_session": "0"}))
            .send(&env.admin)
            .await;
        assert_eq!(loose.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(code_of(loose).await, "not_tightening");
        let backend_swap = Req::post("/admin/v1/sandbox-profiles")
            .json(&json!({"name": "swap", "owner_org_id": org, "parent_profile_id": id, "backend": "docker",
                          "price_per_second": "0.001", "price_per_session": "0"}))
            .send(&env.admin)
            .await;
        assert_eq!(backend_swap.status(), StatusCode::BAD_REQUEST);
        let derived = Req::post("/admin/v1/sandbox-profiles")
            .json(&json!({"name": "tight", "owner_org_id": org, "parent_profile_id": id, "cpu": 2,
                          "allowed_harnesses": ["codex"], "price_per_second": "0.001", "price_per_session": "0"}))
            .send(&env.admin)
            .await;
        assert_eq!(derived.status(), StatusCode::CREATED);
        let derived = body_json(derived).await;
        assert_eq!(derived["parent_profile_id"], id.as_str());
        assert_eq!(derived["owner_org_id"], json!(org));
        assert_eq!(derived["image"], created["image"]);

        let in_use = Req::new(Method::DELETE, &format!("/admin/v1/sandbox-profiles/{id}"))
            .send(&env.platform)
            .await;
        assert_eq!(in_use.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(in_use).await, "in_use");

        let revoked = Req::new(
            Method::DELETE,
            &format!("/admin/v1/sandbox-profiles/{id}/grants/{grant_id}"),
        )
        .send(&env.platform)
        .await;
        assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_put_needs_if_match_and_shows_the_new_settings() {
    bounded(async {
        let env = env("sandbox_http_put").await;
        let created = body_json(
            Req::post("/admin/v1/sandbox-profiles")
                .json(&profile_body("p"))
                .send(&env.platform)
                .await,
        )
        .await;
        let uri = format!("/admin/v1/sandbox-profiles/{}", created["id"].as_str().unwrap());
        let mut next = profile_body("ignored");
        next.as_object_mut().unwrap().remove("name");
        next["cpu"] = json!(2);
        next["price_per_second"] = json!(0.005);
        let missing = Req::new(Method::PUT, &uri).json(&next).send(&env.platform).await;
        assert_eq!(missing.status(), StatusCode::PRECONDITION_REQUIRED);
        let stale = Req::new(Method::PUT, &uri)
            .header("if-match", "9")
            .json(&next)
            .send(&env.platform)
            .await;
        assert_eq!(stale.status(), StatusCode::CONFLICT);
        let updated = Req::new(Method::PUT, &uri)
            .header("if-match", "1")
            .json(&next)
            .send(&env.platform)
            .await;
        assert_eq!(updated.status(), StatusCode::OK);
        let updated = body_json(updated).await;
        assert_eq!(updated["cpu"], "2");
        assert_eq!(updated["price_per_second"], "0.005");
        assert_eq!(updated["version"], 2);

        let invalid = Req::post("/admin/v1/sandbox-profiles")
            .json(&json!({"name": "bad", "backend": "kubernetes", "image": "ubuntu:latest",
                          "max_session_seconds": 10, "max_turn_seconds": 5,
                          "price_per_second": "0", "price_per_session": "0"}))
            .send(&env.platform)
            .await;
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        let metadata = Req::post("/admin/v1/sandbox-profiles")
            .json(&json!({"name": "meta", "backend": "e2b", "max_session_seconds": 10, "max_turn_seconds": 5,
                          "egress_policy": {"mode": "allowlist", "targets": [{"host": "169.254.169.254", "port": 80}]},
                          "price_per_second": "0", "price_per_session": "0"}))
            .send(&env.platform)
            .await;
        assert_eq!(metadata.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code_of(metadata).await, "invalid_profile");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_whose_max_session_seconds_is_above_the_session_ttl_is_refused_with_400() {
    bounded(async {
        let env = env("sandbox_http_profile_ttl").await;
        let mut body = profile_body("too-long");
        body["max_session_seconds"] = json!(DEFAULT_SESSION_TTL.as_secs() + 1);

        let refused = Req::post("/admin/v1/sandbox-profiles")
            .json(&body)
            .send(&env.platform)
            .await;

        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code_of(refused).await, "invalid_profile");
        body["max_session_seconds"] = json!(DEFAULT_SESSION_TTL.as_secs());
        let at_ttl = Req::post("/admin/v1/sandbox-profiles")
            .json(&body)
            .send(&env.platform)
            .await;
        assert_eq!(at_ttl.status(), StatusCode::CREATED);
        env.close().await;
    })
    .await;
}

async fn message_of(reply: axum::response::Response) -> String {
    body_json(reply).await["error"]["message"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn a_profile_without_a_price_is_refused_naming_the_field_and_an_explicit_zero_is_free() {
    bounded(async {
        let env = env("sandbox_http_price_required").await;
        for (field, missing) in [
            ("price_per_second", None),
            ("price_per_session", None),
            ("price_per_session", Some(Value::Null)),
        ] {
            let mut body = profile_body("unpriced");
            match missing {
                None => {
                    body.as_object_mut().unwrap().remove(field);
                }
                Some(null) => body[field] = null,
            }
            let refused = Req::post("/admin/v1/sandbox-profiles")
                .json(&body)
                .send(&env.platform)
                .await;
            assert_eq!(refused.status(), StatusCode::BAD_REQUEST, "{field}");
            assert!(message_of(refused).await.contains(field), "{field}");
        }

        let mut free = profile_body("free");
        free["price_per_second"] = json!(0.0);
        free["price_per_session"] = json!("0");
        let created = Req::post("/admin/v1/sandbox-profiles")
            .json(&free)
            .send(&env.platform)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created = body_json(created).await;
        assert_eq!(created["price_per_second"], "0", "an explicit 0 is stored");
        assert_eq!(created["price_per_session"], "0");
        assert!(
            created.get("price_unstated").is_none(),
            "no row is unpriced (ruling 121)"
        );
        let id = created["id"].as_str().unwrap().to_owned();

        let grant = Req::post(&format!("/admin/v1/sandbox-profiles/{id}/grants"))
            .json(&json!({"kind": "org", "id": OrgId::new(env.ids.org)}))
            .send(&env.platform)
            .await;
        assert_eq!(grant.status(), StatusCode::CREATED);
        let derived = Req::post("/admin/v1/sandbox-profiles")
            .json(
                &json!({"name": "inherits", "owner_org_id": OrgId::new(env.ids.org),
                          "parent_profile_id": id, "cpu": 2}),
            )
            .send(&env.admin)
            .await;
        assert_eq!(derived.status(), StatusCode::BAD_REQUEST);
        assert!(message_of(derived).await.contains("price_per_second"));

        let mut next = profile_body("ignored");
        next.as_object_mut().unwrap().remove("name");
        next.as_object_mut().unwrap().remove("price_per_second");
        let put = Req::new(Method::PUT, &format!("/admin/v1/sandbox-profiles/{id}"))
            .header("if-match", "1")
            .json(&next)
            .send(&env.platform)
            .await;
        assert_eq!(put.status(), StatusCode::BAD_REQUEST);
        assert!(message_of(put).await.contains("price_per_second"));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_tool_reply_never_shows_a_credential_and_one_is_refused_on_write() {
    bounded(async {
        let env = env("sandbox_http_tools").await;
        let profile = body_json(
            Req::post("/admin/v1/sandbox-profiles")
                .json(&profile_body("host"))
                .send(&env.platform)
                .await,
        )
        .await;
        let profile_id = profile["id"].as_str().unwrap();
        let hostile = Req::post("/admin/v1/sandbox-tools")
            .json(
                &json!({"name": "interp", "backend": "kubernetes", "profile_id": profile_id,
                          "config": {"api_key": "sk-live-canary"}}),
            )
            .send(&env.platform)
            .await;
        assert_eq!(hostile.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code_of(hostile).await, "invalid_tool_config");

        let created = Req::post("/admin/v1/sandbox-tools")
            .json(
                &json!({"name": "interp", "backend": "kubernetes", "profile_id": profile_id,
                          "config": {"template": "code-interpreter-v1"}}),
            )
            .send(&env.platform)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created = body_json(created).await;
        assert!(!created.to_string().contains("canary"));
        assert_eq!(
            created["config"],
            json!({"template": "code-interpreter-v1"})
        );
        assert_eq!(created["enabled"], true);
        let uri = format!(
            "/admin/v1/sandbox-tools/{}",
            created["id"].as_str().unwrap()
        );

        let put = Req::new(Method::PUT, &uri)
            .header("if-match", "1")
            .json(&json!({"config": {"region": "eu-west-1"}, "enabled": false}))
            .send(&env.platform)
            .await;
        assert_eq!(put.status(), StatusCode::OK);
        let put = body_json(put).await;
        assert_eq!(put["config"], json!({"region": "eu-west-1"}));
        assert_eq!(put["enabled"], false);

        let hidden = Req::get(&uri).send(&env.admin).await;
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
        let removed = Req::new(Method::DELETE, &uri).send(&env.platform).await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        env.close().await;
    })
    .await;
}
