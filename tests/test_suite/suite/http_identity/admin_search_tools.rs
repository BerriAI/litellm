//! `/admin/v1/search-tools` (plan P9 Task 32): the HTTP edge over the real service on real
//! PostgreSQL. The authority is a fixed actor; what is checked is request parsing, preconditions,
//! error mapping and what a reply shows, above all that no credential is ever shown.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use http::{Method, StatusCode};
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::search_tools;
use litellm_app::UlidGen;
use litellm_app::inference::search::{
    ProbeCheck, ProbeError, ProbeReport, SearchToolError, SearchToolProbes, SearchToolService,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, SearchToolId, UserId};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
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
    let providers = BTreeSet::from(["brave", "perplexity"].map(str::to_owned));
    let service = SearchToolService::new(PgSearchToolRepo::new(pools), UlidGen, providers);
    search_tools::router(Fixed(actor), Arc::new(service), edge(&[], false, None))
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
        application_name: "litellm-test-search-tools-http".to_owned(),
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

async fn code_of(reply: axum::response::Response) -> String {
    body_json(reply).await["error"]["code"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn tools_are_created_granted_updated_and_shown_without_a_credential() {
    bounded(async {
        let env = env("search_http_lifecycle").await;
        let org = OrgId::new(env.ids.org);
        let credential = Ulid::new();
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext,
                                      wrapped_dek, kek_id)
             VALUES ($1, NULL, 'platform-search', 'api_key', $2, $3, 'kek')",
            to_uuid(credential),
            b"canary-ciphertext".as_slice(),
            b"w".as_slice()
        )
        .execute(&env.pool)
        .await
        .unwrap();

        let denied = Req::post("/admin/v1/search-tools")
            .json(&json!({"name": "web", "provider": "brave"}))
            .send(&env.admin)
            .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);

        let created = Req::post("/admin/v1/search-tools")
            .json(
                &json!({"name": "web", "provider": "brave", "credential_id": credential,
                          "params": {"country": "us"}}),
            )
            .send(&env.platform)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created = body_json(created).await;
        let id = created["id"].as_str().unwrap().to_owned();
        assert_eq!(created["owner_org_id"], Value::Null);
        assert_eq!(created["credential_id"], json!(credential));
        assert_eq!(created["params"], json!({"country": "us"}));
        assert_eq!(created["version"], 1);
        assert!(!created.to_string().contains("canary-ciphertext"));

        let hidden = Req::get(&format!("/admin/v1/search-tools/{id}"))
            .send(&env.admin)
            .await;
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);

        let grant = Req::post(&format!("/admin/v1/search-tools/{id}/grants"))
            .json(&json!({"kind": "org", "id": org}))
            .send(&env.platform)
            .await;
        assert_eq!(grant.status(), StatusCode::CREATED);
        let grant_id = body_json(grant).await["id"].as_str().unwrap().to_owned();
        let shown = Req::get(&format!("/admin/v1/search-tools/{id}"))
            .send(&env.admin)
            .await;
        assert_eq!(shown.status(), StatusCode::OK);
        let listed = body_json(Req::get("/admin/v1/search-tools").send(&env.admin).await).await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);
        assert!(!listed.to_string().contains("canary-ciphertext"));
        let grants = body_json(
            Req::get(&format!("/admin/v1/search-tools/{id}/grants"))
                .send(&env.platform)
                .await,
        )
        .await;
        assert_eq!(grants["items"].as_array().unwrap().len(), 1);

        let no_precondition = Req::new(Method::PUT, &format!("/admin/v1/search-tools/{id}"))
            .json(&json!({"provider": "brave"}))
            .send(&env.platform)
            .await;
        assert_eq!(no_precondition.status(), StatusCode::PRECONDITION_REQUIRED);
        let updated = Req::new(Method::PUT, &format!("/admin/v1/search-tools/{id}"))
            .header("if-match", "1")
            .json(&json!({"provider": "brave", "params": {"country": "de"}}))
            .send(&env.platform)
            .await;
        assert_eq!(updated.status(), StatusCode::OK);
        let updated = body_json(updated).await;
        assert_eq!(updated["version"], 2);
        assert_eq!(updated["credential_id"], Value::Null);
        let stale = Req::new(Method::PUT, &format!("/admin/v1/search-tools/{id}"))
            .header("if-match", "1")
            .json(&json!({"provider": "brave"}))
            .send(&env.platform)
            .await;
        assert_eq!(stale.status(), StatusCode::CONFLICT);

        let revoked = Req::new(
            Method::DELETE,
            &format!("/admin/v1/search-tools/{id}/grants/{grant_id}"),
        )
        .send(&env.platform)
        .await;
        assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
        let removed = Req::new(Method::DELETE, &format!("/admin/v1/search-tools/{id}"))
            .send(&env.platform)
            .await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        let gone = Req::get(&format!("/admin/v1/search-tools/{id}"))
            .send(&env.platform)
            .await;
        assert_eq!(gone.status(), StatusCode::NOT_FOUND);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn refusals_are_mapped_and_the_provider_list_names_the_served_providers() {
    bounded(async {
        let env = env("search_http_refusals").await;
        let org = OrgId::new(env.ids.org);
        let providers = body_json(
            Req::get("/admin/v1/search-tools/providers")
                .send(&env.admin)
                .await,
        )
        .await;
        assert_eq!(providers["items"], json!(["brave", "perplexity"]));

        let unknown = Req::post("/admin/v1/search-tools")
            .json(&json!({"name": "web", "owner_org_id": org, "provider": "nope"}))
            .send(&env.admin)
            .await;
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code_of(unknown).await, "unknown_provider");

        let secret = Req::post("/admin/v1/search-tools")
            .json(
                &json!({"name": "web", "owner_org_id": org, "provider": "brave",
                          "params": {"api_key": "sk-live"}}),
            )
            .send(&env.admin)
            .await;
        assert_eq!(secret.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code_of(secret).await, "invalid_params");

        let bad_name = Req::post("/admin/v1/search-tools")
            .json(&json!({"name": "a/b", "owner_org_id": org, "provider": "brave"}))
            .send(&env.admin)
            .await;
        assert_eq!(bad_name.status(), StatusCode::BAD_REQUEST);

        let extra_field = Req::post("/admin/v1/search-tools")
            .json(
                &json!({"name": "web", "owner_org_id": org, "provider": "brave",
                          "api_key": "sk-live"}),
            )
            .send(&env.admin)
            .await;
        assert!(extra_field.status().is_client_error());

        let first = Req::post("/admin/v1/search-tools")
            .json(&json!({"name": "web", "owner_org_id": org, "provider": "brave"}))
            .send(&env.admin)
            .await;
        assert_eq!(first.status(), StatusCode::CREATED);
        let again = Req::post("/admin/v1/search-tools")
            .json(&json!({"name": "web", "owner_org_id": org, "provider": "brave"}))
            .send(&env.admin)
            .await;
        assert_eq!(again.status(), StatusCode::CONFLICT);
        assert_eq!(code_of(again).await, "duplicate");
        env.close().await;
    })
    .await;
}

/// The search tool routes over the services of `base`: the tools and their grants, the allowance
/// lists of teams, projects and users, and the test connection, which a scripted probe answers
/// (the real probe reads the provider registry and the price catalog of a running server).
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    auth: Au,
    edge: litellm_api_http::session::PublicEdge,
) -> axum::Router {
    let providers = BTreeSet::from(["brave", "perplexity"].map(str::to_owned));
    let tools = Arc::new(SearchToolService::new(
        PgSearchToolRepo::new(&base.pools),
        UlidGen,
        providers,
    ));
    let probe = Arc::new(ScriptedProbe(Ok(ProbeReport::Ready {
        provider: "brave".to_owned(),
        base_host: "api.search.brave.com".to_owned(),
    })));
    let allowances = Arc::new(litellm_app::inference::search::SearchAllowances::new(
        PgSearchToolRepo::new(&base.pools),
        UlidGen,
    ));
    search_tools::router(auth.clone(), tools, edge.clone())
        .merge(search_tools::probe_router(
            auth.clone(),
            probe,
            edge.clone(),
        ))
        .merge(search_tools::allowances_router(auth, allowances, edge))
}

struct ScriptedProbe(Result<ProbeReport, ProbeError>);

impl SearchToolProbes for ScriptedProbe {
    async fn probe(&self, _: &Actor, _: SearchToolId) -> Result<ProbeReport, ProbeError> {
        self.0.clone()
    }
}

async fn probe_reply(answer: Result<ProbeReport, ProbeError>) -> axum::response::Response {
    let actor = Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(Ulid::new()),
            },
            grants: Vec::new(),
        },
        audit_id: "test".to_owned(),
    };
    let router = search_tools::probe_router(
        Fixed(actor),
        Arc::new(ScriptedProbe(answer)),
        edge(&[], false, None),
    );
    Req::post(&format!(
        "/admin/v1/search-tools/{}/test-connection",
        SearchToolId::new(Ulid::new())
    ))
    .json(&json!({}))
    .send(&router)
    .await
}

#[tokio::test]
async fn test_connection_reports_the_failed_check_or_the_ready_provider() {
    let ready = probe_reply(Ok(ProbeReport::Ready {
        provider: "brave".to_owned(),
        base_host: "api.search.brave.com".to_owned(),
    }))
    .await;
    assert_eq!(ready.status(), StatusCode::OK);
    assert_eq!(
        body_json(ready).await,
        json!({"ok": true, "provider": "brave", "base_host": "api.search.brave.com"})
    );
    let failed = probe_reply(Ok(ProbeReport::Failed {
        check: ProbeCheck::Price,
    }))
    .await;
    assert_eq!(failed.status(), StatusCode::OK);
    assert_eq!(
        body_json(failed).await,
        json!({"ok": false, "failed_check": "price"})
    );
}

#[tokio::test]
async fn test_connection_maps_rate_limit_and_missing_tool() {
    let limited = probe_reply(Err(ProbeError::RateLimited {
        retry_after_seconds: 4,
    }))
    .await;
    assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(limited.headers()["retry-after"], "4");
    let missing = probe_reply(Err(ProbeError::Tool(SearchToolError::NotFound))).await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
}

/// Ruling 86: `GET /admin/v1/search-tools/callable` lets a team member list its team's tools with
/// the callable fields only (no credential id, no settings, no fallbacks, no version); the
/// management routes stay refused to the member and the viewer reads nothing.
#[tokio::test]
async fn a_member_lists_callable_tools_without_credential_or_settings_and_cannot_write() {
    bounded(async {
        let env = env("search_http_callable").await;
        let team = litellm_domain::ids::TeamId::new(env.ids.team);
        let member = router(
            env.ids.user,
            RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(team),
            },
            &env.pools,
        );
        let viewer = router(
            env.ids.user,
            RoleGrant {
                role: Role::Viewer,
                scope: RoleScope::Team(team),
            },
            &env.pools,
        );
        let credential = Ulid::new();
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext,
                                      wrapped_dek, kek_id)
             VALUES ($1, NULL, 'platform-search', 'api_key', $2, $3, 'kek')",
            to_uuid(credential),
            b"canary-ciphertext".as_slice(),
            b"w".as_slice()
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let created = Req::post("/admin/v1/search-tools")
            .json(
                &json!({"name": "web", "provider": "brave", "credential_id": credential,
                          "params": {"country": "us"}, "info": {"description": "the web"}}),
            )
            .send(&env.platform)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let id = body_json(created).await["id"].as_str().unwrap().to_owned();
        let none_yet = body_json(
            Req::get("/admin/v1/search-tools/callable")
                .send(&member)
                .await,
        )
        .await;
        assert_eq!(
            none_yet["items"],
            json!([]),
            "an ungranted global tool is hidden"
        );
        let grant = Req::post(&format!("/admin/v1/search-tools/{id}/grants"))
            .json(&json!({"kind": "team", "id": team}))
            .send(&env.platform)
            .await;
        assert_eq!(grant.status(), StatusCode::CREATED);

        let listed = Req::get("/admin/v1/search-tools/callable")
            .send(&member)
            .await;
        assert_eq!(listed.status(), StatusCode::OK);
        let listed = body_json(listed).await;
        assert_eq!(
            listed["items"],
            json!([{"id": id, "owner_org_id": null, "name": "web", "provider": "brave",
                    "info": {"description": "the web"}}])
        );
        let text = listed.to_string();
        let credential_text = credential.to_string();
        for leaked in [credential_text.as_str(), "country", "canary-ciphertext"] {
            assert!(!text.contains(leaked), "`{leaked}` reached a member");
        }

        let refused = Req::get("/admin/v1/search-tools/callable")
            .send(&viewer)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        let write = Req::post("/admin/v1/search-tools")
            .json(&json!({"name": "mine", "provider": "brave",
                          "owner_org_id": OrgId::new(env.ids.org)}))
            .send(&member)
            .await;
        assert_eq!(write.status(), StatusCode::FORBIDDEN);
        let delete = Req::new(Method::DELETE, &format!("/admin/v1/search-tools/{id}"))
            .send(&member)
            .await;
        assert!(delete.status().is_client_error(), "{}", delete.status());
        env.close().await;
    })
    .await;
}
