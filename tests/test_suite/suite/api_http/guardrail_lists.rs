//! The `/admin/v1` content filter file and guardrail usage routes (plan Task 44, design §8.22.6)
//! over the real use cases and PostgreSQL store. Callers are authenticated by a token table that
//! only maps a bearer token to an actor; what each actor may see and change is decided by the
//! code under test.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
use litellm_api_http::guardrail_lists::{GuardrailListsApi, router};
use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::guardrails::content_lists::ContentFilterLists;
use litellm_app::guardrails::usage::GuardrailUsage;
use litellm_app::guardrails::verdicts::GuardrailLogging;
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::{Actor, InternalConsumer};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::guardrails::mounts::MountSource;
use litellm_domain::ids::{EventId, GuardrailId, OrgId, RequestId, TeamId, UserId};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent};
use litellm_infra_guardrails_local::content_filter::data::BuiltinCatalog;
use litellm_infra_postgres::guardrail_lists::{
    PgContentFilterLists, PgGuardrailResults, PgGuardrailUsage, PgGuardrailVerdictWriter,
};
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::guardrail::{GuardrailVerdict, GuardrailVerdictWriter};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tower::ServiceExt;
use ulid::Ulid;
use uuid::Uuid;

use crate::support::bounded;

const PLATFORM: &str = "tok-platform";
const VIEWER: &str = "tok-viewer";
const ORG_A: &str = "tok-org-a";
const ORG_B: &str = "tok-org-b";
const TEAM_A: &str = "tok-team-a";

const WORDS: &str = r#"{"blocked_words":[{"keyword":"alpha","action":"BLOCK"},{"keyword":"beta","action":"MASK","description":"d"}]}"#;

struct TokenAuth(BTreeMap<String, Actor>);

impl ApiAuthentication for TokenAuth {
    async fn authenticate_inference(
        &self,
        _creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        creds
            .and_then(|creds| self.0.get(creds.token().expose()))
            .cloned()
            .ok_or(AuthError::Unauthenticated)
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

fn actor(grant: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role: grant, scope }],
        },
        audit_id: user.to_string(),
    }
}

/// The content filter list routes over the real use cases and store of `pools`, behind the
/// management authentication of the caller (the admin sample rig).
pub(crate) fn routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    pools: &PgPools,
    auth: Au,
) -> Router {
    router(GuardrailListsApi {
        auth,
        lists: Arc::new(ContentFilterLists::new(
            PgContentFilterLists::new(pools),
            Arc::new(BuiltinCatalog),
            Arc::new(UlidGen),
        )),
        usage: Arc::new(GuardrailUsage::new(PgGuardrailUsage::new(pools))),
    })
}

struct Site {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    app: Router,
    a: FixtureIds,
    b: FixtureIds,
}

impl Site {
    async fn open(case: &str) -> Site {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: PoolSizes {
                auth: 1,
                admission: 4,
                admin: 8,
                jobs: 8,
                analytics: 4,
                logging: 1,
            },
            acquire_timeout: Duration::from_secs(10),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-guardrail-lists-api".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let tokens = BTreeMap::from([
            (super::NOBODY.to_owned(), super::nobody()),
            (
                PLATFORM.to_owned(),
                actor(Role::PlatformAdmin, RoleScope::Platform),
            ),
            (
                VIEWER.to_owned(),
                actor(Role::PlatformViewer, RoleScope::Platform),
            ),
            (
                ORG_A.to_owned(),
                actor(Role::OrgAdmin, RoleScope::Org(OrgId::new(a.org))),
            ),
            (
                ORG_B.to_owned(),
                actor(Role::OrgAdmin, RoleScope::Org(OrgId::new(b.org))),
            ),
            (
                TEAM_A.to_owned(),
                actor(Role::TeamAdmin, RoleScope::Team(TeamId::new(a.team))),
            ),
        ]);
        let app = router(GuardrailListsApi {
            auth: super::admin_auth(TokenAuth(tokens.clone()), &tokens),
            lists: Arc::new(ContentFilterLists::new(
                PgContentFilterLists::new(&pools),
                Arc::new(BuiltinCatalog),
                Arc::new(UlidGen),
            )),
            usage: Arc::new(GuardrailUsage::new(PgGuardrailUsage::new(&pools))),
        });
        Site {
            _db: db,
            pool,
            pools,
            app,
            a,
            b,
        }
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn call(
        &self,
        token: &str,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header(header::AUTHORIZATION, format!("Bearer {token}"));
        let body = match body {
            Some(body) => {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let mut req = builder.body(body).unwrap();
        req.extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40_000))));
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let (parts, body) = resp.into_parts();
        let bytes = to_bytes(body, usize::MAX).await.unwrap();
        (
            parts.status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn get(&self, token: &str, path: &str) -> (StatusCode, Value) {
        self.call(token, "GET", path, None).await
    }

    async fn post(&self, token: &str, path: &str, body: Value) -> (StatusCode, Value) {
        self.call(token, "POST", path, Some(body)).await
    }

    async fn upload(
        &self,
        token: &str,
        owner: Option<Ulid>,
        kind: &str,
        name: &str,
        content: &str,
    ) -> (StatusCode, Value) {
        self.post(
            token,
            "/admin/v1/content-filter-lists",
            json!({ "owner_org": owner.map(|o| o.to_string()), "kind": kind,
                    "name": name, "content": content }),
        )
        .await
    }

    async fn rollup(&self, guardrail: Ulid, org: Ulid, team: Ulid, decision: &str, count: i64) {
        sqlx::query!(
            "INSERT INTO guardrail_rollups (day, subject_kind, subject_id, org_id, team_id, \
             decision, count, duration_ms_sum, score_sum) \
             VALUES ((now() AT TIME ZONE 'UTC')::date, 'guardrail', $1, $2, $3, $4, $5, $6, $7)",
            Uuid::from(guardrail),
            Uuid::from(org),
            Uuid::from(team),
            decision,
            count,
            count * 10,
            f64::from(i32::try_from(count).unwrap()) * 0.5,
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn outcome(&self, request: Ulid, guardrail: Ulid, org: Ulid, team: Ulid) {
        sqlx::query!(
            "INSERT INTO guardrail_results (request_id, guardrail_id, mode, status, duration_ms, \
             org_id, team_id) VALUES ($1, $2, 'pre_call', 'success', 5, $3, $4)",
            Uuid::from(request),
            Uuid::from(guardrail),
            Uuid::from(org),
            Uuid::from(team),
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

fn id_of(body: &Value) -> String {
    body["id"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn uploaded_files_are_visible_only_to_their_organization() {
    bounded(async {
        let site = Site::open("cfl_visibility").await;
        let (status, body) = site
            .upload(ORG_A, Some(site.a.org), "blocked_words", "mine", WORDS)
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let id = id_of(&body);
        assert_eq!(body["size_bytes"], WORDS.len());

        let (status, body) = site
            .get(ORG_A, &format!("/admin/v1/content-filter-lists/{id}"))
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["content"], WORDS);

        let (status, _) = site
            .get(ORG_B, &format!("/admin/v1/content-filter-lists/{id}"))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "another organization");
        let (_, listed) = site.get(ORG_B, "/admin/v1/content-filter-lists").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 0);
        let (_, listed) = site.get(ORG_A, "/admin/v1/content-filter-lists").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 1);
        let (_, listed) = site.get(PLATFORM, "/admin/v1/content-filter-lists").await;
        assert_eq!(
            listed["data"].as_array().unwrap().len(),
            0,
            "the platform list holds global files only, like the guardrail list"
        );
        let (status, _) = site
            .get(PLATFORM, &format!("/admin/v1/content-filter-lists/{id}"))
            .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "a platform administrator reads it by id"
        );

        let (status, _) = site
            .upload(ORG_A, None, "blocked_words", "global", WORDS)
            .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "an organization cannot write global files"
        );
        let (status, _) = site
            .upload(ORG_A, Some(site.b.org), "blocked_words", "theirs", WORDS)
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "nor another organization's");
        let (status, _) = site
            .upload(VIEWER, None, "blocked_words", "viewer", WORDS)
            .await;
        assert_ne!(status, StatusCode::CREATED, "a viewer only reads");

        let (status, _) = site
            .call(
                ORG_B,
                "DELETE",
                &format!("/admin/v1/content-filter-lists/{id}"),
                None,
            )
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = site
            .call(
                ORG_A,
                "DELETE",
                &format!("/admin/v1/content-filter-lists/{id}"),
                None,
            )
            .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (status, _) = site
            .get(ORG_A, &format!("/admin/v1/content-filter-lists/{id}"))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_files_are_refused_and_validation_names_each_bad_entry() {
    bounded(async {
        let site = Site::open("cfl_validation").await;
        let bad = r#"{"blocked_words":[{"keyword":"ok","action":"ALLOW"},{"action":"BLOCK"},7,{"keyword":3,"action":"MASK","description":1}]}"#;
        let (status, body) = site
            .post(
                PLATFORM,
                "/admin/v1/content-filter-lists/validate",
                json!({ "kind": "blocked_words", "content": bad }),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["valid"], false);
        let errors: Vec<&str> = body["errors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_str().unwrap())
            .collect();
        assert_eq!(
            errors,
            [
                "Entry 0: action must be 'BLOCK' or 'MASK'",
                "Entry 1: missing 'keyword' field",
                "Entry 2: must be an object",
                "Entry 3: 'keyword' must be a string",
                "Entry 3: 'description' must be a string",
            ]
        );

        let (_, body) = site
            .post(
                PLATFORM,
                "/admin/v1/content-filter-lists/validate",
                json!({ "kind": "blocked_words", "content": WORDS }),
            )
            .await;
        assert_eq!((body["valid"].clone(), body["count"].clone()), (json!(true), json!(2)));
        let (_, body) = site
            .post(
                PLATFORM,
                "/admin/v1/content-filter-lists/validate",
                json!({ "kind": "blocked_words", "content": "not json" }),
            )
            .await;
        assert_eq!(body["valid"], false);

        let (status, body) = site
            .upload(PLATFORM, None, "blocked_words", "bad", bad)
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "content");
        let (status, body) = site.upload(PLATFORM, None, "yaml", "x", WORDS).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "kind");
        let (status, _) = site
            .upload(PLATFORM, None, "blocked_words", "bad name!", WORDS)
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) = site
            .post(
                VIEWER,
                "/admin/v1/content-filter-lists/validate",
                json!({ "kind": "blocked_words", "content": WORDS }),
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (_, listed) = site.get(PLATFORM, "/admin/v1/content-filter-lists").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 0, "nothing was stored");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn shipped_files_are_readable_and_a_shipped_category_passes_validation() {
    bounded(async {
        let site = Site::open("cfl_builtin").await;
        let (status, body) = site
            .get(ORG_A, "/admin/v1/content-filter-lists/builtin/categories")
            .await;
        assert_eq!(status, StatusCode::OK);
        let names = body["data"].as_array().unwrap();
        assert!(!names.is_empty());
        let name = names[0].as_str().unwrap().to_owned();

        let (status, file) = site
            .get(
                ORG_A,
                &format!("/admin/v1/content-filter-lists/builtin/categories/{name}"),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        let content = file["content"].as_str().unwrap();
        let (status, uploaded) = site
            .upload(PLATFORM, None, "category", &name, content)
            .await;
        assert_eq!(status, StatusCode::CREATED, "{uploaded}");

        let (status, _) = site
            .get(
                ORG_A,
                "/admin/v1/content-filter-lists/builtin/categories/no_such_category",
            )
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = site
            .get(ORG_A, "/admin/v1/content-filter-lists/builtin/templates")
            .await;
        assert_eq!(status, StatusCode::OK);
        let (status, airlines) = site
            .get(
                ORG_A,
                "/admin/v1/content-filter-lists/builtin/major-airlines",
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert!(airlines["content"].as_str().is_some_and(|c| !c.is_empty()));
        let (status, _) = site
            .get(TEAM_A, "/admin/v1/content-filter-lists/builtin/categories")
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, verdict) = site
            .post(
                PLATFORM,
                "/admin/v1/content-filter-lists/validate",
                json!({ "kind": "category", "name": "broken", "content": "{\"name\":" }),
            )
            .await;
        assert_eq!(
            (status, verdict["valid"].clone()),
            (StatusCode::OK, json!(false))
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn usage_is_scoped_to_the_organizations_the_caller_reads() {
    bounded(async {
        let site = Site::open("cfl_usage").await;
        let guardrail = Ulid::new();
        site.rollup(guardrail, site.a.org, site.a.team, "allow", 3)
            .await;
        site.rollup(guardrail, site.a.org, site.a.team, "block", 1)
            .await;
        site.rollup(guardrail, site.b.org, site.b.team, "allow", 10)
            .await;
        let other = Ulid::new();
        site.rollup(other, site.b.org, site.b.team, "allow", 7)
            .await;

        let total = |body: &Value, id: Ulid, decision: &str| -> Option<u64> {
            body["data"].as_array().unwrap().iter().find_map(|b| {
                (b["guardrail_id"] == id.to_string() && b["decision"] == decision)
                    .then(|| b["totals"]["count"].as_u64().unwrap())
            })
        };
        let (status, all) = site
            .get(PLATFORM, "/admin/v1/guardrail-usage/overview")
            .await;
        assert_eq!(status, StatusCode::OK, "{all}");
        assert_eq!(total(&all, guardrail, "allow"), Some(13));
        assert_eq!(total(&all, guardrail, "block"), Some(1));
        assert_eq!(total(&all, other, "allow"), Some(7));

        let (_, mine) = site.get(ORG_A, "/admin/v1/guardrail-usage/overview").await;
        assert_eq!(total(&mine, guardrail, "allow"), Some(3));
        assert_eq!(
            total(&mine, other, "allow"),
            None,
            "another organization's guardrail"
        );
        let (status, _) = site.get(TEAM_A, "/admin/v1/guardrail-usage/overview").await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, _) = site.get(VIEWER, "/admin/v1/guardrail-usage/overview").await;
        assert_eq!(status, StatusCode::OK, "a viewer reads");

        let (status, detail) = site
            .get(ORG_B, &format!("/admin/v1/guardrail-usage/{guardrail}"))
            .await;
        assert_eq!(status, StatusCode::OK, "{detail}");
        let days = detail["data"].as_array().unwrap();
        assert_eq!(days.len(), 1);
        assert_eq!(days[0]["totals"]["count"], 10);
        assert_eq!(days[0]["totals"]["duration_ms_sum"], 100);

        let (status, _) = site
            .get(
                PLATFORM,
                "/admin/v1/guardrail-usage/overview?from=2026-02-01&to=2024-01-01",
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "to before from");
        let (status, _) = site
            .get(
                PLATFORM,
                "/admin/v1/guardrail-usage/overview?from=2020-01-01&to=2026-01-01",
            )
            .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "window over a year"
        );
        let (status, past) = site
            .get(
                PLATFORM,
                "/admin/v1/guardrail-usage/overview?from=2020-01-01&to=2020-01-31",
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            past["data"].as_array().unwrap().len(),
            0,
            "outside the window"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn result_log_pages_cover_every_row_once_and_respect_organizations() {
    bounded(async {
        let site = Site::open("cfl_logs").await;
        let guardrail = Ulid::new();
        let requests: Vec<Ulid> = (0..5).map(|_| Ulid::new()).collect();
        for request in &requests {
            site.outcome(*request, guardrail, site.a.org, site.a.team)
                .await;
        }
        let foreign = Ulid::new();
        site.outcome(foreign, guardrail, site.b.org, site.b.team)
            .await;

        let mut seen: Vec<String> = Vec::new();
        let mut path = "/admin/v1/guardrail-usage/logs?limit=2".to_owned();
        loop {
            let (status, page) = site.get(ORG_A, &path).await;
            assert_eq!(status, StatusCode::OK, "{page}");
            let rows = page["data"].as_array().unwrap();
            assert!(rows.len() <= 2);
            seen.extend(
                rows.iter()
                    .map(|r| r["request_id"].as_str().unwrap().to_owned()),
            );
            match page["next_cursor"].as_str() {
                Some(cursor) => {
                    path = format!("/admin/v1/guardrail-usage/logs?limit=2&cursor={cursor}")
                }
                None => break,
            }
        }
        let mut expected: Vec<String> = requests.iter().map(|r| format!("req_{r}")).collect();
        seen.sort();
        expected.sort();
        assert_eq!(
            seen, expected,
            "each own row once, none of another organization's"
        );

        let (_, one) = site
            .get(
                PLATFORM,
                &format!("/admin/v1/guardrail-usage/logs?request_id=req_{foreign}"),
            )
            .await;
        assert_eq!(one["data"].as_array().unwrap().len(), 1);
        assert_eq!(
            one["data"][0]["org_id"],
            format!("{}", OrgId::new(site.b.org))
        );
        let (_, none) = site
            .get(
                ORG_A,
                &format!("/admin/v1/guardrail-usage/logs?request_id=req_{foreign}"),
            )
            .await;
        assert_eq!(none["data"].as_array().unwrap().len(), 0);
        let (status, _) = site
            .get(ORG_A, "/admin/v1/guardrail-usage/logs?cursor=garbage")
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        site.close().await;
    })
    .await;
}

fn verdict(
    site: &Site,
    guardrail: Ulid,
    status: GuardrailStatus,
    took_ms: u64,
) -> GuardrailVerdict {
    GuardrailVerdict {
        request: RequestId::from_ulid(Ulid::new()),
        guardrail: GuardrailId::new(guardrail),
        mode: Mode::PreCall,
        status,
        took_ms,
        units: BTreeMap::from([("text_units".to_owned(), 3)]),
        sources: vec![MountSource::Org, MountSource::Key],
        score: Some(0.5),
        org: OrgId::new(site.a.org),
        team: TeamId::new(site.a.team),
    }
}

async fn logged_events(site: &Site) -> Vec<IntegrationEvent> {
    sqlx::query!(
        "SELECT org_id, team_id, metadata FROM event_outbox
         WHERE kind = 'guardrail_verdict' ORDER BY created_seq"
    )
    .fetch_all(&site.pool)
    .await
    .unwrap()
    .into_iter()
    .zip(1u64..)
    .map(|(row, seq)| IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: EventId::new(Ulid::new()),
        kind: EventKind::GuardrailVerdict,
        org: row.org_id.map(|org| OrgId::new(Ulid::from(org))),
        team: row.team_id.map(|team| TeamId::new(Ulid::from(team))),
        key: None,
        body: EventBody::Other(row.metadata),
        content: None,
    })
    .collect()
}

#[tokio::test]
async fn recorded_verdicts_reach_the_usage_api_through_the_consumer() {
    bounded(async {
        let site = Site::open("cfl_verdict_flow").await;
        let guardrail = Ulid::new();
        let writer = PgGuardrailVerdictWriter::new(&site.pools, Arc::new(SystemClock));
        let first = verdict(&site, guardrail, GuardrailStatus::Intervened, 40);
        let second = verdict(&site, guardrail, GuardrailStatus::Intervened, 60);
        let third = verdict(&site, guardrail, GuardrailStatus::Success, 5);
        for v in [&first, &second, &third, &first] {
            writer.write(v).await.unwrap();
        }
        let events = logged_events(&site).await;
        assert_eq!(
            events.len(),
            3,
            "the same check of a request is recorded once"
        );

        let consumer = GuardrailLogging::new(Arc::new(PgGuardrailResults::new(&site.pools)));
        let poison = IntegrationEvent {
            body: EventBody::Other(json!({ "unrelated": true })),
            ..events[0].clone()
        };
        let mut batch = events.clone();
        batch.push(poison);
        consumer.handle(&batch).await.unwrap();
        consumer.handle(&events).await.unwrap();

        let (status, overview) = site.get(ORG_A, "/admin/v1/guardrail-usage/overview").await;
        assert_eq!(status, StatusCode::OK, "{overview}");
        let bucket = |decision: &str| {
            overview["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|b| b["guardrail_id"] == guardrail.to_string() && b["decision"] == decision)
                .map(|b| b["totals"].clone())
        };
        let intervened = bucket("intervened").expect("intervened bucket");
        assert_eq!(
            intervened["count"], 2,
            "a redelivered batch counts nothing twice"
        );
        assert_eq!(intervened["duration_ms_sum"], 100);
        assert_eq!(bucket("success").unwrap()["count"], 1);

        let (_, logs) = site
            .get(ORG_A, "/admin/v1/guardrail-usage/logs?limit=10")
            .await;
        assert_eq!(logs["data"].as_array().unwrap().len(), 3);
        let (_, other) = site.get(ORG_B, "/admin/v1/guardrail-usage/overview").await;
        assert!(other["data"].as_array().unwrap().is_empty());

        let stored = sqlx::query!(
            "SELECT sources, units FROM guardrail_results WHERE request_id = $1",
            Uuid::from(first.request.ulid())
        )
        .fetch_one(&site.pool)
        .await
        .unwrap();
        assert_eq!(stored.sources, vec!["org".to_owned(), "key".to_owned()]);
        assert_eq!(stored.units, json!({ "text_units": 3 }));
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn management_authentication_takes_keys_and_sessions_with_the_csrf_rule() {
    bounded(async {
        let site = Site::open("cfl_session_rules").await;
        super::assert_session_rules(
            &site.app,
            super::SessionRules {
                read: "/admin/v1/content-filter-lists",
                write: "/admin/v1/content-filter-lists",
                body: json!({ "owner_org": null, "kind": "blocked_words",
                              "name": "by-session", "content": WORDS }),
                reader: PLATFORM,
                writer: PLATFORM,
                nobody: super::NOBODY,
                accepted: &[StatusCode::CREATED],
                refused: StatusCode::NOT_FOUND,
            },
        )
        .await;
        site.close().await;
    })
    .await;
}

/// One settled usage event of an attached guardrail operation, as the ledger keeps it.
async fn settled_guardrail_cost(
    site: &Site,
    request: RequestId,
    resource: Ulid,
    (attached_role, cost): (&str, &str),
) {
    sqlx::query(
        "INSERT INTO spend_events
           (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot, role,
            attached_role, origin, org_id, team_id, resource_kind, resource_id, charge_policy,
            status, catalog_version_id, overrides_revision, cost, price_missing, detail,
            cost_breakdown)
         VALUES (now(), $1, $2, $3, 0, 0, 1, 'attached', $4, 'user', $5, $6, 'guardrail', $7,
                 'billable', 'settled', $8, 0, $9::numeric, false, '{}', '{}')",
    )
    .bind(Uuid::from(Ulid::new()))
    .bind(Uuid::from(Ulid::new()))
    .bind(Uuid::from(request.ulid()))
    .bind(attached_role)
    .bind(Uuid::from(site.a.org))
    .bind(Uuid::from(site.a.team))
    .bind(Uuid::from(resource))
    .bind(Uuid::from(Ulid::new()))
    .bind(cost)
    .execute(&site.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn result_rows_carry_what_the_ledger_settled_for_the_check() {
    bounded(async {
        let site = Site::open("cfl_verdict_cost").await;
        let guardrail = Ulid::new();
        let writer = PgGuardrailVerdictWriter::new(&site.pools, Arc::new(SystemClock));
        let billed = verdict(&site, guardrail, GuardrailStatus::Success, 7);
        let unbilled = verdict(&site, guardrail, GuardrailStatus::Success, 9);
        for v in [&billed, &unbilled] {
            writer.write(v).await.unwrap();
        }
        settled_guardrail_cost(
            &site,
            billed.request,
            guardrail,
            ("guardrail_pre", "0.0123"),
        )
        .await;
        settled_guardrail_cost(&site, billed.request, guardrail, ("guardrail_post", "5")).await;
        settled_guardrail_cost(&site, billed.request, Ulid::new(), ("guardrail_pre", "9")).await;

        let events = logged_events(&site).await;
        GuardrailLogging::new(Arc::new(PgGuardrailResults::new(&site.pools)))
            .handle(&events)
            .await
            .unwrap();
        let cost = |request: RequestId| {
            let pool = site.pool.clone();
            async move {
                sqlx::query_scalar::<_, rust_decimal::Decimal>(
                    "SELECT cost FROM guardrail_results WHERE request_id = $1",
                )
                .bind(Uuid::from(request.ulid()))
                .fetch_one(&pool)
                .await
                .unwrap()
                .to_string()
            }
        };
        assert_eq!(
            cost(billed.request).await,
            "0.0123",
            "the check's own operation, not another mode's or another guardrail's"
        );
        assert_eq!(cost(unbilled.request).await, "0");
        site.close().await;
    })
    .await;
}
