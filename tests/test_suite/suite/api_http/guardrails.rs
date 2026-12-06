//! The `/admin/v1` guardrail management routes (plan Task 44, design §8.22.6) over the real use
//! cases and PostgreSQL store. Callers are authenticated by a token table that only maps a bearer
//! token to an actor; what each actor may see and change is decided by the code under test. The
//! driver is a typed stand-in registered under real driver names.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{HeaderMap, Request, StatusCode, header};
use futures_util::future::BoxFuture;
use litellm_api_http::guardrails::{GuardrailsApi, router};
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::guardrails::admin::{AdminServices, GuardrailAdmin, GuardrailWriteGate};
use litellm_app::guardrails::binder::RefusingModels;
use litellm_app::guardrails::resolver::ManifestDrivers;
use litellm_app::guardrails::runner::{GuardrailRunner, RequestModels};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::{Actor, IntegrationSecrets, SecretOpenError};
use litellm_app::license::GatedObject;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{GatedConfig, WriteClass, classify_write};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_infra_guardrails_local::cel::CelRuleDriver;
use litellm_infra_postgres::guardrails_admin::PgGuardrailAdmin;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::egress::GuardrailRegistry;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::{ConfigError, IntegrationRecord};
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tower::ServiceExt;
use ulid::Ulid;

use crate::support::bounded;

const PLATFORM: &str = "tok-platform";
const ORG_A: &str = "tok-org-a";
const ORG_B: &str = "tok-org-b";
const TEAM_A: &str = "tok-team-a";
const VIEWER: &str = "tok-viewer";
const PLAIN: &str = "hide-secrets";
const LICENSED: &str = "banned_keywords";
const CEL_RULE: &str = "cel_rule";
const SECRET_PAYLOAD: &str = "stored-credential-plaintext-9f3a";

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

struct Probe(&'static str);

impl GuardrailDriver for Probe {
    fn name(&self) -> &'static str {
        self.0
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        let hit = cx.input.texts.iter().any(|t| t.text.contains("forbidden"));
        Box::pin(async move {
            Ok(if hit {
                Verdict::Block(litellm_domain::guardrails::verdict::Blocked {
                    guardrail: "probe".to_owned(),
                    reason: "forbidden".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: litellm_domain::guardrails::verdict::BlockPresentation::Error {
                        status: litellm_domain::guardrails::verdict::BlockStatus::BadRequest,
                    },
                })
            } else {
                Verdict::Allow
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        let bad = cfg.config.get("reject").is_some();
        Box::pin(async move {
            if bad {
                Err(ConfigError::InvalidField {
                    path: "params.reject".to_owned(),
                })
            } else {
                Ok(())
            }
        })
    }
}

struct Secrets {
    refuse: AtomicBool,
}

impl IntegrationSecrets for Secrets {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        let refused = self.refuse.load(Ordering::SeqCst);
        Box::pin(async move {
            if refused {
                Err(SecretOpenError::OriginNotAllowed)
            } else {
                Ok(())
            }
        })
    }

    fn open<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async {
            Ok(BTreeMap::from([(
                "token".to_owned(),
                SecretValue::new(SECRET_PAYLOAD),
            )]))
        })
    }
}

/// The license decision of a write by the gate's own classification: without the entitlement a
/// creation or an expansion is refused, a narrowing or a deletion passes.
struct Licence(AtomicBool);

impl GuardrailWriteGate for Licence {
    fn check_write<'a>(
        &'a self,
        _actor: &'a Actor,
        feature: FeatureId,
        (before, after): (Option<&'a GatedConfig>, Option<&'a GatedConfig>),
        _object: &'a GatedObject,
    ) -> BoxFuture<'a, Result<WriteClass, FeatureId>> {
        let class = classify_write(feature, before, after);
        let allowed = self.0.load(Ordering::SeqCst)
            || !matches!(class, WriteClass::Create | WriteClass::Expand);
        Box::pin(async move { if allowed { Ok(class) } else { Err(feature) } })
    }
}

/// The guardrail management routes over the real use cases and store of `pools`, behind the
/// management authentication of the caller (the admin sample rig). The registry holds the real
/// local driver `block_code_execution`; credentials are not used, so the secret store is a probe,
/// and the license decisions of a write are `gate`'s.
pub(crate) fn routes<Au, G>(pools: &PgPools, gate: G, auth: Au) -> Router
where
    Au: litellm_api_http::admin::extract::AdminAuthority,
    G: GuardrailWriteGate + 'static,
{
    let registry = Arc::new(
        StaticGuardrailRegistry::new()
            .register(
                &["block_code_execution"],
                Arc::new(
                    litellm_infra_guardrails_local::block_code::BlockCodeExecutionDriver::new(),
                ),
            )
            .unwrap(),
    );
    let runner = Arc::new(GuardrailRunner::new(
        Arc::clone(&registry) as Arc<dyn GuardrailRegistry>,
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(SystemClock),
    ));
    let admin = GuardrailAdmin::new(
        PgGuardrailAdmin::new(pools),
        AdminServices {
            registry: registry as Arc<dyn GuardrailRegistry>,
            drivers: Arc::new(ManifestDrivers),
            secrets: Arc::new(Secrets {
                refuse: AtomicBool::new(false),
            }),
            gate: Arc::new(gate),
            runner,
            models: RequestModels(Arc::new(RefusingModels)),
            ids: Arc::new(UlidGen),
            default_timeout: Duration::from_secs(5),
        },
    );
    router(GuardrailsApi {
        auth,
        admin: Arc::new(admin),
    })
}

struct Site {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    app: Router,
    a: FixtureIds,
    b: FixtureIds,
    licence: Arc<Licence>,
    secrets: Arc<Secrets>,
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
            application_name: "litellm-test-guardrails-api".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let registry = Arc::new(
            StaticGuardrailRegistry::new()
                .register(&[PLAIN], Arc::new(Probe(PLAIN)))
                .unwrap()
                .register(&[LICENSED], Arc::new(Probe(LICENSED)))
                .unwrap()
                .register(&[CEL_RULE], Arc::new(CelRuleDriver::new()))
                .unwrap(),
        );
        let licence = Arc::new(Licence(AtomicBool::new(true)));
        let secrets = Arc::new(Secrets {
            refuse: AtomicBool::new(false),
        });
        let runner = Arc::new(GuardrailRunner::new(
            Arc::clone(&registry) as Arc<dyn GuardrailRegistry>,
            Arc::new(LoopbackEgressProvider::new()),
            Arc::new(NoAlerts),
            Arc::new(NoopServiceMetrics),
            Arc::new(SystemClock),
        ));
        let admin = GuardrailAdmin::new(
            PgGuardrailAdmin::new(&pools),
            AdminServices {
                registry: Arc::clone(&registry) as Arc<dyn GuardrailRegistry>,
                drivers: Arc::new(ManifestDrivers),
                secrets: Arc::clone(&secrets) as Arc<dyn IntegrationSecrets>,
                gate: Arc::clone(&licence) as Arc<dyn GuardrailWriteGate>,
                runner,
                models: RequestModels(Arc::new(RefusingModels)),
                ids: Arc::new(UlidGen),
                default_timeout: Duration::from_secs(5),
            },
        );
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
        let app = router(GuardrailsApi {
            auth: super::admin_auth(TokenAuth(tokens.clone()), &tokens),
            admin: Arc::new(admin),
        });
        Site {
            _db: db,
            pool,
            pools,
            app,
            a,
            b,
            licence,
            secrets,
        }
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn call(
        &self,
        token: Option<&str>,
        method: &str,
        path: &str,
        body: Option<Value>,
        headers: &[(&str, &str)],
    ) -> (StatusCode, HeaderMap, Value) {
        let mut builder = Request::builder().method(method).uri(path);
        if let Some(token) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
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
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (parts.status, parts.headers, value)
    }

    async fn get(&self, token: &str, path: &str) -> (StatusCode, Value) {
        let (status, _, body) = self.call(Some(token), "GET", path, None, &[]).await;
        (status, body)
    }

    async fn post(&self, token: &str, path: &str, body: Value) -> (StatusCode, Value) {
        let (status, _, body) = self.call(Some(token), "POST", path, Some(body), &[]).await;
        (status, body)
    }

    async fn create(&self, token: &str, owner: Option<Ulid>, name: &str) -> (StatusCode, Value) {
        self.create_with(token, owner, name, PLAIN, json!({})).await
    }

    async fn create_with(
        &self,
        token: &str,
        owner: Option<Ulid>,
        name: &str,
        driver: &str,
        params: Value,
    ) -> (StatusCode, Value) {
        self.post(
            token,
            "/admin/v1/guardrails",
            json!({ "owner_org": owner.map(|o| o.to_string()), "name": name,
                    "driver": driver, "modes": ["pre_call"], "params": params }),
        )
        .await
    }

    async fn patch(&self, token: &str, id: &str, version: u64, body: Value) -> (StatusCode, Value) {
        let version = version.to_string();
        let (status, _, body) = self
            .call(
                Some(token),
                "PATCH",
                &format!("/admin/v1/guardrails/{id}"),
                Some(body),
                &[("if-match", &version)],
            )
            .await;
        (status, body)
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT revision AS "revision!" FROM config_revision WHERE org_id IS NULL"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

struct NoAlerts;

impl litellm_ports::alerting::OpsAlertWriter for NoAlerts {
    fn emit<'a>(
        &'a self,
        _a: &'a litellm_ports::alerting::OpsAlert,
    ) -> BoxFuture<'a, Result<(), litellm_ports::alerting::AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

fn id_of(body: &Value) -> String {
    body["id"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn org_admin_instance_goes_pending_and_global_approval_flips_it() {
    bounded(async {
        let site = Site::open("gr_admin_review").await;
        let (status, body) = site.create(ORG_A, Some(site.a.org), "mine").await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert_eq!(body["status"], "pending_review");
        let id = id_of(&body);

        let (status, _) = site.get(ORG_B, &format!("/admin/v1/guardrails/{id}")).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another organization cannot see it"
        );
        let (status, _) = site
            .post(
                ORG_A,
                &format!("/admin/v1/guardrails/{id}/approve"),
                json!({}),
            )
            .await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "an organization cannot approve itself"
        );
        let (status, _) = site
            .post(
                TEAM_A,
                &format!("/admin/v1/guardrails/{id}/approve"),
                json!({}),
            )
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, body) = site
            .post(
                PLATFORM,
                &format!("/admin/v1/guardrails/{id}/approve"),
                json!({}),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["status"], "active");
        let (status, _) = site
            .post(
                PLATFORM,
                &format!("/admin/v1/guardrails/{id}/approve"),
                json!({}),
            )
            .await;
        assert_eq!(
            status,
            StatusCode::CONFLICT,
            "only a pending instance is reviewed"
        );

        let version = body["version"].as_u64().unwrap();
        let (status, body) = site
            .patch(ORG_A, &id, version, json!({ "priority": 5 }))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["status"], "active",
            "a change that sends nothing out is not reviewed"
        );
        let version = body["version"].as_u64().unwrap();
        let (status, body) = site
            .patch(ORG_A, &id, version, json!({ "params": { "k": 1 } }))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["status"], "pending_review",
            "changed parameters are reviewed again"
        );
        let version = body["version"].as_u64().unwrap();

        let (status, body) = site
            .post(
                PLATFORM,
                &format!("/admin/v1/guardrails/{id}/reject"),
                json!({}),
            )
            .await;
        assert_eq!(
            (status, body["status"].as_str()),
            (StatusCode::OK, Some("rejected"))
        );
        let (status, _) = site
            .patch(ORG_A, &id, version, json!({ "priority": 1 }))
            .await;
        assert_eq!(
            status,
            StatusCode::PRECONDITION_FAILED,
            "a stale version is refused"
        );

        let (status, body) = site
            .create(PLATFORM, Some(site.a.org), "platform-made")
            .await;
        assert_eq!(
            (status, body["status"].as_str()),
            (StatusCode::CREATED, Some("active"))
        );
        let (status, _) = site.get(VIEWER, "/admin/v1/guardrails").await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = site.create(VIEWER, None, "viewer-made").await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, _) = site.create(ORG_A, None, "global-by-org").await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "an organization cannot write the gateway's rows"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn writes_are_validated_audited_and_published() {
    bounded(async {
        let site = Site::open("gr_admin_write").await;
        let before = site.global_revision().await;
        let (status, body) = site.create(PLATFORM, None, "global-one").await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert!(site.global_revision().await > before, "the data plane is told");
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE target_kind = 'guardrail' AND action = 'guardrail.create'"#
        )
        .fetch_one(&site.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1);

        for (driver, params, field) in [
            ("no_such_driver", json!({}), "driver"),
            (PLAIN, json!({ "reject": true }), "params.reject"),
            (PLAIN, json!({ "allow_insecure_http": true, "api_base": "http://x" }), ""),
        ] {
            let (status, body) = site
                .create_with(ORG_A, Some(site.a.org), "bad", driver, params)
                .await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{driver} {body}");
            if !field.is_empty() {
                assert_eq!(body["error"]["field"], field);
            }
        }
        let (status, _) = site.create(ORG_A, Some(site.a.org), "dup").await;
        assert_eq!(status, StatusCode::CREATED);
        let (status, _) = site.create(ORG_A, Some(site.a.org), "dup").await;
        assert_eq!(status, StatusCode::CONFLICT, "a name is taken once per owner");
        let (status, _) = site
            .post(
                ORG_A,
                "/admin/v1/guardrails",
                json!({ "owner_org": site.a.org.to_string(), "name": "x", "driver": PLAIN,
                        "modes": ["pre_call"], "api_base": "http://evil.example" }),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "an unknown field is refused");

        site.secrets.refuse.store(true, Ordering::SeqCst);
        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/guardrails",
                json!({ "owner_org": site.a.org.to_string(), "name": "unbound-credential",
                        "driver": PLAIN, "modes": ["pre_call"],
                        "credential_id": Ulid::new().to_string() }),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "credential_id");
        let details = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(details::text, ' '), '') AS "text!" FROM audit_log WHERE target_kind = 'guardrail'"#
        )
        .fetch_one(&site.pool)
        .await
        .unwrap();
        assert!(!details.contains(SECRET_PAYLOAD));
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_with_an_idempotency_key_replays_the_same_request_and_refuses_another() {
    bounded(async {
        let site = Site::open("gr_admin_idem").await;
        let draft = |name: &str| {
            json!({ "owner_org": site.a.org.to_string(), "name": name, "driver": PLAIN,
                    "modes": ["pre_call"], "params": {} })
        };
        let send = |name: &str, key: &str| {
            let body = draft(name);
            let key = key.to_owned();
            let site = &site;
            async move {
                site.call(
                    Some(ORG_A),
                    "POST",
                    "/admin/v1/guardrails",
                    Some(body),
                    &[("idempotency-key", key.as_str())],
                )
                .await
            }
        };
        let (status, headers, first) = send("idem-one", "key-1").await;
        assert_eq!(status, StatusCode::CREATED, "{first}");
        assert!(headers.get("idempotent-replayed").is_none());

        let (status, headers, again) = send("idem-one", "key-1").await;
        assert_eq!(status, StatusCode::OK, "{again}");
        assert_eq!(headers["idempotent-replayed"], "true");
        assert_eq!(id_of(&again), id_of(&first), "the replay answers the first row");

        let (status, headers, other) = send("idem-two", "key-1").await;
        assert_eq!(status, StatusCode::CONFLICT, "{other}");
        assert!(headers.get("idempotent-replayed").is_none());

        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE target_kind = 'guardrail' AND action = 'guardrail.create'"#
        )
        .fetch_one(&site.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1, "a replay or a refused key writes nothing");

        let (status, _, _) = site
            .call(
                Some(ORG_A),
                "POST",
                "/admin/v1/guardrails",
                Some(draft("idem-bad")),
                &[("idempotency-key", "")],
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn test_endpoint_does_not_bill_and_runs_the_draft_once() {
    bounded(async {
        let site = Site::open("gr_admin_trial").await;
        let draft = json!({ "owner_org": site.a.org.to_string(), "name": "draft",
                            "driver": PLAIN, "modes": ["pre_call"] });
        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/guardrails/test",
                json!({ "draft": draft, "mode": "pre_call", "texts": ["fine", "this is forbidden"] }),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["verdict"], "block");
        let (_, body) = site
            .post(
                ORG_A,
                "/admin/v1/guardrails/test",
                json!({ "draft": draft, "mode": "pre_call", "texts": ["fine"] }),
            )
            .await;
        assert_eq!(body["verdict"], "allow");
        assert!(body["cel_cost"].is_null(), "only a CEL draft has a cost estimate");
        let (status, _) = site
            .post(
                ORG_B,
                "/admin/v1/guardrails/test",
                json!({ "draft": draft, "mode": "pre_call", "texts": ["fine"] }),
            )
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "another organization cannot try this draft");
        let (status, _) = site
            .post(
                ORG_A,
                "/admin/v1/guardrails/test",
                json!({ "draft": draft, "mode": "during_call", "texts": ["fine"] }),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "a mode the draft lacks");
        let (operations, stored) = (
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
                .fetch_one(&site.pool)
                .await
                .unwrap(),
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM guardrail_configs"#)
                .fetch_one(&site.pool)
                .await
                .unwrap(),
        );
        assert_eq!((operations, stored), (0, 0), "a trial bills and stores nothing");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn driver_listing_matches_the_manifest_and_marks_p7_owned_entries() {
    bounded(async {
        let site = Site::open("gr_admin_drivers").await;
        let (status, body) = site.get(VIEWER, "/admin/v1/guardrail-drivers").await;
        assert_eq!(status, StatusCode::OK);
        let listed: Vec<&str> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["name"].as_str().unwrap())
            .collect();
        let manifest: Vec<&str> = DriverKind::ALL.iter().map(|k| k.name()).collect();
        assert_eq!(listed, manifest);
        let by_name = |name: &str| {
            body["data"]
                .as_array()
                .unwrap()
                .iter()
                .find(|d| d["name"] == name)
                .unwrap()
                .clone()
        };
        let plain = by_name(PLAIN);
        assert_eq!(plain["registered"], true);
        assert_eq!(plain["modes"], json!(["pre_call", "post_call"]));
        assert_eq!(
            by_name("mcp_jwt_signer")["registered"],
            false,
            "a P7 driver only holds its name"
        );
        assert_eq!(
            by_name(LICENSED)["license_feature"],
            "ent_guardrail.banned_keywords"
        );
        let (status, _) = site.get(TEAM_A, "/admin/v1/guardrail-drivers").await;
        assert_eq!(
            status,
            StatusCode::OK,
            "the listing is open to every signed-in caller"
        );
        let (status, _) = site
            .get("no-such-token", "/admin/v1/guardrail-drivers")
            .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn unlicensed_scoped_mount_writes_follow_check_write_create_expand_denied_narrow_delete_allowed()
 {
    bounded(async {
        let site = Site::open("gr_admin_mounts").await;
        let (_, body) = site.create(PLATFORM, Some(site.a.org), "mounted").await;
        let id = id_of(&body);
        let path = format!("/admin/v1/guardrails/{id}/mounts");
        let put = |token: &'static str, scopes: Value| {
            let site = &site;
            let path = path.clone();
            async move {
                let (status, _, body) = site
                    .call(
                        Some(token),
                        "PUT",
                        &path,
                        Some(json!({ "scopes": scopes })),
                        &[],
                    )
                    .await;
                (status, body)
            }
        };
        let org = json!({ "type": "org", "id": site.a.org.to_string() });
        let team = json!({ "type": "team", "id": site.a.team.to_string() });

        site.licence.0.store(false, Ordering::SeqCst);
        let (status, body) = put(ORG_A, json!([org.clone()])).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "an organization mount is core: {body}"
        );
        let (status, _) = put(ORG_A, json!([org.clone(), team.clone()])).await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "creating a team mount needs the license"
        );
        let (status, body) = put(ORG_A, json!([org.clone()])).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["scopes"].as_array().unwrap().len(),
            1,
            "the refused write left the mounts"
        );

        site.licence.0.store(true, Ordering::SeqCst);
        let (status, body) = put(ORG_A, json!([org.clone(), team.clone()])).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["scopes"].as_array().unwrap().len(), 2);

        site.licence.0.store(false, Ordering::SeqCst);
        let (status, body) = put(ORG_A, json!([org.clone()])).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "narrowing passes unlicensed: {body}"
        );
        let other = json!({ "type": "team", "id": site.b.team.to_string() });
        let (status, body) = put(ORG_A, json!([other])).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["code"], "foreign_entity");
        let (status, body) = put(
            ORG_A,
            json!([{ "type": "team", "id": Ulid::new().to_string() }]),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");

        let (status, _, _) = site
            .call(
                Some(ORG_A),
                "DELETE",
                &format!("/admin/v1/guardrails/{id}"),
                None,
                &[],
            )
            .await;
        assert_eq!(status, StatusCode::NO_CONTENT, "deleting passes unlicensed");
        let left = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM guardrail_mounts"#)
            .fetch_one(&site.pool)
            .await
            .unwrap();
        assert_eq!(left, 0, "the mounts go with the instance");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_licensed_driver_cannot_be_created_without_its_license() {
    bounded(async {
        let site = Site::open("gr_admin_license").await;
        site.licence.0.store(false, Ordering::SeqCst);
        let (status, body) = site
            .create_with(PLATFORM, None, "kw", LICENSED, json!({}))
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        site.licence.0.store(true, Ordering::SeqCst);
        let (status, _) = site
            .create_with(PLATFORM, None, "kw", LICENSED, json!({}))
            .await;
        assert_eq!(status, StatusCode::CREATED);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn test_endpoint_refuses_a_cel_draft_over_the_cost_limit_and_runs_a_cheap_one() {
    bounded(async {
        let site = Site::open("gr_admin_trial_cel_cost").await;
        let trial = |program: &str, max_cost: u64| {
            json!({
                "draft": {
                    "owner_org": site.a.org.to_string(),
                    "name": "cel-draft",
                    "driver": CEL_RULE,
                    "modes": ["pre_call"],
                    "params": { "program": program, "max_cost": max_cost },
                },
                "mode": "pre_call",
                "texts": ["has x in it"],
            })
        };
        let cheap = r#"{"action": input.texts.exists(t, t.contains("x")) ? "block" : "allow"}"#;
        let (status, body) = site
            .post(ORG_A, "/admin/v1/guardrails/test", trial(cheap, 1_000_000))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["verdict"], "block");
        assert!(
            body["cel_cost"].as_u64().is_some_and(|cost| cost > 0 && cost <= 1_000_000),
            "a CEL draft reports its compile-time cost estimate: {body}"
        );
        let heavy = r#"{"action": input.texts.all(a, input.texts.all(b, re.match("x+", a + b))) ? "block" : "allow"}"#;
        let (status, body) = site
            .post(ORG_A, "/admin/v1/guardrails/test", trial(heavy, 10_000_000))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "program");
        let (status, body) = site
            .post(ORG_A, "/admin/v1/guardrails/test", trial(cheap, 1))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_retired_legacy_driver_is_refused_with_a_code_that_names_the_replacement() {
    bounded(async {
        let site = Site::open("gr_admin_retired").await;
        for (driver, code) in [
            ("lakera", "driver_retired_use_lakera_v2"),
            ("noma", "driver_retired_use_noma_v2"),
            ("agent_365", "unknown_driver"),
            ("no_such_driver", "unknown_driver"),
        ] {
            let (status, body) = site
                .create_with(PLATFORM, None, "retired", driver, json!({}))
                .await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{driver} {body}");
            assert_eq!(body["error"]["code"], code, "{driver} {body}");
            assert_eq!(body["error"]["field"], "driver", "{driver}");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn management_authentication_takes_keys_and_sessions_with_the_csrf_rule() {
    bounded(async {
        let site = Site::open("guardrails_api_session_rules").await;
        super::assert_session_rules(
            &site.app,
            super::SessionRules {
                read: "/admin/v1/guardrails",
                write: "/admin/v1/guardrails",
                body: json!({ "owner_org": null, "name": "by-session", "driver": PLAIN,
                              "modes": ["pre_call"], "params": {} }),
                reader: VIEWER,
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

#[tokio::test]
async fn a_price_override_must_be_a_non_negative_price_for_a_metered_unit() {
    bounded(async {
        let site = Site::open("gr_admin_price_override").await;
        for (params, code) in [
            (
                json!({ "price_override": { "units": -0.01 } }),
                "price_override",
            ),
            (
                json!({ "price_override": { "units": "free" } }),
                "price_override",
            ),
            (json!({ "price_override": 1 }), "price_override"),
            (
                json!({ "price_override": { "units": 0.01 } }),
                "price_override_unit",
            ),
        ] {
            let (status, body) = site
                .create_with(PLATFORM, None, "priced", PLAIN, params.clone())
                .await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{params} {body}");
            assert_eq!(body["error"]["code"], code, "{params} {body}");
            assert_eq!(body["error"]["field"], "params.price_override", "{params}");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn delete_removes_the_guardrail_only_for_its_owner_and_audits_and_publishes() {
    bounded(async {
        let site = Site::open("gr_admin_delete").await;
        let (status, body) = site.create(ORG_A, Some(site.a.org), "doomed").await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let id = id_of(&body);
        let path = format!("/admin/v1/guardrails/{id}");

        let (status, _, _) = site.call(None, "DELETE", &path, None, &[]).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "no token deletes nothing");
        let (status, _, _) = site.call(Some(VIEWER), "DELETE", &path, None, &[]).await;
        assert_ne!(status, StatusCode::NO_CONTENT, "a viewer only reads");
        let (status, _, _) = site.call(Some(ORG_B), "DELETE", &path, None, &[]).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another organization cannot tell the row exists"
        );
        let (status, _) = site.get(ORG_A, &path).await;
        assert_eq!(status, StatusCode::OK, "the refused deletes left the row");

        let revision = site.global_revision().await;
        let (status, _, _) = site.call(Some(ORG_A), "DELETE", &path, None, &[]).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (status, _) = site.get(ORG_A, &path).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "the row is gone");
        let (status, _, _) = site.call(Some(ORG_A), "DELETE", &path, None, &[]).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "a second delete finds nothing");
        assert!(
            site.global_revision().await >= revision,
            "the revision never goes backwards"
        );
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE target_kind = 'guardrail' AND action = 'guardrail.delete'"#
        )
        .fetch_one(&site.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1, "one audit row for the one delete");

        let (status, _, _) = site
            .call(Some(ORG_A), "DELETE", "/admin/v1/guardrails/not-an-id", None, &[])
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "a malformed id is refused");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_guardrail_list_limit_of_zero_or_above_the_cap_is_refused_not_clamped() {
    bounded(async {
        let site = Site::open("guardrails_api_limit_cap").await;
        for limit in ["0", "201", "100000"] {
            let (status, body) = site
                .get(PLATFORM, &format!("/admin/v1/guardrails?limit={limit}"))
                .await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "limit={limit}");
            assert_eq!(body["error"]["field"], "limit", "limit={limit}");
        }
        let (status, _) = site.get(PLATFORM, "/admin/v1/guardrails?limit=200").await;
        assert_eq!(
            status,
            StatusCode::OK,
            "the cap itself is a valid page size"
        );
        site.close().await;
    })
    .await;
}
