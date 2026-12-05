//! The `/admin/v1` integration management routes (plan Task 18, design §8.22.6, §8.11.9) over
//! the real use cases, PostgreSQL store, config validator and test-send path. Callers are
//! authenticated by a token table that only maps a bearer token to an actor; what each actor
//! may see and change is decided by the code under test.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{HeaderMap, Request, StatusCode, header};
use base64::Engine;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_api_http::integrations::{IntegrationsApi, router};
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::{
    Actor, AdminServices, ConfigValidator, DeadLetterReplay, ExportRunError, ExportRunner,
    IntegrationAdmin, IntegrationSecrets, InternalConsumer, ReplayError, ReplayOutcome,
    SecretOpenError, TestSendServices, ensure_internal_consumer,
};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EventId, InstanceId, IntegrationId, OrgId, TeamId, UserId,
};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{
    EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{EgressConfig, EgressFactory};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::event_log::PgEventLog;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgIntegrations;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::ConfigScope;
use litellm_ports::integration::{
    ConfigSchemas, CursorRepo, DeliveryEntitlement, DlqEntry, DlqRepo, EventLogRepo,
    IntegrationRecord, IntegrationRepo, RangeQuery,
};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_test_suite::fake_destination::{
    Behavior, FakeDestination, FakeDestinationDriver, FakeRegistry,
};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use sqlx::PgPool;
use tower::ServiceExt;
use ulid::Ulid;
use zeroize::Zeroizing;

use crate::support::bounded;

const PLATFORM: &str = "tok-platform";
const ORG_A: &str = "tok-org-a";
const ORG_B: &str = "tok-org-b";
const TEAM_A: &str = "tok-team-a";
const ENDPOINT: &str = "https://hooks.example.com/ingest";
const ORIGIN: &str = "https://hooks.example.com";
const SECRET_TOKEN: &str = "AKIAIOSFODNN7EXAMPLE";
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
        _creds: &ApiCredentials,
        _ctx: &RequestContext,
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

struct Entitlement(AtomicBool);

impl DeliveryEntitlement for Entitlement {
    fn entitled(&self, _feature: FeatureId, _scope_key: &str) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

#[derive(Default)]
struct ProbeSecrets {
    calls: Mutex<Vec<&'static str>>,
    refuse: AtomicBool,
}

impl ProbeSecrets {
    fn take(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.calls.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn note(&self, call: &'static str) {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call);
    }
}

impl IntegrationSecrets for ProbeSecrets {
    fn authorize<'a>(
        &'a self,
        _rec: &'a IntegrationRecord,
    ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
        self.note("authorize");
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
        self.note("open");
        Box::pin(async {
            Ok(BTreeMap::from([(
                "token".to_owned(),
                SecretValue::new(SECRET_TOKEN),
            )]))
        })
    }
}

#[derive(Default)]
struct ExportProbe {
    started: Mutex<Vec<IntegrationId>>,
    refuse: AtomicBool,
}

impl ExportRunner for ExportProbe {
    fn run_now(&self, integration: IntegrationId) -> BoxFuture<'_, Result<(), ExportRunError>> {
        self.started
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(integration);
        let refused = self.refuse.load(Ordering::SeqCst);
        Box::pin(async move {
            if refused {
                Err(ExportRunError::NotScheduled)
            } else {
                Ok(())
            }
        })
    }
}

#[derive(Default)]
struct ReplayProbe(Mutex<Vec<(IntegrationId, u64)>>);

impl DeadLetterReplay for ReplayProbe {
    fn replay(
        &self,
        integration: IntegrationId,
        seq: u64,
    ) -> BoxFuture<'_, Result<ReplayOutcome, ReplayError>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((integration, seq));
        Box::pin(async {
            Ok(ReplayOutcome {
                content_expired: false,
            })
        })
    }
}

fn kek() -> KekId {
    KekId("kek-1".to_owned())
}

/// The license gate as the delivery side sees it.
struct GateEntitlement(Arc<dyn litellm_app::license::RuntimeGate>);

impl DeliveryEntitlement for GateEntitlement {
    fn entitled(&self, feature: FeatureId, scope_key: &str) -> bool {
        self.0.runtime(feature, scope_key) == litellm_app::license::RuntimeDecision::Allowed
    }
}

/// The integration routes over the real use cases, store, config validator and test-send path of
/// `pools`, behind the management authentication of the caller (the admin sample rig). The
/// destination of a delivery is a local webhook receiver, returned with the routes: the caller
/// keeps it alive and its `endpoint()` is where a sample integration delivers. Loopback is an
/// allowed egress target, as in the other tests of this module; secrets, exports and the replay
/// of a parked event are probes, and the license decisions are `gate`'s.
pub(crate) async fn routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    pools: &PgPools,
    gate: Arc<dyn litellm_app::license::RuntimeGate>,
    auth: Au,
) -> (Router, FakeDestination) {
    let egress = Arc::new(EgressFactory::new(
        Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
        EgressConfig {
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            request_timeout: Duration::from_secs(10),
        },
    ));
    let schemas = Arc::new(ManifestSchemas::load().unwrap());
    let entitlement = Arc::new(GateEntitlement(gate));
    let secrets = Arc::new(ProbeSecrets::default());
    let admin = IntegrationAdmin::new(
        PgIntegrations::new(pools),
        AdminServices {
            validator: ConfigValidator::new(schemas.clone(), egress.clone(), BTreeMap::new()),
            schemas,
            secrets: secrets.clone(),
            entitlement: entitlement.clone(),
            replay: Arc::new(ReplayProbe::default()),
            exports: Arc::new(ExportProbe::default()),
            clock: Arc::new(SystemClock),
            ids: Arc::new(UlidGen),
        },
        TestSendServices {
            drivers: Arc::new(FakeRegistry::new(FakeDestinationDriver::new(
                litellm_domain::integrations::BatchPolicy {
                    max_events: 512,
                    max_bytes: 4 * 1024 * 1024,
                    max_linger: Duration::ZERO,
                },
            ))),
            egress,
            secrets,
            entitlement,
            clock: Arc::new(SystemClock),
            ids: Arc::new(UlidGen),
            redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
        },
    );
    let destination = FakeDestination::start().await.unwrap();
    (
        router(IntegrationsApi {
            auth,
            admin: Arc::new(admin),
        }),
        destination,
    )
}

struct Site {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    store: PgIntegrations,
    app: Router,
    a: FixtureIds,
    b: FixtureIds,
    entitlement: Arc<Entitlement>,
    secrets: Arc<ProbeSecrets>,
    exports: Arc<ExportProbe>,
    replays: Arc<ReplayProbe>,
    fake: FakeDestination,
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
            application_name: "litellm-test-integrations-api".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let egress = Arc::new(EgressFactory::new(
            Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
            EgressConfig {
                allow_private: vec!["127.0.0.0/8".parse().unwrap()],
                request_timeout: Duration::from_secs(10),
            },
        ));
        let schemas = Arc::new(ManifestSchemas::load().unwrap());
        let entitlement = Arc::new(Entitlement(AtomicBool::new(true)));
        let secrets = Arc::new(ProbeSecrets::default());
        let exports = Arc::new(ExportProbe::default());
        let replays = Arc::new(ReplayProbe::default());
        let store = PgIntegrations::new(&pools);
        let admin = IntegrationAdmin::new(
            store.clone(),
            AdminServices {
                validator: ConfigValidator::new(schemas.clone(), egress.clone(), BTreeMap::new()),
                schemas,
                secrets: secrets.clone(),
                entitlement: entitlement.clone(),
                replay: replays.clone(),
                exports: exports.clone(),
                clock: Arc::new(SystemClock),
                ids: Arc::new(UlidGen),
            },
            TestSendServices {
                drivers: Arc::new(FakeRegistry::new(FakeDestinationDriver::new(
                    litellm_domain::integrations::BatchPolicy {
                        max_events: 512,
                        max_bytes: 4 * 1024 * 1024,
                        max_linger: Duration::ZERO,
                    },
                ))),
                egress,
                secrets: secrets.clone(),
                entitlement: entitlement.clone(),
                clock: Arc::new(SystemClock),
                ids: Arc::new(UlidGen),
                redactor: SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap(),
            },
        );
        let tokens = BTreeMap::from([
            (super::NOBODY.to_owned(), super::nobody()),
            (
                PLATFORM.to_owned(),
                actor(Role::PlatformAdmin, RoleScope::Platform),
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
        let app = router(IntegrationsApi {
            auth: super::admin_auth(TokenAuth(tokens.clone()), &tokens),
            admin: Arc::new(admin),
        });
        Site {
            _db: db,
            pool,
            pools,
            store,
            app,
            a,
            b,
            entitlement,
            secrets,
            exports,
            replays,
            fake: FakeDestination::start().await.unwrap(),
        }
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn org(&self, ids: &FixtureIds) -> OrgId {
        OrgId::new(ids.org)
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

    async fn create_in(&self, token: &str, scope: Value, name: &str) -> (StatusCode, Value) {
        self.post(
            token,
            "/admin/v1/integrations",
            json!({"scope": scope, "kind": "generic_api", "name": name,
                   "config": {"endpoint": ENDPOINT}}),
        )
        .await
    }

    async fn create_org(&self, token: &str, ids: &FixtureIds, name: &str) -> IntegrationId {
        let (status, body) = self
            .create_in(
                token,
                json!({"type": "org", "org_id": ids.org.to_string()}),
                name,
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        body["id"].as_str().unwrap().parse().unwrap()
    }

    async fn insert(&self, scope: IntegrationScope, name: &str, endpoint: &str) -> IntegrationId {
        let rec = IntegrationRecord {
            id: IntegrationId::new(Ulid::new()),
            kind: IntegrationKind::GenericApi,
            scope,
            name: name.to_owned(),
            enabled: true,
            config: json!({ "endpoint": endpoint }),
            credential_id: None,
            event_kinds: vec![],
            suppress_inherited: false,
            content: ContentMode::None,
            version: 1,
            created_by: "tests".to_owned(),
        };
        self.store.create(&rec).await.unwrap();
        rec.id
    }

    async fn events(&self, from: i64, to: i64, ids: &FixtureIds, with_key: bool) {
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, org_id, team_id, key_id, metadata)
             SELECT s, current_date, gen_random_uuid(), 'ops', $3::uuid, $4::uuid, $5::uuid,
                    jsonb_build_object('n', s)
               FROM generate_series($1::bigint, $2::bigint) s",
            from,
            to,
            to_uuid(ids.org),
            to_uuid(ids.team),
            with_key.then(|| to_uuid(ids.key))
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE event_log_watermark SET high = GREATEST(high, $1)",
            to
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn cursor(&self, id: IntegrationId, seq: i64, state: &str, failures: i32, breaker: &str) {
        sqlx::query!(
            "UPDATE integration_cursors
                SET cursor_seq = $2, state = $3, consecutive_failures = $4, breaker_state = $5,
                    last_error = CASE WHEN $4 > 0 THEN 'destination_unavailable' END
              WHERE integration_id = $1",
            to_uuid(id.ulid()),
            seq,
            state,
            failures,
            breaker
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn audit_text(&self) -> String {
        sqlx::query_scalar!(
            r#"SELECT COALESCE(string_agg(action || ' ' || actor_id || ' ' || details::text, ' '), '') AS "text!"
                 FROM audit_log"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn audit_actions(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
            action
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn park(&self, id: IntegrationId, seq: u64) {
        let entry = DlqEntry {
            event: IntegrationEvent {
                schema_version: 1,
                seq,
                event_id: EventId::new(Ulid::new()),
                kind: EventKind::Ops,
                org: Some(self.org(&self.a)),
                team: None,
                key: None,
                body: EventBody::Other(json!({})),
                content: None,
            },
            reason: "destination_rejected".to_owned(),
            attempts: 3,
            parked_at: Timestamp::now(),
            had_content: false,
        };
        DlqRepo::push(&self.store, id, &entry).await.unwrap();
    }
}

fn path(id: IntegrationId, suffix: &str) -> String {
    format!("/admin/v1/integrations/{id}{suffix}")
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

#[tokio::test]
async fn org_admin_manages_only_own_org_integrations() {
    bounded(async {
        let site = Site::open("itg_api_own_org").await;
        let own = site.create_org(ORG_A, &site.a, "own").await;
        let foreign = site.create_org(ORG_B, &site.b, "foreign").await;

        let (status, body) = site.get(ORG_A, "/admin/v1/integrations").await;
        assert_eq!(status, StatusCode::OK);
        let ids: Vec<&str> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec![own.to_string()]);

        let (status, body) = site.get(ORG_A, &path(foreign, "")).await;
        assert_eq!(
            (status, error_code(&body)),
            (StatusCode::NOT_FOUND, "not_found")
        );
        let (status, body) = site
            .create_in(
                ORG_A,
                json!({"type": "org", "org_id": site.b.org.to_string()}),
                "intrusion",
            )
            .await;
        assert_eq!(
            (status, error_code(&body)),
            (StatusCode::NOT_FOUND, "not_found"),
            "another organization's scope is as absent as a missing one"
        );
        let (status, _) = site
            .create_in(ORG_A, json!({"type": "global"}), "platform wide")
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, body) = site.get(PLATFORM, "/admin/v1/integrations").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["data"].as_array().unwrap().len(), 2);
        let (status, _, _) = site
            .call(None, "GET", "/admin/v1/integrations", None, &[])
            .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn team_scope_requires_scoped_callbacks_feature() {
    bounded(async {
        let site = Site::open("itg_api_scoped").await;
        let team = json!({"type": "team", "team_id": site.a.team.to_string()});
        let (status, created) = site.create_in(ORG_A, team.clone(), "team hook").await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        let id: IntegrationId = created["id"].as_str().unwrap().parse().unwrap();
        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": team, "kind": "generic_api", "name": "wide",
                       "config": {"endpoint": ENDPOINT}, "content": "full"}),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let wide: IntegrationId = body["id"].as_str().unwrap().parse().unwrap();

        site.entitlement.0.store(false, Ordering::SeqCst);
        let (status, body) = site.create_in(ORG_A, team, "denied").await;
        assert_eq!(
            (status, error_code(&body)),
            (StatusCode::FORBIDDEN, "license_required")
        );

        let (status, _, widened) = site
            .call(
                Some(ORG_A),
                "PATCH",
                &path(id, ""),
                Some(json!({"content": "full"})),
                &[("if-match", "1")],
            )
            .await;
        assert_eq!(
            (status, error_code(&widened)),
            (StatusCode::FORBIDDEN, "license_required"),
            "widening needs the license"
        );
        let (status, _, narrowed) = site
            .call(
                Some(ORG_A),
                "PATCH",
                &path(wide, ""),
                Some(json!({"content": "none"})),
                &[("if-match", "1")],
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{narrowed}");
        assert_eq!(narrowed["content"], "none");
        let (status, _, _) = site
            .call(Some(ORG_A), "DELETE", &path(id, ""), None, &[])
            .await;
        assert_eq!(
            status,
            StatusCode::NO_CONTENT,
            "delete never needs the license"
        );
        site.close().await;
    })
    .await;
}

async fn credential(site: &Site) -> CredentialId {
    PgKekStore::new(&site.pools)
        .initialize(&kek())
        .await
        .unwrap();
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let ring = KeyRing::from_material(
        kek(),
        SecretValue::new(base64::engine::general_purpose::STANDARD.encode(*material)),
    )
    .unwrap();
    let service = CredentialService::new(
        PgCredentialRepo::new(&site.pools),
        Arc::new(ring),
        Arc::new(PlaintextCache::new(Duration::from_secs(300), 100)),
    );
    service
        .create(
            ConfigScope::Org(site.org(&site.a)),
            None,
            "hook secret",
            CredentialKind::IntegrationSecret,
            format!(r#"{{"values":{{"token":"{SECRET_PAYLOAD}"}}}}"#).as_bytes(),
            vec![ORIGIN.to_owned()],
            &kek(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn secret_values_never_appear_in_any_response_or_audit_row() {
    bounded(async {
        let site = Site::open("itg_api_no_secrets").await;
        let cred = credential(&site).await;
        let (status, created) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": {"type": "org", "org_id": site.a.org.to_string()},
                       "kind": "generic_api", "name": "with secret",
                       "config": {"endpoint": ENDPOINT}, "credential_id": cred.to_string()}),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        let id: IntegrationId = created["id"].as_str().unwrap().parse().unwrap();
        let global = site
            .insert(IntegrationScope::Global, "echo", &site.fake.endpoint())
            .await;

        site.fake.set(Behavior::Reply(
            401,
            format!("bad token {SECRET_TOKEN}").into_bytes(),
        ));
        let mut seen = vec![created.to_string()];
        let (status, tested) = site.post(PLATFORM, &path(global, "/test"), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{tested}");
        assert_eq!(tested["delivered"], false);
        seen.push(tested.to_string());
        for (token, suffix) in [(ORG_A, ""), (ORG_A, "/status"), (ORG_A, "/dlq")] {
            let (status, body) = site.get(token, &path(id, suffix)).await;
            assert_eq!(status, StatusCode::OK, "{suffix}: {body}");
            seen.push(body.to_string());
        }
        let (_, listed) = site.get(ORG_A, "/admin/v1/integrations").await;
        seen.push(listed.to_string());
        let (status, _, patched) = site
            .call(
                Some(ORG_A),
                "PATCH",
                &path(id, ""),
                Some(json!({"name": "renamed"})),
                &[("if-match", "1")],
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        seen.push(patched.to_string());

        let audit = site.audit_text().await;
        assert!(
            audit.contains("integration"),
            "audit rows were written: {audit}"
        );
        for text in seen.iter().map(String::as_str).chain([audit.as_str()]) {
            for secret in [SECRET_TOKEN, SECRET_PAYLOAD] {
                assert!(!text.contains(secret), "{secret} leaked into {text}");
            }
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn unknown_kind_and_bad_config_are_422_with_schema_paths() {
    bounded(async {
        let site = Site::open("itg_api_422").await;
        let scope = json!({"type": "org", "org_id": site.a.org.to_string()});
        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": scope, "kind": "no_such_kind", "name": "x", "config": {}}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "kind");

        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": scope, "kind": "generic_api", "name": "x",
                       "config": {"endpoint": ENDPOINT, "log_format": "bogus"}}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "log_format");

        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": scope, "kind": "generic_api", "name": "x",
                       "config": {"endpoint": ENDPOINT, "headers": {"Authorization": "Bearer abc"}}}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "headers.Authorization");
        assert!(
            !body.to_string().contains("abc"),
            "the refused value is not echoed: {body}"
        );

        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": scope, "kind": "generic_api", "name": "x",
                       "config": {"endpoint": "http://hooks.example.com/ingest"}}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "endpoint");

        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": scope, "kind": "generic_api", "name": "x",
                       "config": {"endpoint": ENDPOINT}, "suppress_inherited": true}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "suppress_inherited");
        site.close().await;
    })
    .await;
}

struct Noop;

impl InternalConsumer for Noop {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn consumes(&self) -> &'static [EventKind] {
        &[EventKind::AdminAudit]
    }

    fn handle<'a>(
        &'a self,
        _batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), litellm_domain::integrations::DeliveryError>> {
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn an_internal_consumer_is_invisible_and_untouchable_through_the_admin_api() {
    bounded(async {
        let site = Site::open("itg_api_internal").await;
        let internal = ensure_internal_consumer(&site.store, &Noop).await.unwrap();
        let own = site.create_org(PLATFORM, &site.a, "own").await;

        let (status, body) = site.get(PLATFORM, "/admin/v1/integrations").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let ids: Vec<String> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        assert!(ids.contains(&own.to_string()));
        assert!(!ids.contains(&internal.to_string()), "{ids:?}");

        let (status, _) = site.get(PLATFORM, &path(internal, "")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        for (method, suffix) in [("DELETE", ""), ("POST", "/pause"), ("POST", "/resume")] {
            let (status, _, _) = site
                .call(
                    Some(PLATFORM),
                    method,
                    &path(internal, suffix),
                    Some(json!({})),
                    &[],
                )
                .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{method} {suffix}");
        }
        let (status, body) = site
            .post(
                PLATFORM,
                "/admin/v1/integrations",
                json!({"scope": {"type": "global"}, "kind": "internal", "name": "x",
                       "config": {"consumer": "noop"}}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "kind");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn rewind_beyond_retention_is_409() {
    bounded(async {
        let site = Site::open("itg_api_rewind").await;
        let id = site.create_org(ORG_A, &site.a, "rewind").await;
        site.events(1, 10, &site.a, false).await;
        sqlx::query!("DELETE FROM event_log WHERE seq < 5")
            .execute(&site.pool)
            .await
            .unwrap();
        site.cursor(id, 8, "active", 0, "closed").await;

        let (status, body) = site
            .post(ORG_A, &path(id, "/rewind"), json!({"to_seq": 2}))
            .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        let (_, state) = site.get(ORG_A, &path(id, "/status")).await;
        assert_eq!(state["cursor_seq"], 8, "a refused rewind moves nothing");

        let (status, body) = site
            .post(ORG_A, &path(id, "/rewind"), json!({"to_seq": 9}))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "to_seq");

        let (status, body) = site
            .post(ORG_A, &path(id, "/rewind"), json!({"to_seq": 5}))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (_, state) = site.get(ORG_A, &path(id, "/status")).await;
        assert_eq!(state["cursor_seq"], 5);
        assert_eq!(site.audit_actions("integration.rewind").await, 1);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn pause_stops_claims_and_resume_continues_from_cursor() {
    bounded(async {
        let site = Site::open("itg_api_pause").await;
        let id = site.create_org(ORG_A, &site.a, "pausable").await;
        site.cursor(id, 3, "stalled", 5, "open").await;
        let later = Timestamp::now() + Duration::from_secs(3600);
        let instance = InstanceId::new(Ulid::new());

        let (status, body) = site.post(ORG_A, &path(id, "/pause"), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["enabled"], false);
        assert!(
            CursorRepo::claim(&site.store, instance, 10, later)
                .await
                .unwrap()
                .is_empty(),
            "a paused destination is never claimed"
        );

        let (status, body) = site.post(ORG_A, &path(id, "/resume"), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["enabled"], true);
        let (_, state) = site.get(ORG_A, &path(id, "/status")).await;
        assert_eq!(state["state"], "active");
        assert_eq!(state["consecutive_failures"], 0);
        assert_eq!(state["breaker"], "closed");
        let claimed = CursorRepo::claim(&site.store, instance, 10, later)
            .await
            .unwrap();
        assert_eq!(claimed.len(), 1);
        assert_eq!(
            claimed[0].cursor_seq, 3,
            "delivery continues from the cursor"
        );
        assert_eq!(site.audit_actions("integration.pause").await, 1);
        assert_eq!(site.audit_actions("integration.resume").await, 1);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn status_reports_lag_and_breaker() {
    bounded(async {
        let site = Site::open("itg_api_status").await;
        let id = site.create_org(ORG_A, &site.a, "status").await;
        site.events(1, 10, &site.a, false).await;
        site.cursor(id, 3, "active", 4, "open").await;
        site.park(id, 2).await;
        site.park(id, 3).await;

        let (status, state) = site.get(ORG_A, &path(id, "/status")).await;
        assert_eq!(status, StatusCode::OK, "{state}");
        assert_eq!(state["cursor_seq"], 3);
        assert_eq!(state["watermark"], 10);
        assert_eq!(state["lag"], 7);
        assert_eq!(state["breaker"], "open");
        assert_eq!(state["consecutive_failures"], 4);
        assert_eq!(state["last_error"], "destination_unavailable");
        assert_eq!(state["dlq_depth"], 2);
        assert_eq!(state["state"], "active");
        site.close().await;
    })
    .await;
}

async fn seqs(log: &PgEventLog, scope: IntegrationScope) -> Vec<u64> {
    let query = RangeQuery {
        scope,
        kinds: Vec::new(),
        after_seq: 0,
        up_to_seq: 5,
        limit: 100,
    };
    log.read_range(&query)
        .await
        .unwrap()
        .iter()
        .map(|event| event.seq)
        .collect()
}

#[tokio::test]
async fn suppress_inherited_blocks_team_destination_for_that_key() {
    bounded(async {
        let site = Site::open("itg_api_suppress").await;
        site.events(1, 3, &site.a, true).await;
        site.events(4, 5, &site.a, false).await;
        let log = PgEventLog::new(&site.pools, Arc::new(SystemClock));
        let org = site.org(&site.a);
        let team = TeamId::new(site.a.team);
        let team_scope = || IntegrationScope::Team { org, team };
        let key_scope = || IntegrationScope::Key {
            org,
            team,
            key: ApiKeyId::new(site.a.key),
        };
        assert_eq!(seqs(&log, team_scope()).await, vec![1, 2, 3, 4, 5]);

        let (status, body) = site
            .post(
                ORG_A,
                "/admin/v1/integrations",
                json!({"scope": {"type": "key", "key_id": site.a.key.to_string()},
                       "kind": "generic_api", "name": "key only",
                       "config": {"endpoint": ENDPOINT}, "suppress_inherited": true}),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let id: IntegrationId = body["id"].as_str().unwrap().parse().unwrap();
        assert_eq!(
            seqs(&log, team_scope()).await,
            vec![4, 5],
            "the team destination no longer receives the key's events"
        );
        assert_eq!(seqs(&log, key_scope()).await, vec![1, 2, 3]);

        let (status, _) = site.post(ORG_A, &path(id, "/pause"), json!({})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            seqs(&log, team_scope()).await,
            vec![1, 2, 3, 4, 5],
            "a paused suppressing destination suppresses nothing"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn idempotency_key_replays_the_same_create() {
    bounded(async {
        let site = Site::open("itg_api_idem").await;
        let body = json!({"scope": {"type": "org", "org_id": site.a.org.to_string()},
                          "kind": "generic_api", "name": "once",
                          "config": {"endpoint": ENDPOINT}});
        let send = |body: Value| {
            let site = &site;
            async move {
                site.call(
                    Some(ORG_A),
                    "POST",
                    "/admin/v1/integrations",
                    Some(body),
                    &[("idempotency-key", "create-1")],
                )
                .await
            }
        };
        let (first, _, created) = send(body.clone()).await;
        assert_eq!(first, StatusCode::CREATED, "{created}");
        let (second, headers, replayed) = send(body.clone()).await;
        assert_eq!(second, StatusCode::OK, "{replayed}");
        assert_eq!(replayed["id"], created["id"]);
        assert_eq!(headers.get("idempotent-replayed").unwrap(), "true");
        let (_, listed) = site.get(ORG_A, "/admin/v1/integrations").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 1);

        let mut changed = body;
        changed["name"] = json!("different");
        let (status, _, refused) = send(changed).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{refused}");
        assert_eq!(error_code(&refused), "idempotency_key_mismatch");
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn kinds_endpoint_matches_the_manifest() {
    bounded(async {
        let site = Site::open("itg_api_kinds").await;
        let schemas = ManifestSchemas::load().unwrap();
        let (status, body) = site.get(ORG_A, "/admin/v1/integration-kinds").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let rows = body["data"].as_array().unwrap();
        let offered: Vec<IntegrationKind> = IntegrationKind::ALL
            .into_iter()
            .filter(|kind| *kind != IntegrationKind::Internal)
            .collect();
        assert_eq!(
            rows.len(),
            offered.len(),
            "internal consumers are not a kind a caller can create"
        );
        for (row, kind) in rows.iter().zip(offered) {
            assert_eq!(row["id"], kind.id());
            assert_eq!(row["aliases"], json!(kind.aliases()));
            assert_eq!(
                row["schema"],
                ConfigSchemas::schema(&schemas, kind).unwrap_or(Value::Null),
                "{}",
                kind.id()
            );
        }
        let (status, _, _) = site
            .call(None, "GET", "/admin/v1/integration-kinds", None, &[])
            .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn health_services_row_is_covered_by_the_test_endpoint() {
    bounded(async {
        let site = Site::open("itg_api_health").await;
        let (status, _) = site.get(PLATFORM, "/health/services").await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "the legacy path does not exist"
        );

        let id = site
            .insert(IntegrationScope::Global, "reachable", &site.fake.endpoint())
            .await;
        let (status, body) = site.post(PLATFORM, &path(id, "/test"), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["delivered"], true, "{body}");
        assert_eq!(body["status"], 200);
        assert_eq!(site.fake.received().len(), 1);

        site.fake.set(Behavior::Reply(503, b"down".to_vec()));
        let (_, body) = site.post(PLATFORM, &path(id, "/test"), json!({})).await;
        assert_eq!(body["delivered"], false);
        assert_eq!(body["status"], 503);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn test_send_authorizes_the_credential_before_opening_it() {
    bounded(async {
        let site = Site::open("itg_api_authorize_first").await;
        let id = site
            .insert(IntegrationScope::Global, "guarded", &site.fake.endpoint())
            .await;
        site.secrets.refuse.store(true, Ordering::SeqCst);
        site.secrets.take();

        let (status, body) = site.post(PLATFORM, &path(id, "/test"), json!({})).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["error"]["field"], "credential_id");
        assert_eq!(
            site.secrets.take(),
            vec!["authorize"],
            "a refused binding never reaches the secret"
        );
        assert!(site.fake.received().is_empty(), "nothing was sent");

        site.secrets.refuse.store(false, Ordering::SeqCst);
        let (status, body) = site.post(PLATFORM, &path(id, "/test"), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(site.secrets.take(), vec!["authorize", "open"]);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn dead_letters_list_replay_and_discard_stay_inside_the_org() {
    bounded(async {
        let site = Site::open("itg_api_dlq").await;
        let id = site.create_org(ORG_A, &site.a, "dlq").await;
        site.park(id, 7).await;

        let (status, body) = site.get(ORG_A, &path(id, "/dlq")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let rows = body["data"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["seq"], 7);
        assert_eq!(rows[0]["reason"], "destination_rejected");
        assert!(rows[0].get("event").is_none() && rows[0].get("content").is_none());

        let (status, _) = site
            .post(ORG_B, &path(id, "/dlq/7/replay"), json!({}))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = site
            .post(ORG_B, &path(id, "/dlq/7/discard"), json!({}))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(site.replays.0.lock().unwrap().is_empty());

        let (status, body) = site
            .post(ORG_A, &path(id, "/dlq/7/replay"), json!({}))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["replayed"], true);
        assert_eq!(*site.replays.0.lock().unwrap(), vec![(id, 7)]);
        let (status, _) = site
            .post(ORG_A, &path(id, "/dlq/7/discard"), json!({}))
            .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (_, body) = site.get(ORG_A, &path(id, "/dlq")).await;
        assert!(body["data"].as_array().unwrap().is_empty());
        assert_eq!(site.audit_actions("integration.dlq_replay").await, 1);
        assert_eq!(site.audit_actions("integration.dlq_discard").await, 1);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn export_runs_are_listed_by_visibility_and_started_through_the_runner() {
    bounded(async {
        let site = Site::open("itg_api_exports").await;
        let own = site.create_org(ORG_A, &site.a, "export a").await;
        let other = site.create_org(ORG_B, &site.b, "export b").await;
        for id in [own, other] {
            sqlx::query!(
                "INSERT INTO export_runs (integration_id, window_start, window_end, status, row_count)
                 VALUES ($1, now() - interval '2 hours', now() - interval '1 hour', 'succeeded', 12)",
                to_uuid(id.ulid())
            )
            .execute(&site.pool)
            .await
            .unwrap();
        }
        let listed = |body: &Value| -> Vec<String> {
            body["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["integration_id"].as_str().unwrap().to_owned())
                .collect()
        };
        let (status, body) = site.get(ORG_A, "/admin/v1/exports").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(listed(&body), vec![own.to_string()]);
        assert_eq!(body["data"][0]["rows"], 12);
        let (_, body) = site.get(PLATFORM, "/admin/v1/exports").await;
        assert_eq!(listed(&body).len(), 2);

        let run = |id: IntegrationId| format!("/admin/v1/exports/{id}/run");
        let (status, _) = site.post(ORG_B, &run(own), json!({})).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(site.exports.started.lock().unwrap().is_empty());
        let (status, _) = site.post(ORG_A, &run(own), json!({})).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(*site.exports.started.lock().unwrap(), vec![own]);
        site.exports.refuse.store(true, Ordering::SeqCst);
        let (status, body) = site.post(ORG_A, &run(own), json!({})).await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(site.audit_actions("integration.export_run").await, 1);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn logging_policy_is_scoped_to_its_owner() {
    bounded(async {
        let site = Site::open("itg_api_policy").await;
        let org = format!("/admin/v1/orgs/{}/logging-policy", site.a.org);
        let team = format!("/admin/v1/teams/{}/logging-policy", site.a.team);
        let key = format!("/admin/v1/keys/{}/logging-policy", site.a.key);
        let policy = json!({"content": "redacted", "retention_days": 7});

        for target in [&org, &team, &key] {
            let (status, _, body) = site
                .call(Some(ORG_A), "PUT", target, Some(policy.clone()), &[])
                .await;
            assert_eq!(status, StatusCode::OK, "{target}: {body}");
            let (status, body) = site.get(ORG_A, target).await;
            assert_eq!(status, StatusCode::OK, "{target}: {body}");
            assert_eq!(body["policy"]["content"], "redacted", "{target}");
            assert_eq!(body["policy"]["retention_days"], 7, "{target}");
            let (status, _) = site.get(ORG_B, target).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{target}");
            let (status, _, _) = site
                .call(Some(ORG_B), "PUT", target, Some(policy.clone()), &[])
                .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{target}");
        }
        let (status, _, body) = site
            .call(
                Some(ORG_A),
                "PUT",
                &org,
                Some(json!({"content": "everything"})),
                &[],
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let (status, _, _) = site
            .call(Some(ORG_A), "PUT", &org, Some(Value::Null), &[])
            .await;
        assert_eq!(status, StatusCode::OK, "null clears the policy");
        let (_, body) = site.get(ORG_A, &org).await;
        assert!(body["policy"].is_null());
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn plugin_consents_belong_to_their_org_and_name_platform_targets() {
    bounded(async {
        let site = Site::open("itg_api_consents").await;
        let platform = site
            .insert(
                IntegrationScope::Global,
                "platform sink",
                &site.fake.endpoint(),
            )
            .await;
        let private = site.create_org(ORG_A, &site.a, "private").await;
        let body = |target: IntegrationId, categories: Value| {
            json!({"org_id": site.a.org.to_string(), "target_kind": "integration",
                   "target_id": target.ulid().to_string(), "data_categories": categories})
        };
        let put = |token: &'static str, payload: Value| {
            let site = &site;
            async move {
                let (status, _, body) = site
                    .call(
                        Some(token),
                        "PUT",
                        "/admin/v1/plugin-consents",
                        Some(payload),
                        &[],
                    )
                    .await;
                (status, body)
            }
        };

        let (status, consent) = put(ORG_A, body(platform, json!(["content", "content"]))).await;
        assert_eq!(status, StatusCode::OK, "{consent}");
        assert_eq!(consent["data_categories"], json!(["content"]));
        let (status, _) = put(ORG_A, body(platform, json!([]))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) = put(ORG_A, body(platform, json!(["telepathy"]))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) = put(ORG_A, body(private, json!(["content"]))).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "only platform-level resources take a consent"
        );
        let (status, _) = put(ORG_B, body(platform, json!(["content"]))).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another org cannot consent for this one"
        );

        let (_, listed) = site.get(ORG_A, "/admin/v1/plugin-consents").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 1);
        let (_, listed) = site.get(ORG_B, "/admin/v1/plugin-consents").await;
        assert!(listed["data"].as_array().unwrap().is_empty());

        let one = format!(
            "/admin/v1/plugin-consents/{}/integration/{}",
            site.a.org,
            platform.ulid()
        );
        let (status, _, _) = site.call(Some(ORG_B), "DELETE", &one, None, &[]).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = site.call(Some(ORG_A), "DELETE", &one, None, &[]).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (_, listed) = site.get(ORG_A, "/admin/v1/plugin-consents").await;
        assert!(listed["data"].as_array().unwrap().is_empty());
        site.close().await;
    })
    .await;
}

struct Probe {
    name: &'static str,
    method: &'static str,
    suffix: &'static str,
    body: Option<Value>,
    headers: &'static [(&'static str, &'static str)],
}

fn probes() -> Vec<Probe> {
    let probe = |name, method, suffix, body: Option<Value>, headers| Probe {
        name,
        method,
        suffix,
        body,
        headers,
    };
    vec![
        probe("get", "GET", "", None, &[]),
        probe(
            "patch",
            "PATCH",
            "",
            Some(json!({"name": "renamed"})),
            &[("if-match", "1")],
        ),
        probe("status", "GET", "/status", None, &[]),
        probe("pause", "POST", "/pause", Some(json!({})), &[]),
        probe("resume", "POST", "/resume", Some(json!({})), &[]),
        probe("rewind", "POST", "/rewind", Some(json!({"to_seq": 0})), &[]),
        probe("test", "POST", "/test", Some(json!({})), &[]),
        probe("dlq", "GET", "/dlq", None, &[]),
        probe("replay", "POST", "/dlq/7/replay", Some(json!({})), &[]),
        probe("discard", "POST", "/dlq/7/discard", Some(json!({})), &[]),
        probe("delete", "DELETE", "", None, &[]),
    ]
}

#[tokio::test]
async fn another_orgs_integration_answers_exactly_like_a_missing_one() {
    bounded(async {
        let site = Site::open("itg_api_404_equality").await;
        let missing = IntegrationId::new(Ulid::new());
        let mut results: Vec<(String, Vec<(StatusCode, Value)>)> = Vec::new();
        for probe in probes() {
            let target = site
                .insert(
                    IntegrationScope::Org(site.org(&site.a)),
                    &format!("target {}", probe.name),
                    &site.fake.endpoint(),
                )
                .await;
            site.park(target, 7).await;
            let mut row = Vec::new();
            for (token, id) in [
                (ORG_B, target),
                (ORG_B, missing),
                (ORG_A, missing),
                (PLATFORM, missing),
            ] {
                let (status, _, body) = site
                    .call(
                        Some(token),
                        probe.method,
                        &path(id, probe.suffix),
                        probe.body.clone(),
                        probe.headers,
                    )
                    .await;
                row.push((status, body));
            }
            let (status, _, body) = site
                .call(
                    Some(ORG_A),
                    probe.method,
                    &format!("/admin/v1/integrations/not-an-id{}", probe.suffix),
                    probe.body.clone(),
                    probe.headers,
                )
                .await;
            row.push((status, body));
            let for_platform = site
                .insert(
                    IntegrationScope::Org(site.org(&site.a)),
                    &format!("platform target {}", probe.name),
                    &site.fake.endpoint(),
                )
                .await;
            site.park(for_platform, 7).await;
            for (token, id, who) in [
                (PLATFORM, for_platform, "the platform admin"),
                (ORG_A, target, "the owning org"),
            ] {
                let (status, _, body) = site
                    .call(
                        Some(token),
                        probe.method,
                        &path(id, probe.suffix),
                        probe.body.clone(),
                        probe.headers,
                    )
                    .await;
                assert!(
                    status != StatusCode::NOT_FOUND && status.as_u16() < 500,
                    "{}: {who} finds the row: {status} {body}",
                    probe.name
                );
            }
            results.push((probe.name.to_owned(), row));
        }
        for (name, row) in &results {
            let (first_status, first_body) = &row[0];
            assert_eq!(*first_status, StatusCode::NOT_FOUND, "{name}: {first_body}");
            for (n, (status, body)) in row.iter().enumerate() {
                assert_eq!(
                    (status, body),
                    (first_status, first_body),
                    "{name}: caller case {n} differs from another org's row"
                );
            }
        }
        assert_eq!(
            site.replays.0.lock().unwrap().len(),
            2,
            "only callers that found the row replayed"
        );

        let list_of = |token: &'static str| {
            let site = &site;
            async move { site.get(token, "/admin/v1/integrations").await }
        };
        let (_, listed) = list_of(ORG_B).await;
        assert!(
            listed["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| { row["scope"]["org_id"] == site.b.org.to_string() }),
            "{listed}"
        );

        let export = |token: &'static str, id: IntegrationId| {
            let site = &site;
            async move {
                site.post(token, &format!("/admin/v1/exports/{id}/run"), json!({}))
                    .await
            }
        };
        let foreign = site
            .insert(
                IntegrationScope::Org(site.org(&site.a)),
                "export",
                &site.fake.endpoint(),
            )
            .await;
        let other_org = export(ORG_B, foreign).await;
        assert_eq!(other_org, export(ORG_B, missing).await);
        assert_eq!(other_org, export(PLATFORM, missing).await);
        assert_eq!(other_org.0, StatusCode::NOT_FOUND);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn management_authentication_takes_keys_and_sessions_with_the_csrf_rule() {
    bounded(async {
        let site = Site::open("integrations_api_session_rules").await;
        super::assert_session_rules(
            &site.app,
            super::SessionRules {
                read: "/admin/v1/integrations",
                write: "/admin/v1/integrations",
                body: json!({"scope": {"type": "global"}, "kind": "generic_api",
                             "name": "by-session", "config": {"endpoint": ENDPOINT}}),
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

mod finops_exports;
mod team_callbacks;

#[tokio::test]
async fn an_integration_list_limit_of_zero_or_above_its_cap_is_refused_not_clamped() {
    bounded(async {
        let site = Site::open("itg_api_limit_cap").await;
        let id = site.create_org(ORG_A, &site.a, "limits").await;
        for (uri, cap) in [
            ("/admin/v1/integrations".to_owned(), 200),
            ("/admin/v1/exports".to_owned(), 200),
            (path(id, "/dlq"), 500),
        ] {
            for limit in [0, cap + 1] {
                let (status, body) = site.get(ORG_A, &format!("{uri}?limit={limit}")).await;
                assert_eq!(
                    status,
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "{uri} limit={limit}"
                );
                assert_eq!(error_code(&body), "invalid_limit", "{uri} limit={limit}");
            }
            let (status, body) = site.get(ORG_A, &format!("{uri}?limit={cap}")).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{uri}: the cap itself is valid: {body}"
            );
        }
        site.close().await;
    })
    .await;
}
