//! Server operations beyond CRUD (plan P7 Task 30): import, drafts, connection tests, health, pin,
//! the public listing flag and OpenAPI specs, over real PostgreSQL and real Redis with the real use
//! cases behind the real routes. The upstream is a recording probe (and, for the credential test,
//! the real connector probe over a recording connector).

use std::future::Future;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use base64::Engine;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::UlidGen;
use litellm_app::admin::Actor;
use litellm_app::integrations::CredentialRows;
use litellm_app::mcp::openapi_specs::OpenApiSpecService;
use litellm_app::mcp::server_credentials::{
    CredentialServerSecrets, SecretFailure, ServerSecret, ServerSecrets,
};
use litellm_app::mcp::server_ops::{
    ConnectorProbe, CredentialDraftTokens, CredentialIssue, DraftOAuthToken, ProbeCredentials,
    ProbeFailure, ProbeLimits, ProbeTarget, ServerOps, ServerOpsConfig, ServerOpsFlows,
    ServerProbe,
};
use litellm_app::mcp::servers::{ServerAdminError, ServerService, SigningKeyService};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::session::UpstreamRef;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::mcp_openapi_specs::PgOpenApiSpecRepo;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_user_directory::PgUpstreamOAuthClients;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_redis::{KeySpace, RedisMcpDrafts};
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::CredentialRow;
use litellm_ports::mcp::{
    CallContext, ConnectError, CredentialSource, ItemPage, McpServerRepo, NewUserCredential,
    OutboundHeaders, PutOutcome, ResolvedCredential, StoredUserCredential, ToolPage, ToolResume,
    UpstreamClient, UpstreamConnector, UpstreamCredentialStore, UpstreamError,
    UpstreamOAuthClients, UserCredentialError, UserCredentialKind, UserCredentialMeta,
};
use litellm_ports::mcp_server_ops::{
    DraftClientSecret, DraftOAuthClient, DraftStore, DraftStoreError,
};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, FetchedDocument};
use litellm_ports::sandbox::{
    BridgeEndpoint, EnsureRequest, EnsureResponse, InstanceInfo, RunnerError, SandboxRunner,
};
use litellm_ports::secrets::EnvelopeError;
use litellm_ports::secrets::{
    KekId, KekStore, SealedRecord, SecretError, SecretResolver, SubkeyPurpose, SubkeySource,
};
use litellm_ports::tenancy::AuditEntry;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

use super::admin::MasterOnly;
use crate::infra_redis::limiter::connect;

const CANARY: &str = "canary-header-value-7f3a";
const INSTANCE: &str = "instance-under-test";

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Ring;

impl SubkeySource for Ring {
    fn subkeys(&self, _: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        Ok(vec![Zeroizing::new([7_u8; 32])])
    }
}

/// What the probe saw and what it answers.
struct ProbeLog {
    calls: Mutex<Vec<(bool, Option<String>)>>,
    answer: Mutex<Result<Vec<ToolDef>, ProbeFailure>>,
}

#[derive(Clone)]
struct FakeProbe(Arc<ProbeLog>);

impl ServerProbe for FakeProbe {
    fn list_tools<'a>(
        &'a self,
        target: ProbeTarget<'a>,
    ) -> BoxFuture<'a, Result<Vec<ToolDef>, ProbeFailure>> {
        Box::pin(async move {
            let saved = matches!(target, ProbeTarget::Saved { .. });
            let url = match target {
                ProbeTarget::Unsaved(def) => def.url.as_ref().map(Url::to_string),
                ProbeTarget::Saved { row, .. } | ProbeTarget::Service(row) => {
                    row.def.url.as_ref().map(Url::to_string)
                }
            };
            lock(&self.0.calls).push((saved, url));
            lock(&self.0.answer).clone()
        })
    }

    fn runner_reachable(&self) -> BoxFuture<'_, bool> {
        Box::pin(async { true })
    }
}

fn echo_tool() -> ToolDef {
    ToolDef {
        name: "echo".to_owned(),
        description: Some("echoes".to_owned()),
        input_schema: json!({"type": "object"}),
        read_only: false,
    }
}

/// Keeps what was stored and for how long, over the real Redis store.
#[derive(Clone)]
struct RecordingDrafts {
    inner: Arc<RedisMcpDrafts>,
    ttls: Arc<Mutex<Vec<Duration>>>,
    blobs: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl DraftStore for RecordingDrafts {
    async fn put(&self, id: &str, sealed: Vec<u8>, ttl: Duration) -> Result<(), DraftStoreError> {
        lock(&self.ttls).push(ttl);
        lock(&self.blobs).push(sealed.clone());
        self.inner.put(id, sealed, ttl).await
    }

    async fn get(&self, id: &str) -> Result<Option<Vec<u8>>, DraftStoreError> {
        self.inner.get(id).await
    }

    async fn delete(&self, id: &str) -> Result<bool, DraftStoreError> {
        self.inner.delete(id).await
    }
}

type MigratedToken = (UserId, OrgId, McpServerId, String);

/// The per-user credential store as the draft promotion sees it: it records the token it is
/// handed and has nothing else to answer.
#[derive(Clone, Default)]
struct RecordedTokens(Arc<Mutex<Vec<MigratedToken>>>);

impl UpstreamCredentialStore for RecordedTokens {
    async fn get(
        &self,
        _: UserId,
        _: McpServerId,
        _: UserCredentialKind,
    ) -> Result<Option<StoredUserCredential>, UserCredentialError> {
        Ok(None)
    }

    async fn put(
        &self,
        credential: &NewUserCredential,
        _: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
        lock(&self.0).push((
            credential.user,
            credential.org,
            credential.server,
            credential.secret.expose().to_owned(),
        ));
        Ok(1)
    }

    async fn put_if_version(
        &self,
        _: &NewUserCredential,
        _: u64,
    ) -> Result<PutOutcome, UserCredentialError> {
        Ok(PutOutcome::Stale)
    }

    async fn delete(
        &self,
        _: UserId,
        _: McpServerId,
        _: UserCredentialKind,
        _: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        Ok(false)
    }

    async fn list_for_server(
        &self,
        _: McpServerId,
    ) -> Result<Vec<UserCredentialMeta>, UserCredentialError> {
        Ok(Vec::new())
    }

    async fn delete_for_org(&self, _: OrgId) -> Result<u64, UserCredentialError> {
        Ok(0)
    }
}

const KEK: &str = "kek-1";

type Sealing = CredentialService<PgCredentialRepo, KeyRing>;
type Tokens = CredentialDraftTokens<RecordedTokens, PgCredentialRepo, KeyRing, PgKekStore>;

fn kek() -> KekId {
    KekId(KEK.to_owned())
}

fn key_ring() -> KeyRing {
    key_ring_of(kek())
}

/// A key ring of fresh key material under `kek`.
fn key_ring_of(kek: KekId) -> KeyRing {
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    KeyRing::from_material(kek, SecretValue::new(encoded)).unwrap()
}

/// A document fetcher that records the scope it was asked under and refuses internal addresses
/// the way the real one does.
#[derive(Clone)]
struct FakeFetcher {
    scopes: Arc<Mutex<Vec<FetchScope>>>,
    body: Arc<Mutex<String>>,
}

impl DocumentFetcher for FakeFetcher {
    fn fetch<'a>(
        &'a self,
        scope: FetchScope,
        url: &'a Url,
        _max_bytes: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        Box::pin(async move {
            lock(&self.scopes).push(scope);
            if url.host_str() == Some("169.254.169.254") {
                return Err(FetchError::Refused);
            }
            Ok(FetchedDocument {
                content_type: None,
                data: Bytes::from(lock(&self.body).clone()),
            })
        })
    }
}

type Ops = ServerOps<PgMcpServerRepo, UlidGen, FakeProbe, RecordingDrafts, Ring, Tokens>;

struct World {
    app: Router,
    ops: Arc<Ops>,
    pool: PgPool,
    pools: PgPools,
    _db: TestDb,
    _redis: TestRedis,
    org_a: OrgId,
    org_b: OrgId,
    team_a: TeamId,
    admin: UserId,
    other: UserId,
    probe: Arc<ProbeLog>,
    ttls: Arc<Mutex<Vec<Duration>>>,
    blobs: Arc<Mutex<Vec<Vec<u8>>>>,
    tokens: RecordedTokens,
    sealing: Arc<Sealing>,
    fetcher: FakeFetcher,
    drafts: RecordingDrafts,
    /// The credential rows the signing key routes open, as the snapshot would hold them.
    rows: SharedRows,
}

const SPEC: &str = r##"
openapi: 3.0.3
info: {title: pets, version: "1"}
paths:
  /pets/{id}:
    get:
      operationId: getPet
      summary: One pet
      parameters:
        - {name: id, in: path, required: true, schema: {type: string}}
    put:
      operationId: putPet
      requestBody:
        content:
          application/json:
            schema: {$ref: "#/components/schemas/Pet"}
components:
  schemas:
    Pet:
      type: object
      properties: {name: {type: string}}
"##;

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
        application_name: "litellm-test-mcp-server-ops".to_owned(),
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
    let mut users = Vec::new();
    for email in ["admin@example.test", "other@example.test"] {
        let id = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, $2)",
            litellm_infra_postgres::ids::to_uuid(id.ulid()),
            email
        )
        .execute(&pool)
        .await
        .unwrap();
        users.push(id);
    }
    let redis = TestRedis::new(case).unwrap();
    let client = connect(&redis).await;
    let ttls = Arc::new(Mutex::new(Vec::new()));
    let blobs = Arc::new(Mutex::new(Vec::new()));
    let drafts = RecordingDrafts {
        inner: Arc::new(RedisMcpDrafts::new(client, KeySpace::new(redis.prefix()))),
        ttls: ttls.clone(),
        blobs: blobs.clone(),
    };
    let probe = Arc::new(ProbeLog {
        calls: Mutex::new(Vec::new()),
        answer: Mutex::new(Ok(vec![echo_tool()])),
    });
    PgKekStore::new(&pools).initialize(&kek()).await.unwrap();
    let sealing = Arc::new(CredentialService::new(
        PgCredentialRepo::new(&pools),
        key_ring(),
        Arc::new(PlaintextCache::new(Duration::from_secs(60), 16)),
    ));
    let tokens = RecordedTokens::default();
    let ops = Arc::new(ServerOps::new(
        PgMcpServerRepo::new(&pools),
        UlidGen,
        FakeProbe(probe.clone()),
        drafts.clone(),
        Ring,
        CredentialDraftTokens::new(
            tokens.clone(),
            Arc::clone(&sealing),
            PgKekStore::new(&pools),
        ),
        ServerOpsConfig {
            instance: INSTANCE.to_owned(),
            health_min_interval: Duration::from_secs(60),
            import_max: 10,
        },
    ));
    let fetcher = FakeFetcher {
        scopes: Arc::new(Mutex::new(Vec::new())),
        body: Arc::new(Mutex::new(SPEC.to_owned())),
    };
    let specs = Arc::new(OpenApiSpecService::new(
        PgOpenApiSpecRepo::new(&pools),
        fetcher.clone(),
        UlidGen,
        1024 * 1024,
    ));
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
    let auth = MasterOnly(proxies);
    let rows = SharedRows::default();
    let signing_keys = Arc::new(SigningKeyService::new(
        PgMcpServerRepo::new(&pools),
        CredentialServerSecrets::new(Arc::clone(&sealing), NoReferences, rows.clone()),
        UlidGen,
        JWKS_CACHE,
    ));
    let app = litellm_api_http::admin::mcp_servers::router(
        auth.clone(),
        Arc::new(ServerService::new(PgMcpServerRepo::new(&pools), UlidGen)),
        edge.clone(),
    )
    .merge(litellm_api_http::admin::mcp_servers::signing_keys_router(
        auth.clone(),
        signing_keys,
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_server_ops::router(
        auth.clone(),
        ops.clone(),
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_server_ops::rest_test_router(
        auth.clone(),
        ops.clone(),
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_server_ops::specs_router(
        auth, specs, edge,
    ));
    World {
        app,
        ops,
        pool,
        pools,
        _db: db,
        _redis: redis,
        org_a: orgs[0],
        org_b: orgs[1],
        team_a,
        admin: users[0],
        other: users[1],
        probe,
        ttls,
        blobs,
        tokens,
        sealing,
        fetcher,
        drafts,
        rows,
    }
}

/// The server routes of the management API over the services of `base`: the registration and
/// review of servers, their operations (import, tests, pins, drafts) and the OpenAPI
/// specifications. The upstream is a probe that lists one tool, and the specification host is a
/// fetcher that serves `SPEC`.
pub(crate) fn routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    base: &crate::http_identity::Base,
    auth: Au,
    edge: PublicEdge,
    signing: &SampleSigning,
) -> Router {
    let probe = Arc::new(ProbeLog {
        calls: Mutex::new(Vec::new()),
        answer: Mutex::new(Ok(vec![echo_tool()])),
    });
    let drafts = RecordingDrafts {
        inner: Arc::new(RedisMcpDrafts::new(
            base.client.clone(),
            KeySpace::new(base.redis.prefix()),
        )),
        ttls: Arc::default(),
        blobs: Arc::default(),
    };
    let sealing = Arc::new(CredentialService::new(
        PgCredentialRepo::new(&base.pools),
        key_ring(),
        Arc::new(PlaintextCache::new(Duration::from_secs(60), 16)),
    ));
    let ops = Arc::new(ServerOps::new(
        PgMcpServerRepo::new(&base.pools),
        UlidGen,
        FakeProbe(probe),
        drafts,
        Ring,
        CredentialDraftTokens::new(
            RecordedTokens::default(),
            sealing,
            PgKekStore::new(&base.pools),
        ),
        ServerOpsConfig {
            instance: INSTANCE.to_owned(),
            health_min_interval: Duration::from_secs(60),
            import_max: 10,
        },
    ));
    let specs = Arc::new(OpenApiSpecService::new(
        PgOpenApiSpecRepo::new(&base.pools),
        FakeFetcher {
            scopes: Arc::default(),
            body: Arc::new(Mutex::new(SPEC.to_owned())),
        },
        UlidGen,
        1024 * 1024,
    ));
    let signing_keys = Arc::new(SigningKeyService::new(
        PgMcpServerRepo::new(&base.pools),
        CredentialServerSecrets::new(
            Arc::clone(&signing.sealing),
            NoReferences,
            signing.rows.clone(),
        ),
        UlidGen,
        JWKS_CACHE,
    ));
    litellm_api_http::admin::mcp_servers::router(
        auth.clone(),
        Arc::new(ServerService::new(
            PgMcpServerRepo::new(&base.pools),
            UlidGen,
        )),
        edge.clone(),
    )
    .merge(litellm_api_http::admin::mcp_servers::signing_keys_router(
        auth.clone(),
        signing_keys,
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_server_ops::router(
        auth.clone(),
        ops.clone(),
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_server_ops::draft_oauth_router(
        auth.clone(),
        ops.clone(),
        draft_relay(ops, base.org, &base.pools),
        edge.clone(),
    ))
    .merge(litellm_api_http::admin::mcp_server_ops::specs_router(
        auth, specs, edge,
    ))
}

/// The draft OAuth relay of the relay tests.
type DraftRelay = litellm_app::mcp::draft_oauth::DraftOAuth<
    litellm_app::mcp::draft_oauth::OpsDrafts<Ops>,
    crate::app::mcp::draft_oauth::Upstream,
    crate::app::oauth::support::MemFlows,
    crate::app::mcp::draft_oauth::Lock,
    crate::app::mcp::draft_oauth::Users,
    crate::app::mcp::draft_oauth::Actors,
    litellm_app::oauth::SharedKeys,
>;

/// The draft OAuth relay over the server operations `ops` and its drafts: the real use case over
/// the fake upstream authorization server, flow store, lock and users of the relay tests, every
/// user a member of `org`.
fn draft_relay(ops: Arc<Ops>, org: OrgId, pools: &PgPools) -> Arc<DraftRelay> {
    let base = url::Url::parse("https://gw.example.com").unwrap();
    Arc::new(litellm_app::mcp::draft_oauth::DraftOAuth::new(
        litellm_app::mcp::draft_oauth::OpsDrafts(ops),
        crate::app::mcp::draft_oauth::Upstream::default(),
        crate::app::oauth::support::MemFlows::default(),
        crate::app::mcp::draft_oauth::Lock::default(),
        crate::app::mcp::draft_oauth::Users { org },
        crate::app::mcp::draft_oauth::Actors,
        crate::app::oauth::support::shared_keys(),
        Arc::new(litellm_api_http::admin::mcp_servers::draft_definition),
        Arc::new(crate::app::oauth::support::TestClock::new()),
        Arc::new(
            litellm_app::oauth::OAuthConfig::new(
                base.clone(),
                litellm_domain::oauth::redirect::RedirectPolicy {
                    gateway_origin: base,
                    trusted_https: Vec::new(),
                    native_callbacks: Vec::new(),
                },
            )
            .with_console_served(true),
        ),
        litellm_app::mcp::draft_oauth::DraftOAuthConfig {
            ephemeral_ttl: Duration::from_secs(600),
            state_ttl: Duration::from_secs(600),
            lock_ttl: Duration::from_secs(5),
            lock_poll: Duration::from_millis(10),
        },
        Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(pools)),
    ))
}

fn server(name: &str, org: Option<OrgId>, url: &str) -> Value {
    json!({
        "owner_org": org.map(|org| org.to_string()),
        "name": name,
        "transport": "http",
        "url": url,
        "auth": {"kind": "none"},
        "static_headers": {"x-team": CANARY},
        "default_cost_per_query": "0",
    })
}

impl World {
    async fn call_as(
        &self,
        method: &str,
        path: &str,
        actor: &str,
        user: UserId,
        extra: &[(&str, String)],
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header("host", "gateway.test")
            .header("x-actor", actor)
            .header("x-user", user.to_string());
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
        self.call_as(method, path, actor, self.admin, &[], body)
            .await
    }

    fn org_admin(&self, org: OrgId) -> String {
        format!("org:{org}")
    }

    fn actor(&self, role: Role, scope: RoleScope, user: UserId) -> Actor {
        Actor {
            subject: Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant { role, scope }],
            },
            audit_id: "suite".to_owned(),
        }
    }

    async fn add_server(&self, name: &str, auth: Value) -> String {
        let mut body = server(name, None, "https://mcp.example.com/mcp");
        body["auth"] = auth;
        let (status, reply) = self
            .call("POST", "/admin/v1/mcp-servers", "platform", Some(body))
            .await;
        assert_eq!(status, StatusCode::CREATED, "{reply}");
        reply["id"].as_str().unwrap().to_owned()
    }

    async fn audit_actions(&self) -> Vec<String> {
        sqlx::query_scalar!("SELECT action FROM audit_log ORDER BY id")
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }

    /// A credential row of `kind` owned by `org`, or by `user` inside it. The write path of a
    /// server reads only the kind and the owners, so the sealed bytes are placeholders.
    async fn credential_row(&self, kind: &str, org: Option<OrgId>, user: Option<UserId>) -> String {
        let id = CredentialId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO credentials
               (id, owner_org, owner_user_id, name, credential_kind, ciphertext, wrapped_dek,
                kek_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            litellm_infra_postgres::ids::to_uuid(id.ulid()),
            org.map(|org| litellm_infra_postgres::ids::to_uuid(org.ulid())),
            user.map(|user| litellm_infra_postgres::ids::to_uuid(user.ulid())),
            format!("{kind}-{id}"),
            kind,
            b"sealed".as_slice(),
            b"wrapped".as_slice(),
            "kek-1"
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id.to_string()
    }

    async fn server_total(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_servers"#)
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn static_server(name: &str, org: Option<OrgId>, credential: &str) -> Value {
    let mut body = server(name, org, "https://mcp.example.com/mcp");
    body["auth"] = json!({"kind": "static", "scheme": "bearer", "header_name": null});
    body["credential_id"] = json!(credential);
    body
}

fn client_credentials_server(
    name: &str,
    org: Option<OrgId>,
    method: &str,
    client: Option<Value>,
) -> Value {
    let mut body = server(name, org, "https://mcp.example.com/mcp");
    body["auth"] = json!({"kind": "oauth2_client_credentials",
                          "token_url": "https://idp.example.com/token", "scopes": [],
                          "audience": null, "resource": null, "token_endpoint_auth": method});
    if let Some(client) = client {
        body["oauth_client"] = client;
    }
    body
}

#[tokio::test(flavor = "multi_thread")]
async fn a_private_key_jwt_or_none_server_links_a_client_whose_key_is_a_usable_same_owner_key() {
    let w = world("http_mcp_server_linked_client").await;
    let key = w
        .credential_row("oauth_private_key", Some(w.org_a), None)
        .await;
    let other_org_key = w
        .credential_row("oauth_private_key", Some(w.org_b), None)
        .await;
    let secret = w
        .credential_row("oauth_client_credentials", Some(w.org_a), None)
        .await;
    let api_key = w.credential_row("api_key", Some(w.org_a), None).await;
    let org_admin = w.org_admin(w.org_a);
    let create = |body: Value| {
        let (w, actor) = (&w, org_admin.clone());
        async move {
            w.call("POST", "/admin/v1/mcp-servers", &actor, Some(body))
                .await
        }
    };

    let (status, created) = create(client_credentials_server(
        "signed",
        Some(w.org_a),
        "private_key_jwt",
        Some(json!({"client_id": "signed-client", "credential_id": key})),
    ))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["linked_client_id"], "signed-client");
    let id = created["id"].as_str().unwrap().to_owned();
    let server_uuid =
        litellm_infra_postgres::ids::to_uuid(id.parse::<McpServerId>().unwrap().ulid());
    let linked = sqlx::query!(
        "SELECT c.client_id, c.token_endpoint_auth_method, c.credential_id
           FROM mcp_servers s JOIN mcp_oauth_clients c ON c.id = s.oauth_client_id
          WHERE s.id = $1",
        server_uuid
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(linked.client_id, "signed-client");
    assert_eq!(linked.token_endpoint_auth_method, "private_key_jwt");
    assert_eq!(
        linked.credential_id,
        Some(litellm_infra_postgres::ids::to_uuid(
            key.parse::<CredentialId>().unwrap().ulid()
        ))
    );
    let details = sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = 'mcp_server.create' AND target_id = $1",
        id
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(details["linked_client"]["client_id"], "signed-client");
    assert_eq!(details["linked_client"]["credential_id"], key.as_str());
    let (status, public) = create(client_credentials_server(
        "public",
        Some(w.org_a),
        "none",
        Some(json!({"client_id": "public-client"})),
    ))
    .await;
    assert_eq!(status, StatusCode::CREATED, "{public}");
    assert_eq!(public["linked_client_id"], "public-client");

    // Another organization's key reads as unavailable, like any credential the caller cannot use.
    let (status, reply) = create(client_credentials_server(
        "foreign_key",
        Some(w.org_a),
        "private_key_jwt",
        Some(json!({"client_id": "c", "credential_id": other_org_key})),
    ))
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "credential_unavailable");
    for (name, body, reason) in [
        (
            "unlinked",
            client_credentials_server("unlinked", Some(w.org_a), "private_key_jwt", None),
            "needs a linked client",
        ),
        (
            "unlinked_public",
            client_credentials_server("unlinked_public", Some(w.org_a), "none", None),
            "needs a linked client",
        ),
        (
            "keyless",
            client_credentials_server(
                "keyless",
                Some(w.org_a),
                "private_key_jwt",
                Some(json!({"client_id": "c"})),
            ),
            "needs an oauth_private_key credential",
        ),
        (
            "secret_as_key",
            client_credentials_server(
                "secret_as_key",
                Some(w.org_a),
                "private_key_jwt",
                Some(json!({"client_id": "c", "credential_id": secret})),
            ),
            "is not oauth_private_key",
        ),
        (
            "public_with_key",
            client_credentials_server(
                "public_with_key",
                Some(w.org_a),
                "none",
                Some(json!({"client_id": "c", "credential_id": key})),
            ),
            "takes no credential",
        ),
        (
            "static_with_client",
            {
                let mut body = static_server("static_with_client", Some(w.org_a), &api_key);
                body["oauth_client"] = json!({"client_id": "c"});
                body
            },
            "takes a linked client",
        ),
    ] {
        let (status, reply) = create(body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{name}: {reply}");
        assert_eq!(reply["error"]["code"], "invalid_server", "{name}");
        assert!(
            reply["error"]["details"]["reason"]
                .as_str()
                .unwrap()
                .contains(reason),
            "{name}: {reply}"
        );
    }
    let (status, reply) = create(client_credentials_server(
        "empty_client_id",
        Some(w.org_a),
        "none",
        Some(json!({"client_id": " "})),
    ))
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(
        w.server_total().await,
        2,
        "no refused write stored a server"
    );

    // An update that moves the server to a client secret drops the linked client with the auth.
    let (status, moved) = w
        .call_as(
            "PUT",
            &format!("/admin/v1/mcp-servers/{id}"),
            &org_admin,
            w.admin,
            &[("if-match", created["version"].to_string())],
            Some({
                let mut body =
                    client_credentials_server("signed", Some(w.org_a), "client_secret_basic", None);
                body["credential_id"] = json!(secret);
                body
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{moved}");
    assert_eq!(moved["linked_client_id"], Value::Null);
    let clients = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM mcp_oauth_clients WHERE server_id = $1"#,
        server_uuid
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(clients, 0);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn import_is_one_transaction_with_per_item_results_and_rolls_back_on_failure() {
    let w = world("http_mcp_ops_import").await;
    w.add_server("taken", json!({"kind": "none"})).await;
    let url = "https://mcp.example.com/mcp";
    let batch = json!({"servers": [
        server("fresh_one", None, url),
        server("fresh_two", None, url),
        server("taken", None, url),
    ]});
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(batch),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["committed"], false);
    assert_eq!(reply["results"][2]["error"]["code"], "name_taken");
    assert_eq!(reply["results"][0]["error"]["code"], "not_applied");
    let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_servers"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(count, 1, "the failed import wrote nothing");

    // An invalid entry is reported by index and nothing is written either.
    let mut bad = server("bad_one", None, url);
    bad["url"] = json!("ftp://x.example.com");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(json!({"servers": [server("ok_one", None, url), bad]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["results"][1]["error"]["code"], "invalid_server");

    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(json!({"servers": [
                server("fresh_one", None, url),
                server("fresh_two", None, url),
            ]})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    assert_eq!(reply["committed"], true);
    assert_eq!(reply["results"][0]["status"], "created");
    let imported = w
        .audit_actions()
        .await
        .iter()
        .filter(|a| *a == "mcp_server.import")
        .count();
    assert_eq!(imported, 2, "each imported server is audited");
    // An organization administrator cannot import into the global scope.
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            &w.org_admin(w.org_a),
            Some(json!({"servers": [server("g", None, url)]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    w.close().await;
}

/// Coordinator ruling 108 of 2026-12-06: every imported server and every saved draft states its
/// default per-call price; an item without one refuses the whole request naming the field and
/// writes nothing, and a stated price becomes the server's `*` price row.
#[tokio::test(flavor = "multi_thread")]
async fn an_import_item_without_a_default_price_is_refused_naming_the_field() {
    let w = world("http_mcp_ops_import_price").await;
    let url = "https://mcp.example.com/mcp";
    let mut unpriced = server("unpriced", None, url);
    unpriced
        .as_object_mut()
        .unwrap()
        .remove("default_cost_per_query");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(json!({"servers": [server("priced", None, url), unpriced.clone()]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "invalid_server_settings");
    assert_eq!(reply["error"]["details"]["field"], "default_cost_per_query");
    let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_servers"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(count, 0, "the refused import wrote nothing");

    // A draft saves only with a stated price.
    let (status, draft) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-drafts",
            "platform",
            Some(unpriced.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{draft}");
    let save = format!(
        "/admin/v1/mcp-server-drafts/{}/save",
        draft["id"].as_str().unwrap()
    );
    let (status, reply) = w.call("POST", &save, "platform", Some(unpriced)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["details"]["field"], "default_cost_per_query");

    let mut priced = server("priced", None, url);
    priced["default_cost_per_query"] = json!("0.02");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(json!({"servers": [priced]})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let stated: Vec<String> = sqlx::query_scalar!(
        r#"SELECT p.unit_price::text AS "price!" FROM mcp_tool_prices p
             JOIN mcp_servers s ON s.id = p.server_id
            WHERE s.name = 'priced' AND p.tool_name = '*'"#
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert_eq!(stated, ["0.02"]);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn draft_is_creator_only_expires_in_5_minutes_and_never_visible_to_principals() {
    let w = world("http_mcp_ops_draft").await;
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-drafts",
            "platform",
            Some(server("drafted", None, "https://mcp.example.com/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    assert_eq!(reply["expires_in_secs"], 300);
    let id = reply["id"].as_str().unwrap().to_owned();
    assert_eq!(*lock(&w.ttls), vec![Duration::from_secs(300)]);
    // At rest the draft is sealed: the header value is nowhere in what Redis holds.
    assert!(
        lock(&w.blobs)
            .iter()
            .all(|blob| !String::from_utf8_lossy(blob).contains(CANARY))
    );
    let path = format!("/admin/v1/mcp-server-drafts/{id}");
    let (status, shown) = w.call("GET", &path, "platform", None).await;
    assert_eq!(status, StatusCode::OK, "{shown}");
    assert!(
        !shown.to_string().contains(CANARY),
        "header values stay hidden"
    );
    assert_eq!(shown["server"]["static_headers"], json!(["x-team"]));
    // Another administrator, even one with the same role, finds nothing; so does a delete.
    let (status, _) = w
        .call_as("GET", &path, "platform", w.other, &[], None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = w
        .call_as("DELETE", &path, "platform", w.other, &[], None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A draft is no server: no row, no listing.
    let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_servers"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(count, 0);
    let (_, listed) = w
        .call("GET", "/admin/v1/mcp-servers", "platform", None)
        .await;
    assert_eq!(
        listed["items"].as_array().map(Vec::len),
        Some(0),
        "{listed}"
    );
    // The creator discards it.
    let (status, _) = w.call("DELETE", &path, "platform", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = w.call("GET", &path, "platform", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn draft_promotion_migrates_oauth_state() {
    let w = world("http_mcp_ops_promote").await;
    let org = w.org_a;
    let admin = w.org_admin(org);
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-drafts",
            &admin,
            Some(server("promoted", Some(org), "https://mcp.example.org/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let id = reply["id"].as_str().unwrap().to_owned();
    let actor = w.actor(Role::OrgAdmin, RoleScope::Org(org), w.admin);
    w.ops
        .attach_draft_oauth(
            &actor,
            &id,
            Some(DraftOAuthClient {
                issuer: "https://issuer.example.org".to_owned(),
                client_id: "client-1".to_owned(),
                redirect_uris: vec!["https://gw.example.com/cb".to_owned()],
                expires_at: None,
                client_secret: None,
                token_endpoint_auth_method: None,
            }),
            Some(DraftOAuthToken {
                secret: SecretValue::new("access-token-xyz"),
                expires_at: None,
                scopes: vec!["read".to_owned()],
                issuer: Some("https://issuer.example.org".to_owned()),
                subject: None,
            }),
        )
        .await
        .unwrap();
    // The token never shows, the client does.
    let path = format!("/admin/v1/mcp-server-drafts/{id}");
    let (_, shown) = w.call("GET", &path, &admin, None).await;
    assert_eq!(shown["has_oauth_token"], true);
    assert_eq!(shown["oauth_client"]["client_id"], "client-1");
    assert!(!shown.to_string().contains("access-token-xyz"));
    // Another administrator cannot save it.
    let save = format!("{path}/save");
    let body = server("promoted", Some(org), "https://mcp.example.org/mcp");
    let (status, _) = w
        .call_as("POST", &save, &admin, w.other, &[], Some(body.clone()))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, reply) = w.call("POST", &save, &admin, Some(body)).await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let server_id: McpServerId = reply["id"].as_str().unwrap().parse().unwrap();
    let linked = sqlx::query!(
        r#"SELECT c.client_id AS "client_id!", c.issuer AS "issuer!",
                  (s.oauth_client_id = c.id) AS "linked!"
             FROM mcp_oauth_clients c JOIN mcp_servers s ON s.id = c.server_id
            WHERE c.server_id = $1"#,
        litellm_infra_postgres::ids::to_uuid(server_id.ulid())
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(linked.client_id, "client-1");
    assert!(linked.linked, "the server points at the migrated client");
    let credentials = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM credentials"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(credentials, 0, "a public client has no secret to store");
    let method = sqlx::query_scalar!(
        r#"SELECT token_endpoint_auth_method AS "method!" FROM mcp_oauth_clients"#
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(method, "none", "a client without a secret is public");
    let migrated = lock(&w.tokens.0).clone();
    assert_eq!(migrated.len(), 1);
    assert_eq!(
        migrated[0].0, w.admin,
        "the token becomes the creator's own"
    );
    assert_eq!(migrated[0].1, org);
    assert_eq!(migrated[0].2, server_id);
    assert_eq!(migrated[0].3, "access-token-xyz");
    let (status, _) = w.call("GET", &path, &admin, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "a saved draft is gone");
    w.close().await;
}

const CLIENT_SECRET: &str = "s3cret-client-value-4d1e";

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

/// Resolves nothing: a client secret that reached storage as a reference would be a bug here.
struct NoReferences;

impl SecretResolver for NoReferences {
    fn resolve(
        &self,
        _: &SecretRef,
    ) -> impl Future<Output = Result<SecretValue, SecretError>> + Send {
        std::future::ready(Err(SecretError::NotFound))
    }
}

struct StoredRows(Vec<CredentialRow>);

impl CredentialRows for StoredRows {
    fn row(&self, id: CredentialId) -> Option<CredentialRow> {
        self.0.iter().find(|row| row.id == id).cloned()
    }
}

fn confidential_client(secret: &str, method: Option<&str>) -> DraftOAuthClient {
    DraftOAuthClient {
        issuer: "https://issuer.example.org".to_owned(),
        client_id: "client-2".to_owned(),
        redirect_uris: vec!["https://gw.example.com/cb".to_owned()],
        expires_at: None,
        token_endpoint_auth_method: method.map(str::to_owned),
        client_secret: Some(DraftClientSecret {
            secret: SecretValue::new(secret),
            token_endpoint: Url::parse("https://issuer.example.org/token").unwrap(),
        }),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_confidential_clients_secret_is_saved_as_a_credential_of_the_server_owner() {
    let w = world("http_mcp_ops_promote_secret").await;
    let org = w.org_a;
    let admin = w.org_admin(org);
    let body = server("confidential", Some(org), "https://mcp.example.org/mcp");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-drafts",
            &admin,
            Some(body.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let id = reply["id"].as_str().unwrap().to_owned();
    let actor = w.actor(Role::OrgAdmin, RoleScope::Org(org), w.admin);
    w.ops
        .attach_draft_oauth(
            &actor,
            &id,
            Some(confidential_client(
                CLIENT_SECRET,
                Some("client_secret_post"),
            )),
            None,
        )
        .await
        .unwrap();
    // The secret is not shown and the sealed draft record does not hold it in the clear.
    let path = format!("/admin/v1/mcp-server-drafts/{id}");
    let (_, shown) = w.call("GET", &path, &admin, None).await;
    assert_eq!(shown["oauth_client"]["client_id"], "client-2");
    assert!(!shown.to_string().contains(CLIENT_SECRET));
    assert!(
        lock(&w.blobs)
            .iter()
            .all(|blob| !contains(blob, CLIENT_SECRET)),
        "the draft record is sealed"
    );

    let (status, reply) = w
        .call("POST", &format!("{path}/save"), &admin, Some(body))
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let server_id: McpServerId = reply["id"].as_str().unwrap().parse().unwrap();

    // The client row points at a credential row of the server's owner, and only the credential
    // store can read the secret out of it.
    let stored = sqlx::query!(
        r#"SELECT k.id AS "id!", k.credential_kind AS "kind!", k.owner_org, k.owner_user_id,
                  k.name AS "name!", k.ciphertext AS "ciphertext!",
                  k.wrapped_dek AS "wrapped_dek!", k.kek_id AS "kek_id!", k.version AS "version!",
                  (s.oauth_client_id = c.id) AS "linked!"
             FROM mcp_oauth_clients c
             JOIN mcp_servers s ON s.id = c.server_id
             JOIN credentials k ON k.id = c.credential_id
            WHERE c.server_id = $1"#,
        litellm_infra_postgres::ids::to_uuid(server_id.ulid())
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert!(stored.linked, "the server points at the migrated client");
    assert_eq!(stored.kind, "oauth_client_credentials");
    assert_eq!(
        stored.owner_org,
        Some(litellm_infra_postgres::ids::to_uuid(org.ulid()))
    );
    assert!(stored.owner_user_id.is_none());
    assert_eq!(stored.name, format!("mcp-oauth-client-{server_id}"));
    assert!(!contains(&stored.ciphertext, CLIENT_SECRET));
    let leaked = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM (
               SELECT c::text AS t FROM mcp_oauth_clients c
               UNION ALL SELECT s::text FROM mcp_servers s
               UNION ALL SELECT a::text FROM audit_log a
           ) held WHERE t LIKE '%' || $1 || '%'"#,
        CLIENT_SECRET
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(
        leaked, 0,
        "no row but the sealed credential carries the secret"
    );
    let audited = sqlx::query_scalar!(
        "SELECT action FROM audit_log WHERE target_kind = 'credential' ORDER BY id"
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert_eq!(audited, ["credential.create"]);

    let row = CredentialRow {
        id: CredentialId::new(litellm_infra_postgres::ids::from_uuid(stored.id)),
        owner_org: Some(org),
        owner_user_id: None,
        name: stored.name,
        kind: CredentialKind::OauthClientCredentials,
        allowed_provider: None,
        allowed_origins: Vec::new(),
        sealed: SealedRecord {
            kek_id: KekId(stored.kek_id),
            wrapped_dek: stored.wrapped_dek,
            ciphertext: stored.ciphertext,
        },
        version: u64::try_from(stored.version).unwrap(),
    };
    let registered = PgUpstreamOAuthClients::new(&w.pools)
        .for_server(server_id)
        .await
        .unwrap()
        .expect("the saved server has a client");
    assert_eq!(registered.client_id, "client-2");
    assert_eq!(
        registered.auth_method,
        litellm_domain::mcp::auth::ClientAuthMethod::ClientSecretPost,
        "the registered authentication method is kept"
    );
    assert_eq!(registered.credential_id, Some(row.id));
    let mut saved = PgMcpServerRepo::new(&w.pools)
        .get(server_id)
        .await
        .unwrap()
        .unwrap();
    saved.credential_id = registered.credential_id;
    let opener = CredentialServerSecrets::new(
        Arc::clone(&w.sealing),
        NoReferences,
        StoredRows(vec![row.clone()]),
    );
    let ServerSecret::Client { client_id, secret } = opener.open(&saved).await.unwrap() else {
        panic!("the saved server's client is not confidential");
    };
    assert_eq!(client_id, "client-2");
    assert_eq!(secret.expose(), CLIENT_SECRET);
    // Another organization's server never opens it.
    let mut foreign = saved.clone();
    foreign.def.owner_org = Some(w.org_b);
    let opener =
        CredentialServerSecrets::new(Arc::clone(&w.sealing), NoReferences, StoredRows(vec![row]));
    assert_eq!(
        opener.open(&foreign).await.err(),
        Some(SecretFailure::NotFound)
    );
    let (status, _) = w.call("GET", &path, &admin, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "a saved draft is gone");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_platform_drafts_client_secret_becomes_a_platform_credential() {
    let w = world("http_mcp_ops_promote_platform_secret").await;
    let body = server("platform_confidential", None, "https://mcp.example.org/mcp");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-drafts",
            "platform",
            Some(body.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let id = reply["id"].as_str().unwrap().to_owned();
    let actor = w.actor(Role::PlatformAdmin, RoleScope::Platform, w.admin);
    w.ops
        .attach_draft_oauth(
            &actor,
            &id,
            Some(confidential_client(
                CLIENT_SECRET,
                Some("client_secret_post"),
            )),
            None,
        )
        .await
        .unwrap();
    let (status, reply) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-server-drafts/{id}/save"),
            "platform",
            Some(body),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let owners = sqlx::query_scalar!(
        r#"SELECT k.owner_org IS NULL AS "platform!"
             FROM credentials k JOIN mcp_oauth_clients c ON c.credential_id = k.id"#
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert_eq!(owners, [true]);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_secret_that_is_a_secret_reference_is_refused_and_the_draft_is_kept() {
    let w = world("http_mcp_ops_promote_reference_secret").await;
    let body = server("reference_secret", None, "https://mcp.example.org/mcp");
    let (_, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-drafts",
            "platform",
            Some(body.clone()),
        )
        .await;
    let id = reply["id"].as_str().unwrap().to_owned();
    let actor = w.actor(Role::PlatformAdmin, RoleScope::Platform, w.admin);
    w.ops
        .attach_draft_oauth(
            &actor,
            &id,
            Some(confidential_client(
                "secret://env/PLATFORM_SIGNING_KEY",
                None,
            )),
            None,
        )
        .await
        .unwrap();
    let path = format!("/admin/v1/mcp-server-drafts/{id}");
    let (status, reply) = w
        .call("POST", &format!("{path}/save"), "platform", Some(body))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "draft_client_unusable");
    let (status, _) = w.call("GET", &path, "platform", None).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the draft is kept for a new registration"
    );
    let written = sqlx::query_scalar!(
        r#"SELECT (SELECT count(*) FROM mcp_servers WHERE name = 'reference_secret')
                + (SELECT count(*) FROM credentials)
                + (SELECT count(*) FROM mcp_oauth_clients) AS "n!""#
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(written, 0, "a refused secret writes nothing");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_saved_servers_client_needs_write_on_the_owner_and_is_stored_once_with_its_secret() {
    let w = world("http_mcp_ops_saved_client").await;
    let org = w.org_a;
    let admin = w.org_admin(org);
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &admin,
            Some(server(
                "saved_oauth",
                Some(org),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let id: McpServerId = reply["id"].as_str().unwrap().parse().unwrap();
    let owner = w.actor(Role::OrgAdmin, RoleScope::Org(org), w.admin);
    let stranger = w.actor(Role::OrgAdmin, RoleScope::Org(w.org_b), w.other);
    let member = w.actor(Role::Member, RoleScope::Org(org), w.other);
    let platform_only = w.actor(Role::OrgAdmin, RoleScope::Org(org), w.other);
    let platform = w
        .add_server("platform_oauth", json!({"kind": "none"}))
        .await
        .parse::<McpServerId>()
        .unwrap();

    // Another organization's administrator does not see the server, a member may not write it,
    // and an organization administrator may not write a platform server.
    assert_eq!(
        w.ops.oauth_client_target(&stranger, id).await.err(),
        Some(ServerAdminError::NotFound)
    );
    assert!(matches!(
        w.ops.oauth_client_target(&member, id).await.err(),
        Some(ServerAdminError::Forbidden | ServerAdminError::NotFound)
    ));
    assert!(matches!(
        w.ops
            .oauth_client_target(&platform_only, platform)
            .await
            .err(),
        Some(ServerAdminError::Forbidden | ServerAdminError::NotFound)
    ));
    assert!(
        w.ops
            .register_oauth_client(&member, id, confidential_client(CLIENT_SECRET, None))
            .await
            .is_err()
    );
    let nothing = sqlx::query_scalar!(
        r#"SELECT (SELECT count(*) FROM credentials) + (SELECT count(*) FROM mcp_oauth_clients) AS "n!""#
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(nothing, 0, "a refused caller stores nothing");

    // The owner's administrator registers; the secret lands in a credential of the owner.
    let def = w.ops.oauth_client_target(&owner, id).await.unwrap();
    assert_eq!(def.name, "saved_oauth");
    w.ops
        .register_oauth_client(&owner, id, confidential_client(CLIENT_SECRET, None))
        .await
        .unwrap();
    let stored = sqlx::query!(
        r#"SELECT c.token_endpoint_auth_method AS "method!", k.owner_org,
                  (s.oauth_client_id = c.id) AS "linked!"
             FROM mcp_oauth_clients c
             JOIN mcp_servers s ON s.id = c.server_id
             JOIN credentials k ON k.id = c.credential_id
            WHERE c.server_id = $1"#,
        litellm_infra_postgres::ids::to_uuid(id.ulid())
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert!(stored.linked);
    assert_eq!(stored.method, "client_secret_basic");
    assert_eq!(
        stored.owner_org,
        Some(litellm_infra_postgres::ids::to_uuid(org.ulid()))
    );
    let audited = sqlx::query_scalar!(
        "SELECT action FROM audit_log WHERE action IN ('mcp_server.oauth_client_register', 'credential.create') ORDER BY at, id"
    )
    .fetch_all(&w.pool)
    .await
    .unwrap();
    assert_eq!(
        audited,
        ["credential.create", "mcp_server.oauth_client_register"]
    );
    let leaked = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM (
               SELECT c::text AS t FROM mcp_oauth_clients c
               UNION ALL SELECT a::text FROM audit_log a
           ) held WHERE t LIKE '%' || $1 || '%'"#,
        CLIENT_SECRET
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(leaked, 0);

    // A server has one client: asking again changes nothing.
    assert_eq!(
        w.ops.oauth_client_target(&owner, id).await.err(),
        Some(ServerAdminError::OauthClientExists)
    );
    assert_eq!(
        w.ops
            .register_oauth_client(&owner, id, confidential_client("another-secret-9", None))
            .await
            .err(),
        Some(ServerAdminError::OauthClientExists)
    );
    let credentials = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM credentials"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(credentials, 1);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_credential_is_refused_when_the_key_that_sealed_it_is_no_longer_active() {
    let w = world("http_mcp_ops_stale_kek").await;
    let org = w.org_a;
    let body = server("stale_kek", Some(org), "https://mcp.example.org/mcp");
    // A rotation that activates another key after a credential was sealed must refuse the write of
    // that record: the repository is handed a record sealed under the key that is now retired.
    let sealed_under_old = w
        .sealing
        .prepare_new(
            litellm_ports::config::ConfigScope::Org(org),
            None,
            "stale-client",
            CredentialKind::OauthClientCredentials,
            br#"{"token_endpoint":"https://issuer.example.org/token","client_id":"c","client_secret":"s"}"#,
            None,
            Vec::new(),
            &kek(),
        )
        .unwrap();
    sqlx::query!("UPDATE kek_state SET active_kek_id = 'kek-2' WHERE id = 1")
        .execute(&w.pool)
        .await
        .unwrap();
    let server_id = McpServerId::new(Ulid::new());
    let created = litellm_ports::mcp::McpServerRepo::create(
        &PgMcpServerRepo::new(&w.pools),
        &litellm_ports::tenancy::AuditEntry {
            id: litellm_domain::ids::EventId::new(Ulid::new()),
            actor_kind: litellm_ports::tenancy::AuditActorKind::System,
            actor_id: "suite".to_owned(),
        },
        server_id,
        &parse_def(&body),
        litellm_domain::money::Money::ZERO,
        &litellm_ports::mcp::ServerCredentialRefs::default(),
        w.admin,
        Some(&litellm_ports::mcp_server_ops::PromotedOAuthClient {
            issuer: "https://issuer.example.org".to_owned(),
            client_id: "c".to_owned(),
            redirect_uris: Vec::new(),
            expires_at: None,
            credential: Some(litellm_ports::mcp_server_ops::PromotedCredential {
                credential: sealed_under_old,
                audit: litellm_ports::tenancy::AuditEntry {
                    id: litellm_domain::ids::EventId::new(Ulid::new()),
                    actor_kind: litellm_ports::tenancy::AuditActorKind::System,
                    actor_id: "suite".to_owned(),
                },
            }),
            auth_method: litellm_domain::mcp::auth::ClientAuthMethod::ClientSecretBasic,
        }),
        None,
    )
    .await;
    assert!(
        created.is_err(),
        "a record sealed under a retired key is refused"
    );
    let written = sqlx::query_scalar!(
        r#"SELECT (SELECT count(*) FROM credentials) + (SELECT count(*) FROM mcp_oauth_clients)
                + (SELECT count(*) FROM mcp_servers WHERE id = $1) AS "n!""#,
        litellm_infra_postgres::ids::to_uuid(server_id.ulid())
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(written, 0, "the server row rolls back with the credential");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn test_connection_goes_through_url_policy_and_returns_only_sanitized_class() {
    let w = world("http_mcp_ops_test_connection").await;
    let org_admin = w.org_admin(w.org_a);
    let good = server("probe_me", None, "https://mcp.example.com/mcp");
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:test-connection",
            "platform",
            Some(json!({"server": good})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply, json!({"ok": true, "tool_count": 1}));
    let (_, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:test-list-tools",
            "platform",
            Some(json!({"server": server("probe_me", None, "https://mcp.example.com/mcp")})),
        )
        .await;
    assert_eq!(reply["tools"][0]["name"], "echo");
    // An organization's definition naming an internal address is refused before any connection.
    let calls_before = lock(&w.probe.calls).len();
    let internal = server("probe_internal", Some(w.org_a), "http://127.0.0.1:9000/mcp");
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:test-connection",
            &org_admin,
            Some(json!({"server": internal})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        lock(&w.probe.calls).len(),
        calls_before,
        "nothing was connected"
    );
    // A failure is a class, not the upstream's words.
    *lock(&w.probe.answer) = Err(ProbeFailure::Blocked);
    let (_, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:test-connection",
            "platform",
            Some(json!({"server": server("probe_me", None, "https://mcp.example.com/mcp")})),
        )
        .await;
    assert_eq!(
        reply,
        json!({"ok": false, "error_class": "destination_refused"})
    );
    // A member cannot test, and a stdio definition is not probed.
    let member = format!("member:{}", w.org_a);
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:test-connection",
            &member,
            Some(json!({"server": server("m", Some(w.org_a), "https://mcp.example.org/mcp")})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let mut stdio = server("stdio_one", None, "https://x.example.com/mcp");
    stdio["transport"] = json!("stdio");
    stdio["url"] = Value::Null;
    stdio["stdio_spec_id"] = json!(Ulid::new().to_string());
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:test-connection",
            "platform",
            Some(json!({"server": stdio})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "not_testable");
    // The same use cases answer the data-plane test routes with the same capability check.
    let (status, reply) = w
        .call(
            "POST",
            "/mcp-rest/test/tools/list",
            "platform",
            Some(json!({"server": server("probe_me", None, "https://mcp.example.com/mcp")})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let (status, _) = w
        .call(
            "POST",
            "/mcp-rest/test/connection",
            &member,
            Some(json!({"server": server("m", Some(w.org_a), "https://mcp.example.org/mcp")})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_rest_test_routes_delegate_to_the_same_use_cases_and_require_manage_capability() {
    let w = world("http_mcp_ops_rest_test").await;
    let id = w.add_server("saved_one", json!({"kind": "none"})).await;
    let by_id = json!({"server_id": id});
    let (status, reply) = w
        .call(
            "POST",
            "/mcp-rest/test/connection",
            "platform",
            Some(by_id.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["ok"], true);
    let saved_calls = lock(&w.probe.calls)
        .iter()
        .filter(|(saved, _)| *saved)
        .count();
    assert_eq!(saved_calls, 1, "a saved server is probed as saved");
    // Another organization's administrator cannot reach a global server's test.
    let (status, _) = w
        .call(
            "POST",
            "/mcp-rest/test/connection",
            &w.org_admin(w.org_b),
            Some(by_id),
        )
        .await;
    assert!(
        matches!(status, StatusCode::NOT_FOUND | StatusCode::FORBIDDEN),
        "{status}"
    );
    // The body must name exactly one target.
    let (status, _) = w
        .call(
            "POST",
            "/mcp-rest/test/connection",
            "platform",
            Some(json!({})),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    w.close().await;
}

/// Records what the connector was handed.
struct RecordingConnector {
    seen: Mutex<Vec<(String, Vec<String>, bool)>>,
    /// The user each connect was made for.
    callers: Mutex<Vec<Option<UserId>>>,
    block_host: Option<&'static str>,
}

struct OneToolClient;

impl UpstreamClient for OneToolClient {
    fn session_id(&self) -> Option<String> {
        None
    }
    fn list_tools<'a>(
        &'a self,
        _: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ToolPage, UpstreamError>> {
        Box::pin(async {
            Ok(ToolPage {
                tools: vec![echo_tool()],
                next_cursor: None,
            })
        })
    }
    fn call_tool<'a>(
        &'a self,
        _: &'a str,
        _: Option<Value>,
        _: Option<&'a ToolResume>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn list_prompts<'a>(
        &'a self,
        _: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn get_prompt<'a>(
        &'a self,
        _: &'a str,
        _: Option<Value>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn list_resources<'a>(
        &'a self,
        _: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn list_resource_templates<'a>(
        &'a self,
        _: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn read_resource<'a>(
        &'a self,
        _: &'a str,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn subscribe<'a>(
        &'a self,
        _: &'a str,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
    fn cancel<'a>(&'a self, _: &'a str) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async { Err(UpstreamError::Unavailable) })
    }
}

impl UpstreamConnector for RecordingConnector {
    fn connect<'a>(
        &'a self,
        server: &'a litellm_domain::mcp::server::McpServerDef,
        cred: &'a ResolvedCredential,
        _: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
        Box::pin(async move {
            lock(&self.callers).push(ctx.caller.user);
            let host = server.url.as_ref().and_then(Url::host_str).unwrap_or("");
            lock(&self.seen).push((
                host.to_owned(),
                cred.headers
                    .iter()
                    .map(|(name, _)| name.to_owned())
                    .collect(),
                matches!(cred.kind, CredentialSource::None),
            ));
            if self.block_host == Some(host) {
                return Err(ConnectError::Blocked);
            }
            Ok(Arc::new(OneToolClient) as Arc<dyn UpstreamClient>)
        })
    }
}

struct GatewayCredentials;

impl ProbeCredentials for GatewayCredentials {
    fn resolve<'a>(
        &'a self,
        _: &'a litellm_ports::config::McpServerRow,
        _: UserId,
    ) -> BoxFuture<'a, Result<ResolvedCredential, CredentialIssue>> {
        Box::pin(async {
            let headers = [(
                "authorization".to_owned(),
                SecretValue::new("Bearer gateway-secret"),
            )];
            Ok(ResolvedCredential {
                headers: OutboundHeaders::new(headers.into_iter().collect()),
                kind: CredentialSource::Platform,
                signer: None,
            })
        })
    }

    fn resolve_service<'a>(
        &'a self,
        server: &'a litellm_ports::config::McpServerRow,
    ) -> BoxFuture<'a, Result<ResolvedCredential, CredentialIssue>> {
        self.resolve(server, UserId::new(ulid::Ulid::new()))
    }
}

struct DownRunner;

impl SandboxRunner for DownRunner {
    async fn ensure(&self, _: &EnsureRequest) -> Result<EnsureResponse, RunnerError> {
        Err(RunnerError::Unavailable)
    }
    async fn delete_instance(
        &self,
        _: &litellm_domain::ids::InstanceId,
    ) -> Result<(), RunnerError> {
        Err(RunnerError::Unavailable)
    }
    async fn list_instances(&self, _: Option<OrgId>) -> Result<Vec<InstanceInfo>, RunnerError> {
        Err(RunnerError::Unavailable)
    }
    async fn bridge_client(
        &self,
        _: &litellm_domain::ids::InstanceId,
    ) -> Result<BridgeEndpoint, RunnerError> {
        Err(RunnerError::Unavailable)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn test_connection_sends_no_gateway_credential_to_a_client_supplied_url() {
    let w = world("http_mcp_ops_credentials").await;
    let connector = Arc::new(RecordingConnector {
        seen: Mutex::new(Vec::new()),
        callers: Mutex::new(Vec::new()),
        block_host: Some("metadata.internal.example"),
    });
    let probe = ConnectorProbe::new(
        connector.clone(),
        GatewayCredentials,
        DownRunner,
        ProbeLimits {
            timeout: Duration::from_secs(5),
            max_pages: 4,
        },
    );
    let ops = Arc::new(ServerOps::new(
        PgMcpServerRepo::new(&w.pools),
        UlidGen,
        probe,
        w.drafts.clone(),
        Ring,
        CredentialDraftTokens::new(
            RecordedTokens::default(),
            Arc::clone(&w.sealing),
            PgKekStore::new(&w.pools),
        ),
        ServerOpsConfig {
            instance: INSTANCE.to_owned(),
            health_min_interval: Duration::from_secs(60),
            import_max: 10,
        },
    ));
    let actor = w.actor(Role::PlatformAdmin, RoleScope::Platform, w.admin);
    let id = w
        .add_server("saved_gw", json!({"kind": "none"}))
        .await
        .parse::<McpServerId>()
        .unwrap();
    // The saved server is read under the administrator's credential for it.
    ops.probe(&actor, litellm_app::mcp::server_ops::ProbeInput::Saved(id))
        .await
        .unwrap();
    // An unsaved definition, even at the saved server's own address, carries only the client's headers.
    let mut def = parse_def(&server("unsaved_gw", None, "https://mcp.example.com/mcp"));
    ops.probe(
        &actor,
        litellm_app::mcp::server_ops::ProbeInput::Unsaved(&def),
    )
    .await
    .unwrap();
    // The egress policy's refusal is a class of its own.
    def.url = Some(Url::parse("https://metadata.internal.example/mcp").unwrap());
    let outcome = ops
        .probe(
            &actor,
            litellm_app::mcp::server_ops::ProbeInput::Unsaved(&def),
        )
        .await
        .unwrap();
    assert_eq!(
        outcome,
        litellm_app::mcp::server_ops::ProbeOutcome::Failed(ProbeFailure::Blocked)
    );
    let seen = lock(&connector.seen).clone();
    assert_eq!(seen[0].1, vec!["authorization".to_owned()]);
    assert!(!seen[0].2, "the saved server used its credential");
    assert_eq!(
        seen[1].1,
        vec!["x-team".to_owned()],
        "only the client's own header"
    );
    assert!(seen[1].2, "no gateway credential kind for a client URL");
    assert!(seen[2].2);
    // A saved server is probed as the administrator who asked, so a launch that depends on the
    // user resolves for that user; an unsaved definition has no one to launch for.
    assert_eq!(*lock(&connector.callers), [Some(w.admin), None, None]);
    w.close().await;
}

fn parse_def(body: &Value) -> litellm_domain::mcp::server::McpServerDef {
    litellm_domain::mcp::server::McpServerDef {
        owner_org: None,
        name: body["name"].as_str().unwrap().to_owned(),
        alias: None,
        short_prefix: None,
        transport: litellm_domain::mcp::server::UpstreamTransport::Http,
        url: Some(Url::parse(body["url"].as_str().unwrap()).unwrap()),
        protocol: litellm_domain::mcp::server::ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: litellm_domain::mcp::auth::UpstreamAuth::None,
        static_headers: [("x-team".to_owned(), CANARY.to_owned())]
            .into_iter()
            .collect(),
        forward_headers: Vec::new(),
        visibility: litellm_domain::mcp::server::Visibility::Granted,
        network_exposure: litellm_domain::mcp::server::NetworkExposure::Public,
        approval_status: litellm_domain::mcp::server::ApprovalStatus::Active,
    }
}
#[tokio::test(flavor = "multi_thread")]
async fn health_row_stores_class_not_text() {
    let w = world("http_mcp_ops_health").await;
    let id = w.add_server("healthy_one", json!({"kind": "none"})).await;
    let path = format!("/admin/v1/mcp-servers/{id}/health");
    let (_, unknown) = w.call("GET", &path, "platform", None).await;
    assert_eq!(unknown["status"], "unknown", "no check has run yet");
    *lock(&w.probe.answer) = Err(ProbeFailure::Class(
        litellm_ports::mcp_server_ops::HealthErrorClass::Timeout,
    ));
    let (status, reply) = w
        .call("GET", &format!("{path}?refresh=true"), "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["status"], "unhealthy");
    assert_eq!(reply["error_class"], "timeout");
    let row =
        sqlx::query!("SELECT status, error_class, checked_by_instance FROM mcp_server_health")
            .fetch_one(&w.pool)
            .await
            .unwrap();
    assert_eq!(row.status, "unhealthy");
    assert_eq!(row.error_class.as_deref(), Some("timeout"));
    assert_eq!(row.checked_by_instance.as_deref(), Some(INSTANCE));
    // An on-demand check inside the minimum interval answers from the stored row.
    let before = lock(&w.probe.calls).len();
    let (_, again) = w
        .call("GET", &format!("{path}?refresh=true"), "platform", None)
        .await;
    assert_eq!(again["error_class"], "timeout");
    assert_eq!(lock(&w.probe.calls).len(), before, "rate limited");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn per_user_credential_server_health_is_unknown() {
    let w = world("http_mcp_ops_health_per_user").await;
    let id = w
        .add_server("byok_one", json!({"kind": "byok", "scheme": "bearer"}))
        .await;
    let (status, reply) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{id}/health?refresh=true"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["status"], "unknown");
    assert!(
        lock(&w.probe.calls).is_empty(),
        "a server that takes per-user credentials is not connected for a check"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn pin_requires_credential_for_per_user_servers_409() {
    let w = world("http_mcp_ops_pin").await;
    let plain = w.add_server("plain_one", json!({"kind": "none"})).await;
    let byok = w
        .add_server("byok_two", json!({"kind": "byok", "scheme": "bearer"}))
        .await;
    let (status, reply) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-servers/{plain}/pin"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["tools"][0]["name"], "echo");
    let pinned = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_pinned_catalogs"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(pinned, 1);
    let (status, _) = w
        .call(
            "DELETE",
            &format!("/admin/v1/mcp-servers/{plain}/pin"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let pinned = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_pinned_catalogs"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(pinned, 0);
    // A per-user server needs the administrator's own credential; without one the answer is 409.
    *lock(&w.probe.answer) = Err(ProbeFailure::Class(
        litellm_ports::mcp_server_ops::HealthErrorClass::AuthRequired,
    ));
    let (status, reply) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-servers/{byok}/pin"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{reply}");
    assert_eq!(reply["error"]["code"], "pin_requires_credential");
    // A static server failing the same way is a gateway error, not a credential prompt.
    let (status, reply) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-servers/{plain}/pin"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{reply}");
    // Live tools of a saved server come from the same probe.
    *lock(&w.probe.answer) = Ok(vec![echo_tool()]);
    let (_, live) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{plain}/tools"),
            "platform",
            None,
        )
        .await;
    assert_eq!(live["tools"][0]["name"], "echo");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn public_listing_needs_the_version_and_stays_with_global_servers() {
    let w = world("http_mcp_ops_listing").await;
    let id = w.add_server("listed_one", json!({"kind": "none"})).await;
    let path = format!("/admin/v1/mcp-servers/{id}");
    let (_, row) = w.call("GET", &path, "platform", None).await;
    let version = row["version"].as_u64().unwrap().to_string();
    let (status, _) = w
        .call(
            "PATCH",
            &path,
            "platform",
            Some(json!({"public_listing": true})),
        )
        .await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    let (status, reply) = w
        .call_as(
            "PATCH",
            &path,
            "platform",
            w.admin,
            &[("if-match", version.clone())],
            Some(json!({"public_listing": true})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let listed = sqlx::query_scalar!("SELECT public_listing FROM mcp_servers")
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert!(listed);
    // The version moved on, so the old one conflicts.
    let (status, _) = w
        .call_as(
            "PATCH",
            &path,
            "platform",
            w.admin,
            &[("if-match", version)],
            Some(json!({"public_listing": false})),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT);
    // An organization administrator cannot publish.
    let (status, _) = w
        .call_as(
            "PATCH",
            &path,
            &w.org_admin(w.org_a),
            w.admin,
            &[("if-match", "2".to_owned())],
            Some(json!({"public_listing": true})),
        )
        .await;
    assert!(
        matches!(status, StatusCode::NOT_FOUND | StatusCode::FORBIDDEN),
        "{status}"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn openapi_spec_create_refresh_preview_and_rbac() {
    let w = world("http_mcp_ops_specs").await;
    let org = w.org_a;
    let admin = w.org_admin(org);
    let (status, spec) = w
        .call(
            "POST",
            "/admin/v1/mcp-openapi-specs",
            &admin,
            Some(json!({
                "owner_org": org.to_string(),
                "name": "pets",
                "url": "https://api.example.org/openapi.yaml",
            })),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{spec}");
    assert_eq!(
        *lock(&w.fetcher.scopes),
        vec![FetchScope::Org(org)],
        "an organization's spec is fetched under its own, public-only, scope"
    );
    let id = spec["id"].as_str().unwrap().to_owned();
    let (_, preview) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-openapi-specs/{id}/tools"),
            &admin,
            None,
        )
        .await;
    let names: Vec<&str> = preview["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    // Design §8.10 (OpenAPI tools): the tool name is the normalized `operationId`, which the
    // legacy `sanitize_openapi_tool_name` lower-cases (`domain::mcp::openapi::sanitize_tool_name`).
    assert_eq!(names, vec!["getpet", "putpet"], "{preview}");
    assert_eq!(
        preview["tools"][1]["input_schema"]["properties"]["body"]["properties"]["name"]["type"],
        "string",
        "a local reference is inlined"
    );
    // Refresh needs the version, re-fetches and bumps it.
    let refresh = format!("/admin/v1/mcp-openapi-specs/{id}/refresh");
    let (status, _) = w.call("POST", &refresh, &admin, None).await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    let (status, refreshed) = w
        .call_as(
            "POST",
            &refresh,
            &admin,
            w.admin,
            &[("if-match", "1".to_owned())],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{refreshed}");
    assert_eq!(refreshed["version"], 2);
    let (status, _) = w
        .call_as(
            "POST",
            &refresh,
            &admin,
            w.admin,
            &[("if-match", "1".to_owned())],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT);
    // Another organization finds nothing; a member cannot create; the global scope is the platform's.
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-openapi-specs/{id}"),
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // The list reads the visible scope (I43): org A lists its spec without naming its org, org B
    // lists none of it, and naming org A is refused to org B.
    let spec_ids = |body: &Value| -> Vec<String> {
        body["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["id"].as_str().unwrap().to_owned())
            .collect()
    };
    let (status, mine) = w
        .call("GET", "/admin/v1/mcp-openapi-specs", &admin, None)
        .await;
    assert_eq!(status, StatusCode::OK, "{mine}");
    assert_eq!(spec_ids(&mine), [id.clone()]);
    let (status, theirs) = w
        .call("GET", "/admin/v1/mcp-openapi-specs", &w.org_admin(w.org_b), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{theirs}");
    assert!(spec_ids(&theirs).is_empty(), "{theirs}");
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-openapi-specs?org_id={org}"),
            &w.org_admin(w.org_b),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let member = format!("member:{org}");
    let create = json!({"owner_org": org.to_string(), "name": "m", "content": SPEC});
    let (status, _) = w
        .call("POST", "/admin/v1/mcp-openapi-specs", &member, Some(create))
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let global = json!({"name": "global_pets", "content": SPEC});
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-openapi-specs",
            &admin,
            Some(global.clone()),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "an org admin cannot write a global spec"
    );
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-openapi-specs",
            "platform",
            Some(global),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    // An address the fetcher refuses, and a document that is no OpenAPI, are 422.
    let (status, refused) = w
        .call(
            "POST",
            "/admin/v1/mcp-openapi-specs",
            &admin,
            Some(json!({
                "owner_org": org.to_string(),
                "name": "metadata",
                "url": "http://169.254.169.254/openapi.json",
            })),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{refused}");
    assert_eq!(refused["error"]["code"], "destination_refused");
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-openapi-specs",
            "platform",
            Some(json!({"name": "junk", "content": "not: openapi"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let actions = w.audit_actions().await;
    assert!(actions.iter().any(|a| a == "mcp_openapi_spec.create"));
    assert!(actions.iter().any(|a| a == "mcp_openapi_spec.refresh"));
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn all_writes_are_audited_and_idempotent_by_key() {
    let w = world("http_mcp_ops_idempotency").await;
    let key = [("idempotency-key", "create-once".to_owned())];
    let body = server("once_only", None, "https://mcp.example.com/mcp");
    let (status, first) = w
        .call_as(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            w.admin,
            &key,
            Some(body.clone()),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{first}");
    let (status, second) = w
        .call_as(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            w.admin,
            &key,
            Some(body),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{second}");
    assert_eq!(
        first["id"], second["id"],
        "the replay answers with the same server"
    );
    let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_servers"#)
        .fetch_one(&w.pool)
        .await
        .unwrap();
    assert_eq!(count, 1);
    // The same key with another request is refused.
    let (status, mismatch) = w
        .call_as(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            w.admin,
            &key,
            Some(server("another", None, "https://mcp.example.com/mcp")),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{mismatch}");
    // A header value change alone is a different request only by its names: values are not digested.
    let id = first["id"].as_str().unwrap();
    let path = format!("/admin/v1/mcp-servers/{id}");
    w.call("POST", &format!("{path}/pin"), "platform", None)
        .await;
    w.call("DELETE", &format!("{path}/pin"), "platform", None)
        .await;
    let (_, row) = w.call("GET", &path, "platform", None).await;
    w.call_as(
        "PATCH",
        &path,
        "platform",
        w.admin,
        &[("if-match", row["version"].to_string())],
        Some(json!({"public_listing": true})),
    )
    .await;
    let actions = w.audit_actions().await;
    for expected in [
        "mcp_server.create",
        "mcp_server.pin",
        "mcp_server.unpin",
        "mcp_server.public_listing",
    ] {
        assert!(
            actions.iter().any(|a| a == expected),
            "{expected}: {actions:?}"
        );
    }
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_credential_must_be_usable_by_the_caller_and_match_the_owner_and_auth_kind() {
    let w = world("http_mcp_server_credential_rules").await;
    let own = w.credential_row("api_key", Some(w.org_a), None).await;
    let other_org = w.credential_row("api_key", Some(w.org_b), None).await;
    let platform = w.credential_row("api_key", None, None).await;
    let wrong_kind = w.credential_row("aws", Some(w.org_a), None).await;
    let personal = w
        .credential_row("api_key", Some(w.org_a), Some(w.admin))
        .await;
    let org_admin = w.org_admin(w.org_a);
    let create = |actor: String, body: Value| {
        let w = &w;
        async move {
            w.call("POST", "/admin/v1/mcp-servers", &actor, Some(body))
                .await
        }
    };

    let (status, reply) = create(
        org_admin.clone(),
        static_server("own_key", Some(w.org_a), &own),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    assert_eq!(reply["credential_id"], own.as_str());
    let details = sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = 'mcp_server.create' AND target_id = $1",
        reply["id"].as_str().unwrap()
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(details["credential_id"], own.as_str());

    // Another organization's credential, a user's credential and an unknown id read the same.
    let unknown = CredentialId::new(Ulid::new()).to_string();
    for (name, credential) in [
        ("other_org_key", &other_org),
        ("personal_key", &personal),
        ("unknown_key", &unknown),
    ] {
        let (status, reply) = create(
            org_admin.clone(),
            static_server(name, Some(w.org_a), credential),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{name}: {reply}");
        assert_eq!(reply["error"]["code"], "credential_unavailable", "{name}");
    }
    let (status, reply) = create(
        "platform".to_owned(),
        static_server("personal_by_platform", Some(w.org_a), &personal),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "credential_unavailable");

    // The platform may use a platform credential, but not on an organization's server; an
    // organization's credential does not serve a global server either.
    for (name, org, credential) in [
        ("platform_key_on_org", Some(w.org_a), &platform),
        ("org_key_on_global", None, &own),
    ] {
        let (status, reply) =
            create("platform".to_owned(), static_server(name, org, credential)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{name}: {reply}");
        assert_eq!(reply["error"]["code"], "invalid_server", "{name}");
        assert!(
            reply["error"]["details"]["reason"]
                .as_str()
                .unwrap()
                .contains("own organization"),
            "{name}: {reply}"
        );
    }
    let (status, reply) = create(
        org_admin.clone(),
        static_server("aws_for_static", Some(w.org_a), &wrong_kind),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert!(
        reply["error"]["details"]["reason"]
            .as_str()
            .unwrap()
            .contains("does not match the auth variant"),
        "{reply}"
    );
    // An auth variant that takes no credential refuses one.
    let mut keyless = server("keyless", Some(w.org_a), "https://mcp.example.com/mcp");
    keyless["credential_id"] = json!(own);
    let (status, reply) = create(org_admin.clone(), keyless).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "invalid_server");
    assert_eq!(
        w.server_total().await,
        1,
        "no refused write stored a server"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_submitter_who_can_see_but_not_write_a_credential_cannot_put_it_on_a_server() {
    let w = world("http_mcp_server_credential_submit").await;
    let own = w.credential_row("api_key", Some(w.org_a), None).await;
    let submitter = format!("team-admin:{}", w.team_a);
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &submitter,
            Some(static_server("proposed", Some(w.org_a), &own)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "credential_unavailable");
    assert_eq!(w.server_total().await, 0);
    // The same submission without a credential is accepted: the refusal is about the credential.
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &submitter,
            Some(server(
                "proposed",
                Some(w.org_a),
                "https://mcp.example.com/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_import_that_carries_a_credential_reference_is_refused_and_writes_nothing() {
    let w = world("http_mcp_server_credential_import").await;
    let platform = w.credential_row("api_key", None, None).await;
    let batch = json!({"servers": [static_server("imported", None, &platform)]});
    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(batch),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(w.server_total().await, 0);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_update_keeps_sets_or_clears_the_credential_but_a_signing_key_only_rotates() {
    let w = world("http_mcp_server_credential_update").await;
    let first = w.credential_row("api_key", None, None).await;
    let second = w.credential_row("api_key", None, None).await;
    let put = |id: String, version: Value, body: Value| {
        let w = &w;
        async move {
            w.call_as(
                "PUT",
                &format!("/admin/v1/mcp-servers/{id}"),
                "platform",
                w.admin,
                &[("if-match", version.to_string())],
                Some(body),
            )
            .await
        }
    };
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            Some(static_server("keyed", None, &first)),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let id = created["id"].as_str().unwrap().to_owned();
    let mut kept = static_server("keyed", None, &first);
    kept.as_object_mut().unwrap().remove("credential_id");
    kept["alias"] = json!("keyed_alias");
    let (status, row) = put(id.clone(), created["version"].clone(), kept).await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(
        row["credential_id"],
        first.as_str(),
        "an absent field keeps"
    );
    let (status, row) = put(
        id.clone(),
        row["version"].clone(),
        static_server("keyed", None, &second),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["credential_id"], second.as_str());
    let details = sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = 'mcp_server.update' AND target_id = $1
          ORDER BY at DESC LIMIT 1",
        id
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(details["credential_id"], second.as_str());
    let mut cleared = static_server("keyed", None, &second);
    cleared["credential_id"] = Value::Null;
    let (status, reply) = put(id.clone(), row["version"].clone(), cleared).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "invalid_server", "static needs one");

    let key = w.credential_row("oauth_private_key", None, None).await;
    let next_key = w.credential_row("oauth_private_key", None, None).await;
    let signer = |credential: Option<&str>| {
        let mut body = server("signed", None, "https://mcp.example.com/mcp");
        body["auth"] = json!({"kind": "jwt_signer", "issuer": "https://gw.example.com",
                              "audience": "upstream", "ttl_secs": 60});
        if let Some(credential) = credential {
            body["credential_id"] = json!(credential);
        }
        body
    };
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            Some(signer(Some(&key))),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let signed = created["id"].as_str().unwrap().to_owned();
    let mut swap_to_null = signer(None);
    swap_to_null["credential_id"] = Value::Null;
    for body in [signer(Some(&next_key)), swap_to_null] {
        let (status, reply) = put(signed.clone(), created["version"].clone(), body).await;
        assert_eq!(status, StatusCode::CONFLICT, "{reply}");
        assert_eq!(reply["error"]["code"], "signing_key_rotation_required");
    }
    let (status, row) = put(signed.clone(), created["version"].clone(), signer(None)).await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["credential_id"], key.as_str(), "the signing key stays");
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_variables_credential_is_a_same_owner_integration_secret_and_a_read_shows_only_names() {
    let w = world("http_mcp_server_variables_credential").await;
    let own = w
        .credential_row("integration_secret", Some(w.org_a), None)
        .await;
    let other_org = w
        .credential_row("integration_secret", Some(w.org_b), None)
        .await;
    let platform = w.credential_row("integration_secret", None, None).await;
    let api_key = w.credential_row("api_key", Some(w.org_a), None).await;
    let org_admin = w.org_admin(w.org_a);
    let with_variables = |name: &str, credential: &str| {
        let mut body = server(name, Some(w.org_a), "https://mcp.example.com/mcp");
        body["variables_credential_id"] = json!(credential);
        body
    };

    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &org_admin,
            Some(with_variables("with_globals", &own)),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["variables_credential_id"], own.as_str());
    assert_eq!(created["credential_id"], Value::Null);
    let id = created["id"].as_str().unwrap().to_owned();

    let (status, reply) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            &org_admin,
            Some(with_variables("other_org_globals", &other_org)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{reply}");
    assert_eq!(reply["error"]["code"], "credential_unavailable");
    for (actor, name, credential, reason) in [
        (
            org_admin.as_str(),
            "api_key_globals",
            &api_key,
            "must be an integration_secret",
        ),
        (
            "platform",
            "platform_globals",
            &platform,
            "must belong to the server's owner",
        ),
    ] {
        let (status, reply) = w
            .call(
                "POST",
                "/admin/v1/mcp-servers",
                actor,
                Some(with_variables(name, credential)),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{name}: {reply}");
        assert_eq!(reply["error"]["code"], "invalid_server", "{name}");
        assert!(
            reply["error"]["details"]["reason"]
                .as_str()
                .unwrap()
                .contains(reason),
            "{name}: {reply}"
        );
    }

    sqlx::query!(
        "UPDATE mcp_servers SET variables = $2::jsonb WHERE id = $1",
        litellm_infra_postgres::ids::to_uuid(id.parse::<McpServerId>().unwrap().ulid()),
        json!([
            {"name": "REGION", "scope": "global", "secret": true},
            {"name": "TENANT", "scope": "user", "secret": true}
        ])
    )
    .execute(&w.pool)
    .await
    .unwrap();
    let (status, row) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{id}"),
            &org_admin,
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["global_variable_names"], json!(["REGION"]));
    assert!(row.get("variables").is_none(), "no values: {row}");

    let mut cleared = server("with_globals", Some(w.org_a), "https://mcp.example.com/mcp");
    cleared["variables_credential_id"] = Value::Null;
    let (status, row) = w
        .call_as(
            "PUT",
            &format!("/admin/v1/mcp-servers/{id}"),
            &org_admin,
            w.admin,
            &[("if-match", row["version"].to_string())],
            Some(cleared),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{row}");
    assert_eq!(row["variables_credential_id"], Value::Null);
    let details = sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = 'mcp_server.update' AND target_id = $1",
        id
    )
    .fetch_one(&w.pool)
    .await
    .unwrap();
    assert_eq!(details["variables_credential_id"], Value::Null);
    assert_eq!(w.server_total().await, 1);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn legacy_server_capabilities_are_served_by_the_new_resources() {
    let w = world("http_mcp_ops_legacy").await;
    let url = "https://mcp.example.com/mcp";
    // /v1/mcp/server (create, list, read), /server/health, /server/import, /server/{id}/pin,
    // /make_public and the submission routes each have their resource.
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            Some(server("legacy_one", None, url)),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let id = created["id"].as_str().unwrap();
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{id}"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{id}/health"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers:import",
            "platform",
            Some(json!({"servers": [server("legacy_two", None, url)]})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, _) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-servers/{id}/pin"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let member = format!("member-team:{}", w.team_a);
    let (status, submitted) = w
        .call(
            "POST",
            "/admin/v1/mcp-server-submissions",
            &member,
            Some(server(
                "legacy_proposed",
                Some(w.org_a),
                "https://mcp.example.org/mcp",
            )),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{submitted}");
    let sid = submitted["id"].as_str().unwrap();
    let (status, _) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-server-submissions/{sid}/approve"),
            &w.org_admin(w.org_a),
            Some(json!({})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    w.close().await;
}

mod draft_oauth {
    use litellm_app::mcp::draft_oauth::{DraftCallbacks, DraftOAuth, DraftOAuthConfig, OpsDrafts};
    use litellm_app::oauth::OAuthConfig;
    use litellm_app::oauth::authorize::UpstreamResult;
    use litellm_domain::oauth::redirect::RedirectPolicy;

    use super::*;
    use crate::app::mcp::draft_oauth::{Actors, Lock, Upstream, Users};
    use crate::app::oauth::support::{MemFlows, TestClock, shared_keys};

    type Relay = DraftOAuth<
        OpsDrafts<Ops>,
        Upstream,
        MemFlows,
        Lock,
        Users,
        Actors,
        litellm_app::oauth::SharedKeys,
    >;

    fn with_relay(w: &mut World) -> (Arc<Relay>, Upstream) {
        let upstream = Upstream::default();
        let base = Url::parse("https://gw.example.com").unwrap();
        let relay = Arc::new(DraftOAuth::new(
            OpsDrafts(w.ops.clone()),
            upstream.clone(),
            MemFlows::default(),
            Lock::default(),
            Users { org: w.org_a },
            Actors,
            shared_keys(),
            Arc::new(litellm_api_http::admin::mcp_servers::draft_definition),
            Arc::new(TestClock::new()),
            Arc::new(
                OAuthConfig::new(
                    base.clone(),
                    RedirectPolicy {
                        gateway_origin: base,
                        trusted_https: Vec::new(),
                        native_callbacks: Vec::new(),
                    },
                )
                .with_console_served(true),
            ),
            DraftOAuthConfig {
                ephemeral_ttl: Duration::from_secs(600),
                state_ttl: Duration::from_secs(600),
                lock_ttl: Duration::from_secs(5),
                lock_poll: Duration::from_millis(10),
            },
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&w.pools)),
        ));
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
        let routes = litellm_api_http::admin::mcp_server_ops::draft_oauth_router(
            MasterOnly(proxies),
            w.ops.clone(),
            relay.clone(),
            edge,
        );
        w.app = w.app.clone().merge(routes);
        (relay, upstream)
    }

    async fn server_count(w: &World) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_servers"#)
            .fetch_one(&w.pool)
            .await
            .unwrap()
    }

    fn relayed(org: OrgId) -> Value {
        let mut body = server("relayed", Some(org), "https://mcp.example.org/mcp");
        body["auth"] = json!({"kind": "oauth_delegate", "dcr_bridge": false});
        body
    }

    /// The administration authority of the route tests: the master-key authority, plus a platform
    /// viewer (`x-actor: viewer`) and a caller that is not authenticated (`x-actor: anonymous`).
    #[derive(Clone)]
    struct Gate(MasterOnly);

    impl litellm_api_http::admin::extract::AdminAuthority for Gate {
        async fn authenticate(
            &self,
            parts: &http::request::Parts,
        ) -> Result<
            litellm_api_http::admin::extract::AdminCaller,
            litellm_api_http::admin::error::AdminError,
        > {
            let actor = parts.headers.get("x-actor").and_then(|v| v.to_str().ok());
            if actor == Some("anonymous") {
                return Err(litellm_app::auth::AuthError::Unauthenticated.into());
            }
            let mut caller = self.0.authenticate(parts).await?;
            if actor == Some("viewer") {
                caller.actor.subject = Subject {
                    caller: Caller::Session {
                        user: UserId::new(Ulid::new()),
                    },
                    grants: vec![RoleGrant {
                        role: Role::PlatformViewer,
                        scope: RoleScope::Platform,
                    }],
                };
            }
            Ok(caller)
        }
    }

    async fn send(app: &Router, path: &str, actor: &str, body: Value) -> (StatusCode, Value) {
        let mut request = Request::builder()
            .method("POST")
            .uri(path)
            .header("host", "gateway.test")
            .header("x-actor", actor)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([10, 0, 0, 1], 50_000))));
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_saved_server_registration_route_answers_201_404_409_403_and_401() {
        let mut w = world("http_mcp_ops_saved_client_route").await;
        let (relay, upstream) = with_relay(&mut w);
        let proxies = TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        };
        let gated = litellm_api_http::admin::mcp_server_ops::draft_oauth_router(
            Gate(MasterOnly(proxies.clone())),
            w.ops.clone(),
            relay,
            PublicEdge {
                trusted_proxies: proxies,
                cookies: CookieConfig {
                    secure: false,
                    domain: None,
                },
            },
        );
        let org = w.org_a;
        let admin = w.org_admin(org);
        let mut ids = Vec::new();
        for name in ["route_first", "route_second"] {
            let mut body = relayed(org);
            body["name"] = json!(name);
            let (status, reply) = w
                .call("POST", "/admin/v1/mcp-servers", &admin, Some(body))
                .await;
            assert_eq!(status, StatusCode::CREATED, "{reply}");
            ids.push(reply["id"].as_str().unwrap().to_owned());
        }
        let path = |id: &str| format!("/admin/v1/mcp-servers/{id}/oauth-client/register");

        // 401: no authenticated caller; 403: a caller who sees the server but may not write it;
        // 404: another organization's administrator, and ids that name nothing. Nothing of these
        // reaches the upstream.
        let (status, _) = send(&gated, &path(&ids[0]), "anonymous", json!({})).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, refused) = send(&gated, &path(&ids[0]), "viewer", json!({})).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{refused}");
        let stranger = w.org_admin(w.org_b);
        let (status, _) = send(&gated, &path(&ids[0]), &stranger, json!({})).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        for id in [Ulid::new().to_string(), "not-a-server".to_owned()] {
            let (status, _) = send(&gated, &path(&id), &admin, json!({})).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{id}");
        }
        assert!(lock(&upstream.0.registrations).is_empty());

        // 201: the owner's administrator registers; the reply never carries a secret and the
        // client row is linked to the server.
        let (status, client) = send(&gated, &path(&ids[0]), &admin, json!({})).await;
        assert_eq!(status, StatusCode::CREATED, "{client}");
        assert_eq!(client["client_id"], "minted-1");
        assert_eq!(client["has_client_secret"], false);
        assert!(client.get("client_secret").is_none());
        let linked = sqlx::query_scalar!(
            r#"SELECT (s.oauth_client_id = c.id) AS "linked!"
                 FROM mcp_oauth_clients c JOIN mcp_servers s ON s.id = c.server_id
                WHERE c.server_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(ids[0].parse::<McpServerId>().unwrap().ulid())
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert!(linked);

        // 409: a server has one client; the second asks nothing of the upstream, and the other
        // server is unaffected.
        let (status, again) = send(&gated, &path(&ids[0]), &admin, json!({})).await;
        assert_eq!(status, StatusCode::CONFLICT, "{again}");
        assert_eq!(again["error"]["code"], "oauth_client_exists");
        assert_eq!(lock(&upstream.0.registrations).len(), 1);
        let (status, _) = send(&gated, &path(&ids[1]), &admin, json!({})).await;
        assert_eq!(status, StatusCode::CREATED);
        w.close().await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_drafts_oauth_relay_serves_its_creator_and_creates_nothing_until_the_draft_is_saved()
    {
        let mut w = world("http_mcp_ops_draft_oauth").await;
        let (relay, upstream) = with_relay(&mut w);
        let org = w.org_a;
        let admin = w.org_admin(org);
        let (status, reply) = w
            .call(
                "POST",
                "/admin/v1/mcp-server-drafts",
                &admin,
                Some(relayed(org)),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{reply}");
        let id = reply["id"].as_str().unwrap().to_owned();
        let register = format!("/admin/v1/mcp-server-drafts/{id}/oauth/register");
        let authorize = format!("/admin/v1/mcp-server-drafts/{id}/oauth/authorize");

        // Another administrator, even of the same organization, finds no draft to relay.
        for (path, body) in [
            (&register, json!({})),
            (&authorize, json!({"return_to": "/ui/servers"})),
        ] {
            let (status, _) = w
                .call_as("POST", path, &admin, w.other, &[], Some(body))
                .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
        }
        assert!(lock(&upstream.0.registrations).is_empty());
        assert!(lock(&upstream.0.authorizations).is_empty());

        // The creator registers a client and authorizes with it.
        let (status, client) = w.call("POST", &register, &admin, Some(json!({}))).await;
        assert_eq!(status, StatusCode::CREATED, "{client}");
        assert_eq!(client["client_id"], "minted-1");
        assert_eq!(client["has_client_secret"], false);
        let (status, started) = w
            .call(
                "POST",
                &authorize,
                &admin,
                Some(json!({"return_to": "/ui/servers", "scopes": ["mcp.read"]})),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{started}");
        let url = Url::parse(started["authorization_url"].as_str().unwrap()).unwrap();
        let state = url
            .query_pairs()
            .find(|(name, _)| name == "state")
            .map(|(_, value)| value.into_owned())
            .unwrap();
        let (status, refused) = w
            .call(
                "POST",
                &authorize,
                &admin,
                Some(json!({"return_to": "https://evil.example/"})),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");

        // The callback of another user continues nothing; the creator's attaches the token.
        let code = || UpstreamResult::Code {
            code: "upstream-code",
            state: &state,
            issuer: Some("https://idp.example/"),
        };
        assert!(relay.callback(w.other, code()).await.is_err());
        let state_after_theft = relay.callback(w.admin, code()).await.unwrap();
        assert!(
            state_after_theft.is_none(),
            "the refused attempt consumed the state"
        );
        let (status, started) = w
            .call(
                "POST",
                &authorize,
                &admin,
                Some(json!({"return_to": "/ui/servers"})),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{started}");
        let url = Url::parse(started["authorization_url"].as_str().unwrap()).unwrap();
        let state = url
            .query_pairs()
            .find(|(name, _)| name == "state")
            .map(|(_, value)| value.into_owned())
            .unwrap();
        let to = relay
            .callback(
                w.admin,
                UpstreamResult::Code {
                    code: "upstream-code",
                    state: &state,
                    issuer: Some("https://idp.example/"),
                },
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(to, "/ui/servers?mcp_draft_oauth=connected");
        let path = format!("/admin/v1/mcp-server-drafts/{id}");
        let (_, shown) = w.call("GET", &path, &admin, None).await;
        assert_eq!(shown["has_oauth_token"], true);
        assert_eq!(shown["oauth_client"]["client_id"], "minted-1");
        assert!(!shown.to_string().contains("draft-access-token"));

        // Nothing of it is a server (a stored client needs one) or a credential yet.
        assert_eq!(server_count(&w).await, 0);
        assert!(lock(&w.tokens.0).is_empty());

        // A member cannot open a draft at all; saving is the ordinary, checked route.
        let (status, _) = w
            .call_as(
                "POST",
                "/admin/v1/mcp-server-drafts",
                &format!("member:{org}"),
                w.other,
                &[],
                Some(relayed(org)),
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, saved) = w
            .call("POST", &format!("{path}/save"), &admin, Some(relayed(org)))
            .await;
        assert_eq!(status, StatusCode::CREATED, "{saved}");
        assert_eq!(server_count(&w).await, 1);
        let server_id: McpServerId = saved["id"].as_str().unwrap().parse().unwrap();
        let linked = sqlx::query!(
            r#"SELECT c.client_id AS "client_id!", c.issuer AS "issuer!",
                  (s.oauth_client_id = c.id) AS "linked!"
             FROM mcp_oauth_clients c JOIN mcp_servers s ON s.id = c.server_id
            WHERE c.server_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(server_id.ulid())
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert_eq!(linked.client_id, "minted-1");
        assert!(linked.linked);
        let migrated = lock(&w.tokens.0).clone();
        assert_eq!(migrated.len(), 1);
        assert_eq!(migrated[0].3, "draft-access-token");
        w.close().await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn forwarded_host_headers_never_change_the_console_callback_a_draft_flow_sends() {
        let mut w = world("http_mcp_ops_draft_console_callback").await;
        let (_relay, upstream) = with_relay(&mut w);
        let org = w.org_a;
        let admin = w.org_admin(org);
        let (status, reply) = w
            .call(
                "POST",
                "/admin/v1/mcp-server-drafts",
                &admin,
                Some(relayed(org)),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{reply}");
        let id = reply["id"].as_str().unwrap().to_owned();
        let register = format!("/admin/v1/mcp-server-drafts/{id}/oauth/register");
        let authorize = format!("/admin/v1/mcp-server-drafts/{id}/oauth/authorize");
        // The request's own host is `gateway.test`; the forwarded headers name another one. Neither
        // is the configured external base, and neither reaches the redirect.
        let forged = [
            ("x-forwarded-host", "evil.example".to_owned()),
            ("x-forwarded-proto", "http".to_owned()),
            ("forwarded", "host=evil.example;proto=http".to_owned()),
        ];
        let (status, client) = w
            .call_as("POST", &register, &admin, w.admin, &forged, Some(json!({})))
            .await;
        assert_eq!(status, StatusCode::CREATED, "{client}");
        let (status, started) = w
            .call_as(
                "POST",
                &authorize,
                &admin,
                w.admin,
                &forged,
                Some(json!({"return_to": "/ui/servers"})),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{started}");
        let console = "https://gw.example.com/ui/mcp/oauth/callback";
        assert_eq!(
            lock(&upstream.0.registrations)[0].redirect_uris,
            [console, "https://gw.example.com/callback"]
        );
        let seen = lock(&upstream.0.authorizations).clone();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].redirect, console);
        w.close().await;
    }

    /// The draft relay over the production user directory (`PgCredentialUsers`), which resolves
    /// only an active user with a home organization: the organization whose key seals the token.
    fn with_directory_relay(w: &mut World) -> Upstream {
        let upstream = Upstream::default();
        let base = Url::parse("https://gw.example.com").unwrap();
        let relay = Arc::new(DraftOAuth::new(
            OpsDrafts(w.ops.clone()),
            upstream.clone(),
            MemFlows::default(),
            Lock::default(),
            litellm_infra_postgres::mcp_user_directory::PgCredentialUsers::new(&w.pools),
            Actors,
            shared_keys(),
            Arc::new(litellm_api_http::admin::mcp_servers::draft_definition),
            Arc::new(TestClock::new()),
            Arc::new(
                OAuthConfig::new(
                    base.clone(),
                    RedirectPolicy {
                        gateway_origin: base,
                        trusted_https: Vec::new(),
                        native_callbacks: Vec::new(),
                    },
                )
                .with_console_served(true),
            ),
            DraftOAuthConfig {
                ephemeral_ttl: Duration::from_secs(600),
                state_ttl: Duration::from_secs(600),
                lock_ttl: Duration::from_secs(5),
                lock_poll: Duration::from_millis(10),
            },
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&w.pools)),
        ));
        let proxies = TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        };
        let routes = litellm_api_http::admin::mcp_server_ops::draft_oauth_router(
            MasterOnly(proxies.clone()),
            w.ops.clone(),
            relay,
            PublicEdge {
                trusted_proxies: proxies,
                cookies: CookieConfig {
                    secure: false,
                    domain: None,
                },
            },
        );
        w.app = w.app.clone().merge(routes);
        upstream
    }

    /// Ruling 117: a draft's token is sealed under its creator's home organization, and there is no
    /// platform-level sealing key. A platform administrator with no home organization is refused
    /// 403 on authorize, kept fail closed, and nothing reaches the upstream authorization server;
    /// once the same administrator has a home organization the authorization starts.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_platform_admin_without_a_home_org_is_refused_draft_authorize_and_nothing_reaches_upstream()
     {
        let mut w = world("http_mcp_ops_draft_oauth_no_home_org").await;
        let upstream = with_directory_relay(&mut w);
        let (status, reply) = w
            .call(
                "POST",
                "/admin/v1/mcp-server-drafts",
                "platform",
                Some(relayed_global()),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{reply}");
        let id = reply["id"].as_str().unwrap().to_owned();
        let authorize = format!("/admin/v1/mcp-server-drafts/{id}/oauth/authorize");
        let body = json!({"return_to": "/ui/servers", "scopes": ["mcp.read"]});

        let (status, refused) = w
            .call("POST", &authorize, "platform", Some(body.clone()))
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{refused}");
        assert!(
            lock(&upstream.0.registrations).is_empty(),
            "no client is minted"
        );
        assert!(
            lock(&upstream.0.authorizations).is_empty(),
            "no authorization is started"
        );

        sqlx::query!(
            "UPDATE users SET home_org_id = $2 WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(w.admin.ulid()),
            litellm_infra_postgres::ids::to_uuid(w.org_a.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let (status, started) = w.call("POST", &authorize, "platform", Some(body)).await;
        assert_eq!(status, StatusCode::OK, "{started}");
        let seen = lock(&upstream.0.authorizations).clone();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].org, w.org_a, "sealed under the home organization");
        w.close().await;
    }

    fn relayed_global() -> Value {
        let mut body = server("relayed_global", None, "https://mcp.example.org/mcp");
        body["auth"] = json!({"kind": "oauth_delegate", "dcr_bridge": false});
        body
    }
}

/// The JWK Set cache time of the signing key routes: a retired key stays published for the longest
/// token lifetime (300 s) plus this.
const JWKS_CACHE: Duration = Duration::from_secs(600);

/// Credential rows that grow as a test stores credentials, as a reloaded snapshot would hold them.
#[derive(Clone, Default)]
struct SharedRows(Arc<Mutex<Vec<CredentialRow>>>);

impl CredentialRows for SharedRows {
    fn row(&self, id: CredentialId) -> Option<CredentialRow> {
        lock(&self.0).iter().find(|row| row.id == id).cloned()
    }
}

fn signer_pem() -> String {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, 2048)
        .unwrap()
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string()
}

fn suite_audit() -> AuditEntry {
    AuditEntry {
        id: litellm_domain::ids::EventId::new(Ulid::new()),
        actor_kind: litellm_ports::tenancy::AuditActorKind::System,
        actor_id: "suite".to_owned(),
    }
}

impl World {
    /// Seals and stores a credential of `owner` and makes its row readable to the signing key
    /// routes.
    async fn stored_credential(
        &self,
        owner: Option<OrgId>,
        kind: CredentialKind,
        payload: Value,
    ) -> CredentialId {
        store_credential(
            &self.sealing,
            &self.rows,
            &self.pools,
            &kek(),
            owner,
            kind,
            payload,
        )
        .await
    }

    async fn rsa_key(&self, owner: Option<OrgId>, kid: Option<&str>) -> CredentialId {
        self.stored_credential(
            owner,
            CredentialKind::OauthPrivateKey,
            json!({"private_key_pem": signer_pem(), "key_id": kid}),
        )
        .await
    }

    /// A `jwt_signer` server of `owner` signing with `current`, written through the repository so
    /// that a case can also make one with no signing key.
    async fn jwt_signer_server(
        &self,
        owner: Option<OrgId>,
        name: &str,
        current: Option<CredentialId>,
    ) -> McpServerId {
        let mut def = parse_def(&server(name, owner, "https://mcp.example.com/mcp"));
        def.owner_org = owner;
        def.auth = litellm_domain::mcp::auth::UpstreamAuth::JwtSigner {
            issuer: "https://gw.example.com".to_owned(),
            audience: "https://mcp.example.com".to_owned(),
            ttl_secs: 300,
        };
        let id = McpServerId::new(Ulid::new());
        McpServerRepo::create(
            &PgMcpServerRepo::new(&self.pools),
            &suite_audit(),
            id,
            &def,
            litellm_domain::money::Money::ZERO,
            &litellm_ports::mcp::ServerCredentialRefs {
                credential: current,
                ..Default::default()
            },
            self.admin,
            None,
            None,
        )
        .await
        .unwrap();
        id
    }

    /// The `kid`s the gateway publishes for `server` now: its current key, then the next and
    /// retired keys the store says are published.
    async fn published_kids(&self, server: McpServerId) -> Vec<String> {
        let repo = PgMcpServerRepo::new(&self.pools);
        let row = repo.get(server).await.unwrap().unwrap();
        let rotated = litellm_ports::mcp::SigningKeyRepo::published_signing_keys(&repo, &[server])
            .await
            .unwrap();
        let secrets = CredentialServerSecrets::new(
            Arc::clone(&self.sealing),
            NoReferences,
            self.rows.clone(),
        );
        litellm_app::mcp::server_credentials::published_signing_keys(&secrets, &[row], &rotated)
            .await
            .iter()
            .map(|key| key["kid"].as_str().unwrap().to_owned())
            .collect()
    }

    async fn current_credential(&self, server: McpServerId) -> Option<CredentialId> {
        PgMcpServerRepo::new(&self.pools)
            .get(server)
            .await
            .unwrap()
            .unwrap()
            .credential_id
    }
}

fn states(reply: &Value) -> Vec<(String, String)> {
    reply["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| {
            (
                key["state"].as_str().unwrap().to_owned(),
                key["kid"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

fn pair(state: &str, kid: &str) -> (String, String) {
    (state.to_owned(), kid.to_owned())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_next_key_is_published_without_signing_and_promoting_it_retires_the_old_key_for_the_overlap()
 {
    let w = world("http_mcp_signing_rotation").await;
    let old = w.rsa_key(None, Some("key-old")).await;
    let id = w.jwt_signer_server(None, "signer", Some(old)).await;
    let path = format!("/admin/v1/mcp-servers/{id}/signing-keys");
    let (status, listed) = w.call("GET", &path, "platform", None).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    assert_eq!(states(&listed), [pair("current", "key-old")]);
    assert_eq!(w.published_kids(id).await, ["key-old"]);

    let new = w.rsa_key(None, Some("key-new")).await;
    let (status, added) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": new.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{added}");
    assert_eq!(
        states(&added),
        [pair("current", "key-old"), pair("next", "key-new")]
    );
    assert!(
        !added.to_string().contains("PRIVATE KEY"),
        "no key material in a reply"
    );
    assert_eq!(
        w.current_credential(id).await,
        Some(old),
        "a next key does not sign"
    );
    assert_eq!(w.published_kids(id).await, ["key-old", "key-new"]);

    let (status, promoted) = w
        .call("POST", &format!("{path}/promote"), "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{promoted}");
    assert_eq!(
        states(&promoted),
        [pair("current", "key-new"), pair("retired", "key-old")]
    );
    assert_eq!(w.current_credential(id).await, Some(new));
    let retired = &promoted["keys"][1];
    let retired_at: jiff::Timestamp = retired["retired_at"].as_str().unwrap().parse().unwrap();
    let until: jiff::Timestamp = retired["publish_until"].as_str().unwrap().parse().unwrap();
    assert_eq!(
        until.duration_since(retired_at),
        jiff::SignedDuration::from_secs(300 + 600),
        "the overlap is the longest token lifetime plus the JWK Set cache time"
    );
    assert_eq!(w.published_kids(id).await, ["key-new", "key-old"]);

    // When the window ends the retired key leaves the JWK Set; its row stays as the record.
    sqlx::query!(
        "UPDATE mcp_signing_keys SET retired_at = now() - interval '2 seconds',
                publish_until = now() - interval '1 second'
          WHERE credential_id = $1",
        litellm_infra_postgres::ids::to_uuid(old.ulid())
    )
    .execute(&w.pool)
    .await
    .unwrap();
    assert_eq!(w.published_kids(id).await, ["key-new"]);
    let (_, listed) = w.call("GET", &path, "platform", None).await;
    assert_eq!(
        states(&listed),
        [pair("current", "key-new"), pair("retired", "key-old")]
    );
    let actions = w.audit_actions().await;
    assert!(
        actions.contains(&"mcp_server.signing_key_add".to_owned()),
        "{actions:?}"
    );
    assert!(
        actions.contains(&"mcp_server.signing_key_promote".to_owned()),
        "{actions:?}"
    );
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_retired_or_current_credential_is_refused_as_a_next_key_so_a_retired_key_never_signs_again()
 {
    let w = world("http_mcp_signing_reuse").await;
    let old = w.rsa_key(None, Some("key-old")).await;
    let id = w.jwt_signer_server(None, "signer", Some(old)).await;
    let other_current = w.rsa_key(None, Some("key-other")).await;
    let other = w
        .jwt_signer_server(None, "other_signer", Some(other_current))
        .await;
    let path = format!("/admin/v1/mcp-servers/{id}/signing-keys");
    let new = w.rsa_key(None, Some("key-new")).await;
    let (status, _) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": new.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, _) = w
        .call("POST", &format!("{path}/promote"), "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK);

    for (server, credential) in [(id, old), (other, old), (id, new), (id, other_current)] {
        let (status, reply) = w
            .call(
                "POST",
                &format!("/admin/v1/mcp-servers/{server}/signing-keys"),
                "platform",
                Some(json!({"credential_id": credential.to_string()})),
            )
            .await;
        assert_eq!(status, StatusCode::CONFLICT, "{reply}");
        assert_eq!(reply["error"]["code"], "signing_key_taken", "{reply}");
    }
    assert_eq!(w.current_credential(id).await, Some(new));
    assert_eq!(w.current_credential(other).await, Some(other_current));
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_next_key_must_be_an_owned_rsa_key_with_an_unused_kid_and_only_one_waits() {
    let w = world("http_mcp_signing_refusals").await;
    let current = w.rsa_key(None, Some("key-1")).await;
    let id = w.jwt_signer_server(None, "signer", Some(current)).await;
    let path = format!("/admin/v1/mcp-servers/{id}/signing-keys");
    let refusals = [
        (
            w.rsa_key(Some(w.org_a), Some("org-key")).await,
            "credential_id",
        ),
        (CredentialId::new(Ulid::new()), "credential_id"),
        (
            w.stored_credential(None, CredentialKind::ApiKey, json!({"api_key": "k-1"}))
                .await,
            "rsa_private_key_with_kid",
        ),
        (w.rsa_key(None, None).await, "rsa_private_key_with_kid"),
        (w.rsa_key(None, Some("key-1")).await, "kid_in_use"),
    ];
    for (credential, reason) in refusals {
        let (status, reply) = w
            .call(
                "POST",
                &path,
                "platform",
                Some(json!({"credential_id": credential.to_string()})),
            )
            .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{reason}: {reply}"
        );
        assert_eq!(reply["error"]["code"], "signing_key_unusable", "{reply}");
        assert_eq!(reply["error"]["details"]["reason"], reason, "{reply}");
    }
    let (status, _) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": "nope"})),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let first = w.rsa_key(None, Some("key-2")).await;
    let (status, _) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": first.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let second = w.rsa_key(None, Some("key-3")).await;
    let (status, reply) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": second.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{reply}");
    assert_eq!(reply["error"]["code"], "next_key_exists");
    let (status, reply) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": first.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{reply}");
    assert_eq!(
        reply["error"]["code"], "signing_key_taken",
        "the waiting key again"
    );
    assert_eq!(w.current_credential(id).await, Some(current));
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn promoting_without_a_next_key_or_rotating_a_server_that_does_not_sign_is_refused() {
    let w = world("http_mcp_signing_no_next").await;
    let current = w.rsa_key(None, Some("key-1")).await;
    let id = w.jwt_signer_server(None, "signer", Some(current)).await;
    let (status, reply) = w
        .call(
            "POST",
            &format!("/admin/v1/mcp-servers/{id}/signing-keys/promote"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{reply}");
    assert_eq!(reply["error"]["code"], "no_next_key");
    assert_eq!(w.current_credential(id).await, Some(current));

    let plain = w.add_server("plain", json!({"kind": "none"})).await;
    let key = w.rsa_key(None, Some("key-2")).await;
    for (method, suffix, body) in [
        ("GET", "", None),
        ("POST", "", Some(json!({"credential_id": key.to_string()}))),
        ("POST", "/promote", None),
    ] {
        let (status, reply) = w
            .call(
                method,
                &format!("/admin/v1/mcp-servers/{plain}/signing-keys{suffix}"),
                "platform",
                body,
            )
            .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{method} {suffix}: {reply}"
        );
        assert_eq!(reply["error"]["code"], "not_jwt_signer");
    }
    let unknown = McpServerId::new(Ulid::new());
    let (status, _) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{unknown}/signing-keys"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    w.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn signing_keys_are_read_and_rotated_only_by_who_may_read_and_write_the_server() {
    let w = world("http_mcp_signing_authz").await;
    let platform = w
        .jwt_signer_server(
            None,
            "platform_signer",
            Some(w.rsa_key(None, Some("p-1")).await),
        )
        .await;
    let org_key = w.rsa_key(Some(w.org_a), Some("o-1")).await;
    let org = w
        .jwt_signer_server(Some(w.org_a), "org_signer", Some(org_key))
        .await;
    let platform_next = w.rsa_key(None, Some("p-2")).await;
    let org_next = w.rsa_key(Some(w.org_a), Some("o-2")).await;
    let admin_a = w.org_admin(w.org_a);
    let admin_b = w.org_admin(w.org_b);
    let member = format!("member-team:{}", w.team_a);
    let calls = |server: McpServerId, next: CredentialId| {
        [
            (
                "GET",
                format!("/admin/v1/mcp-servers/{server}/signing-keys"),
                None,
            ),
            (
                "POST",
                format!("/admin/v1/mcp-servers/{server}/signing-keys"),
                Some(json!({"credential_id": next.to_string()})),
            ),
            (
                "POST",
                format!("/admin/v1/mcp-servers/{server}/signing-keys/promote"),
                None,
            ),
        ]
    };
    // Who cannot read the server finds nothing; who can read but not write is forbidden.
    let cases: [(&str, McpServerId, CredentialId, [StatusCode; 3]); 5] = [
        (
            &admin_a,
            platform,
            platform_next,
            [StatusCode::NOT_FOUND; 3],
        ),
        (&admin_b, org, org_next, [StatusCode::NOT_FOUND; 3]),
        (&member, org, org_next, [StatusCode::NOT_FOUND; 3]),
        ("grantless", org, org_next, [StatusCode::NOT_FOUND; 3]),
        (
            "platform-viewer",
            platform,
            platform_next,
            [StatusCode::OK, StatusCode::FORBIDDEN, StatusCode::FORBIDDEN],
        ),
    ];
    for (actor, server, next, expected) in cases {
        for ((method, path, body), want) in calls(server, next).into_iter().zip(expected) {
            let (status, reply) = w.call(method, &path, actor, body).await;
            assert_eq!(status, want, "{actor} {method} {path}: {reply}");
        }
    }
    assert_eq!(w.current_credential(org).await, Some(org_key));
    assert!(
        !w.audit_actions()
            .await
            .iter()
            .any(|action| action.starts_with("mcp_server.signing_key")),
        "a refused rotation writes nothing"
    );

    // The organization's own administrator rotates its server.
    let path = format!("/admin/v1/mcp-servers/{org}/signing-keys");
    let (status, reply) = w
        .call(
            "POST",
            &path,
            &admin_a,
            Some(json!({"credential_id": org_next.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{reply}");
    let (status, reply) = w
        .call("POST", &format!("{path}/promote"), &admin_a, None)
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(w.current_credential(org).await, Some(org_next));
    w.close().await;
}

/// A server update never changes the signing key of a `jwt_signer` server: the 409 names the
/// rotation routes, and adding a next key and promoting it there is what changes it.
#[tokio::test(flavor = "multi_thread")]
async fn a_signing_credential_changes_through_the_rotation_routes_and_never_through_an_update() {
    let w = world("http_mcp_signing_update_or_rotate").await;
    let old = w.rsa_key(None, Some("key-old")).await;
    let new = w.rsa_key(None, Some("key-new")).await;
    let signer = |credential: CredentialId| {
        let mut body = server("signed", None, "https://mcp.example.com/mcp");
        body["auth"] = json!({"kind": "jwt_signer", "issuer": "https://gw.example.com",
                              "audience": "upstream", "ttl_secs": 60});
        body["credential_id"] = json!(credential.to_string());
        body
    };
    let (status, created) = w
        .call(
            "POST",
            "/admin/v1/mcp-servers",
            "platform",
            Some(signer(old)),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    let id: McpServerId = created["id"].as_str().unwrap().parse().unwrap();

    let (status, reply) = w
        .call_as(
            "PUT",
            &format!("/admin/v1/mcp-servers/{id}"),
            "platform",
            w.admin,
            &[("if-match", created["version"].to_string())],
            Some(signer(new)),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{reply}");
    assert_eq!(reply["error"]["code"], "signing_key_rotation_required");
    let message = reply["error"]["message"].as_str().unwrap();
    assert!(
        message.contains("/admin/v1/mcp-servers/{id}/signing-keys")
            && message.contains("/signing-keys/promote"),
        "the refusal names the rotation routes: {message}"
    );
    assert_eq!(w.current_credential(id).await, Some(old));

    let path = format!("/admin/v1/mcp-servers/{id}/signing-keys");
    let (status, added) = w
        .call(
            "POST",
            &path,
            "platform",
            Some(json!({"credential_id": new.to_string()})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{added}");
    let (status, promoted) = w
        .call("POST", &format!("{path}/promote"), "platform", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{promoted}");
    assert_eq!(w.current_credential(id).await, Some(new));
    let (status, read) = w
        .call(
            "GET",
            &format!("/admin/v1/mcp-servers/{id}"),
            "platform",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{read}");
    assert_eq!(read["credential_id"], new.to_string());
    w.close().await;
}

/// Seals `payload` under `kek`, stores it as a credential of `owner` and makes its row readable to
/// the signing key routes over `rows`.
async fn store_credential(
    sealing: &Sealing,
    rows: &SharedRows,
    pools: &PgPools,
    kek: &KekId,
    owner: Option<OrgId>,
    kind: CredentialKind,
    payload: Value,
) -> CredentialId {
    let scope = owner.map_or(litellm_ports::config::ConfigScope::Global, |org| {
        litellm_ports::config::ConfigScope::Org(org)
    });
    let new = sealing
        .prepare_new(
            scope,
            None,
            &format!("signing-{}", Ulid::new()),
            kind,
            payload.to_string().as_bytes(),
            None,
            Vec::new(),
            kek,
        )
        .unwrap();
    let version =
        litellm_ports::credentials::CredentialRepo::insert(&PgCredentialRepo::new(pools), &new)
            .await
            .unwrap();
    lock(&rows.0).push(CredentialRow {
        id: new.id,
        owner_org: owner,
        owner_user_id: None,
        name: new.name.clone(),
        kind,
        allowed_provider: None,
        allowed_origins: Vec::new(),
        sealed: new.sealed.clone(),
        version,
    });
    new.id
}

/// The signing keys behind the sample rig's JWT signer servers: one sealer and the credential rows
/// it opens, shared by the signing key routes and by the rig that stores the keys, as the
/// snapshot a production instance reloads would hold them.
#[derive(Clone)]
pub(crate) struct SampleSigning {
    sealing: Arc<Sealing>,
    rows: SharedRows,
    kek: KekId,
}

impl SampleSigning {
    /// Seals under `kek`, the KEK the rig makes active.
    pub(crate) fn new(base: &crate::http_identity::Base, kek: KekId) -> SampleSigning {
        SampleSigning {
            sealing: Arc::new(CredentialService::new(
                PgCredentialRepo::new(&base.pools),
                key_ring_of(kek.clone()),
                Arc::new(PlaintextCache::new(Duration::from_secs(60), 16)),
            )),
            rows: SharedRows::default(),
            kek,
        }
    }

    /// A gateway-wide RSA signing key named `kid`, sealed under the rig's active KEK: the
    /// management API makes no `oauth_private_key` credential, so the rig stores it.
    pub(crate) async fn platform_key(
        &self,
        base: &crate::http_identity::Base,
        kid: &str,
    ) -> CredentialId {
        store_credential(
            &self.sealing,
            &self.rows,
            &base.pools,
            &self.kek,
            None,
            CredentialKind::OauthPrivateKey,
            json!({"private_key_pem": signer_pem(), "key_id": kid}),
        )
        .await
    }
}
