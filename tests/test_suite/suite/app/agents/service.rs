//! The agent registry use cases (plan P9 Task 28, design §8.23.7) on the rig's real PostgreSQL,
//! the real outbound client and the real URL policy.
//!
//! D2 exception: the peer is a local server that serves fixed answers and records connections,
//! the credential store and the embedder are typed stand-ins that record what the registry asks
//! them. They check this repository's authorization, outbound policy, audit and ranking flow.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode, header};
use axum::routing::{any, get};
use axum::serve::ListenerExt;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::agents::SystemTeamSealer;
use litellm_app::agents::{
    AgentCredentials, AgentDeps, AgentError, AgentService, AgentTimeouts, CredentialEdit,
    CredentialEdits, CredentialOwner, CredentialsUnavailable, DiscoverRequest, DiscoveryMode,
    IdempotencyRequest, ListQuery, MASK, SearchQuery,
};
use litellm_app::auth::Principal;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::router::smart::Embedder;
use litellm_app::secrets::TeamSealer;
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{
    AgentId, CredentialId, EventId, GrantId, McpServerId, ModelGroupId, OrgId, TeamId, UserId,
};
use litellm_domain::platform::agent::kill_switch::{
    KillAuth, KillMethod, KillOutcome, KillSwitchConfig,
};
use litellm_domain::platform::agent::record::{
    AgentDefinition, AgentMcpTool, AgentSpec, CardVersion, ExecutionMode, MODEL_GROUP_BACKEND,
    ModelGroupRef, Publicity, SpecInvalid,
};
use litellm_infra_http::{HttpAgentOutbound, HttpClients, HttpConfig};
use litellm_infra_postgres::agents::{PgAgentGrants, PgAgentRepo, PgSearchModels};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::Grantee;
use litellm_ports::platform::{AgentRepo, AgentScope};
use litellm_ports::secrets::KekId;
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::tenant::GroupPolicy;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio::task::JoinHandle;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::app::subcall::{mark_system, org_system_team};
use crate::support::bounded;

const CANARY: &str = "canary-secret-7f3a91";

struct Peer {
    addr: SocketAddr,
    connections: Arc<AtomicUsize>,
    task: JoinHandle<()>,
}

impl Peer {
    async fn start(redirect_to: Option<String>, card: Option<(&'static str, Value)>) -> Peer {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&connections);
        let location = redirect_to.unwrap_or_else(|| "/ok".to_owned());
        let mut app = Router::new()
            .route("/ok", get(|| async { "ok" }))
            .route("/big", get(|| async { vec![b'x'; 2048] }))
            .route("/boom", any(|| async { StatusCode::SERVICE_UNAVAILABLE }))
            .route(
                "/redirect",
                any(move || async move { (StatusCode::FOUND, [(header::LOCATION, location)]) }),
            )
            .route("/echo", any(echo));
        if let Some((path, body)) = card {
            app = app.route(path, get(move || async move { json_reply(&body) }));
        }
        let listener = listener.tap_io(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("peer stopped: {error}");
            }
        });
        Peer {
            addr,
            connections,
            task,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.addr.port())
    }

    fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn json_reply(body: &Value) -> ([(header::HeaderName, &'static str); 1], String) {
    (
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
}

async fn echo(request: Request) -> ([(header::HeaderName, &'static str); 1], String) {
    let (parts, body) = request.into_parts();
    let bytes: Bytes = axum::body::to_bytes(body, 1 << 20)
        .await
        .unwrap_or_default();
    let header_of = |headers: &HeaderMap, name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    json_reply(&json!({
        "method": parts.method.as_str(),
        "query": parts.uri.query(),
        "authorization": header_of(&parts.headers, "authorization"),
        "x_api_key": header_of(&parts.headers, "x-api-key"),
        "content_type": header_of(&parts.headers, "content-type"),
        "body": String::from_utf8_lossy(&bytes),
    }))
}

#[derive(Default)]
struct Creds {
    rows: Mutex<BTreeMap<CredentialId, (CredentialOwner, String)>>,
}

impl Creds {
    fn add(&self, org: Option<OrgId>, secret: &str) -> CredentialId {
        let id = CredentialId::new(Ulid::new());
        self.rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, (CredentialOwner { org, user: None }, secret.to_owned()));
        id
    }
}

struct SharedCreds(Arc<Creds>);

impl AgentCredentials for SharedCreds {
    fn owner(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<Option<CredentialOwner>, CredentialsUnavailable>> {
        Box::pin(async move {
            let rows = self.0.rows.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(rows.get(&id).map(|(owner, _)| *owner))
        })
    }

    fn open_secret(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<SecretValue, CredentialsUnavailable>> {
        Box::pin(async move {
            let rows = self.0.rows.lock().unwrap_or_else(PoisonError::into_inner);
            rows.get(&id)
                .map(|(_, secret)| SecretValue::new(secret.clone()))
                .ok_or(CredentialsUnavailable)
        })
    }
}

#[derive(Default)]
struct Asked {
    calls: Mutex<Vec<(TeamId, String, Vec<String>)>>,
}

impl Asked {
    fn calls(&self) -> Vec<(TeamId, String, Vec<String>)> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

struct SharedEmbed(Arc<Asked>);

fn vector_of(text: &str) -> Vec<f32> {
    let lower = text.to_lowercase();
    ["translate", "pdf", "forecast"]
        .iter()
        .map(|word| lower.matches(word).count() as f32)
        .collect()
}

impl Embedder for SharedEmbed {
    fn embed<'a>(
        &'a self,
        parent: &'a SubCallParent,
        model: &'a str,
        texts: Vec<String>,
        _: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async move {
            self.0
                .calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((parent.principal.team, model.to_owned(), texts.clone()));
            Ok(EmbedReply {
                vectors: texts.iter().map(|text| vector_of(text)).collect(),
                tokens_in: 1,
            })
        })
    }
}

type Svc = AgentService<Repo, HttpAgentOutbound, SharedCreds, SharedEmbed, PgSearchModels, UlidGen>;
pub(super) type Sealer = TeamSealer<KeyRing, PgTeamDekRepo>;
pub(super) type Repo = PgAgentRepo<SystemTeamSealer<Sealer>>;

pub(super) struct Env {
    pub(super) rig: Rig,
    svc: Svc,
    pub(super) repo: Repo,
    platform_team: TeamId,
    pool: PgPool,
    creds: Arc<Creds>,
    asked: Arc<Asked>,
    pub(super) org: OrgId,
    other: OrgId,
    platform: Actor,
    org_admin: Actor,
}

fn actor(user: UserId, grant: RoleGrant, who: &str) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![grant],
        },
        audit_id: who.to_owned(),
    }
}

async fn env(case: &str) -> Env {
    env_with(case, Setup::default()).await
}

pub(super) async fn env_with(case: &str, setup: Setup) -> Env {
    let mut rig = Rig::open(case, setup).await;
    rig.publish().await;
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    let outbound = HttpAgentOutbound::new(clients, vec!["127.0.0.0/8".parse().unwrap()]);
    let creds = Arc::new(Creds::default());
    let asked = Arc::new(Asked::default());
    let platform_team = make_platform_system(&mut rig).await;
    let mut material = [0u8; 32];
    OsRng.fill_bytes(&mut material);
    let ring = KeyRing::from_material(
        KekId("responses-kek".to_owned()),
        SecretValue::new(STANDARD.encode(material)),
    )
    .unwrap();
    let team_sealer = Arc::new(TeamSealer::new(
        ring,
        PgTeamDekRepo::new(rig.pools()),
        rig.services().snapshot.clone(),
        Duration::from_secs(60),
        16,
    ));
    let repo = PgAgentRepo::new(
        rig.pools(),
        SystemTeamSealer::new(team_sealer, rig.services().snapshot.clone()),
    );
    let svc = AgentService::new(
        AgentDeps {
            repo: repo.clone(),
            grants: Arc::new(PgAgentGrants::new(rig.pools())),
            outbound,
            credentials: SharedCreds(Arc::clone(&creds)),
            embedder: SharedEmbed(Arc::clone(&asked)),
            models: PgSearchModels::new(rig.pools()),
            ids: UlidGen,
        },
        rig.services().snapshot.clone(),
        AgentTimeouts {
            health_check: Duration::from_secs(2),
            discover: Duration::from_secs(3),
            ..AgentTimeouts::default()
        },
    );
    let org = rig.org();
    let other = rig.other_org().await;
    let user = rig.stack.fx.owner;
    let platform = actor(
        user,
        RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        },
        "platform",
    );
    let org_admin = actor(
        user,
        RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(org),
        },
        "org-admin",
    );
    let pool = rig.pg().clone();
    Env {
        rig,
        svc,
        repo,
        platform_team,
        pool,
        creds,
        asked,
        org,
        other,
        platform,
        org_admin,
    }
}

pub(super) async fn credential(env: &Env, org: Option<OrgId>, secret: &str) -> CredentialId {
    let id = env.creds.add(org, secret);
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, $3, 'api_key', '\\x00', '\\x00', 'kek')",
        to_uuid(id.ulid()),
        org.map(|org| to_uuid(org.ulid())),
        id.to_string()
    )
    .execute(&env.pool)
    .await
    .unwrap();
    id
}

/// Makes a new organization the platform's system organization, so that global agents have a
/// system team to seal their secrets under and to run maintenance work as. Returns that team.
async fn make_platform_system(rig: &mut Rig) -> TeamId {
    let platform = rig.other_org().await;
    let team = mark_system(rig, platform).await;
    sqlx::query!(
        "UPDATE organizations SET is_system = true WHERE id = $1",
        to_uuid(platform.ulid())
    )
    .execute(rig.pg())
    .await
    .unwrap();
    rig.bump_org(platform).await;
    rig.publish().await;
    TeamId::new(uuid_ulid(team))
}

fn uuid_ulid(id: uuid::Uuid) -> Ulid {
    litellm_infra_postgres::ids::from_uuid(id)
}

pub(super) fn spec(owner: Option<OrgId>, name: &str) -> AgentSpec {
    AgentSpec {
        owner_org: owner,
        name: name.to_owned(),
        card: json!({"name": name, "description": format!("{name} agent"), "skills": []}),
        card_version: CardVersion::V1_0,
        backend_kind: "a2a".to_owned(),
        backend_url: Some("https://agent.example.com/".to_owned()),
        credential_id: None,
        static_headers: BTreeMap::new(),
        passthrough_headers: Vec::new(),
        kill_switch: None,
        enabled: true,
        execution_mode: ExecutionMode::Autonomous,
        price: None,
        require_trace_id: false,
        guardrails: Vec::new(),
        limit_policy: None,
        bridge_config: None,
        definition: None,
    }
}

fn webhook(url: &str, method: KillMethod) -> KillSwitchConfig {
    KillSwitchConfig {
        url: url.to_owned(),
        method,
        headers: BTreeMap::new(),
        query_params: BTreeMap::new(),
        body: None,
        auth: None,
        credential_id: None,
        disable_on_fire: false,
    }
}

fn with_kill(owner: Option<OrgId>, name: &str, kill: KillSwitchConfig) -> AgentSpec {
    AgentSpec {
        kill_switch: Some(kill),
        ..spec(owner, name)
    }
}

fn keep() -> CredentialEdits {
    CredentialEdits {
        backend: CredentialEdit::Keep,
        kill_switch: CredentialEdit::Keep,
    }
}

pub(super) fn audit_entry() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

pub(super) async fn insert_direct(env: &Env, spec: &AgentSpec) -> AgentId {
    let id = AgentId::new(Ulid::new());
    env.repo
        .create(&audit_entry(), id, spec, None, None)
        .await
        .unwrap();
    id
}

pub(super) async fn principal(env: &Env) -> Arc<Principal> {
    let inbound = env.rig.inbound(json!({}), &[]);
    env.rig
        .services()
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
        .await
        .unwrap()
}

async fn audit_rows(pool: &PgPool, action: &str) -> Vec<Value> {
    sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = $1 ORDER BY at",
        action
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

async fn enabled(pool: &PgPool, id: AgentId) -> bool {
    sqlx::query_scalar!(
        "SELECT enabled FROM agents WHERE id = $1",
        to_uuid(id.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

fn is_not_found<T: std::fmt::Debug>(result: Result<T, AgentError>) -> bool {
    matches!(result, Err(AgentError::NotFound))
}

#[tokio::test]
async fn kill_switch_to_a_private_range_or_metadata_address_is_refused() {
    bounded(async {
        let env = env("agent_kill_refused").await;
        let peer = Peer::start(None, None).await;
        let private = insert_direct(
            &env,
            &with_kill(
                Some(env.org),
                "loopback-private",
                webhook(&peer.url("/ok"), KillMethod::Get),
            ),
        )
        .await;
        let fired = env
            .svc
            .fire_kill_switch(&env.org_admin, private)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fired.outcome, KillOutcome::BadGateway502);
        assert_eq!((fired.status, fired.error), (None, Some("refused")));
        assert_eq!(peer.connections(), 0, "no connection was made");

        let metadata = env
            .svc
            .create(
                &env.platform,
                with_kill(
                    None,
                    "metadata",
                    webhook("http://169.254.169.254/latest/meta-data", KillMethod::Get),
                ),
            )
            .await
            .unwrap();
        let fired = env
            .svc
            .fire_kill_switch(&env.platform, metadata.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fired.outcome, KillOutcome::BadGateway502);
        assert_eq!(fired.error, Some("refused"));
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn kill_switch_does_not_follow_redirects() {
    bounded(async {
        let env = env("agent_kill_redirect").await;
        let target = Peer::start(None, None).await;
        let peer = Peer::start(Some(target.url("/ok")), None).await;
        let agent = env
            .svc
            .create(
                &env.platform,
                with_kill(
                    None,
                    "redirecting",
                    webhook(&peer.url("/redirect"), KillMethod::Get),
                ),
            )
            .await
            .unwrap();
        let fired = env
            .svc
            .fire_kill_switch(&env.platform, agent.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fired.status, Some(302));
        assert_eq!(fired.outcome, KillOutcome::BadGateway502);
        assert_eq!(peer.connections(), 1);
        assert_eq!(
            target.connections(),
            0,
            "the redirect target was never reached"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn kill_switch_response_is_truncated_to_2000_chars_and_audited() {
    bounded(async {
        let env = env("agent_kill_truncate").await;
        let peer = Peer::start(None, None).await;
        let agent = env
            .svc
            .create(
                &env.platform,
                with_kill(None, "big", webhook(&peer.url("/big"), KillMethod::Get)),
            )
            .await
            .unwrap();
        let fired = env
            .svc
            .fire_kill_switch(&env.platform, agent.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fired.outcome, KillOutcome::Ok200);
        assert_eq!(
            fired
                .response_body
                .as_ref()
                .map(|body| body.chars().count()),
            Some(2000)
        );
        let rows = audit_rows(&env.pool, "agent.kill_switch_fired").await;
        assert_eq!(rows.len(), 1);
        let recorded = rows[0]["response_body"].as_str().unwrap();
        assert_eq!(recorded.chars().count(), 2000);
        assert_eq!(rows[0]["method"], "GET");
        assert_eq!(rows[0]["outcome"], 200);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn kill_switch_default_leaves_the_agent_enabled() {
    bounded(async {
        let env = env("agent_kill_default").await;
        let peer = Peer::start(None, None).await;
        let agent = env
            .svc
            .create(
                &env.platform,
                with_kill(None, "stays", webhook(&peer.url("/ok"), KillMethod::Get)),
            )
            .await
            .unwrap();
        env.svc
            .fire_kill_switch(&env.platform, agent.id)
            .await
            .unwrap();
        assert!(enabled(&env.pool, agent.id).await);
        assert_eq!(
            env.svc.get(&env.platform, agent.id).await.unwrap().version,
            1
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn disable_on_fire_disables_in_the_same_transaction() {
    bounded(async {
        let env = env("agent_kill_disable").await;
        let peer = Peer::start(None, None).await;
        for (name, path) in [("fires-ok", "/ok"), ("fires-503", "/boom")] {
            let kill = KillSwitchConfig {
                disable_on_fire: true,
                ..webhook(&peer.url(path), KillMethod::Get)
            };
            let agent = env
                .svc
                .create(&env.platform, with_kill(None, name, kill))
                .await
                .unwrap();
            env.svc
                .fire_kill_switch(&env.platform, agent.id)
                .await
                .unwrap();
            assert!(!enabled(&env.pool, agent.id).await, "{name} is disabled");
            let version = env.svc.get(&env.platform, agent.id).await.unwrap().version;
            assert_eq!(version, 2);
        }
        assert_eq!(
            audit_rows(&env.pool, "agent.kill_switch_fired").await.len(),
            2
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_agent_without_a_kill_switch_fires_nothing_and_records_nothing() {
    bounded(async {
        let env = env("agent_kill_unconfigured").await;
        let agent = env
            .svc
            .create(&env.platform, spec(None, "plain"))
            .await
            .unwrap();
        let fired = env
            .svc
            .fire_kill_switch(&env.platform, agent.id)
            .await
            .unwrap();
        assert!(fired.is_none());
        assert!(
            audit_rows(&env.pool, "agent.kill_switch_fired")
                .await
                .is_empty()
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn kill_switch_secret_comes_from_the_credential_in_the_configured_form() {
    bounded(async {
        let env = env("agent_kill_auth").await;
        let peer = Peer::start(None, None).await;
        let credential = credential(&env, None, "s3cret").await;
        let cases = [
            (KillAuth::Bearer, "authorization", "Bearer s3cret"),
            (
                KillAuth::ApiKey {
                    header_name: "x-api-key".to_owned(),
                },
                "x_api_key",
                "s3cret",
            ),
            (
                KillAuth::Basic {
                    username: "ops".to_owned(),
                },
                "authorization",
                "Basic b3BzOnMzY3JldA==",
            ),
        ];
        for (index, (auth, field, expected)) in cases.into_iter().enumerate() {
            let kill = KillSwitchConfig {
                auth: Some(auth),
                credential_id: Some(credential),
                query_params: BTreeMap::from([("reason".to_owned(), "test".to_owned())]),
                body: serde_json::from_value(json!({"stop": true})).unwrap(),
                ..webhook(&peer.url("/echo"), KillMethod::Post)
            };
            let agent = env
                .svc
                .create(
                    &env.platform,
                    with_kill(None, &format!("auth-{index}"), kill),
                )
                .await
                .unwrap();
            let fired = env
                .svc
                .fire_kill_switch(&env.platform, agent.id)
                .await
                .unwrap()
                .unwrap();
            let seen: Value =
                serde_json::from_str(fired.response_body.as_deref().unwrap()).unwrap();
            assert_eq!(seen[field], expected);
            assert_eq!(seen["method"], "POST");
            assert_eq!(seen["query"], "reason=test");
            assert_eq!(seen["content_type"], "application/json");
            assert_eq!(seen["body"], "{\"stop\":true}");
            assert!(
                !fired.url.contains("reason"),
                "the reported url has no query"
            );
        }
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn agent_secrets_never_reach_logs_or_audit_details() {
    bounded(async {
        let env = env("agent_secrets").await;
        let peer = Peer::start(None, None).await;
        let credential = credential(&env, None, CANARY).await;
        let mut base = with_kill(
            None,
            "secretive",
            KillSwitchConfig {
                auth: Some(KillAuth::Bearer),
                credential_id: Some(credential),
                headers: BTreeMap::from([("x-hook".to_owned(), CANARY.to_owned())]),
                query_params: BTreeMap::from([("token".to_owned(), CANARY.to_owned())]),
                ..webhook(&peer.url("/ok"), KillMethod::Get)
            },
        );
        base.static_headers
            .insert("x-upstream-token".to_owned(), CANARY.to_owned());
        let agent = env.svc.create(&env.platform, base.clone()).await.unwrap();
        assert!(!format!("{agent:?}").contains(CANARY), "Debug output");
        env.svc
            .update(&env.platform, agent.id, 1, base, keep())
            .await
            .unwrap();
        env.svc
            .fire_kill_switch(&env.platform, agent.id)
            .await
            .unwrap();
        let audit = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(details::text || actor_id || action || target_id, ' '), '') AS "t!" FROM audit_log"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        let outbox = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(metadata::text, ' '), '') AS "t!" FROM event_outbox"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert!(!audit.contains(CANARY));
        assert!(!outbox.contains(CANARY));
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn make_public_requires_platform_admin_and_a_global_agent() {
    bounded(async {
        let env = env("agent_make_public").await;
        let global = env
            .svc
            .create(&env.platform, spec(None, "global"))
            .await
            .unwrap();
        let private = env
            .svc
            .create(&env.org_admin, spec(Some(env.org), "private"))
            .await
            .unwrap();

        assert!(is_not_found(
            env.svc.make_public(&env.org_admin, global.id, 1).await
        ));
        assert_eq!(
            env.svc.make_public(&env.platform, private.id, 1).await,
            Err(AgentError::NotGlobal)
        );
        assert_eq!(
            env.svc.make_public(&env.org_admin, private.id, 1).await,
            Err(AgentError::NotGlobal)
        );
        assert_eq!(
            env.svc.make_public(&env.platform, global.id, 7).await,
            Err(AgentError::VersionConflict)
        );
        assert_eq!(
            env.svc.make_public(&env.platform, global.id, 1).await,
            Ok(2)
        );
        let after = env.svc.get(&env.platform, global.id).await.unwrap();
        assert_eq!(after.visibility, Publicity::Public);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_private_agent_never_appears_in_public_listings() {
    bounded(async {
        let env = env("agent_public_listing").await;
        let public = env
            .svc
            .create(&env.platform, spec(None, "hub"))
            .await
            .unwrap();
        env.svc
            .create(&env.platform, spec(None, "internal-global"))
            .await
            .unwrap();
        env.svc
            .create(&env.org_admin, spec(Some(env.org), "private"))
            .await
            .unwrap();
        env.svc
            .make_public(&env.platform, public.id, 1)
            .await
            .unwrap();
        let listed: Vec<String> = env
            .svc
            .public_listing()
            .await
            .unwrap()
            .into_iter()
            .map(|agent| agent.spec.name)
            .collect();
        assert_eq!(listed, vec!["hub".to_owned()]);
        env.rig.close().await;
    })
    .await;
}

fn card_of(name: &str) -> Value {
    json!({"name": name, "description": "an agent", "skills": []})
}

#[tokio::test]
async fn discover_by_org_admin_is_limited_to_org_private_and_url_policy() {
    bounded(async {
        let env = env("agent_discover").await;
        let peer = Peer::start(
            None,
            Some(("/.well-known/agent-card.json", card_of("remote"))),
        )
        .await;
        let request = |org: Option<OrgId>, allow: bool| DiscoverRequest {
            org,
            url: peer.url(""),
            mode: DiscoveryMode::WellKnownFallback,
            allow_private_network: allow,
        };

        assert_eq!(
            env.svc.discover(&env.org_admin, request(None, false)).await,
            Err(AgentError::Forbidden),
            "a global discovery is the platform's"
        );
        assert_eq!(
            env.svc
                .discover(&env.org_admin, request(Some(env.other), false))
                .await,
            Err(AgentError::Forbidden)
        );
        assert_eq!(
            env.svc
                .discover(&env.org_admin, request(Some(env.org), false))
                .await,
            Err(AgentError::PrivateNetworkNeedsPlatformAdmin),
            "an internal address is the platform administrator's call"
        );
        assert_eq!(
            env.svc
                .discover(&env.org_admin, request(Some(env.org), true))
                .await,
            Err(AgentError::PrivateNetworkNeedsPlatformAdmin)
        );
        assert_eq!(peer.connections(), 0);

        assert_eq!(
            env.svc.discover(&env.platform, request(None, false)).await,
            Err(AgentError::DiscoverFailed),
            "without the explicit allowance the policy refuses the address"
        );
        assert_eq!(peer.connections(), 0);
        assert!(
            audit_rows(&env.pool, "agent.discover").await.is_empty(),
            "a refused or failed discovery writes no audit row"
        );
        let card = env
            .svc
            .discover(&env.platform, request(None, true))
            .await
            .unwrap();
        assert_eq!(card["name"], "remote");
        let rows = audit_rows(&env.pool, "agent.discover").await;
        assert_eq!(
            rows.len(),
            1,
            "a discovery that found a card writes one row"
        );
        assert_eq!(rows[0]["path"], "/.well-known/agent-card.json");
        assert_eq!(rows[0]["allow_private_network"], true);
        let origin =
            sqlx::query_scalar!("SELECT target_id FROM audit_log WHERE action = 'agent.discover'")
                .fetch_one(&env.pool)
                .await
                .unwrap();
        let served = url::Url::parse(&peer.url("")).unwrap();
        assert_eq!(origin, served.origin().ascii_serialization());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn discover_tries_the_fallback_paths_and_the_langgraph_query() {
    bounded(async {
        let env = env("agent_discover_paths").await;
        let root = Peer::start(None, Some(("/agent.json", card_of("root-only")))).await;
        let request = |peer: &Peer, mode: DiscoveryMode| DiscoverRequest {
            org: None,
            url: format!("{}/", peer.url("")),
            mode,
            allow_private_network: true,
        };
        let card = env
            .svc
            .discover(
                &env.platform,
                request(&root, DiscoveryMode::WellKnownFallback),
            )
            .await
            .unwrap();
        assert_eq!(card["name"], "root-only");
        assert_eq!(
            env.svc
                .discover(
                    &env.platform,
                    request(
                        &root,
                        DiscoveryMode::LanggraphPlatform {
                            assistant_id: String::new()
                        }
                    )
                )
                .await,
            Err(AgentError::Invalid(SpecInvalid::BackendUrl))
        );
        let none = Peer::start(None, None).await;
        assert_eq!(
            env.svc
                .discover(
                    &env.platform,
                    request(&none, DiscoveryMode::WellKnownFallback)
                )
                .await,
            Err(AgentError::DiscoverFailed)
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn static_header_values_are_restored_from_the_stored_secret_when_masked() {
    bounded(async {
        let env = env("agent_mask").await;
        let mut created = spec(Some(env.org), "masked");
        created
            .static_headers
            .insert("x-token".to_owned(), CANARY.to_owned());
        let agent = env
            .svc
            .create(&env.org_admin, created.clone())
            .await
            .unwrap();

        let mut edited = created.clone();
        edited.name = "masked-renamed".to_owned();
        edited
            .static_headers
            .insert("x-token".to_owned(), MASK.to_owned());
        env.svc
            .update(&env.org_admin, agent.id, 1, edited.clone(), keep())
            .await
            .unwrap();
        let stored = env.svc.get(&env.org_admin, agent.id).await.unwrap();
        assert_eq!(stored.spec.name, "masked-renamed");
        assert_eq!(stored.spec.static_headers["x-token"], CANARY);

        edited
            .static_headers
            .insert("x-new".to_owned(), MASK.to_owned());
        assert_eq!(
            env.svc
                .update(&env.org_admin, agent.id, 2, edited, keep())
                .await,
            Err(AgentError::Invalid(SpecInvalid::HeaderValue)),
            "a masked value with nothing stored is refused, never stored as the mask"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn credential_edits_keep_clear_or_set_the_reference() {
    bounded(async {
        let env = env("agent_credential_edit").await;
        let first = credential(&env, Some(env.org), "one").await;
        let second = credential(&env, Some(env.org), "two").await;
        let mut created = spec(Some(env.org), "credentialed");
        created.credential_id = Some(first);
        let agent = env
            .svc
            .create(&env.org_admin, created.clone())
            .await
            .unwrap();
        let read = |expected: Option<CredentialId>, version: u64| {
            let svc = &env.svc;
            let actor = &env.org_admin;
            async move {
                let stored = svc.get(actor, agent.id).await.unwrap();
                assert_eq!(
                    (stored.spec.credential_id, stored.version),
                    (expected, version)
                );
            }
        };
        let plain = spec(Some(env.org), "credentialed");
        env.svc
            .update(&env.org_admin, agent.id, 1, plain.clone(), keep())
            .await
            .unwrap();
        read(Some(first), 2).await;
        env.svc
            .update(
                &env.org_admin,
                agent.id,
                2,
                plain.clone(),
                CredentialEdits {
                    backend: CredentialEdit::Set(second),
                    kill_switch: CredentialEdit::Keep,
                },
            )
            .await
            .unwrap();
        read(Some(second), 3).await;
        env.svc
            .update(
                &env.org_admin,
                agent.id,
                3,
                plain,
                CredentialEdits {
                    backend: CredentialEdit::Clear,
                    kill_switch: CredentialEdit::Keep,
                },
            )
            .await
            .unwrap();
        read(None, 4).await;
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn foreign_org_agent_is_404() {
    bounded(async {
        let env = env("agent_foreign").await;
        let foreign = insert_direct(&env, &spec(Some(env.other), "theirs")).await;
        let global = env
            .svc
            .create(&env.platform, spec(None, "ungranted"))
            .await
            .unwrap();
        for id in [foreign, global.id] {
            assert!(is_not_found(env.svc.get(&env.org_admin, id).await));
            assert!(is_not_found(
                env.svc
                    .update(&env.org_admin, id, 1, spec(Some(env.org), "x"), keep())
                    .await
            ));
            assert!(is_not_found(env.svc.delete(&env.org_admin, id).await));
            assert!(is_not_found(
                env.svc.fire_kill_switch(&env.org_admin, id).await
            ));
            assert!(is_not_found(env.svc.grants(&env.org_admin, id).await));
        }
        assert!(env.svc.list(&env.org_admin).await.unwrap().is_empty());

        let own = env
            .svc
            .create(&env.org_admin, spec(Some(env.org), "mine"))
            .await
            .unwrap();
        let listed: Vec<AgentId> = env
            .svc
            .list(&env.org_admin)
            .await
            .unwrap()
            .into_iter()
            .map(|agent| agent.id)
            .collect();
        assert_eq!(listed, vec![own.id]);
        assert_eq!(env.svc.list(&env.platform).await.unwrap().len(), 3);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn writes_are_limited_to_the_owner_and_checked_before_they_are_stored() {
    bounded(async {
        let env = env("agent_write_rules").await;
        assert_eq!(
            env.svc.create(&env.org_admin, spec(None, "global")).await,
            Err(AgentError::Forbidden)
        );
        assert_eq!(
            env.svc
                .create(&env.org_admin, spec(Some(env.other), "elsewhere"))
                .await,
            Err(AgentError::Forbidden)
        );
        let internal = AgentSpec {
            backend_url: Some("http://10.0.0.5:8080/".to_owned()),
            ..spec(Some(env.org), "internal")
        };
        assert_eq!(
            env.svc.create(&env.org_admin, internal.clone()).await,
            Err(AgentError::PrivateNetworkNeedsPlatformAdmin)
        );
        assert!(
            env.svc
                .create(
                    &env.platform,
                    AgentSpec {
                        owner_org: None,
                        name: "internal-global".to_owned(),
                        ..internal
                    }
                )
                .await
                .is_ok()
        );
        let nameless = AgentSpec {
            name: "  ".to_owned(),
            ..spec(Some(env.org), "x")
        };
        assert_eq!(
            env.svc.create(&env.org_admin, nameless).await,
            Err(AgentError::Invalid(SpecInvalid::Name))
        );
        let reserved = AgentSpec {
            static_headers: BTreeMap::from([("X-LiteLLM-User-Id".to_owned(), "x".to_owned())]),
            ..spec(Some(env.org), "reserved")
        };
        assert_eq!(
            env.svc.create(&env.org_admin, reserved).await,
            Err(AgentError::Invalid(SpecInvalid::HeaderName))
        );
        let foreign_credential = credential(&env, Some(env.other), "theirs").await;
        let global_credential = credential(&env, None, "platform").await;
        for credential in [
            foreign_credential,
            global_credential,
            CredentialId::new(Ulid::new()),
        ] {
            let bound = AgentSpec {
                credential_id: Some(credential),
                ..spec(Some(env.org), "borrowing")
            };
            assert_eq!(
                env.svc.create(&env.org_admin, bound).await,
                Err(AgentError::CredentialUnavailable)
            );
        }
        let org_wide = credential(&env, Some(env.org), "mine").await;
        let own = AgentSpec {
            credential_id: Some(org_wide),
            ..spec(Some(env.org), "own-credential")
        };
        assert!(env.svc.create(&env.org_admin, own).await.is_ok());
        let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM agents"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(count, 2, "only the two valid writes were stored");
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn agent_name_is_unique_per_owner_org() {
    bounded(async {
        let env = env("agent_unique").await;
        let first = env
            .svc
            .create(&env.org_admin, spec(Some(env.org), "twin"))
            .await
            .unwrap();
        assert_eq!(
            env.svc
                .create(&env.org_admin, spec(Some(env.org), "twin"))
                .await,
            Err(AgentError::Duplicate)
        );
        insert_direct(&env, &spec(Some(env.other), "twin")).await;
        env.svc
            .create(&env.platform, spec(None, "twin"))
            .await
            .unwrap();
        assert_eq!(
            env.svc.create(&env.platform, spec(None, "twin")).await,
            Err(AgentError::Duplicate),
            "global names are unique among global agents"
        );
        env.svc.delete(&env.org_admin, first.id).await.unwrap();
        env.svc
            .create(&env.org_admin, spec(Some(env.org), "twin"))
            .await
            .unwrap();
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn agent_grants_and_access_group_membership_roundtrip() {
    bounded(async {
        let env = env("agent_grants").await;
        let global = env
            .svc
            .create(&env.platform, spec(None, "shared"))
            .await
            .unwrap();
        let private = env
            .svc
            .create(&env.org_admin, spec(Some(env.org), "mine"))
            .await
            .unwrap();
        let scope = AgentScope {
            org: env.org,
            team: Some(env.rig.stack.fx.team),
            project: None,
        };
        let ids = |agents: Vec<litellm_domain::platform::agent::record::Agent>| -> Vec<AgentId> {
            agents.into_iter().map(|agent| agent.id).collect()
        };
        assert_eq!(
            ids(env.repo.list_visible(scope).await.unwrap()),
            vec![private.id]
        );

        assert!(is_not_found(
            env.svc
                .grant(
                    &env.org_admin,
                    global.id,
                    Grantee::Team(env.rig.stack.fx.team)
                )
                .await
        ));
        let grant = env
            .svc
            .grant(
                &env.platform,
                global.id,
                Grantee::Team(env.rig.stack.fx.team),
            )
            .await
            .unwrap();
        let mut both = vec![global.id, private.id];
        both.sort();
        assert_eq!(ids(env.repo.list_visible(scope).await.unwrap()), both);
        let other_scope = AgentScope {
            org: env.other,
            team: None,
            project: None,
        };
        assert!(env.repo.list_visible(other_scope).await.unwrap().is_empty());
        assert_eq!(
            env.svc
                .grants(&env.platform, global.id)
                .await
                .unwrap()
                .len(),
            1
        );

        assert!(is_not_found(
            env.svc
                .grant(&env.org_admin, private.id, Grantee::Org(env.other))
                .await,
        ));
        assert!(matches!(
            env.svc
                .grant(&env.platform, private.id, Grantee::Org(env.other))
                .await,
            Err(AgentError::NotFound)
        ));

        env.svc
            .revoke_grant(&env.platform, global.id, grant)
            .await
            .unwrap();
        assert_eq!(
            ids(env.repo.list_visible(scope).await.unwrap()),
            vec![private.id]
        );
        assert!(is_not_found(
            env.svc
                .revoke_grant(&env.platform, global.id, GrantId::new(Ulid::new()))
                .await
        ));

        let group = Ulid::new();
        let user = to_uuid(env.rig.stack.fx.owner.ulid());
        sqlx::query!(
            "INSERT INTO access_groups (id, name) VALUES ($1, 'group')",
            to_uuid(group)
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO access_group_members (id, access_group_id, agent_id) VALUES ($1, $2, $3)",
            to_uuid(Ulid::new()),
            to_uuid(group),
            to_uuid(global.id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, access_group_id, org_id, created_by_user_id)
             VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(group),
            to_uuid(env.org.ulid()),
            user
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            ids(env.repo.list_visible(scope).await.unwrap()),
            both,
            "a grant on an access group reaches its agents"
        );

        env.svc.delete(&env.platform, global.id).await.unwrap();
        let members = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM access_group_members WHERE agent_id = $1"#,
            to_uuid(global.id.ulid())
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(members, 0);
        let retired = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM retired_agents WHERE original_agent_id = $1"#,
            to_uuid(global.id.ulid())
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(retired, 1);
        assert_eq!(
            ids(env.repo.list_visible(scope).await.unwrap()),
            vec![private.id]
        );
        env.rig.close().await;
    })
    .await;
}

async fn named_agent(env: &Env, owner: Option<OrgId>, name: &str, description: &str) -> AgentId {
    let created = AgentSpec {
        card: json!({"name": name, "description": description, "skills": [{"name": name, "description": description, "tags": []}]}),
        ..spec(owner, name)
    };
    insert_direct(env, &created).await
}

async fn grant_to_org(env: &Env, agent: AgentId) {
    sqlx::query!(
        "INSERT INTO grants (id, agent_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(agent.ulid()),
        to_uuid(env.org.ulid()),
        to_uuid(env.rig.stack.fx.owner.ulid())
    )
    .execute(&env.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn agent_search_ranks_by_cosine_over_visible_agents_only() {
    bounded(async {
        let env = env("agent_search").await;
        let translator = named_agent(&env, Some(env.org), "translator", "translate text").await;
        let reader = named_agent(&env, Some(env.org), "reader", "extract pdf pdf pdf").await;
        let granted = named_agent(&env, None, "granted-translator", "translate translate").await;
        grant_to_org(&env, granted).await;
        named_agent(
            &env,
            None,
            "ungranted-translator",
            "translate translate translate",
        )
        .await;
        named_agent(&env, Some(env.other), "foreign-translator", "translate").await;
        sqlx::query!(
            "UPDATE organizations SET skill_search_embedding_model = 'embed' WHERE id = $1",
            to_uuid(env.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let caller = principal(&env).await;
        let search = |text: &str, top_k: usize| ListQuery {
            health_check: false,
            search: Some(SearchQuery {
                text: text.to_owned(),
                top_k,
            }),
        };

        let hits = env
            .svc
            .listing(&caller, search("translate", 10))
            .await
            .unwrap();
        let ranked: Vec<AgentId> = hits.iter().map(|hit| hit.agent.id).collect();
        assert_eq!(
            ranked.len(),
            3,
            "the ungranted global and the foreign agent are not ranked"
        );
        assert!(ranked.contains(&translator) && ranked.contains(&granted));
        assert_eq!(
            ranked.last(),
            Some(&reader),
            "no cosine with the query ranks last"
        );
        let top = env.svc.listing(&caller, search("pdf", 1)).await.unwrap();
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].agent.id, reader);
        assert!((top[0].score.unwrap() - 1.0).abs() < 1e-4);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn query_embedding_is_billed_to_the_caller_and_maintenance_embeddings_to_the_system_team() {
    bounded(async {
        let env = env("agent_search_billing").await;
        let platform_team = env.platform_team;
        named_agent(&env, Some(env.org), "translator", "translate").await;
        let shared = named_agent(&env, None, "shared-translator", "translate").await;
        grant_to_org(&env, shared).await;
        sqlx::query!(
            "UPDATE organizations SET skill_search_embedding_model = 'embed' WHERE id = $1",
            to_uuid(env.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let caller = principal(&env).await;
        let system = org_system_team(&env.rig, env.org).await;
        let query = ListQuery {
            health_check: false,
            search: Some(SearchQuery {
                text: "translate".to_owned(),
                top_k: 5,
            }),
        };
        env.svc.listing(&caller, query.clone()).await.unwrap();
        let calls = env.asked.calls();
        assert_eq!(calls.len(), 3);
        let (global, private, ask) = (&calls[0], &calls[1], &calls[2]);
        assert_eq!(
            global.0, platform_team,
            "a global agent's text is the platform system team's"
        );
        assert!(global.2[0].contains("shared-translator"));
        assert_eq!(
            to_uuid(private.0.ulid()),
            system,
            "an organization's agent text is its org-system team's"
        );
        assert!(private.2[0].contains("translator"));
        assert_eq!(ask.0, caller.team, "the query is the caller's");
        assert_eq!(ask.2, vec!["translate".to_owned()]);
        assert_eq!(
            (global.1.as_str(), private.1.as_str(), ask.1.as_str()),
            ("embed", "embed", "embed")
        );

        env.svc.listing(&caller, query).await.unwrap();
        let again = env.asked.calls();
        assert_eq!(again.len(), 4, "a second search embeds the query only");
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn search_needs_an_embedding_model_and_an_edit_re_embeds_the_agent() {
    bounded(async {
        let env = env("agent_search_model").await;
        let id = named_agent(&env, Some(env.org), "translator", "translate").await;
        let caller = principal(&env).await;
        let query = ListQuery {
            health_check: false,
            search: Some(SearchQuery {
                text: "translate".to_owned(),
                top_k: 5,
            }),
        };
        assert_eq!(
            env.svc.listing(&caller, query.clone()).await,
            Err(AgentError::SearchNotConfigured)
        );
        assert!(env.asked.calls().is_empty());

        sqlx::query!(
            "UPDATE organizations SET skill_search_embedding_model = 'embed' WHERE id = $1",
            to_uuid(env.org.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        env.svc.listing(&caller, query.clone()).await.unwrap();
        assert_eq!(env.asked.calls().len(), 2);

        let edited = AgentSpec {
            card: json!({"name": "translator", "description": "forecast", "skills": []}),
            ..spec(Some(env.org), "translator")
        };
        env.svc
            .update(&env.org_admin, id, 1, edited, keep())
            .await
            .unwrap();
        let hits = env.svc.listing(&caller, query).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0].score.is_some_and(|score| score.abs() < 1e-6),
            "the edited card no longer matches the query"
        );
        let calls = env.asked.calls();
        assert!(
            calls[2].2[0].contains("forecast"),
            "the new text was embedded"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn listing_shows_enabled_visible_agents_and_health_check_filters_unreachable_ones() {
    bounded(async {
        let env = env("agent_health").await;
        let up = Peer::start(None, None).await;
        let broken = Peer::start(None, None).await;
        let closed = {
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            listener.local_addr().unwrap().port()
        };
        let with_card = |name: &str, url: String| AgentSpec {
            card: json!({"name": name, "url": url, "description": "d", "skills": []}),
            ..spec(None, name)
        };
        let mut ids = Vec::new();
        for (name, url) in [
            ("up", up.url("/ok")),
            ("broken", broken.url("/boom")),
            ("closed", format!("http://127.0.0.1:{closed}/")),
        ] {
            ids.push(insert_direct(&env, &with_card(name, url)).await);
        }
        let without_url = insert_direct(&env, &spec(None, "no-url")).await;
        let disabled = insert_direct(
            &env,
            &AgentSpec {
                enabled: false,
                ..with_card("disabled", up.url("/ok"))
            },
        )
        .await;
        ids.push(without_url);
        ids.push(disabled);
        let private = insert_direct(
            &env,
            &AgentSpec {
                card: json!({"name": "private", "url": up.url("/ok"), "skills": []}),
                ..spec(Some(env.org), "private")
            },
        )
        .await;
        for id in ids.iter().chain([&private]) {
            grant_to_org(&env, *id).await;
        }
        let caller = principal(&env).await;
        let names = |listed: Vec<litellm_app::agents::Listed>| {
            let mut names: Vec<String> = listed.into_iter().map(|l| l.agent.spec.name).collect();
            names.sort();
            names
        };
        let all = env
            .svc
            .listing(
                &caller,
                ListQuery {
                    health_check: false,
                    search: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(
            names(all),
            ["broken", "closed", "no-url", "private", "up"],
            "a disabled agent is not listed"
        );
        let healthy = env
            .svc
            .listing(
                &caller,
                ListQuery {
                    health_check: true,
                    search: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(
            names(healthy),
            ["no-url", "up"],
            "503 and a closed port are unhealthy, an agent without an address stays, and an \
             organization's agent is not probed at a loopback address"
        );
        env.rig.close().await;
    })
    .await;
}

fn unfiltered() -> ListQuery {
    ListQuery {
        health_check: false,
        search: None,
    }
}

async fn listed_names(env: &Env, caller: &Arc<Principal>) -> Vec<String> {
    let mut names: Vec<String> = env
        .svc
        .listing(caller, unfiltered())
        .await
        .unwrap()
        .into_iter()
        .map(|listed| listed.agent.spec.name)
        .collect();
    names.sort();
    names
}

#[tokio::test]
async fn a_key_whose_allowlist_excludes_an_agent_does_not_list_it() {
    bounded(async {
        let env = env("agent_listing_key_allowlist").await;
        let allowed = insert_direct(&env, &spec(Some(env.org), "allowed")).await;
        let excluded = insert_direct(&env, &spec(Some(env.org), "excluded")).await;
        let caller = principal(&env).await;
        assert_eq!(listed_names(&env, &caller).await, ["allowed", "excluded"]);
        let key = caller.key.expect("the rig caller authenticates with a key");
        sqlx::query!(
            "UPDATE api_keys SET allowed_agents = $1 WHERE id = $2",
            &[to_uuid(allowed.ulid())][..],
            to_uuid(key.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            listed_names(&env, &caller).await,
            ["allowed"],
            "an agent the key may not call is not listed, as its card and call are 404"
        );
        sqlx::query!(
            "UPDATE teams SET allowed_agents = $1 WHERE id = $2",
            &[to_uuid(excluded.ulid())][..],
            to_uuid(caller.team.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert!(
            listed_names(&env, &caller).await.is_empty(),
            "the team allowlist intersects the key's: the key allows only `allowed`, the team \
             only `excluded`"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_identity_managed_agent_is_not_listed() {
    bounded(async {
        let env = env("agent_listing_identity_managed").await;
        insert_direct(&env, &spec(Some(env.org), "plain")).await;
        let managed = insert_direct(&env, &spec(Some(env.org), "managed")).await;
        sqlx::query!(
            "UPDATE agents SET identity_managed = true WHERE id = $1",
            to_uuid(managed.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let caller = principal(&env).await;
        assert_eq!(
            listed_names(&env, &caller).await,
            ["plain"],
            "an identity-managed agent has no card or call, so it is not listed"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_reader_sees_only_the_grants_of_its_own_organizations() {
    bounded(async {
        let env = env("agent_grants_scoped").await;
        let global = env
            .svc
            .create(&env.platform, spec(None, "shared"))
            .await
            .unwrap();
        let to_a = env
            .svc
            .grant(&env.platform, global.id, Grantee::Org(env.org))
            .await
            .unwrap();
        let to_b = env
            .svc
            .grant(&env.platform, global.id, Grantee::Org(env.other))
            .await
            .unwrap();

        let ids = |grants: Vec<litellm_ports::platform::AgentGrant>| -> Vec<GrantId> {
            grants.into_iter().map(|grant| grant.id).collect()
        };
        let seen = ids(env.svc.grants(&env.org_admin, global.id).await.unwrap());
        assert_eq!(seen, vec![to_a], "org A's reader never sees org B's grant");
        let mut all = vec![to_a, to_b];
        all.sort();
        assert_eq!(
            ids(env.svc.grants(&env.platform, global.id).await.unwrap()),
            all,
            "a platform-level writer sees every grant"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_masked_kill_switch_body_value_keeps_the_stored_secret() {
    bounded(async {
        let env = env("agent_mask_body").await;
        let kill = KillSwitchConfig {
            body: serde_json::from_value(json!({"token": CANARY, "reason": "stop"})).unwrap(),
            ..webhook("https://hook.example.com/stop", KillMethod::Post)
        };
        let agent = env
            .svc
            .create(&env.platform, with_kill(None, "bodied", kill.clone()))
            .await
            .unwrap();

        let sent = KillSwitchConfig {
            body: serde_json::from_value(json!({"token": MASK, "reason": "halt"})).unwrap(),
            ..kill.clone()
        };
        env.svc
            .update(
                &env.platform,
                agent.id,
                1,
                with_kill(None, "bodied", sent),
                keep(),
            )
            .await
            .unwrap();
        let stored = env.svc.get(&env.platform, agent.id).await.unwrap();
        let body = stored.spec.kill_switch.unwrap().body.unwrap();
        assert_eq!(body["token"], CANARY);
        assert_eq!(body["reason"], "halt");

        let unknown = KillSwitchConfig {
            body: serde_json::from_value(json!({"other": MASK})).unwrap(),
            ..kill
        };
        assert_eq!(
            env.svc
                .update(
                    &env.platform,
                    agent.id,
                    2,
                    with_kill(None, "bodied", unknown),
                    keep()
                )
                .await,
            Err(AgentError::Invalid(SpecInvalid::KillSwitch)),
            "a mask with nothing stored is refused, never stored as the mask"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn stored_secrets_are_only_reused_for_the_address_they_were_stored_for() {
    bounded(async {
        let env = env("agent_origin_binding").await;
        let backend_credential = credential(&env, Some(env.org), "backend").await;
        let hook_credential = credential(&env, Some(env.org), "hook").await;
        let mut stored = with_kill(
            Some(env.org),
            "bound",
            KillSwitchConfig {
                headers: BTreeMap::from([("x-hook".to_owned(), CANARY.to_owned())]),
                query_params: BTreeMap::from([("token".to_owned(), CANARY.to_owned())]),
                body: serde_json::from_value(json!({"token": CANARY})).unwrap(),
                auth: Some(KillAuth::Bearer),
                credential_id: Some(hook_credential),
                ..webhook("https://hook.example.com/stop", KillMethod::Post)
            },
        );
        stored.credential_id = Some(backend_credential);
        stored
            .static_headers
            .insert("x-token".to_owned(), CANARY.to_owned());
        let agent = env
            .svc
            .create(&env.org_admin, stored.clone())
            .await
            .unwrap();

        let masked = |backend: &str, hook: &str| {
            let mut sent = stored.clone();
            sent.backend_url = Some(backend.to_owned());
            sent.static_headers
                .insert("x-token".to_owned(), MASK.to_owned());
            if let Some(kill) = sent.kill_switch.as_mut() {
                kill.url = hook.to_owned();
                kill.headers.insert("x-hook".to_owned(), MASK.to_owned());
                kill.query_params
                    .insert("token".to_owned(), MASK.to_owned());
                kill.body = serde_json::from_value(json!({"token": MASK})).unwrap();
            }
            sent
        };
        let update = |sent: AgentSpec, version: u64| {
            env.svc
                .update(&env.org_admin, agent.id, version, sent, keep())
        };

        update(
            masked(
                "https://agent.example.com/v2/other",
                "https://hook.example.com/elsewhere?x=1",
            ),
            1,
        )
        .await
        .unwrap();
        let kept = env.svc.get(&env.org_admin, agent.id).await.unwrap();
        assert_eq!(kept.spec.static_headers["x-token"], CANARY);
        assert_eq!(kept.spec.credential_id, Some(backend_credential));
        let kill = kept.spec.kill_switch.unwrap();
        assert_eq!(kill.headers["x-hook"], CANARY);
        assert_eq!(kill.query_params["token"], CANARY);
        assert_eq!(kill.body.unwrap()["token"], CANARY);
        assert_eq!(kill.credential_id, Some(hook_credential));

        for backend in [
            "https://attacker.example.net/",
            "http://agent.example.com/",
            "https://agent.example.com:8443/",
        ] {
            assert_eq!(
                update(masked(backend, "https://hook.example.com/stop"), 2).await,
                Err(AgentError::Invalid(SpecInvalid::HeaderValue)),
                "{backend}"
            );
        }
        let mut cleared = masked(
            "https://attacker.example.net/",
            "https://hook.example.com/stop",
        );
        cleared.static_headers.clear();
        assert_eq!(
            update(cleared, 2).await,
            Err(AgentError::Invalid(SpecInvalid::BackendUrl)),
            "the stored backend credential is not kept for another address"
        );
        for hook in [
            "https://attacker.example.net/stop",
            "https://hook.example.com:444/stop",
        ] {
            assert_eq!(
                update(masked("https://agent.example.com/", hook), 2).await,
                Err(AgentError::Invalid(SpecInvalid::HeaderValue)),
                "{hook}"
            );
        }
        let mut hook_only = masked(
            "https://agent.example.com/",
            "https://attacker.example.net/stop",
        );
        if let Some(kill) = hook_only.kill_switch.as_mut() {
            kill.headers.clear();
            kill.query_params.clear();
            kill.body = None;
        }
        assert_eq!(
            update(hook_only, 2).await,
            Err(AgentError::Invalid(SpecInvalid::KillSwitch)),
            "the stored webhook credential is not kept for another address"
        );

        let mut fresh = stored.clone();
        fresh.backend_url = Some("https://moved.example.com/".to_owned());
        fresh
            .static_headers
            .insert("x-token".to_owned(), "again".to_owned());
        let replaced = env
            .svc
            .update(
                &env.org_admin,
                agent.id,
                2,
                fresh,
                CredentialEdits {
                    backend: CredentialEdit::Set(backend_credential),
                    kill_switch: CredentialEdit::Keep,
                },
            )
            .await;
        assert_eq!(
            replaced,
            Ok(3),
            "secrets sent in clear move with the address"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn secrets_are_sealed_at_rest_under_the_owners_system_team() {
    bounded(async {
        let env = env("agent_sealed").await;
        let org_team = org_system_team(&env.rig, env.org).await;
        let mut sensitive = spec(Some(env.org), "sealed-org");
        sensitive
            .static_headers
            .insert("x-token".to_owned(), CANARY.to_owned());
        let org_agent = env.svc.create(&env.org_admin, sensitive).await.unwrap();
        let mut global = with_kill(
            None,
            "sealed-global",
            webhook("https://hook.example.com/stop", KillMethod::Post),
        );
        global
            .static_headers
            .insert("x-token".to_owned(), CANARY.to_owned());
        let global_agent = env.svc.create(&env.platform, global).await.unwrap();
        let plain = env
            .svc
            .create(&env.platform, spec(None, "no-secrets"))
            .await
            .unwrap();

        let row = |agent: AgentId| {
            let pool = env.pool.clone();
            async move {
                sqlx::query!(
                    "SELECT secrets, secrets_team FROM agents WHERE id = $1",
                    to_uuid(agent.ulid())
                )
                .fetch_one(&pool)
                .await
                .unwrap()
            }
        };
        let org_row = row(org_agent.id).await;
        let sealed = org_row.secrets.unwrap();
        assert!(!sealed.windows(CANARY.len()).any(|w| w == CANARY.as_bytes()));
        assert_eq!(org_row.secrets_team, Some(org_team));
        let global_row = row(global_agent.id).await;
        assert_eq!(
            global_row.secrets_team,
            Some(to_uuid(env.platform_team.ulid())),
            "a global agent is sealed under the platform's system team"
        );
        let none = row(plain.id).await;
        assert!(none.secrets.is_none() && none.secrets_team.is_none());

        let read = env.svc.get(&env.org_admin, org_agent.id).await.unwrap();
        assert_eq!(read.spec.static_headers["x-token"], CANARY);
        let read = env.svc.get(&env.platform, global_agent.id).await.unwrap();
        assert!(read.spec.kill_switch.is_some());

        sqlx::query!(
            "UPDATE agents SET secrets_team = $2 WHERE id = $1",
            to_uuid(org_agent.id.ulid()),
            to_uuid(env.platform_team.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            env.svc.get(&env.org_admin, org_agent.id).await,
            Err(AgentError::Unavailable),
            "secrets that do not open are an error, never empty headers"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_with_an_idempotency_key_is_replayed_and_a_different_request_is_refused() {
    bounded(async {
        let env = env("agent_idempotency").await;
        let request = |digest: u8| IdempotencyRequest {
            key: "key-1".to_owned(),
            request_sha256: [digest; 32],
        };
        let first = env
            .svc
            .create_idempotent(&env.platform, spec(None, "once"), Some(request(1)))
            .await
            .unwrap();
        assert!(!first.replayed);
        let again = env
            .svc
            .create_idempotent(&env.platform, spec(None, "once"), Some(request(1)))
            .await
            .unwrap();
        assert!(again.replayed);
        assert_eq!(again.agent.id, first.agent.id);
        assert_eq!(
            env.svc
                .create_idempotent(&env.platform, spec(None, "once"), Some(request(2)))
                .await,
            Err(AgentError::IdempotencyMismatch)
        );
        let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM agents"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(count, 1);

        let other_user = Actor {
            subject: Subject {
                caller: Caller::Key {
                    key: litellm_domain::ids::ApiKeyId::new(Ulid::new()),
                    owner_user: Some(env.rig.stack.fx.owner),
                    scopes: std::collections::BTreeSet::from([
                        KeyScope::AdminRead,
                        KeyScope::AdminWrite,
                    ]),
                },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            audit_id: "other".to_owned(),
        };
        let separate = env
            .svc
            .create_idempotent(&other_user, spec(None, "twice"), Some(request(1)))
            .await
            .unwrap();
        assert!(!separate.replayed, "the key belongs to its caller");

        let failed = env
            .svc
            .create_idempotent(
                &env.platform,
                spec(None, "once"),
                Some(IdempotencyRequest {
                    key: "key-2".to_owned(),
                    request_sha256: [3; 32],
                }),
            )
            .await;
        assert_eq!(failed, Err(AgentError::Duplicate));
        let records = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM idempotency_keys WHERE key = 'key-2'"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            records, 0,
            "a refused create leaves no record, the key can be retried"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_changed_embedding_model_re_embeds_the_agents() {
    bounded(async {
        let env = env("agent_model_change").await;
        named_agent(&env, Some(env.org), "translator", "translate").await;
        let caller = principal(&env).await;
        let query = ListQuery {
            health_check: false,
            search: Some(SearchQuery {
                text: "translate".to_owned(),
                top_k: 5,
            }),
        };
        for model in ["embed", "embed-2"] {
            sqlx::query!(
                "UPDATE organizations SET skill_search_embedding_model = $2 WHERE id = $1",
                to_uuid(env.org.ulid()),
                model
            )
            .execute(&env.pool)
            .await
            .unwrap();
            assert_eq!(
                env.svc.listing(&caller, query.clone()).await.unwrap().len(),
                1
            );
        }
        let calls = env.asked.calls();
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].1, "embed");
        assert_eq!(calls[2].1, "embed-2");
        assert!(
            calls[2].2[0].contains("translator"),
            "the agent text was embedded again"
        );
        env.rig.close().await;
    })
    .await;
}

/// A sealer whose data key is not wrapped by the active KEK.
struct StaleAgentSealer;

impl litellm_ports::platform::AgentSealer for StaleAgentSealer {
    fn seal<'a>(
        &'a self,
        _: Option<OrgId>,
        _: &'a [u8],
        _: &'a [u8],
    ) -> BoxFuture<'a, Result<(TeamId, Vec<u8>), litellm_ports::blob::SealFailure>> {
        Box::pin(async { Err(litellm_ports::blob::SealFailure::StaleKek) })
    }

    fn open<'a>(
        &'a self,
        _: TeamId,
        _: &'a [u8],
        _: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>> {
        Box::pin(async { Err(litellm_ports::blob::SealFailure::StaleKek) })
    }
}

#[tokio::test]
async fn a_stale_kek_while_sealing_agent_secrets_is_kek_rotating_and_stores_nothing() {
    bounded(async {
        let env = env("agent_stale_kek").await;
        let repo = PgAgentRepo::new(env.rig.pools(), StaleAgentSealer);
        let mut with_secret = spec(Some(env.org), "sealed");
        with_secret
            .static_headers
            .insert("x-token".to_owned(), CANARY.to_owned());
        let refused = repo
            .create(
                &audit_entry(),
                AgentId::new(Ulid::new()),
                &with_secret,
                None,
                None,
            )
            .await
            .map(|_| ());
        assert_eq!(
            refused,
            Err(litellm_ports::platform::AgentRepoError::KekRotating)
        );
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM agents"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(stored, 0);
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_agent_search_top_k_of_zero_or_above_one_hundred_is_refused_before_any_embedding() {
    bounded(async {
        let env = env("agent_search_top_k").await;
        let caller = principal(&env).await;
        for top_k in [0, 101] {
            let query = ListQuery {
                health_check: false,
                search: Some(SearchQuery {
                    text: "translate".to_owned(),
                    top_k,
                }),
            };
            assert_eq!(
                env.svc.listing(&caller, query).await,
                Err(AgentError::TopKOutOfRange),
                "top_k {top_k}"
            );
        }
        assert!(env.asked.calls().is_empty(), "nothing was embedded");
        env.rig.close().await;
    })
    .await;
}

/// A stored agent definition of `owner` (§8.23.7.1) naming `group`, with a system prompt.
pub(super) fn definition_spec(
    owner: Option<OrgId>,
    name: &str,
    group: ModelGroupRef,
    owners: (Option<TeamId>, Option<UserId>),
) -> AgentSpec {
    AgentSpec {
        backend_kind: MODEL_GROUP_BACKEND.to_owned(),
        backend_url: None,
        definition: Some(AgentDefinition {
            owner_team: owners.0,
            owner_user: owners.1,
            model_group: group,
            system_prompt: Some(DEFINITION_PROMPT.to_owned()),
            mcp_tools: Vec::new(),
        }),
        ..spec(owner, name)
    }
}

pub(super) const DEFINITION_PROMPT: &str = "You answer as the definition-canary-91 assistant.";

fn team_actor(env: &Env, role: Role) -> Actor {
    actor(
        env.rig.stack.fx.owner,
        RoleGrant {
            role,
            scope: RoleScope::Team(env.rig.stack.fx.team),
        },
        "team-actor",
    )
}

#[test]
fn definition_spec_rules_refuse_backend_fields_and_inconsistent_owners() {
    let org = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let user = UserId::new(Ulid::new());
    let group = ModelGroupRef::Pinned(ModelGroupId::new(Ulid::new()));
    let valid = definition_spec(Some(org), "def", group.clone(), (Some(team), Some(user)));
    assert_eq!(valid.validate(), Ok(()));
    let missing = AgentSpec {
        definition: None,
        ..valid.clone()
    };
    assert_eq!(missing.validate(), Err(SpecInvalid::Definition));
    let on_a2a = AgentSpec {
        backend_kind: "a2a".to_owned(),
        backend_url: Some("https://agent.example.com/".to_owned()),
        ..valid.clone()
    };
    assert_eq!(on_a2a.validate(), Err(SpecInvalid::Definition));
    let with_url = AgentSpec {
        backend_url: Some("https://agent.example.com/".to_owned()),
        ..valid.clone()
    };
    assert_eq!(with_url.validate(), Err(SpecInvalid::DefinitionField));
    let priced = AgentSpec {
        guardrails: vec!["pii".to_owned()],
        ..valid.clone()
    };
    assert_eq!(priced.validate(), Err(SpecInvalid::DefinitionField));
    let user_without_team = definition_spec(Some(org), "def", group.clone(), (None, Some(user)));
    assert_eq!(user_without_team.validate(), Err(SpecInvalid::OwnerScope));
    let team_without_org = definition_spec(None, "def", group.clone(), (Some(team), None));
    assert_eq!(team_without_org.validate(), Err(SpecInvalid::OwnerScope));
    let server = McpServerId::new(Ulid::new());
    let mut twice = valid.clone();
    if let Some(definition) = twice.definition.as_mut() {
        let tool = AgentMcpTool {
            server_id: server,
            allowed_tools: None,
            auto_execute: false,
        };
        definition.mcp_tools = vec![tool.clone(), tool];
    }
    assert_eq!(twice.validate(), Err(SpecInvalid::Definition));
    let mut blank = valid.clone();
    if let Some(definition) = blank.definition.as_mut() {
        definition.system_prompt = Some("   ".to_owned());
    }
    assert_eq!(blank.validate(), Err(SpecInvalid::Definition));
}

#[test]
fn definition_owner_scope_narrows_callers_and_the_authz_target() {
    let org = OrgId::new(Ulid::new());
    let (team, other_team) = (TeamId::new(Ulid::new()), TeamId::new(Ulid::new()));
    let (user, other_user) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let group = ModelGroupRef::Pinned(ModelGroupId::new(Ulid::new()));
    let org_owned = definition_spec(Some(org), "def", group.clone(), (None, None));
    assert!(org_owned.admits_caller(other_team, None));
    let team_owned = definition_spec(Some(org), "def", group.clone(), (Some(team), None));
    assert!(team_owned.admits_caller(team, Some(other_user)));
    assert!(!team_owned.admits_caller(other_team, Some(user)));
    let user_owned = definition_spec(Some(org), "def", group, (Some(team), Some(user)));
    assert!(user_owned.admits_caller(team, Some(user)));
    assert!(!user_owned.admits_caller(team, Some(other_user)));
    assert!(!user_owned.admits_caller(team, None));
    assert!(!user_owned.admits_caller(other_team, Some(user)));
    let target = user_owned.target();
    assert_eq!(
        (target.org, target.team, target.owner_user),
        (Some(org), Some(team), Some(user))
    );
    assert!(spec(Some(org), "a2a").admits_caller(other_team, None));
}

#[tokio::test]
async fn definition_pins_the_group_its_owner_reaches_and_audits_without_the_prompt() {
    bounded(async {
        let mut env = env("agent_definition_pinned").await;
        let group = env
            .rig
            .group("def-shared", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        env.rig.publish().await;
        let created = env
            .svc
            .create(
                &env.org_admin,
                definition_spec(
                    Some(env.org),
                    "shared-helper",
                    ModelGroupRef::Named("def-shared".to_owned()),
                    (None, None),
                ),
            )
            .await
            .unwrap();
        let stored = created.spec.definition.clone().unwrap();
        assert_eq!(stored.model_group, ModelGroupRef::Pinned(group));
        assert_eq!(stored.system_prompt.as_deref(), Some(DEFINITION_PROMPT));
        let read = env.svc.get(&env.org_admin, created.id).await.unwrap();
        assert_eq!(read.spec.definition, Some(stored));
        let audits = audit_rows(&env.pool, "agent.create").await;
        let last = audits.last().unwrap();
        assert_eq!(last["model_group_id"], json!(group.to_string()));
        assert_eq!(last["backend_kind"], json!(MODEL_GROUP_BACKEND));
        assert!(
            !last.to_string().contains("definition-canary-91"),
            "the audit row never carries the system prompt: {last}"
        );
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn definition_naming_a_group_or_server_outside_the_owner_scope_is_refused() {
    bounded(async {
        let mut env = env("agent_definition_scope").await;
        env.rig.ungranted_group("def-hidden").await;
        let foreign = env.rig.private_group(env.other, "def-foreign").await;
        env.rig.bump_org(env.other).await;
        let shared = env
            .rig
            .group("def-open", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        env.rig.publish().await;
        let refused =
            |group: ModelGroupRef| definition_spec(Some(env.org), "scoped", group, (None, None));
        for group in [
            ModelGroupRef::Named("def-hidden".to_owned()),
            ModelGroupRef::Named("def-foreign".to_owned()),
            ModelGroupRef::Pinned(foreign),
            ModelGroupRef::Named("no-such-group".to_owned()),
        ] {
            let result = env.svc.create(&env.org_admin, refused(group.clone())).await;
            assert!(
                matches!(result, Err(AgentError::DanglingReference)),
                "{group:?}: {result:?}"
            );
        }
        let mut unknown_server = refused(ModelGroupRef::Pinned(shared));
        if let Some(definition) = unknown_server.definition.as_mut() {
            definition.mcp_tools = vec![AgentMcpTool {
                server_id: McpServerId::new(Ulid::new()),
                allowed_tools: None,
                auto_execute: true,
            }];
        }
        let result = env.svc.create(&env.org_admin, unknown_server).await;
        assert!(
            matches!(result, Err(AgentError::DanglingReference)),
            "{result:?}"
        );
        let foreign_team = definition_spec(
            Some(env.org),
            "foreign-team",
            ModelGroupRef::Pinned(shared),
            (Some(TeamId::new(Ulid::new())), None),
        );
        let result = env.svc.create(&env.org_admin, foreign_team).await;
        assert!(
            matches!(result, Err(AgentError::DanglingReference)),
            "{result:?}"
        );
        assert!(audit_rows(&env.pool, "agent.create").await.is_empty());
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn definition_owner_scope_follows_the_authz_matrix_and_never_moves() {
    bounded(async {
        let mut env = env("agent_definition_owners").await;
        let group = env
            .rig
            .group("def-owned", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        env.rig.publish().await;
        let (team, me) = (env.rig.stack.fx.team, env.rig.stack.fx.owner);
        let member = team_actor(&env, Role::Member);
        let team_admin = team_actor(&env, Role::TeamAdmin);
        let pinned = ModelGroupRef::Pinned(group);
        let own = env
            .svc
            .create(
                &member,
                definition_spec(
                    Some(env.org),
                    "mine",
                    pinned.clone(),
                    (Some(team), Some(me)),
                ),
            )
            .await
            .unwrap();
        for (name, owners) in [
            ("org-wide", (None, None)),
            ("team-wide", (Some(team), None)),
            ("someone-else", (Some(team), Some(UserId::new(Ulid::new())))),
        ] {
            let result = env
                .svc
                .create(
                    &member,
                    definition_spec(Some(env.org), name, pinned.clone(), owners),
                )
                .await;
            assert!(
                matches!(result, Err(AgentError::Forbidden)),
                "{name}: {result:?}"
            );
        }
        let team_owned = env
            .svc
            .create(
                &team_admin,
                definition_spec(
                    Some(env.org),
                    "team-helper",
                    pinned.clone(),
                    (Some(team), None),
                ),
            )
            .await
            .unwrap();
        let result = env
            .svc
            .create(
                &team_admin,
                definition_spec(Some(env.org), "org-helper", pinned.clone(), (None, None)),
            )
            .await;
        assert!(matches!(result, Err(AgentError::Forbidden)), "{result:?}");
        let listed: Vec<AgentId> = env
            .svc
            .list(&team_admin)
            .await
            .unwrap()
            .into_iter()
            .map(|agent| agent.id)
            .collect();
        assert!(
            listed.contains(&own.id) && listed.contains(&team_owned.id),
            "{listed:?}"
        );
        let moved = definition_spec(Some(env.org), "team-helper", pinned.clone(), (None, None));
        let result = env
            .svc
            .update(
                &env.org_admin,
                team_owned.id,
                team_owned.version,
                moved,
                keep(),
            )
            .await;
        assert!(
            matches!(result, Err(AgentError::Invalid(SpecInvalid::OwnerScope))),
            "{result:?}"
        );
        let rekinded = AgentSpec {
            definition: None,
            ..spec(Some(env.org), "team-helper")
        };
        let result = env
            .svc
            .update(
                &env.org_admin,
                team_owned.id,
                team_owned.version,
                rekinded,
                keep(),
            )
            .await;
        assert!(
            matches!(result, Err(AgentError::Invalid(SpecInvalid::Definition))),
            "{result:?}"
        );
        let audits = audit_rows(&env.pool, "agent.create").await;
        assert_eq!(audits.len(), 2);
        assert_eq!(audits[1]["owner_team"], json!(team.to_string()));
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn agents_list_and_get_agree_for_every_role_in_the_matrix() {
    bounded(async {
        let mut env = env("agent_list_get_agree").await;
        let group = env
            .rig
            .group("def-agree", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        env.rig.publish().await;
        let (team, me) = (env.rig.stack.fx.team, env.rig.stack.fx.owner);
        let pinned = ModelGroupRef::Pinned(group);
        let granted = insert_direct(&env, &spec(None, "granted-global")).await;
        grant_to_org(&env, granted).await;
        let ungranted = insert_direct(&env, &spec(None, "ungranted-global")).await;
        let private = insert_direct(&env, &spec(Some(env.org), "org-private")).await;
        let foreign = insert_direct(&env, &spec(Some(env.other), "other-org-private")).await;
        let team_owned = insert_direct(
            &env,
            &definition_spec(Some(env.org), "team-def", pinned.clone(), (Some(team), None)),
        )
        .await;
        let mine = insert_direct(
            &env,
            &definition_spec(Some(env.org), "my-def", pinned, (Some(team), Some(me))),
        )
        .await;
        let all = [granted, ungranted, private, foreign, team_owned, mine];
        let other_org_admin = actor(
            me,
            RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(env.other),
            },
            "other-org-admin",
        );
        let expectations = [
            ("platform", env.platform.clone(), all.to_vec()),
            (
                "org_admin",
                env.org_admin.clone(),
                vec![granted, private, team_owned, mine],
            ),
            ("other_org_admin", other_org_admin, vec![foreign]),
            (
                "team_admin",
                team_actor(&env, Role::TeamAdmin),
                vec![team_owned, mine],
            ),
            ("member", team_actor(&env, Role::Member), vec![mine]),
        ];
        for (who, reader, expected) in expectations {
            let mut listed: Vec<AgentId> = env
                .svc
                .list(&reader)
                .await
                .unwrap()
                .into_iter()
                .map(|agent| agent.id)
                .collect();
            listed.sort();
            let mut expected = expected;
            expected.sort();
            assert_eq!(listed, expected, "{who} lists exactly what it may read");
            for id in all {
                let read = env.svc.get(&reader, id).await;
                assert_eq!(
                    read.is_ok(),
                    listed.contains(&id),
                    "{who}: get of {id} agrees with the list ({read:?})"
                );
                if !listed.contains(&id) {
                    assert!(is_not_found(read), "{who}: an unlisted agent is 404");
                }
            }
        }
        env.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn definition_of_a_team_takes_the_team_organization_when_the_write_leaves_it_out() {
    bounded(async {
        let mut env = env("agent_definition_team_org").await;
        let group = env
            .rig
            .group(
                "def-team-org",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
            )
            .await;
        env.rig.publish().await;
        let (team, me) = (env.rig.stack.fx.team, env.rig.stack.fx.owner);
        let member = team_actor(&env, Role::Member);
        let created = env
            .svc
            .create(
                &member,
                definition_spec(
                    None,
                    "orgless",
                    ModelGroupRef::Pinned(group),
                    (Some(team), Some(me)),
                ),
            )
            .await
            .unwrap();
        assert_eq!(created.spec.owner_org, Some(env.org));
        let unknown = definition_spec(
            None,
            "unknown-team",
            ModelGroupRef::Pinned(group),
            (Some(TeamId::new(Ulid::new())), None),
        );
        let result = env.svc.create(&env.platform, unknown).await;
        assert!(
            matches!(result, Err(AgentError::Invalid(SpecInvalid::OwnerScope))),
            "{result:?}"
        );
        env.rig.close().await;
    })
    .await;
}
