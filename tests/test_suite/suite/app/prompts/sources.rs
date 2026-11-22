//! Prompts read from an external repository (plan P9 Task 9, design §8.23.1) on real PostgreSQL,
//! the real outbound client and the real URL policy.
//!
//! D2 exception: the repository host is a local peer that serves what the test chooses and records
//! the requests it receives. The paths follow the public GitLab "repository files raw" and
//! Bitbucket Cloud "src" APIs (`fixtures/prompt_sources/SOURCE.toml`); the peer checks only this
//! repository's request construction, limits and error handling, not any vendor's behavior.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::agents::{AgentCredentials, CredentialOwner, CredentialsUnavailable};
use litellm_app::prompts::{ON_DEMAND_LIMITS, PromptSourceError, PromptSources};
use litellm_domain::ids::{CredentialId, EventId, OrgId, PromptId};
use litellm_domain::platform::prompt::template::{SourceKind, VersionOrigin};
use litellm_infra_http::{HttpAgentOutbound, HttpClients, HttpConfig};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine, RepositorySource};
use litellm_ports::platform::{FetchLimits, NewSourcedPrompt, PromptRepo, PromptSourceRepo};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio::task::JoinHandle;
use ulid::Ulid;

use crate::support::bounded;

const TOKEN: &str = "canary-token-3d9f20";
const SYNC: FetchLimits = FetchLimits {
    timeout: Duration::from_secs(5),
    max_bytes: 256 * 1024,
};

#[derive(Clone)]
enum Mode {
    Text(String),
    Bytes(Vec<u8>),
    Status(u16),
    Sleep(Duration),
    Redirect(String),
}

#[derive(Debug, Clone)]
struct Hit {
    uri: String,
    private_token: Option<String>,
    authorization: Option<String>,
}

struct Peer {
    addr: SocketAddr,
    hits: Arc<Mutex<Vec<Hit>>>,
    mode: Arc<Mutex<Mode>>,
    task: JoinHandle<()>,
}

#[derive(Clone)]
struct PeerState {
    hits: Arc<Mutex<Vec<Hit>>>,
    mode: Arc<Mutex<Mode>>,
}

async fn serve(State(state): State<PeerState>, request: Request) -> Response {
    let headers: &HeaderMap = request.headers();
    let text = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    state
        .hits
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Hit {
            uri: request.uri().to_string(),
            private_token: text("private-token"),
            authorization: text("authorization"),
        });
    let mode = state
        .mode
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    match mode {
        Mode::Text(body) => body.into_response(),
        Mode::Bytes(body) => body.into_response(),
        Mode::Status(code) => StatusCode::from_u16(code).unwrap().into_response(),
        Mode::Sleep(wait) => {
            tokio::time::sleep(wait).await;
            "late".into_response()
        }
        Mode::Redirect(to) => (StatusCode::FOUND, [(header::LOCATION, to)]).into_response(),
    }
}

impl Peer {
    async fn start(mode: Mode) -> Peer {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(Mutex::new(Vec::new()));
        let mode = Arc::new(Mutex::new(mode));
        let app = Router::new()
            .route("/{*rest}", any(serve))
            .with_state(PeerState {
                hits: Arc::clone(&hits),
                mode: Arc::clone(&mode),
            });
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("peer stopped: {error}");
            }
        });
        Peer {
            addr,
            hits,
            mode,
            task,
        }
    }

    fn base(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.addr.port())
    }

    fn set(&self, mode: Mode) {
        *self.mode.lock().unwrap_or_else(PoisonError::into_inner) = mode;
    }

    fn hits(&self) -> Vec<Hit> {
        self.hits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[derive(Default)]
struct Creds {
    rows: Mutex<BTreeMap<CredentialId, (CredentialOwner, String)>>,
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

type Sources = PromptSources<
    PgPromptRepo,
    RepositorySource<HttpAgentOutbound>,
    SharedCreds,
    MiniJinjaEngine,
    UlidGen,
>;

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    sources: Sources,
    repo: PgPromptRepo,
    creds: Arc<Creds>,
    a: FixtureIds,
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
        application_name: "litellm-test-prompt-sources".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    let outbound = HttpAgentOutbound::new(clients, vec!["127.0.0.0/8".parse().unwrap()]);
    let creds = Arc::new(Creds::default());
    let repo = PgPromptRepo::new(&pools);
    let sources = PromptSources::new(
        repo.clone(),
        RepositorySource::new(outbound),
        SharedCreds(Arc::clone(&creds)),
        MiniJinjaEngine::new(EngineLimits::default()),
        UlidGen,
        SYNC,
    );
    Env {
        _db: db,
        pool,
        pools,
        sources,
        repo,
        creds,
        a,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn org(&self) -> OrgId {
        OrgId::new(self.a.org)
    }

    async fn credential(&self, owner: Option<OrgId>) -> CredentialId {
        let id = CredentialId::new(Ulid::new());
        self.creds
            .rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                id,
                (
                    CredentialOwner {
                        org: owner,
                        user: None,
                    },
                    TOKEN.to_owned(),
                ),
            );
        sqlx::query!(
            "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, $2, $3, 'api_key', '\\x00', '\\x00', 'kek')",
            to_uuid(id.ulid()),
            owner.map(|org| to_uuid(org.ulid())),
            id.to_string()
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn sourced(
        &self,
        owner: Option<OrgId>,
        kind: SourceKind,
        config: Value,
        credential: Option<CredentialId>,
        tracked: &[&str],
    ) -> PromptId {
        let id = PromptId::new(Ulid::new());
        self.repo
            .create_sourced(
                &entry(),
                id,
                &NewSourcedPrompt {
                    owner_org: owner,
                    name: format!("p-{id}"),
                    source_kind: kind,
                    description: None,
                    config,
                    credential,
                    tracked_refs: tracked.iter().map(|text| (*text).to_owned()).collect(),
                },
            )
            .await
            .unwrap();
        id
    }

    async fn gitlab(&self, peer: &Peer, tracked: &[&str], extra: Value) -> PromptId {
        let mut config = json!({
            "base_url": peer.base("/api/v4"),
            "project": "group/proj",
            "path": "prompts/a.prompt",
        });
        config
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        self.sourced(None, SourceKind::Gitlab, config, None, tracked)
            .await
    }

    async fn versions(&self, id: PromptId) -> Vec<litellm_ports::platform::PromptVersion> {
        self.repo.versions(id).await.unwrap()
    }
}

fn entry() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

const PROMPT: &str = "---\nmodel: m\n---\nUser: from the repository";

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_gitlab_file_is_requested_by_its_encoded_project_path_ref_and_token() {
    bounded(async {
        let env = env("psrc_gitlab_shape").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let credential = env.credential(None).await;
        let id = env
            .sourced(
                None,
                SourceKind::Gitlab,
                json!({"base_url": peer.base("/api/v4/"), "project": "group/sub/proj", "path": "prompts/a b.prompt"}),
                Some(credential),
                &[],
            )
            .await;
        let version = env.sources.version_at(id, Some("v1.2")).await.unwrap();
        assert_eq!(version.template.content(), "User: from the repository");
        let hits = peer.hits();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].uri,
            "/api/v4/projects/group%2Fsub%2Fproj/repository/files/prompts%2Fa%20b.prompt/raw?ref=v1.2"
        );
        assert_eq!(hits[0].private_token.as_deref(), Some(TOKEN));
        assert_eq!(hits[0].authorization, None);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_bitbucket_custom_base_url_is_honored_and_the_token_is_a_bearer() {
    bounded(async {
        let env = env("psrc_bitbucket").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let credential = env.credential(None).await;
        let id = env
            .sourced(
                None,
                SourceKind::Bitbucket,
                json!({"base_url": peer.base("/self-hosted/2.0"), "workspace": "ws", "repository": "repo",
                       "path": "dir/a.prompt", "branch": "develop"}),
                Some(credential),
                &[],
            )
            .await;
        env.sources.version_at(id, None).await.unwrap();
        let hits = peer.hits();
        assert_eq!(hits.len(), 1, "the custom base address was used");
        assert!(
            hits[0].uri.ends_with("/self-hosted/2.0/repositories/ws/repo/src/develop/dir/a.prompt"),
            "{}",
            hits[0].uri
        );
        assert_eq!(hits[0].authorization.as_deref(), Some(&*format!("Bearer {TOKEN}")));
        assert_eq!(hits[0].private_token, None);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_ref_is_the_requested_one_then_the_managers_then_the_branch() {
    bounded(async {
        let env = env("psrc_ref_priority").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let with_manager = env
            .gitlab(&peer, &[], json!({"branch": "dev", "ref": "release"}))
            .await;
        let branch_only = env.gitlab(&peer, &[], json!({"branch": "dev"})).await;
        let defaulted = env.gitlab(&peer, &[], json!({})).await;
        env.sources
            .version_at(with_manager, Some("tag-9"))
            .await
            .unwrap();
        env.sources.version_at(with_manager, None).await.unwrap();
        env.sources.version_at(branch_only, None).await.unwrap();
        env.sources.version_at(defaulted, None).await.unwrap();
        let refs: Vec<String> = peer
            .hits()
            .iter()
            .map(|hit| hit.uri.rsplit_once("ref=").unwrap().1.to_owned())
            .collect();
        assert_eq!(refs, ["tag-9", "release", "dev", "main"]);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sync_inserts_a_version_only_when_the_content_hash_changes() {
    bounded(async {
        let env = env("psrc_sync_hash").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let id = env.gitlab(&peer, &["main", "release"], json!({})).await;
        let first = env.sources.sync_once().await.unwrap();
        assert_eq!((first.fetched, first.inserted, first.failed), (2, 2, 0));
        let again = env.sources.sync_once().await.unwrap();
        assert_eq!((again.fetched, again.inserted, again.failed), (2, 0, 0));
        assert_eq!(env.versions(id).await.len(), 2);

        peer.set(Mode::Text("---\nmodel: m\n---\nUser: changed".to_owned()));
        let changed = env.sources.sync_once().await.unwrap();
        assert_eq!(changed.inserted, 2);
        let rows = env.versions(id).await;
        assert_eq!(rows.len(), 4);
        assert!(rows.iter().all(|row| row.origin == VersionOrigin::Sync));
        assert_eq!(
            rows.iter().map(|row| row.version_no).max(),
            Some(4),
            "versions of one environment are numbered in order"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failing_source_changes_nothing_and_never_serves_another_version() {
    bounded(async {
        let env = env("psrc_failure").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let id = env.gitlab(&peer, &["main"], json!({})).await;
        env.sources.sync_once().await.unwrap();
        for failure in [Mode::Status(500), Mode::Status(404), Mode::Status(403)] {
            peer.set(failure);
            let report = env.sources.sync_once().await.unwrap();
            assert_eq!((report.inserted, report.failed), (0, 1));
            assert_eq!(
                env.sources.version_at(id, Some("other")).await,
                Err(PromptSourceError::Unavailable)
            );
        }
        assert_eq!(
            env.versions(id).await.len(),
            1,
            "the stored version is untouched"
        );
        let stored = env.sources.version_at(id, Some("main")).await.unwrap();
        assert_eq!(
            stored.version_no, 1,
            "the tracked ref still answers from the store"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_tracked_ref_is_never_fetched_on_demand() {
    bounded(async {
        let env = env("psrc_tracked_no_network").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let id = env.gitlab(&peer, &["main"], json!({})).await;
        assert_eq!(
            env.sources.version_at(id, None).await,
            Err(PromptSourceError::Unavailable),
            "not synced yet"
        );
        assert!(
            peer.hits().is_empty(),
            "a tracked ref never touches the network"
        );
        env.sources.sync_once().await.unwrap();
        assert_eq!(peer.hits().len(), 1);
        env.sources.version_at(id, None).await.unwrap();
        assert_eq!(peer.hits().len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_on_demand_result_is_stored_and_answers_the_next_request_from_the_store() {
    bounded(async {
        let env = env("psrc_on_demand_cached").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let id = env.gitlab(&peer, &["main"], json!({})).await;
        let first = env.sources.version_at(id, Some("feature-x")).await.unwrap();
        assert_eq!(first.origin, VersionOrigin::OnDemand);
        let second = env.sources.version_at(id, Some("feature-x")).await.unwrap();
        assert_eq!(second.id, first.id);
        assert_eq!(peer.hits().len(), 1);
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_on_demand_file_over_256_kib_is_refused_and_one_at_the_limit_is_taken() {
    bounded(async {
        let env = env("psrc_on_demand_size").await;
        let at_limit = format!(
            "---\nmodel: m\n---\n{}",
            "x".repeat(ON_DEMAND_LIMITS.max_bytes - 17)
        );
        assert_eq!(at_limit.len(), ON_DEMAND_LIMITS.max_bytes);
        let peer = Peer::start(Mode::Text(at_limit)).await;
        let id = env.gitlab(&peer, &[], json!({})).await;
        env.sources.version_at(id, Some("fits")).await.unwrap();

        peer.set(Mode::Text(format!(
            "---\nmodel: m\n---\n{}",
            "x".repeat(ON_DEMAND_LIMITS.max_bytes)
        )));
        assert_eq!(
            env.sources.version_at(id, Some("too-big")).await,
            Err(PromptSourceError::Unavailable)
        );
        assert_eq!(
            env.versions(id).await.len(),
            1,
            "nothing was stored for the oversized file"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_on_demand_fetch_gives_up_after_three_seconds() {
    bounded(async {
        let env = env("psrc_on_demand_timeout").await;
        let peer = Peer::start(Mode::Sleep(Duration::from_secs(30))).await;
        let id = env.gitlab(&peer, &[], json!({})).await;
        let started = Instant::now();
        let result = env.sources.version_at(id, Some("slow")).await;
        let waited = started.elapsed();
        assert_eq!(result, Err(PromptSourceError::Unavailable));
        assert!(waited >= Duration::from_secs(2), "{waited:?}");
        assert!(waited < Duration::from_secs(10), "{waited:?}");
        assert!(env.versions(id).await.is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_address_in_a_private_range_is_refused_for_an_organization_and_a_redirect_is_not_followed()
 {
    bounded(async {
        let env = env("psrc_private_and_redirect").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let private = env
            .sourced(
                Some(env.org()),
                SourceKind::Gitlab,
                json!({"base_url": peer.base("/api/v4"), "project": "p", "path": "a.prompt"}),
                None,
                &[],
            )
            .await;
        assert_eq!(
            env.sources.version_at(private, Some("main")).await,
            Err(PromptSourceError::Unavailable)
        );
        assert!(
            peer.hits().is_empty(),
            "no connection was made to a private range"
        );

        let target = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let redirecting = Peer::start(Mode::Redirect(target.base("/elsewhere"))).await;
        let id = env.gitlab(&redirecting, &[], json!({})).await;
        assert_eq!(
            env.sources.version_at(id, Some("main")).await,
            Err(PromptSourceError::Unavailable)
        );
        assert_eq!(redirecting.hits().len(), 1);
        assert!(target.hits().is_empty(), "the redirect was not followed");
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn external_text_that_is_not_a_template_is_refused_before_it_is_stored() {
    bounded(async {
        let env = env("psrc_content_checks").await;
        let peer = Peer::start(Mode::Text("User: {% include 'secret' %}".to_owned())).await;
        let id = env.gitlab(&peer, &["main"], json!({})).await;
        assert_eq!(
            env.sources.version_at(id, Some("a")).await,
            Err(PromptSourceError::InvalidContent)
        );
        peer.set(Mode::Text("---\n- not a mapping\n---\nUser: x".to_owned()));
        assert_eq!(
            env.sources.version_at(id, Some("b")).await,
            Err(PromptSourceError::InvalidContent)
        );
        peer.set(Mode::Bytes(vec![0xff, 0xfe, 0x00]));
        assert_eq!(
            env.sources.version_at(id, Some("c")).await,
            Err(PromptSourceError::Unavailable)
        );
        assert_eq!(env.sources.sync_once().await.unwrap().failed, 1);
        assert!(env.versions(id).await.is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_credential_of_another_owner_is_not_sent_and_the_token_never_reaches_a_record() {
    bounded(async {
        let env = env("psrc_credentials").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let foreign = env.credential(Some(env.org())).await;
        let global = env
            .sourced(
                None,
                SourceKind::Gitlab,
                json!({"base_url": peer.base("/api/v4"), "project": "p", "path": "a.prompt"}),
                Some(foreign),
                &[],
            )
            .await;
        let refused = env.sources.version_at(global, Some("main")).await;
        assert_eq!(refused, Err(PromptSourceError::Unavailable));
        assert!(
            peer.hits().is_empty(),
            "a credential of another owner is never used"
        );

        let own = env.credential(None).await;
        let id = env
            .sourced(
                None,
                SourceKind::Gitlab,
                json!({"base_url": peer.base("/api/v4"), "project": "p", "path": "a.prompt"}),
                Some(own),
                &["main"],
            )
            .await;
        env.sources.sync_once().await.unwrap();
        assert_eq!(peer.hits().len(), 1);
        let rows = sqlx::query_scalar!("SELECT details FROM audit_log")
            .fetch_all(&env.pool)
            .await
            .unwrap();
        assert!(!rows.iter().any(|row| row.to_string().contains(TOKEN)));
        let stored = env.versions(id).await;
        assert!(!format!("{stored:?}").contains(TOKEN));
        let message = PromptSourceError::Unavailable.to_string();
        assert!(!message.contains(TOKEN));
        env.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_source_configuration_that_does_not_parse_serves_nothing() {
    bounded(async {
        let env = env("psrc_bad_config").await;
        let peer = Peer::start(Mode::Text(PROMPT.to_owned())).await;
        let bad = [
            json!({"base_url": peer.base("/api/v4"), "project": "p", "path": "../escape.prompt"}),
            json!({"base_url": "ftp://example.com", "project": "p", "path": "a.prompt"}),
            json!({"base_url": peer.base("/api/v4"), "path": "a.prompt"}),
            json!({"base_url": peer.base("/api/v4"), "project": "p", "path": "a.prompt", "unknown": 1}),
        ];
        for config in bad {
            let id = env.sourced(None, SourceKind::Gitlab, config, None, &["main"]).await;
            assert_eq!(
                env.sources.version_at(id, None).await,
                Err(PromptSourceError::NoSource)
            );
        }
        assert_eq!(env.sources.sync_once().await.unwrap().failed, 4);
        assert!(peer.hits().is_empty());
        let invalid_ref = env.gitlab(&peer, &[], json!({})).await;
        assert_eq!(
            env.sources.version_at(invalid_ref, Some("a..b")).await,
            Err(PromptSourceError::InvalidRef)
        );
        assert!(peer.hits().is_empty());
        env.close().await;
    })
    .await;
}
