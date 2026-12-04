//! A user's own provider connections (plan P10 Task 14; design §8.11.1, A.3.11) over PostgreSQL,
//! a real team sealer and a local fake device authorization server (narrow D2 exception: its
//! answers are written here to drive this repository's requests; GitHub itself is the live case
//! `live::provider_connections::github_device_flow`, recorded as acceptance debt).

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::{CONTENT_TYPE, HeaderName};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use futures_util::future::BoxFuture;
use ipnet::IpNet;
use jiff::SignedDuration;
use litellm_app::UlidGen;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::provider_connections::{PollState, ProviderConnections};
use litellm_app::config::{ReloadConfig, Reloader};
use litellm_app::secrets::TeamSealer;
use litellm_domain::ids::{CredentialId, UserId};
use litellm_infra_cloud_auth::device_flow::{CopilotTokenExchange, DeviceFlow, GithubPersonalFlow};
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_http::{Egress, HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::provider_connections::PgPersonalConnections;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::provider_connections::{
    ConnectionRepoError, FlowError, PersonalCredential, PersonalFlow, PersonalFlows,
    PersonalTokenCache,
};
use litellm_ports::secrets::{Envelope, KekId, KekStore, TeamDekRepo};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::app::keys::{Fx, TestClock, fixture};
use crate::support::bounded;

const TOKEN: &str = "gho_abcdefghijklmnopqrstuvwxyz0123456789";
const NAME: &str = "github-copilot";

/// What the fake authorization server answers to the next poll.
#[derive(Clone, Copy)]
enum Poll {
    Pending,
    SlowDown,
    Denied,
    Expired,
    Granted,
}

struct Upstream {
    poll: Mutex<Poll>,
    seat: AtomicBool,
    polls: AtomicUsize,
}

/// A JSON answer (axum is built without its `json` feature).
fn json_reply(
    status: StatusCode,
    value: Value,
) -> (StatusCode, [(HeaderName, &'static str); 1], String) {
    (
        status,
        [(CONTENT_TYPE, "application/json")],
        value.to_string(),
    )
}

async fn device_code(_: State<Arc<Upstream>>) -> impl IntoResponse {
    json_reply(
        StatusCode::OK,
        json!({
            "device_code": "dev-code-1", "user_code": "ABCD-1234",
            "verification_uri": "http://127.0.0.1/device", "expires_in": 900, "interval": 5,
        }),
    )
}

async fn access_token(State(up): State<Arc<Upstream>>) -> impl IntoResponse {
    up.polls.fetch_add(1, Ordering::SeqCst);
    let next = *up.poll.lock().unwrap_or_else(PoisonError::into_inner);
    json_reply(
        StatusCode::OK,
        match next {
            Poll::Pending => json!({"error": "authorization_pending"}),
            Poll::SlowDown => json!({"error": "slow_down"}),
            Poll::Denied => json!({"error": "access_denied"}),
            Poll::Expired => json!({"error": "expired_token"}),
            Poll::Granted => json!({"access_token": TOKEN}),
        },
    )
}

async fn copilot(State(up): State<Arc<Upstream>>) -> impl IntoResponse {
    if up.seat.load(Ordering::SeqCst) {
        json_reply(
            StatusCode::OK,
            json!({"token": "tid=x", "expires_at": 4_000_000_000_i64}),
        )
    } else {
        json_reply(StatusCode::FORBIDDEN, json!({"message": "no seat"}))
    }
}

struct FakeServer {
    addr: SocketAddr,
    up: Arc<Upstream>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn fake_server() -> FakeServer {
    let up = Arc::new(Upstream {
        poll: Mutex::new(Poll::Pending),
        seat: AtomicBool::new(true),
        polls: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/login/device/code", post(device_code))
        .route("/login/oauth/access_token", post(access_token))
        .route("/copilot_internal/v2/token", get(copilot))
        .with_state(Arc::clone(&up));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    FakeServer { addr, up, task }
}

impl FakeServer {
    fn answer(&self, next: Poll) {
        *self.up.poll.lock().unwrap_or_else(PoisonError::into_inner) = next;
    }
}

/// The flow of every credential: a real `GithubPersonalFlow` over the fake server.
struct Flows {
    addr: SocketAddr,
}

impl PersonalFlows for Flows {
    fn flow<'a>(
        &'a self,
        _credential: &'a PersonalCredential,
    ) -> BoxFuture<'a, Result<Arc<dyn PersonalFlow>, FlowError>> {
        Box::pin(async move {
            let loopback: IpNet = "127.0.0.0/8".parse().unwrap();
            let egress = TokenEgress::new(
                HttpClients::new(HttpConfig::default()).unwrap(),
                UrlPolicy::with_allowed(vec![loopback]),
                Egress::Direct,
            );
            let base = format!("http://{}", self.addr);
            let url = |path: &str| Url::parse(&format!("{base}{path}")).unwrap();
            let device = DeviceFlow::new(
                egress.clone(),
                url("/login/device/code"),
                url("/login/oauth/access_token"),
                "client-1".to_owned(),
                vec!["read:user".to_owned()],
            )
            .unwrap();
            let seat =
                CopilotTokenExchange::new(egress, url("/copilot_internal/v2/token")).unwrap();
            Ok(Arc::new(GithubPersonalFlow::new(
                device,
                seat,
                None,
                self.addr.ip().to_string(),
            )) as Arc<dyn PersonalFlow>)
        })
    }
}

/// Records what was invalidated and can refuse.
#[derive(Default)]
struct Cache {
    calls: Mutex<Vec<(UserId, CredentialId)>>,
    refuse: AtomicBool,
}

/// The rig keeps its own handle on the cache; the service holds this wrapper.
struct SharedCache(Arc<Cache>);

impl PersonalTokenCache for SharedCache {
    fn invalidate(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> BoxFuture<'_, Result<(), ConnectionRepoError>> {
        Box::pin(async move {
            let cache = &self.0;
            cache
                .calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((user, credential));
            if cache.refuse.load(Ordering::SeqCst) {
                Err(ConnectionRepoError::Db("cache down".to_owned()))
            } else {
                Ok(())
            }
        })
    }
}

type Service = ProviderConnections<
    PgPersonalConnections,
    Flows,
    TeamSealer<KeyRing, PgTeamDekRepo>,
    SharedCache,
    TestClock,
    UlidGen,
>;

struct Rig {
    fx: Fx,
    server: FakeServer,
    cache: Arc<Cache>,
    service: Service,
    credential: CredentialId,
}

fn material() -> SecretValue {
    use base64::Engine;
    use rand::RngCore;
    let mut bytes = [0_u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    SecretValue::new(base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// A credential row marked `per_user_oauth` (the sealed settings are not read by the fake flow).
async fn credential(
    rig_fx: &Fx,
    name: &str,
    per_user: bool,
    kind: &str,
    provider: &str,
) -> CredentialId {
    let id = CredentialId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, allowed_provider, ciphertext,
                                  wrapped_dek, kek_id, per_user_oauth)
         VALUES ($1, $2, $3, $4, '\\x00'::bytea, '\\x00'::bytea, 'kek-a', $5)",
        to_uuid(id.ulid()),
        name,
        kind,
        provider,
        per_user
    )
    .execute(&rig_fx.h.pool)
    .await
    .unwrap();
    id
}

async fn rig(case: &str) -> Rig {
    let fx = fixture(case).await;
    let server = fake_server().await;
    let kek = KekId("kek-a".to_owned());
    let ring = KeyRing::from_material(kek.clone(), material()).unwrap();
    // The team data key is created up front; the snapshot below never loaded a KEK state.
    PgKekStore::new(&fx.h.pools).initialize(&kek).await.unwrap();
    let repo = PgTeamDekRepo::new(&fx.h.pools);
    for team in [fx.team] {
        repo.get_or_create(team, &kek, || ring.new_wrapped_data_key(&kek))
            .await
            .unwrap();
    }
    let source = PgSnapshotSource::new(
        &fx.h.pools,
        SecretValue::new(fx.h.db.url()),
        format!("litellm-test-connections-{}", Ulid::new()),
    );
    let (_reloader, snapshot) = Reloader::new(
        source,
        PgCatalogStore::new(&fx.h.pools, Arc::new(UlidGen)),
        litellm_app::SystemClock,
        ReloadConfig {
            check_interval: Duration::from_secs(3600),
            deadline: Duration::from_secs(120),
        },
    );
    let cache = Arc::new(Cache::default());
    let credential = credential(&fx, NAME, true, "oauth_device", "github_copilot").await;
    let service = ProviderConnections::new(
        PgPersonalConnections::new(&fx.h.pools),
        Flows { addr: server.addr },
        TeamSealer::new(
            ring,
            PgTeamDekRepo::new(&fx.h.pools),
            snapshot,
            Duration::from_secs(60),
            16,
        ),
        SharedCache(Arc::clone(&cache)),
        fx.clock.clone(),
        UlidGen,
    );
    Rig {
        fx,
        server,
        cache,
        service,
        credential,
    }
}

/// Starts a flow for `actor` and returns its handle.
async fn start(rig: &Rig, actor: &litellm_ports::tenancy::Actor) -> SecretValue {
    rig.service.start(actor, NAME).await.unwrap().flow_handle
}

async fn connect(rig: &Rig, actor: &litellm_ports::tenancy::Actor) {
    let handle = start(rig, actor).await;
    rig.server.answer(Poll::Granted);
    assert_eq!(
        rig.service.poll(actor, NAME, &handle).await.unwrap(),
        PollState::Connected
    );
}

async fn rows(rig: &Rig) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM user_provider_connections"#)
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn start_poll_connected_flow_against_a_local_fake_device_endpoint() {
    bounded(async {
        let rig = rig("pc_flow").await;
        let me = &rig.fx.member;
        let started = rig.service.start(me, NAME).await.unwrap();
        assert_eq!(started.user_code, "ABCD-1234");
        assert_eq!((started.expires_in, started.interval), (900, 5));
        assert_eq!(rows(&rig).await, 0);
        let listed = rig.service.list(me).await.unwrap();
        assert!(!listed[0].connected);
        rig.server.answer(Poll::Pending);
        assert_eq!(
            rig.service
                .poll(me, NAME, &started.flow_handle)
                .await
                .unwrap(),
            PollState::Pending
        );
        rig.server.answer(Poll::Granted);
        assert_eq!(
            rig.service
                .poll(me, NAME, &started.flow_handle)
                .await
                .unwrap(),
            PollState::Connected
        );
        let listed = rig.service.list(me).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].connected);
        assert_eq!(listed[0].credential_name, NAME);
        assert_eq!(listed[0].provider, "github_copilot");
        assert!(listed[0].connected_at.is_some());
        assert_eq!(rows(&rig).await, 1);
    })
    .await;
}

#[tokio::test]
async fn poll_states_cover_the_documented_set() {
    bounded(async {
        let rig = rig("pc_states").await;
        let me = &rig.fx.member;
        let handle = start(&rig, me).await;
        for (answer, expected) in [
            (Poll::Pending, PollState::Pending),
            (Poll::SlowDown, PollState::SlowDown),
            (Poll::Denied, PollState::Denied),
            (Poll::Expired, PollState::Expired),
        ] {
            rig.server.answer(answer);
            assert_eq!(rig.service.poll(me, NAME, &handle).await.unwrap(), expected);
        }
        rig.server.up.seat.store(false, Ordering::SeqCst);
        rig.server.answer(Poll::Granted);
        assert_eq!(
            rig.service.poll(me, NAME, &handle).await.unwrap(),
            PollState::NoCopilotSeat
        );
        assert_eq!(rows(&rig).await, 0, "no seat, nothing stored");
        rig.server.up.seat.store(true, Ordering::SeqCst);
        assert_eq!(
            rig.service.poll(me, NAME, &handle).await.unwrap(),
            PollState::Connected
        );
        assert_eq!(
            [
                "pending",
                "slow_down",
                "expired",
                "denied",
                "no_copilot_seat",
                "connected"
            ],
            [
                PollState::Pending.name(),
                PollState::SlowDown.name(),
                PollState::Expired.name(),
                PollState::Denied.name(),
                PollState::NoCopilotSeat.name(),
                PollState::Connected.name()
            ]
        );
    })
    .await;
}

#[tokio::test]
async fn flow_handle_is_bound_to_user_credential_and_host_and_expires() {
    bounded(async {
        let rig = rig("pc_handle").await;
        let me = &rig.fx.member;
        let handle = start(&rig, me).await;
        let other_user = rig.fx.h.user("other@example.test", None).await;
        let other = rig
            .fx
            .h
            .member(
                other_user,
                rig.fx.org,
                Some(rig.fx.team),
                litellm_domain::authz::Role::Member,
            )
            .await;
        rig.server.answer(Poll::Granted);
        assert!(matches!(
            rig.service.poll(&other, NAME, &handle).await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        credential(
            &rig.fx,
            "second-copilot",
            true,
            "oauth_device",
            "github_copilot",
        )
        .await;
        assert!(matches!(
            rig.service.poll(me, "second-copilot", &handle).await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        assert!(matches!(
            rig.service
                .poll(me, NAME, &SecretValue::new("not-a-handle"))
                .await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        let mut tampered = handle.expose().to_owned();
        tampered.push('A');
        assert!(matches!(
            rig.service
                .poll(me, NAME, &SecretValue::new(tampered))
                .await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        assert_eq!(rows(&rig).await, 0, "no refused poll stored anything");
        rig.fx.clock.advance(SignedDuration::from_secs(901));
        assert_eq!(
            rig.service.poll(me, NAME, &handle).await.unwrap(),
            PollState::Expired
        );
        assert_eq!(
            rig.server.up.polls.load(Ordering::SeqCst),
            0,
            "no provider call for a refused or expired handle"
        );
    })
    .await;
}

#[tokio::test]
async fn delete_invalidates_cache_then_row_and_is_idempotent() {
    bounded(async {
        let rig = rig("pc_delete").await;
        let me = &rig.fx.member;
        connect(&rig, me).await;
        rig.cache.refuse.store(true, Ordering::SeqCst);
        assert_eq!(
            rig.service.delete(me, NAME).await,
            Err(AdminFailure::Persistence)
        );
        assert_eq!(rows(&rig).await, 1, "a failed invalidation leaves the row");
        rig.cache.refuse.store(false, Ordering::SeqCst);
        rig.service.delete(me, NAME).await.unwrap();
        assert_eq!(rows(&rig).await, 0);
        rig.service
            .delete(me, NAME)
            .await
            .expect("a second delete is still success");
        let calls = rig.cache.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        assert!(
            calls
                .iter()
                .all(|(_, credential)| *credential == rig.credential)
        );
        assert!(!rig.service.list(me).await.unwrap()[0].connected);
    })
    .await;
}

#[tokio::test]
async fn token_never_returned_or_logged() {
    bounded(async {
        let rig = rig("pc_secret").await;
        let me = &rig.fx.member;
        connect(&rig, me).await;
        let absent = sqlx::query_scalar!(
            r#"SELECT (position(convert_to($1, 'UTF8') IN ciphertext) = 0) AS "absent!"
                 FROM user_provider_connections"#,
            TOKEN
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert!(absent, "the token is sealed at rest");
        let audit = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(details::text || target_id || actor_id, ' '), '') AS "t!"
                 FROM audit_log"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert!(!audit.contains(TOKEN));
        let listed = format!("{:?}", rig.service.list(me).await.unwrap());
        assert!(!listed.contains(TOKEN));
        let started = rig.service.start(me, NAME).await.unwrap();
        assert!(!started.flow_handle.expose().contains("dev-code-1"));
    })
    .await;
}

#[tokio::test]
async fn only_credentials_marked_per_user_oauth_can_be_connected() {
    bounded(async {
        let rig = rig("pc_marked").await;
        let me = &rig.fx.member;
        credential(&rig.fx, "plain-device", false, "oauth_device", "github_copilot").await;
        for name in ["plain-device", "missing"] {
            assert_eq!(
                rig.service.start(me, name).await.unwrap_err(),
                AdminFailure::NotFound
            );
            assert_eq!(
                rig.service.delete(me, name).await.unwrap_err(),
                AdminFailure::NotFound
            );
        }
        let listed = rig.service.list(me).await.unwrap();
        assert_eq!(listed.len(), 1, "only the marked credential is offered");
        let bad = sqlx::query!(
            "INSERT INTO credentials (id, name, credential_kind, allowed_provider, ciphertext,
                                      wrapped_dek, kek_id, per_user_oauth)
             VALUES ($1, 'bad', 'api_key', 'openai', '\\x00'::bytea, '\\x00'::bytea, 'kek-a', true)",
            to_uuid(Ulid::new())
        )
        .execute(&rig.fx.h.pool)
        .await;
        assert!(bad.is_err(), "the table refuses the marker on any other kind");
    })
    .await;
}

#[tokio::test]
async fn other_users_connections_are_hidden() {
    bounded(async {
        let rig = rig("pc_hidden").await;
        let me = &rig.fx.member;
        connect(&rig, me).await;
        let other_user = rig.fx.h.user("stranger@example.test", None).await;
        let other = rig
            .fx
            .h
            .member(
                other_user,
                rig.fx.org,
                Some(rig.fx.team),
                litellm_domain::authz::Role::Member,
            )
            .await;
        let theirs = rig.service.list(&other).await.unwrap();
        assert_eq!(theirs.len(), 1);
        assert!(
            !theirs[0].connected,
            "the stranger sees the credential, not my connection"
        );
        rig.service.delete(&other, NAME).await.unwrap();
        assert_eq!(
            rows(&rig).await,
            1,
            "deleting as a stranger touches only their own row"
        );
        assert!(rig.service.list(me).await.unwrap()[0].connected);
        let no_team = rig.fx.h.user("loner@example.test", None).await;
        let loner = litellm_ports::tenancy::Actor {
            subject: litellm_domain::authz::Subject {
                caller: litellm_domain::authz::Caller::Session { user: no_team },
                grants: vec![],
            },
            audit_id: no_team.to_string(),
        };
        assert!(rig.service.list(&loner).await.unwrap().is_empty());
        assert_eq!(
            rig.service.start(&loner, NAME).await.unwrap_err(),
            AdminFailure::Forbidden,
            "a user without a team has no data key to seal under"
        );
        let key = litellm_ports::tenancy::Actor {
            subject: litellm_domain::authz::Subject {
                caller: litellm_domain::authz::Caller::MasterKey,
                grants: vec![],
            },
            audit_id: "master".to_owned(),
        };
        assert_eq!(
            rig.service.list(&key).await.unwrap_err(),
            AdminFailure::Forbidden
        );
    })
    .await;
}

#[tokio::test]
async fn a_stale_kek_while_sealing_a_flow_handle_is_kek_rotating() {
    bounded(async {
        let rig = rig("pc_stale_kek").await;
        // The team's data key is gone and the snapshot knows no active KEK, so the key a seal
        // needs cannot be created under the active KEK: a retry after the reload succeeds.
        sqlx::query!(
            "DELETE FROM team_deks WHERE team_id = $1",
            to_uuid(rig.fx.team.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let started = rig.service.start(&rig.fx.member, NAME).await.map(|_| ());
        assert_eq!(started, Err(AdminFailure::KekRotating));
        assert_eq!(rows(&rig).await, 0);
    })
    .await;
}

async fn start_audit_rows(rig: &Rig) -> Vec<(String, String)> {
    sqlx::query!(
        r#"SELECT target_id, actor_id FROM audit_log
            WHERE action = 'provider_connection.start' ORDER BY at"#
    )
    .fetch_all(&rig.fx.h.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.target_id, row.actor_id))
    .collect()
}

#[tokio::test]
async fn a_started_flow_writes_one_audit_row_and_a_refused_start_writes_none() {
    bounded(async {
        let rig = rig("pc_start_audit").await;
        let me = &rig.fx.member;
        credential(
            &rig.fx,
            "plain-device",
            false,
            "oauth_device",
            "github_copilot",
        )
        .await;
        assert_eq!(
            rig.service.start(me, "plain-device").await.unwrap_err(),
            AdminFailure::NotFound
        );
        assert!(start_audit_rows(&rig).await.is_empty());

        start(&rig, me).await;
        assert_eq!(
            start_audit_rows(&rig).await,
            [(rig.credential.to_string(), me.audit_id.clone())]
        );
        assert_eq!(rows(&rig).await, 0, "a start still stores no connection");
    })
    .await;
}
