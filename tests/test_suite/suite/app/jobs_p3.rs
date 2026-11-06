//! P3 background jobs (plan Task 32; design §8.4.2.4, §8.3, §8.16; D3, D36): model discovery and
//! active probing, over the real adapter, real PostgreSQL and Redis, and a `FakeOllama` as the
//! upstream (narrow D2 exception: its replies are written here, to drive this repository's
//! discovery, billing and health flow; the real-Ollama cases skip without an installation).

use std::collections::BTreeSet;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::auth::{Credentials, Principal, RequestContext};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::CredentialResolver;
use litellm_app::inference::models::Models;
use litellm_app::jobs::{
    ActiveProbe, DISCOVERY_PERIOD, Job, MAX_MODEL_ID_BYTES, MAX_MODELS_PER_DEPLOYMENT,
    ModelDiscovery, PROBE_TICK, ProbeServices, Schedule, sanitize_listed,
};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::admission::models::{
    Discover, ModelGroupKind, UnknownModelPolicy, WildcardPolicy,
};
use litellm_domain::ids::{CredentialId, DeploymentId, InstanceId, ModelGroupId, OrgId, TeamId};
use litellm_domain::router::cooldown::{FailureClass, MinuteStats};
use litellm_domain::router::health::HealthState;
use litellm_domain::router::policy::{CooldownPolicy, RoutingPolicy};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_infra_redis::{KeySpace, RedisHealthStore};
use litellm_ports::billing::{SystemTeam, SystemTeamRepo};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::health::{FailureSample, HealthKey, HealthReport, HealthStore};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::models::DiscoveryRepo;
use litellm_ports::provider::{
    EmbeddingsProvider, ListedModel, ProviderPorts, ProviderRegistry, ResolvedCredentials,
};
use litellm_test_suite::fake_ollama::{Behavior, FakeOllama};
use litellm_test_suite::tenant::GroupPolicy;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{Rig, closed_port, ollama_adapter};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const DISCOVERY: JobName = JobName("model_discovery");
const PROBE: JobName = JobName("active_probe");
const OLLAMA: &str = "ollama";

async fn lease_of(rig: &Rig, job: JobName, epoch: u64) -> LeaderLease {
    let pool = rig.pools().admin();
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        job.0,
        i64::try_from(epoch).unwrap()
    )
    .execute(pool)
    .await
    .unwrap();
    LeaderLease {
        job,
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

fn base(upstream: &FakeOllama) -> Url {
    Url::parse(&upstream.base_url()).unwrap()
}

fn nz(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap()
}

/// What the discovery job asked credentials for.
#[derive(Default)]
struct Asked(Mutex<Vec<AskedFor>>);

type AskedFor = (DeploymentId, Option<OrgId>, Option<CredentialId>);

impl CredentialResolver for Asked {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        _: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
            deployment.id,
            deployment.owner_org,
            deployment.credential_id,
        ));
        Box::pin(std::future::ready(Ok(ResolvedCredentials::None)))
    }
}

impl Asked {
    fn count(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }
}

fn discovery(rig: &Rig, resolver: Arc<dyn CredentialResolver>) -> ModelDiscovery<PgDiscoveryRepo> {
    let services = rig.services();
    ModelDiscovery {
        snapshot: services.snapshot.clone(),
        providers: Arc::clone(&services.providers),
        credentials: resolver,
        repo: PgDiscoveryRepo::new(rig.pools()),
    }
}

fn provider_api(allow: &[&str], deny: &[&str]) -> WildcardPolicy {
    WildcardPolicy {
        allow: allow.iter().map(|entry| (*entry).to_owned()).collect(),
        deny: deny.iter().map(|entry| (*entry).to_owned()).collect(),
        unknown_model_policy: UnknownModelPolicy::AllowUnpriced,
        discover: Discover::ProviderApi,
    }
}

async fn stored(rig: &Rig, deployment: DeploymentId) -> Vec<String> {
    PgDiscoveryRepo::new(rig.pools())
        .discovered(&[deployment])
        .await
        .unwrap()
        .into_iter()
        .map(|row| row.model_id)
        .collect()
}

async fn principal(rig: &Rig) -> Arc<Principal> {
    let services = rig.services();
    services
        .auth
        .authenticate_inference(
            Some(&Credentials::Bearer(rig.key_secret().clone())),
            &RequestContext {
                peer: [127, 0, 0, 1].into(),
                client_ip: [127, 0, 0, 1].into(),
                route: "/v1/models".to_owned(),
                trusted_peer: false,
                identity_headers: std::collections::BTreeMap::new(),
            },
        )
        .await
        .unwrap()
}

async fn listed(rig: &Rig) -> BTreeSet<String> {
    let models = Models::new(
        rig.services().snapshot.clone(),
        Arc::new(PgDiscoveryRepo::new(rig.pools())),
        Arc::new(SystemClock),
    );
    let p = principal(rig).await;
    models
        .list(&p, false)
        .await
        .unwrap()
        .data
        .into_iter()
        .map(|model| model.id)
        .collect()
}

/// A wildcard group `pattern` with one ollama deployment on `upstream`.
async fn wildcard(
    rig: &Rig,
    pattern: &str,
    policy: WildcardPolicy,
    upstream: &FakeOllama,
) -> (ModelGroupId, DeploymentId) {
    let group = rig.wildcard(pattern, policy).await;
    let deployment = rig
        .deployment(group, OLLAMA, base(upstream), "{capture}")
        .await;
    (group, deployment)
}

async fn upstream_with(tags: &[&str]) -> FakeOllama {
    let upstream = FakeOllama::start(Behavior::Json(json!({}))).await.unwrap();
    upstream.set_tags(tags);
    upstream
}

#[test]
fn the_periods_are_the_design_defaults() {
    assert_eq!(
        DISCOVERY_PERIOD,
        Duration::from_secs(3600),
        "model discovery runs hourly (§8.16)"
    );
    assert_eq!(PROBE_TICK, Duration::from_secs(5));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn discovery_writes_discovered_models() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_discovery", Setup::default()).await;
        let upstream = upstream_with(&["llama3", "mistral:7b", "hf.co/org/m:Q4"]).await;
        let (_, deployment) = wildcard(&rig, "ollama/*", provider_api(&[], &[]), &upstream).await;
        rig.publish().await;
        let job = discovery(&rig, rig.services().credentials.clone());
        assert_eq!(job.name(), DISCOVERY);
        assert_eq!(job.schedule(), Schedule::Every(DISCOVERY_PERIOD));
        assert!(job.admin_only());
        let lease = lease_of(&rig, DISCOVERY, 1).await;
        assert!(
            stored(&rig, deployment).await.is_empty(),
            "nothing before the job ran"
        );
        assert!(!listed(&rig).await.contains("ollama/llama3"));

        job.run_once(&lease).await.unwrap();
        assert_eq!(upstream.requests_to("/api/tags").len(), 1);
        assert_eq!(
            stored(&rig, deployment).await,
            ["hf.co/org/m:Q4", "llama3", "mistral:7b"]
        );
        let ids = listed(&rig).await;
        for expected in [
            "ollama/llama3",
            "ollama/mistral:7b",
            "ollama/hf.co/org/m:Q4",
        ] {
            assert!(ids.contains(expected), "{expected} in {ids:?}");
        }
        assert!(!ids.contains("ollama/*"), "the pattern is not a model");

        upstream.set_tags(&["llama3", "qwen3"]);
        job.run_once(&lease).await.unwrap();
        assert_eq!(
            stored(&rig, deployment).await,
            ["hf.co/org/m:Q4", "llama3", "mistral:7b", "qwen3"],
            "a model that is no longer listed stays (§8.4.2.4), a new one is added once"
        );
        rig.close().await;
    })
    .await;
}

#[test]
fn what_an_upstream_lists_is_checked_before_it_is_stored() {
    let model = |id: &str| ListedModel {
        id: id.to_owned(),
        created: None,
        owned_by: None,
    };
    let long = "a".repeat(MAX_MODEL_ID_BYTES);
    let too_long = "a".repeat(MAX_MODEL_ID_BYTES + 1);
    let mut input: Vec<ListedModel> = [
        "a-ok",
        "has space",
        "star*",
        "{capture}",
        "semi;colon",
        "unicod\u{e9}",
        "",
        "line\nbreak",
        "tab\tbed",
        "../up",
        &long,
        &too_long,
        "a-ok",
    ]
    .iter()
    .map(|id| model(id))
    .collect();
    input.extend((0..1200).map(|i| model(&format!("m{i:04}"))));
    let sanitized = sanitize_listed(input);
    assert_eq!(sanitized.ids.len(), MAX_MODELS_PER_DEPLOYMENT);
    assert_eq!(sanitized.truncated, 1200 + 3 - MAX_MODELS_PER_DEPLOYMENT);
    assert_eq!(
        sanitized.rejected, 9,
        "spaces, star, braces, semicolon, non-ASCII, empty, newline, tab, too long"
    );
    assert!(
        sanitized.ids.windows(2).all(|pair| pair[0] < pair[1]),
        "sorted and distinct"
    );
    assert!(sanitized.ids.contains(&"a-ok".to_owned()) && sanitized.ids.contains(&long));
    assert!(
        sanitized.ids.contains(&"../up".to_owned()),
        "a path-like name is a name"
    );
    assert!(!sanitized.ids.contains(&too_long));
    assert!(
        sanitized
            .ids
            .iter()
            .all(|id| id.len() <= MAX_MODEL_ID_BYTES)
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn untrusted_names_never_reach_the_store() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_untrusted", Setup::default()).await;
        let mut tags: Vec<String> = ["a-ok", "has space", "star*", "{capture}", "line\nbreak"]
            .iter()
            .map(|tag| (*tag).to_owned())
            .collect();
        tags.push("b".repeat(MAX_MODEL_ID_BYTES + 1));
        tags.extend((0..1100).map(|i| format!("m{i:04}")));
        let refs: Vec<&str> = tags.iter().map(String::as_str).collect();
        let upstream = upstream_with(&refs).await;
        let (_, deployment) = wildcard(&rig, "ollama/*", provider_api(&[], &[]), &upstream).await;
        rig.publish().await;
        let lease = lease_of(&rig, DISCOVERY, 1).await;
        discovery(&rig, rig.services().credentials.clone())
            .run_once(&lease)
            .await
            .unwrap();
        let rows = stored(&rig, deployment).await;
        assert_eq!(rows.len(), MAX_MODELS_PER_DEPLOYMENT);
        assert!(rows.contains(&"a-ok".to_owned()));
        for bad in ["has space", "star*", "{capture}", "line\nbreak"] {
            assert!(!rows.contains(&bad.to_owned()), "{bad:?}");
        }
        assert!(rows.iter().all(|id| id.len() <= MAX_MODEL_ID_BYTES));
        rig.close().await;
    })
    .await;
}

async fn insert_credential(rig: &Rig, owner: Option<OrgId>, name: &str) -> CredentialId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id) \
         VALUES ($1, $2, $3, 'api_key', $4, $5, 'kek-1')",
        to_uuid(id),
        owner.map(|o| to_uuid(o.ulid())),
        name,
        b"cipher".as_slice(),
        b"wrapped".as_slice()
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
    CredentialId::new(id)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn one_list_call_serves_the_deployments_that_share_a_source() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_dedupe", Setup::default()).await;
        let shared = upstream_with(&["shared-model"]).await;
        let other = upstream_with(&["other-model"]).await;
        let (_, first) = wildcard(&rig, "ollama/*", provider_api(&[], &[]), &shared).await;
        let (_, second) = wildcard(&rig, "ollama2/*", provider_api(&[], &[]), &shared).await;
        let (_, elsewhere) = wildcard(&rig, "ollama3/*", provider_api(&[], &[]), &other).await;
        let (_, keyed) = wildcard(&rig, "ollama4/*", provider_api(&[], &[]), &shared).await;
        let credential = insert_credential(&rig, None, "ollama-key").await;
        sqlx::query!(
            "UPDATE deployments SET credential_id = $2 WHERE id = $1",
            to_uuid(keyed.ulid()),
            to_uuid(credential.ulid())
        )
        .execute(&rig.stack.fx.h.pool)
        .await
        .unwrap();
        rig.publish().await;
        let asked = Arc::new(Asked::default());
        let lease = lease_of(&rig, DISCOVERY, 1).await;

        discovery(&rig, Arc::clone(&asked) as Arc<dyn CredentialResolver>)
            .run_once(&lease)
            .await
            .unwrap();
        assert_eq!(
            shared.requests_to("/api/tags").len(),
            2,
            "one call for the deployments without a credential, one for the credential's"
        );
        assert_eq!(other.requests_to("/api/tags").len(), 1);
        assert_eq!(asked.count(), 3, "credentials are resolved once per source");
        let seen = asked.0.lock().unwrap().clone();
        assert!(
            seen.iter()
                .any(|(id, _, credential_id)| *id == keyed && *credential_id == Some(credential))
        );
        for deployment in [first, second, keyed] {
            assert_eq!(stored(&rig, deployment).await, ["shared-model"]);
        }
        assert_eq!(stored(&rig, elsewhere).await, ["other-model"]);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn discovered_models_do_not_bypass_the_group_rules_or_ownership() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_access", Setup::default()).await;
        let upstream = upstream_with(&["llama3", "llama-secret", "mistral"]).await;
        let (_, public) = wildcard(
            &rig,
            "ollama/*",
            provider_api(&["llama*"], &["llama-secret"]),
            &upstream,
        )
        .await;
        rig.publish().await;
        let lease = lease_of(&rig, DISCOVERY, 1).await;
        discovery(&rig, rig.services().credentials.clone())
            .run_once(&lease)
            .await
            .unwrap();
        assert_eq!(
            stored(&rig, public).await,
            ["llama-secret", "llama3", "mistral"],
            "the job stores what the upstream lists"
        );
        let ids = listed(&rig).await;
        assert!(ids.contains("ollama/llama3"));
        assert!(
            !ids.contains("ollama/llama-secret") && !ids.contains("ollama/mistral"),
            "allow and deny still filter what /v1/models shows: {ids:?}"
        );
        rig.close().await;
    })
    .await;

    bounded(async {
        let mut rig = Rig::open(
            "jobs_p3_access_key",
            Setup {
                key_models: vec!["something-else".to_owned()],
                ..Setup::default()
            },
        )
        .await;
        let upstream = upstream_with(&["llama3"]).await;
        wildcard(&rig, "ollama/*", provider_api(&[], &[]), &upstream).await;
        rig.publish().await;
        let lease = lease_of(&rig, DISCOVERY, 1).await;
        discovery(&rig, rig.services().credentials.clone())
            .run_once(&lease)
            .await
            .unwrap();
        assert!(
            !listed(&rig).await.contains("ollama/llama3"),
            "a key narrowed to other models does not get the discovered ones"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_source_that_fails_does_not_stop_the_others_and_fails_the_run() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_partial", Setup::default()).await;
        let good = upstream_with(&["good-model"]).await;
        let bad = upstream_with(&[]).await;
        bad.queue(Behavior::Status(500, "boom".to_owned(), Vec::new()));
        let (_, good_deployment) = wildcard(&rig, "ollama/*", provider_api(&[], &[]), &good).await;
        let (_, bad_deployment) = wildcard(&rig, "ollama2/*", provider_api(&[], &[]), &bad).await;
        rig.publish().await;
        let lease = lease_of(&rig, DISCOVERY, 1).await;
        let result = discovery(&rig, rig.services().credentials.clone())
            .run_once(&lease)
            .await;
        assert!(
            matches!(&result, Err(JobError::Job(reason)) if reason.starts_with("model_discovery_failed")),
            "{result:?}"
        );
        assert_eq!(stored(&rig, good_deployment).await, ["good-model"]);
        assert!(stored(&rig, bad_deployment).await.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deposed_leader_stores_nothing() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_fenced", Setup::default()).await;
        let upstream = upstream_with(&["llama3"]).await;
        let (_, deployment) = wildcard(&rig, "ollama/*", provider_api(&[], &[]), &upstream).await;
        rig.publish().await;
        lease_of(&rig, DISCOVERY, 5).await;
        let stale = LeaderLease {
            job: DISCOVERY,
            epoch: LeaderEpoch(4),
            instance: InstanceId::new(Ulid::new()),
            last_started: None,
        };
        let result = discovery(&rig, rig.services().credentials.clone())
            .run_once(&stale)
            .await;
        assert!(matches!(result, Err(JobError::Fenced { .. })), "{result:?}");
        assert!(stored(&rig, deployment).await.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn exact_groups_and_catalog_only_groups_are_not_listed() {
    bounded(async {
        let mut rig = Rig::open("jobs_p3_scope", Setup::default()).await;
        let upstream = upstream_with(&["llama3"]).await;
        let exact = rig
            .group("exact", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(exact, OLLAMA, base(&upstream), "llama3")
            .await;
        let catalog_only = WildcardPolicy {
            discover: Discover::Catalog,
            ..provider_api(&[], &[])
        };
        wildcard(&rig, "ollama/*", catalog_only, &upstream).await;
        rig.publish().await;
        let lease = lease_of(&rig, DISCOVERY, 1).await;
        discovery(&rig, rig.services().credentials.clone())
            .run_once(&lease)
            .await
            .unwrap();
        assert!(
            upstream.requests().is_empty(),
            "nothing asks the upstream for its models"
        );
        rig.close().await;
    })
    .await;
}

// ---- Active probing ----

/// A clock a test moves.
struct Moving(Mutex<jiff::Timestamp>);

impl Clock for Moving {
    fn now(&self) -> jiff::Timestamp {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Moving {
    fn advance(&self, seconds: i64) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *now = now
            .checked_add(jiff::SignedDuration::from_secs(seconds))
            .unwrap();
    }
}

struct ProbeWorld {
    rig: Rig,
    upstream: FakeOllama,
    store: Arc<RedisHealthStore>,
    clock: Arc<Moving>,
    deployment: DeploymentId,
}

fn probing(interval: Option<u32>) -> GroupPolicy {
    GroupPolicy {
        routing: RoutingPolicy {
            probe_interval_s: interval.map(nz),
            cooldown: CooldownPolicy {
                cooldown_ms: NonZeroU64::new(1).unwrap(),
                ..CooldownPolicy::default()
            },
            ..RoutingPolicy::default()
        },
        ..GroupPolicy::default()
    }
}

/// The `platform-system` organization and team.
async fn insert_system_team(rig: &Rig) -> (OrgId, TeamId) {
    let (org, team) = (Ulid::new(), Ulid::new());
    sqlx::query!(
        "WITH o AS (INSERT INTO organizations (id, name, is_system)
                    VALUES ($1, 'platform-system', true))
         INSERT INTO teams (id, org_id, name, is_system)
         VALUES ($2, $1, 'platform-system', true)",
        to_uuid(org),
        to_uuid(team)
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
    (OrgId::new(org), TeamId::new(team))
}

/// A gateway-wide group with one deployment answering `answer`. An organization's deployment
/// cannot be a local server (its endpoint must be public, §8.14), so only gateway-wide ones are
/// probed against a `FakeOllama`.
async fn probe_world(case: &str, interval: Option<u32>, answer: Behavior) -> ProbeWorld {
    let mut rig = Rig::open(case, Setup::default()).await;
    let upstream = FakeOllama::start(answer).await.unwrap();
    let group = rig
        .group("probed", ModelGroupKind::Exact, probing(interval))
        .await;
    let deployment = rig
        .deployment(group, OLLAMA, base(&upstream), "llama3")
        .await;
    rig.publish().await;
    let store = Arc::new(RedisHealthStore::new(
        connect(&rig._health).await,
        KeySpace::new(rig._health.prefix()),
    ));
    ProbeWorld {
        rig,
        upstream,
        store,
        clock: Arc::new(Moving(Mutex::new(
            jiff::Timestamp::now()
                .checked_add(jiff::SignedDuration::from_hours(1))
                .unwrap(),
        ))),
        deployment,
    }
}

impl ProbeWorld {
    fn key(&self) -> HealthKey {
        HealthKey {
            deployment: self.deployment,
            captured: None,
            org: None,
        }
    }

    async fn state(&self) -> HealthState {
        self.store.snapshot(&[self.key()]).await.unwrap()[0]
    }

    /// Trips the deployment's breaker for a millisecond, the way a 429 does.
    async fn cool(&self) {
        self.store
            .report(&[HealthReport {
                key: self.key(),
                delta: MinuteStats {
                    requests: 1,
                    failures: 1,
                },
                tokens: 0,
                failures: vec![FailureSample {
                    status: 429,
                    class: FailureClass::RateLimited,
                    single: false,
                    lone: false,
                    allowed_fails: None,
                    cooldown_ms: 1,
                }],
                probe: None,
            }])
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(matches!(
            self.state().await,
            HealthState::CoolingDown { .. }
        ));
    }

    fn job(
        &self,
    ) -> ActiveProbe<
        litellm_infra_postgres::billing::PgBillingRepo,
        litellm_infra_postgres::billing::PgBillingRepo,
    > {
        let providers = Arc::clone(&self.rig.services().providers);
        self.job_with(self.rig.stack.repo.clone(), providers)
    }

    fn job_with<T: SystemTeamRepo>(
        &self,
        teams: T,
        providers: Arc<ProviderRegistry>,
    ) -> ActiveProbe<litellm_infra_postgres::billing::PgBillingRepo, T> {
        let services = self.rig.services();
        ActiveProbe::new(ProbeServices {
            snapshot: services.snapshot.clone(),
            providers,
            credentials: Arc::clone(&services.credentials),
            health: Arc::clone(&self.store) as Arc<dyn HealthStore>,
            billing: self.rig.stack.repo.clone(),
            teams,
            clock: Arc::clone(&self.clock) as Arc<dyn Clock>,
            ids: Arc::new(UlidGen),
            instance: InstanceId::new(Ulid::new()),
        })
    }

    async fn events(&self) -> Vec<EventRow> {
        sqlx::query_as!(
            EventRow,
            r#"SELECT origin, team_id, org_id, settlement_basis, status, cost, detail
                 FROM spend_events WHERE deployment_id = $1 ORDER BY event_at"#,
            to_uuid(self.deployment.ulid())
        )
        .fetch_all(&self.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn operation_states(&self) -> Vec<(String, Option<String>)> {
        sqlx::query!(
            "SELECT state, settlement_basis FROM billing_operations WHERE deployment_id = $1",
            to_uuid(self.deployment.ulid())
        )
        .fetch_all(&self.rig.stack.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| (row.state, row.settlement_basis))
        .collect()
    }

    async fn tenant_events(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE team_id = $1"#,
            to_uuid(self.rig.stack.fx.team.ulid())
        )
        .fetch_one(&self.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }
}

struct EventRow {
    origin: String,
    team_id: uuid::Uuid,
    org_id: uuid::Uuid,
    settlement_basis: Option<String>,
    status: String,
    cost: rust_decimal::Decimal,
    detail: Value,
}

fn answer(counts: Option<(u64, u64)>) -> Behavior {
    let mut body = json!({ "model": "llama3", "created_at": "2026-11-05T10:00:00Z",
                           "message": { "role": "assistant", "content": "pong" },
                           "done": true, "done_reason": "length" });
    if let Some((input, output)) = counts {
        body["prompt_eval_count"] = json!(input);
        body["eval_count"] = json!(output);
    }
    Behavior::Json(body)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn probe_bills_system_team() {
    bounded(async {
        let world = probe_world("jobs_p3_probe_bills", Some(30), answer(Some((4, 1)))).await;
        let (platform_org, platform_team) = insert_system_team(&world.rig).await;
        let job = world.job();
        assert_eq!(job.name(), PROBE);
        assert_eq!(job.schedule(), Schedule::Every(PROBE_TICK));
        assert!(job.admin_only());
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;

        job.run_once(&lease).await.unwrap();
        let sent = world.upstream.requests_to("/api/chat");
        assert_eq!(sent.len(), 1, "one probe");
        let body = sent[0].json();
        assert_eq!(
            body["messages"],
            json!([{ "role": "user", "content": "ping" }])
        );
        assert_eq!(
            body["options"]["num_predict"],
            json!(1),
            "the smallest real call"
        );
        assert_eq!(body["stream"], json!(false));

        let events = world.events().await;
        assert_eq!(events.len(), 1, "one spend event");
        let event = &events[0];
        assert_eq!(event.origin, "system");
        assert_eq!(
            event.team_id,
            to_uuid(platform_team.ulid()),
            "the platform-system team pays"
        );
        assert_eq!(event.org_id, to_uuid(platform_org.ulid()));
        assert_eq!(event.settlement_basis.as_deref(), Some("authoritative"));
        assert_eq!(event.status, "settled");
        assert_eq!(
            event.detail.pointer("/llm/usage/input_uncached"),
            Some(&json!(4))
        );
        assert_eq!(
            event.detail.pointer("/llm/usage/output_text"),
            Some(&json!(1))
        );
        assert_eq!(
            event.cost,
            rust_decimal::Decimal::ZERO,
            "a self-hosted model is priced at 0"
        );
        assert_eq!(
            world.operation_states().await,
            [("settled".to_owned(), Some("authoritative".to_owned()))]
        );
        assert_eq!(
            world.tenant_events().await,
            0,
            "no tenant is charged for a probe"
        );
        assert_eq!(
            world.state().await,
            HealthState::Healthy,
            "a successful probe closes the breaker"
        );
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_cooling_deployments_of_groups_that_ask_are_probed_once_per_interval() {
    bounded(async {
        let world = probe_world(
            "jobs_p3_probe_interval",
            Some(30),
            Behavior::Status(500, "boom".to_owned(), Vec::new()),
        )
        .await;
        insert_system_team(&world.rig).await;
        let lease = lease_of(&world.rig, PROBE, 1).await;
        let job = world.job();
        job.run_once(&lease).await.unwrap();
        assert!(
            world.upstream.requests().is_empty(),
            "a healthy deployment is not probed"
        );

        world.cool().await;
        job.run_once(&lease).await.unwrap();
        assert_eq!(world.upstream.requests().len(), 1);
        world.cool().await;
        job.run_once(&lease).await.unwrap();
        assert_eq!(
            world.upstream.requests().len(),
            1,
            "the interval has not passed"
        );
        world.clock.advance(29);
        job.run_once(&lease).await.unwrap();
        assert_eq!(world.upstream.requests().len(), 1, "29 of 30 seconds");
        world.clock.advance(1);
        job.run_once(&lease).await.unwrap();
        assert_eq!(world.upstream.requests().len(), 2, "the interval passed");
        assert_eq!(
            world.operation_states().await.len(),
            2,
            "one operation per probe"
        );
        world.rig.close().await;
    })
    .await;

    bounded(async {
        let world = probe_world("jobs_p3_probe_off", None, answer(Some((4, 1)))).await;
        insert_system_team(&world.rig).await;
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;
        world.job().run_once(&lease).await.unwrap();
        assert!(
            world.upstream.requests().is_empty(),
            "a group without a probe interval is never probed"
        );
        assert!(world.events().await.is_empty());
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failed_probe_keeps_the_deployment_cooling_and_settles_like_any_call() {
    bounded(async {
        let world = probe_world(
            "jobs_p3_probe_fails",
            Some(30),
            Behavior::Status(500, "boom".to_owned(), Vec::new()),
        )
        .await;
        insert_system_team(&world.rig).await;
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;
        world.job().run_once(&lease).await.unwrap();
        assert_eq!(world.upstream.requests_to("/api/chat").len(), 1);
        assert!(
            matches!(world.state().await, HealthState::CoolingDown { .. }),
            "still cooling"
        );
        assert_eq!(
            world.operation_states().await,
            [("uncertain".to_owned(), None)],
            "a 5xx after the send cannot prove that nothing was generated (§8.7.1), no exception for probes"
        );
        assert_eq!(world.tenant_events().await, 0);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_probe_that_never_left_settles_as_proven_zero() {
    bounded(async {
        let world = probe_world("jobs_p3_probe_unsent", Some(30), answer(Some((4, 1)))).await;
        insert_system_team(&world.rig).await;
        let closed = format!("http://127.0.0.1:{}", closed_port());
        sqlx::query!(
            "UPDATE deployments SET endpoint = $2 WHERE id = $1",
            to_uuid(world.deployment.ulid()),
            json!({ "kind": "url", "base_url": closed })
        )
        .execute(&world.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let mut rig = world.rig;
        rig.publish().await;
        let world = ProbeWorld { rig, ..world };
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;
        world.job().run_once(&lease).await.unwrap();
        assert!(matches!(
            world.state().await,
            HealthState::CoolingDown { .. }
        ));
        assert_eq!(
            world.operation_states().await,
            [("settled".to_owned(), Some("proven_zero".to_owned()))]
        );
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_probe_that_cannot_be_prepared_is_not_sent_holds_no_right_and_waits_an_interval() {
    bounded(async {
        let world = probe_world("jobs_p3_probe_unbilled", Some(30), answer(Some((4, 1)))).await;
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;
        let job = world.job();
        job.run_once(&lease).await.unwrap();
        assert!(
            world.upstream.requests().is_empty(),
            "no system team, no probe"
        );
        assert!(
            matches!(world.state().await, HealthState::CoolingDown { .. }),
            "the probe right was not taken, so real traffic may recover the deployment"
        );
        assert!(world.events().await.is_empty() && world.operation_states().await.is_empty());

        insert_system_team(&world.rig).await;
        job.run_once(&lease).await.unwrap();
        assert!(
            world.upstream.requests().is_empty(),
            "an unprepared group is looked at again after its interval, not every tick"
        );
        world.clock.advance(30);
        job.run_once(&lease).await.unwrap();
        assert_eq!(world.upstream.requests().len(), 1);
        world.rig.close().await;
    })
    .await;
}

/// A system team no organization row backs: the admission of its probe fails.
struct Bogus;

impl SystemTeamRepo for Bogus {
    async fn system_team(&self, _: Option<OrgId>) -> Result<Option<SystemTeam>, JobError> {
        Ok(Some(SystemTeam {
            org: OrgId::new(Ulid::new()),
            org_policy: None,
            org_version: 0,
            team: TeamId::new(Ulid::new()),
            team_policy: None,
            team_version: 0,
        }))
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failing_admission_sends_nothing_reports_nothing_and_holds_no_right() {
    bounded(async {
        let world = probe_world("jobs_p3_probe_admit", Some(30), answer(Some((4, 1)))).await;
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;
        let providers = Arc::clone(&world.rig.services().providers);
        let result = world.job_with(Bogus, providers).run_once(&lease).await;
        assert!(
            matches!(&result, Err(JobError::Job(reason)) if reason.starts_with("active_probe_failed")),
            "{result:?}"
        );
        assert!(world.upstream.requests().is_empty());
        assert!(
            matches!(world.state().await, HealthState::CoolingDown { .. }),
            "neither the right nor a Failed result: the breaker is as it was"
        );
        assert!(world.operation_states().await.is_empty());
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_provider_without_chat_is_probed_with_an_embedding() {
    bounded(async {
        let world = probe_world(
            "jobs_p3_probe_embed",
            Some(30),
            Behavior::Json(
                json!({ "model": "llama3", "embeddings": [[0.5, 1.0]], "prompt_eval_count": 2 }),
            ),
        )
        .await;
        insert_system_team(&world.rig).await;
        let lease = lease_of(&world.rig, PROBE, 1).await;
        world.cool().await;
        let snapshot = world.rig.services().snapshot.clone();
        let adapter = Arc::new(ollama_adapter(&snapshot));
        let registry = Arc::new(
            ProviderRegistry::new([ProviderPorts {
                chat: None,
                messages: None,
                responses: None,
                completions: None,
                embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
                count_tokens: None,
                models: None,
                bound: adapter,
            }])
            .unwrap(),
        );
        world
            .job_with(world.rig.stack.repo.clone(), registry)
            .run_once(&lease)
            .await
            .unwrap();
        assert!(world.upstream.requests_to("/api/chat").is_empty());
        let sent = world.upstream.requests_to("/api/embed");
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].json()["input"], json!("ping"));
        let events = world.events().await;
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0].detail.pointer("/llm/usage/input_uncached"),
            Some(&json!(2))
        );
        assert_eq!(world.state().await, HealthState::Healthy);
        world.rig.close().await;
    })
    .await;
}
