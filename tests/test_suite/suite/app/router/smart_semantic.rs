//! The semantic router's request path and its embeddings job (plan Task 39, design §8.24.2).
//!
//! D2 exception: the upstream is the rig's typed `StubEmbeddings` (one vector `[n]` per input
//! reading as the number `n`); the stub embedder of the request-path cases only records what the
//! router asks for. They check this repository's routing, billing and control flow.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_app::router::smart::Embedder;
use litellm_app::router::smart::embeddings_job::{EMBEDDINGS_PERIOD, RouterEmbeddingsJob};
use litellm_app::router::smart::hook::SmartStrategy;
use litellm_app::router::smart::semantic::{SemanticRequest, SemanticRouter, SemanticStrategy};
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{InstanceId, OrgId, RouterProfileId};
use litellm_domain::smart_routing::decision::{Cause, ClassifierFailureReason};
use litellm_domain::smart_routing::profile::{
    RouterKind, RouterProfileConfig, SemanticCfg, SemanticRoute,
};
use litellm_domain::smart_routing::text::{Content, Message, Role};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::router_embeddings::PgRouterEmbeddings;
use litellm_ports::config::RouterProfileRow;
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::router_embeddings::{RouterEmbeddingError, RouterEmbeddingStore, StoredVector};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::fixture::World;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::app::subcall::{mark_system, org_system_team, parent_of, runner, stocked};
use crate::support::bounded;

const DEFAULT: &str = "default-model";
const JOB: JobName = JobName("router_embeddings");

type Rows = Arc<Mutex<BTreeMap<(RouterProfileId, u64), Vec<StoredVector>>>>;

#[derive(Clone, Default)]
struct MemStore {
    rows: Rows,
}

impl MemStore {
    fn put(&self, profile: RouterProfileId, version: u64, rows: Vec<StoredVector>) {
        let mut all = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|(id, _), _| *id != profile);
        all.insert((profile, version), rows);
    }
}

impl RouterEmbeddingStore for MemStore {
    async fn load(
        &self,
        profile: RouterProfileId,
        version: u64,
    ) -> Result<Vec<StoredVector>, RouterEmbeddingError> {
        let all = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(all.get(&(profile, version)).cloned().unwrap_or_default())
    }

    async fn ready_versions(
        &self,
        _: &[RouterProfileId],
    ) -> Result<Vec<(RouterProfileId, u64)>, RouterEmbeddingError> {
        let all = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(all.keys().copied().collect())
    }

    async fn replace(
        &self,
        _: &LeaderLease,
        profile: RouterProfileId,
        version: u64,
        rows: &[StoredVector],
    ) -> Result<(), RouterEmbeddingError> {
        self.put(profile, version, rows.to_vec());
        Ok(())
    }
}

enum Answer {
    Vector(Vec<f32>),
    Empty,
    Timeout,
    Fail,
}

struct Stub {
    seen: Mutex<Vec<(String, Vec<String>)>>,
    answer: Mutex<Answer>,
}

impl Stub {
    fn new(answer: Answer) -> Arc<Stub> {
        Arc::new(Stub {
            seen: Mutex::new(Vec::new()),
            answer: Mutex::new(answer),
        })
    }

    fn calls(&self) -> Vec<(String, Vec<String>)> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

struct Shared(Arc<Stub>);

impl Embedder for Shared {
    fn embed<'a>(
        &'a self,
        _: &'a SubCallParent,
        model: &'a str,
        texts: Vec<String>,
        _: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async move {
            self.0
                .seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((model.to_owned(), texts));
            match &*self.0.answer.lock().unwrap_or_else(PoisonError::into_inner) {
                Answer::Vector(v) => Ok(EmbedReply {
                    vectors: vec![v.clone()],
                    tokens_in: 1,
                }),
                Answer::Empty => Ok(EmbedReply {
                    vectors: Vec::new(),
                    tokens_in: 0,
                }),
                Answer::Timeout => Err(SubCallError::Timeout),
                Answer::Fail => Err(SubCallError::Internal("failed")),
            }
        })
    }
}

fn cfg(max_input_chars: usize) -> SemanticCfg {
    let route = |name: &str, utterance: &str| SemanticRoute {
        name: name.to_owned(),
        description: None,
        utterances: vec![utterance.to_owned()],
        score_threshold: None,
    };
    SemanticCfg {
        routes: vec![route("code-model", "1"), route("chat-model", "2")],
        embedding_model: "embed".to_owned(),
        max_input_chars,
    }
}

fn profile(cfg: &SemanticCfg, version: u64) -> RouterProfileRow {
    RouterProfileRow {
        id: RouterProfileId::new(Ulid::new()),
        owner_org: None,
        name: "auto".to_owned(),
        kind: RouterKind::Semantic,
        config: Some(RouterProfileConfig::Semantic(cfg.clone())),
        default_target: Some(DEFAULT.to_owned()),
        tags: Vec::new(),
        version,
    }
}

fn vectors() -> Vec<StoredVector> {
    vec![
        StoredVector {
            route: "code-model".to_owned(),
            utterance_idx: 0,
            vector: vec![1.0, 0.0],
        },
        StoredVector {
            route: "chat-model".to_owned(),
            utterance_idx: 1,
            vector: vec![0.0, 1.0],
        },
    ]
}

fn user(text: &str) -> Vec<Message> {
    vec![Message {
        role: Role::User,
        content: Some(Content::Text(text.to_owned())),
    }]
}

fn dummy_parent() -> SubCallParent {
    SubCallParent {
        principal: Arc::new(World::new().principal()),
        request_id: None,
        origin: UsageOrigin::RouterEmbedding,
        cancel: CancellationToken::new(),
        deadline: Instant::now() + Duration::from_secs(60),
    }
}

async fn route_with(
    router: &SemanticRouter<MemStore, Shared>,
    row: &RouterProfileRow,
    cfg: &SemanticCfg,
    text: &str,
) -> litellm_app::router::smart::semantic::SemanticOutcome {
    let parent = dummy_parent();
    router
        .route(SemanticRequest {
            profile: row,
            cfg,
            messages: &user(text),
            parent: &parent,
            timeout: Duration::from_secs(3),
        })
        .await
        .unwrap()
}

#[test]
fn the_strategy_candidates_are_the_routes_and_the_default_target() {
    let config = cfg(2000);
    let row = profile(&config, 1);
    let strategy = SemanticStrategy::new(
        SemanticRouter::new(
            MemStore::default(),
            Shared(Stub::new(Answer::Fail)),
            Duration::ZERO,
        ),
        Duration::from_secs(3),
    );

    assert_eq!(
        strategy.candidate_groups(&row),
        vec![
            "code-model".to_owned(),
            "chat-model".to_owned(),
            DEFAULT.to_owned()
        ]
    );

    let mut no_default = row.clone();
    no_default.default_target = None;
    assert_eq!(
        strategy.candidate_groups(&no_default),
        vec!["code-model".to_owned(), "chat-model".to_owned()]
    );

    let mut other_kind = row;
    other_kind.config = None;
    assert_eq!(
        strategy.candidate_groups(&other_kind),
        vec![DEFAULT.to_owned()]
    );
}

#[tokio::test]
async fn embedding_failure_falls_back_to_default_with_semantic_error_and_reason() {
    bounded(async {
        let cases = [
            (Answer::Timeout, ClassifierFailureReason::Timeout),
            (Answer::Fail, ClassifierFailureReason::ClassifierError),
            (Answer::Empty, ClassifierFailureReason::ClassifierError),
            (
                Answer::Vector(vec![0.0, 0.0]),
                ClassifierFailureReason::ClassifierError,
            ),
        ];
        for (answer, reason) in cases {
            let config = cfg(2000);
            let row = profile(&config, 1);
            let store = MemStore::default();
            store.put(row.id, 1, vectors());
            let stub = Stub::new(answer);
            let router = SemanticRouter::new(store, Shared(Arc::clone(&stub)), Duration::ZERO);

            let outcome = route_with(&router, &row, &config, "hello").await;

            assert_eq!(outcome.target, DEFAULT);
            assert_eq!(outcome.cause, Cause::SemanticError);
            assert_eq!(outcome.failure, Some(reason));
            assert_eq!(outcome.classifier_model, "embed");
        }
    })
    .await;
}

#[tokio::test]
async fn utterance_vectors_are_never_computed_on_the_request_path() {
    bounded(async {
        let config = cfg(2000);
        let row = profile(&config, 1);
        let store = MemStore::default();
        store.put(row.id, 1, vectors());
        let stub = Stub::new(Answer::Vector(vec![1.0, 0.0]));
        let router = SemanticRouter::new(store.clone(), Shared(Arc::clone(&stub)), Duration::ZERO);

        let outcome = route_with(&router, &row, &config, "write code").await;

        assert_eq!(
            (outcome.target.as_str(), outcome.cause),
            ("code-model", Cause::SemanticMatch)
        );
        assert_eq!(
            stub.calls(),
            vec![("embed".to_owned(), vec!["write code".to_owned()])],
            "one embedding of the query and none of the utterances"
        );

        let pending_row = profile(&config, 1);
        let pending = route_with(&router, &pending_row, &config, "write code").await;
        assert_eq!(
            (pending.target.as_str(), pending.cause),
            (DEFAULT, Cause::EmbeddingsPending)
        );
        assert_eq!(
            stub.calls().len(),
            1,
            "a profile without vectors costs no embedding call"
        );
    })
    .await;
}

#[tokio::test]
async fn profile_edit_invalidates_vectors_by_version_and_pending_routes_to_default() {
    bounded(async {
        let config = cfg(2000);
        let mut row = profile(&config, 1);
        let store = MemStore::default();
        store.put(row.id, 1, vectors());
        let stub = Stub::new(Answer::Vector(vec![0.0, 1.0]));
        let router = SemanticRouter::new(store.clone(), Shared(Arc::clone(&stub)), Duration::ZERO);
        let first = route_with(&router, &row, &config, "chat").await;
        assert_eq!(first.target, "chat-model");

        row.version = 2;
        let edited = route_with(&router, &row, &config, "chat").await;
        assert_eq!(
            (edited.target.as_str(), edited.cause),
            (DEFAULT, Cause::EmbeddingsPending)
        );

        let lease = LeaderLease {
            job: JOB,
            epoch: LeaderEpoch(1),
            instance: InstanceId::new(Ulid::new()),
            last_started: None,
        };
        store.replace(&lease, row.id, 2, &vectors()).await.unwrap();
        let after = route_with(&router, &row, &config, "chat").await;
        assert_eq!(
            (after.target.as_str(), after.cause),
            ("chat-model", Cause::SemanticMatch)
        );
        assert!(
            store.load(row.id, 1).await.unwrap().is_empty(),
            "the old version is gone"
        );
    })
    .await;
}

#[tokio::test]
async fn rows_that_do_not_match_the_profile_are_not_used() {
    bounded(async {
        let config = cfg(2000);
        let row = profile(&config, 1);
        let store = MemStore::default();
        store.put(row.id, 1, vectors().into_iter().take(1).collect());
        let stub = Stub::new(Answer::Vector(vec![1.0, 0.0]));
        let router = SemanticRouter::new(store, Shared(Arc::clone(&stub)), Duration::ZERO);

        let outcome = route_with(&router, &row, &config, "x").await;

        assert_eq!(
            (outcome.target.as_str(), outcome.cause),
            (DEFAULT, Cause::EmbeddingsPending)
        );
        assert!(stub.calls().is_empty());
    })
    .await;
}

#[tokio::test]
async fn text_longer_than_max_input_chars_is_truncated_before_embedding() {
    bounded(async {
        let config = cfg(5);
        let row = profile(&config, 1);
        let store = MemStore::default();
        store.put(row.id, 1, vectors());
        let stub = Stub::new(Answer::Vector(vec![1.0, 0.0]));
        let router = SemanticRouter::new(store, Shared(Arc::clone(&stub)), Duration::ZERO);

        route_with(&router, &row, &config, "abcdefghij").await;

        assert_eq!(
            stub.calls(),
            vec![("embed".to_owned(), vec!["abcde".to_owned()])]
        );
    })
    .await;
}

#[tokio::test]
async fn a_request_without_user_text_routes_to_default_without_an_embedding_call() {
    bounded(async {
        let config = cfg(2000);
        let row = profile(&config, 1);
        let store = MemStore::default();
        store.put(row.id, 1, vectors());
        let stub = Stub::new(Answer::Vector(vec![1.0, 0.0]));
        let router = SemanticRouter::new(store, Shared(Arc::clone(&stub)), Duration::ZERO);
        let parent = dummy_parent();

        let outcome = router
            .route(SemanticRequest {
                profile: &row,
                cfg: &config,
                messages: &[],
                parent: &parent,
                timeout: Duration::from_secs(3),
            })
            .await
            .unwrap();

        assert_eq!(
            (outcome.target.as_str(), outcome.cause),
            (DEFAULT, Cause::SemanticNoMatch)
        );
        assert!(stub.calls().is_empty());
    })
    .await;
}

fn real_cfg() -> SemanticCfg {
    let mut config = cfg(2000);
    config.routes = vec![
        SemanticRoute {
            name: "code-model".to_owned(),
            description: None,
            utterances: vec!["1".to_owned(), "2".to_owned()],
            score_threshold: None,
        },
        SemanticRoute {
            name: "chat-model".to_owned(),
            description: None,
            utterances: vec!["3".to_owned()],
            score_threshold: None,
        },
    ];
    config
}

async fn insert_profile(rig: &Rig, owner: Option<OrgId>, config: &SemanticCfg) -> RouterProfileId {
    let id = Ulid::new();
    let stored = RouterProfileConfig::Semantic(config.clone())
        .to_stored()
        .unwrap();
    sqlx::query!(
        "INSERT INTO router_profiles (id, owner_org, name, kind, config, default_target) \
         VALUES ($1, $2, $3, 'semantic', $4, $5)",
        to_uuid(id),
        owner.map(|o| to_uuid(o.ulid())),
        format!("auto-{id}"),
        stored,
        DEFAULT
    )
    .execute(rig.pg())
    .await
    .unwrap();
    RouterProfileId::new(id)
}

async fn lease_of(rig: &Rig, epoch: u64) -> LeaderLease {
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        JOB.0,
        i64::try_from(epoch).unwrap()
    )
    .execute(rig.pools().admin())
    .await
    .unwrap();
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

type Job = RouterEmbeddingsJob<
    PgRouterEmbeddings,
    litellm_app::subcall::SubCallRunner<crate::app::inference::rig::Api>,
>;

fn job(rig: &Rig) -> Job {
    RouterEmbeddingsJob {
        snapshot: rig.services().snapshot.clone(),
        store: PgRouterEmbeddings::new(rig.pools()),
        embedder: runner(rig),
    }
}

#[tokio::test]
async fn query_embedding_is_attached_and_billed_to_the_caller() {
    bounded(async {
        let rig = stocked("smart_semantic_query", Setup::default()).await;
        let parent = parent_of(&rig, UsageOrigin::RouterEmbedding).await;
        let config = real_cfg();
        let row = profile(&config, 1);
        let store = MemStore::default();
        store.put(
            row.id,
            1,
            vec![
                StoredVector {
                    route: "code-model".to_owned(),
                    utterance_idx: 0,
                    vector: vec![1.0],
                },
                StoredVector {
                    route: "code-model".to_owned(),
                    utterance_idx: 1,
                    vector: vec![2.0],
                },
                StoredVector {
                    route: "chat-model".to_owned(),
                    utterance_idx: 2,
                    vector: vec![-1.0],
                },
            ],
        );
        let router = SemanticRouter::new(store, runner(&rig), Duration::ZERO);

        let outcome = router
            .route(SemanticRequest {
                profile: &row,
                cfg: &config,
                messages: &user("5"),
                parent: &parent,
                timeout: Duration::from_secs(30),
            })
            .await
            .unwrap();

        assert_eq!(
            (outcome.target.as_str(), outcome.cause),
            ("code-model", Cause::SemanticMatch)
        );
        let rows = sqlx::query!(
            "SELECT origin, team_id, org_id FROM spend_events WHERE parent_request_id = $1",
            to_uuid(parent.request_id.unwrap().ulid())
        )
        .fetch_all(rig.pg())
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].origin, "router_embedding");
        assert_eq!(rows[0].team_id, to_uuid(parent.principal.team.ulid()));
        assert_eq!(rows[0].org_id, to_uuid(parent.principal.org.ulid()));
        let seen = rig.stub_embed.seen.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![vec!["5".to_owned()]],
            "only the query was embedded"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn classifier_budget_denial_routes_to_default_and_never_fails_the_parent() {
    bounded(async {
        let rig = stocked(
            "smart_semantic_budget",
            Setup {
                team_policy: Some(crate::app::admission::e2e::policy(
                    Some(crate::infra_postgres::billing::monthly("100.00")),
                    None,
                )),
                ..Setup::default()
            },
        )
        .await;
        let parent = parent_of(&rig, UsageOrigin::RouterEmbedding).await;
        sqlx::query!("UPDATE budget_accounts SET hard_limit = settled WHERE scope_kind = 'team'")
            .execute(rig.pg())
            .await
            .unwrap();
        let config = real_cfg();
        let row = profile(&config, 1);
        let store = MemStore::default();
        store.put(
            row.id,
            1,
            vec![
                StoredVector {
                    route: "code-model".to_owned(),
                    utterance_idx: 0,
                    vector: vec![1.0],
                },
                StoredVector {
                    route: "code-model".to_owned(),
                    utterance_idx: 1,
                    vector: vec![2.0],
                },
                StoredVector {
                    route: "chat-model".to_owned(),
                    utterance_idx: 2,
                    vector: vec![-1.0],
                },
            ],
        );
        let router = SemanticRouter::new(store, runner(&rig), Duration::ZERO);

        let outcome = router
            .route(SemanticRequest {
                profile: &row,
                cfg: &config,
                messages: &user("5"),
                parent: &parent,
                timeout: Duration::from_secs(30),
            })
            .await
            .unwrap();

        assert_eq!(outcome.target, DEFAULT);
        assert_eq!(outcome.cause, Cause::SemanticError);
        assert_eq!(
            outcome.failure,
            Some(ClassifierFailureReason::ClassifierError)
        );
        assert!(
            rig.stub_embed.seen.lock().unwrap().is_empty(),
            "the denied call never reached the upstream"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn utterance_embedding_is_billed_to_the_owner_system_team() {
    bounded(async {
        let mut rig = stocked("smart_semantic_job_billing", Setup::default()).await;
        let org = rig.org();
        let org_system = org_system_team(&rig, org).await;
        let platform = rig.other_org().await;
        let platform_team = mark_system(&rig, platform).await;
        sqlx::query!(
            "UPDATE organizations SET is_system = true WHERE id = $1",
            to_uuid(platform.ulid())
        )
        .execute(rig.pg())
        .await
        .unwrap();
        let embed_group = sqlx::query_scalar!("SELECT id FROM model_groups WHERE name = 'embed'")
            .fetch_one(rig.pg())
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            embed_group,
            to_uuid(platform.ulid()),
            to_uuid(rig.stack.fx.owner.ulid())
        )
        .execute(rig.pg())
        .await
        .unwrap();
        let config = real_cfg();
        let private = insert_profile(&rig, Some(org), &config).await;
        let global = insert_profile(&rig, None, &config).await;
        rig.bump_org(platform).await;
        rig.bump_org(org).await;
        rig.publish().await;
        let job = job(&rig);
        let lease = lease_of(&rig, 1).await;

        litellm_app::jobs::Job::run_once(&job, &lease).await.unwrap();

        let rows = sqlx::query!(
            "SELECT team_id, org_id, origin, parent_request_id FROM spend_events ORDER BY team_id"
        )
        .fetch_all(rig.pg())
        .await
        .unwrap();
        let mut teams: Vec<_> = rows.iter().map(|r| r.team_id).collect();
        teams.sort();
        let mut want = vec![org_system, platform_team];
        want.sort();
        assert_eq!(teams, want, "one batch per profile, each paid by its owner's system team");
        assert!(rows.iter().all(|r| r.origin == "router_embedding" && r.parent_request_id.is_none()));
        let store = PgRouterEmbeddings::new(rig.pools());
        for id in [private, global] {
            let stored = store.load(id, 1).await.unwrap();
            let indexes: Vec<u32> = stored.iter().map(|v| v.utterance_idx).collect();
            let routes: Vec<&str> = stored.iter().map(|v| v.route.as_str()).collect();
            assert_eq!(indexes, vec![0, 1, 2]);
            assert_eq!(routes, vec!["code-model", "code-model", "chat-model"]);
            assert_eq!(stored[2].vector, vec![3.0]);
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn embeddings_job_runs_only_on_the_leader() {
    bounded(async {
        let mut rig = stocked("smart_semantic_job_leader", Setup::default()).await;
        let org = rig.org();
        let profile_id = insert_profile(&rig, Some(org), &real_cfg()).await;
        rig.bump_org(org).await;
        rig.publish().await;
        let job = job(&rig);
        assert!(!litellm_app::jobs::Job::admin_only(&job));
        assert_eq!(
            litellm_app::jobs::Job::schedule(&job),
            litellm_app::jobs::Schedule::Every(EMBEDDINGS_PERIOD)
        );
        let store = PgRouterEmbeddings::new(rig.pools());

        let _current = lease_of(&rig, 2).await;
        let deposed = LeaderLease {
            epoch: LeaderEpoch(1),
            ..lease_of(&rig, 2).await
        };
        let outcome = litellm_app::jobs::Job::run_once(&job, &deposed).await;
        assert!(
            matches!(outcome, Err(JobError::Fenced { .. })),
            "{outcome:?}"
        );
        assert!(store.load(profile_id, 1).await.unwrap().is_empty());

        let leader = lease_of(&rig, 3).await;
        litellm_app::jobs::Job::run_once(&job, &leader)
            .await
            .unwrap();
        assert_eq!(store.load(profile_id, 1).await.unwrap().len(), 3);
        rig.stub_embed.calls.store(0, Ordering::SeqCst);
        litellm_app::jobs::Job::run_once(&job, &leader)
            .await
            .unwrap();
        assert_eq!(
            rig.stub_embed.calls.load(Ordering::SeqCst),
            0,
            "vectors that are ready are not recomputed"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_that_cannot_be_embedded_does_not_stop_the_others() {
    bounded(async {
        let mut rig = stocked("smart_semantic_job_isolation", Setup::default()).await;
        let org = rig.org();
        let mut broken = real_cfg();
        broken.embedding_model = "no-such-group".to_owned();
        let bad = insert_profile(&rig, Some(org), &broken).await;
        let good = insert_profile(&rig, Some(org), &real_cfg()).await;
        rig.bump_org(org).await;
        rig.publish().await;
        let job = job(&rig);
        let lease = lease_of(&rig, 1).await;

        let outcome = litellm_app::jobs::Job::run_once(&job, &lease).await;

        assert!(matches!(outcome, Err(JobError::Job(_))), "{outcome:?}");
        let store = PgRouterEmbeddings::new(rig.pools());
        assert!(store.load(bad, 1).await.unwrap().is_empty());
        assert_eq!(store.load(good, 1).await.unwrap().len(), 3);
        rig.close().await;
    })
    .await;
}
