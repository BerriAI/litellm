//! The semantic cache layer over the real stack (PostgreSQL team keys, a real key ring, the real
//! snapshot publisher): namespaces, the threshold, per-hit authorization, sealing, retention and
//! the rule that nothing but a hit is ever visible to the caller (design §8.5, plan Task 36).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_app::auth::Principal;
use litellm_app::cache::semantic::{
    Embed, NoSemantic, SemanticCache, SemanticConfig, SemanticLayer, SemanticLookup, split_query,
};
use litellm_app::cache::{CacheControls, CacheDecision, CacheRequest, KeyedControls, MissReason};
use litellm_app::router::smart::Embedder;
use litellm_app::secrets::TeamSealer;
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent};
use litellm_domain::admission::scopes::AllowedModels;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::cache::{SemanticPolicy, ThresholdMilli};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::platform::similarity::cosine;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::cache::RetentionSource;
use litellm_ports::provider::Protocol;
use litellm_ports::semantic_cache::{
    EntryId, Hit, Namespace, SemanticEntry, SemanticError, SemanticStore,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::{
    NO_CONTROLS, Retention, Rig, SECRET_ANSWER, answer, caching_group, kek_id, limits, miss,
    request, with_controls,
};
use crate::app::router::fixture::World;
use crate::support::bounded;

type TestSemantic = SemanticCache<KeyRing, PgTeamDekRepo>;

const CONFIG: SemanticConfig = SemanticConfig {
    max_query_bytes: 4096,
    max_payload_bytes: 65_536,
    candidates: 3,
    embed_timeout: Duration::from_secs(5),
};

/// An in-memory store that ranks with the production cosine. `forced_score` makes it answer every
/// entry of the namespace with that score whatever `min_score` says, as a lax backend would.
#[derive(Default)]
struct MemStore {
    entries: Mutex<Vec<(Namespace, SemanticEntry)>>,
    unavailable: AtomicBool,
    forced_score: Mutex<Option<f32>>,
    searched: Mutex<Vec<Namespace>>,
}

impl MemStore {
    fn count(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    fn only(&self) -> (Namespace, SemanticEntry) {
        let entries = self.entries.lock().unwrap();
        assert_eq!(entries.len(), 1);
        entries[0].clone()
    }
}

impl SemanticStore for MemStore {
    fn search<'a>(
        &'a self,
        ns: &'a Namespace,
        query: &'a [f32],
        k: usize,
        min_score: f32,
    ) -> BoxFuture<'a, Result<Vec<Hit>, SemanticError>> {
        Box::pin(async move {
            self.searched.lock().unwrap().push(*ns);
            if self.unavailable.load(Ordering::SeqCst) {
                return Err(SemanticError::Unavailable);
            }
            let forced = *self.forced_score.lock().unwrap();
            let mut hits: Vec<Hit> = self
                .entries
                .lock()
                .unwrap()
                .iter()
                .filter(|(entry_ns, _)| entry_ns == ns)
                .filter_map(|(_, entry)| {
                    let score = forced.or_else(|| cosine(query, &entry.vector))?;
                    (forced.is_some() || score >= min_score).then(|| Hit {
                        id: entry.id,
                        score,
                        payload: entry.payload.clone(),
                    })
                })
                .collect();
            hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            hits.truncate(k);
            Ok(hits)
        })
    }

    fn put<'a>(
        &'a self,
        ns: &'a Namespace,
        entry: SemanticEntry,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(async move {
            let mut entries = self.entries.lock().unwrap();
            entries.retain(|(entry_ns, old)| !(entry_ns == ns && old.id == entry.id));
            entries.push((*ns, entry));
            Ok(())
        })
    }

    fn delete<'a>(
        &'a self,
        ns: &'a Namespace,
        id: EntryId,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(async move {
            self.entries
                .lock()
                .unwrap()
                .retain(|(entry_ns, old)| !(entry_ns == ns && old.id == id));
            Ok(())
        })
    }
}

/// Embeds a text as the vector scripted for it; a text it does not know is orthogonal to all.
#[derive(Default)]
struct Scripted {
    vectors: Mutex<HashMap<String, Vec<f32>>>,
    calls: AtomicUsize,
    fail: AtomicBool,
    wrong_count: AtomicBool,
}

impl Scripted {
    fn with(texts: &[(&str, Vec<f32>)]) -> Scripted {
        let scripted = Scripted::default();
        for (text, vector) in texts {
            scripted
                .vectors
                .lock()
                .unwrap()
                .insert((*text).to_owned(), vector.clone());
        }
        scripted
    }
}

impl Embedder for Scripted {
    fn embed<'a>(
        &'a self,
        _parent: &'a SubCallParent,
        _model: &'a str,
        texts: Vec<String>,
        _timeout: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(SubCallError::Internal("scripted"));
            }
            let vectors = self.vectors.lock().unwrap();
            let mut out: Vec<Vec<f32>> = texts
                .iter()
                .map(|text| {
                    vectors
                        .get(text)
                        .cloned()
                        .unwrap_or_else(|| vec![0.0, 0.0, 1.0])
                })
                .collect();
            if self.wrong_count.load(Ordering::SeqCst) {
                out.push(vec![1.0, 0.0, 0.0]);
            }
            Ok(EmbedReply {
                vectors: out,
                tokens_in: 3,
            })
        })
    }
}

fn parent(p: &Principal) -> SubCallParent {
    SubCallParent {
        principal: Arc::new(p.clone()),
        request_id: None,
        origin: UsageOrigin::System,
        cancel: CancellationToken::new(),
        deadline: Instant::now() + Duration::from_secs(60),
    }
}

fn set_semantic(world: &mut World, group: ModelGroupId, embedding: ModelGroupId, milli: u16) {
    let row = world.groups.iter_mut().find(|row| row.id == group).unwrap();
    row.settings.as_mut().unwrap().cache.semantic = Some(SemanticPolicy {
        threshold_milli: ThresholdMilli::try_from(milli).unwrap(),
        embedding_group: embedding,
    });
}

async fn layer(
    rig: &Rig,
    world: &World,
    store: &Arc<MemStore>,
    retention: Arc<dyn RetentionSource>,
) -> TestSemantic {
    let snapshot = world.publish().await;
    let ring = KeyRing::from_material(kek_id(), SecretValue::new(rig.material.clone())).unwrap();
    let sealer = TeamSealer::new(
        ring,
        PgTeamDekRepo::new(&rig.pools),
        snapshot.clone(),
        Duration::from_secs(60),
        16,
    );
    SemanticCache::new(
        Arc::clone(store) as Arc<dyn SemanticStore>,
        Arc::new(sealer),
        snapshot,
        rig.clock.clone(),
        retention,
        CONFIG,
    )
}

async fn lookup(
    cache: &TestSemantic,
    embedder: &Scripted,
    p: &Principal,
    req: CacheRequest<'_>,
    controls: &CacheControls,
) -> SemanticLookup {
    let parent = parent(p);
    cache
        .lookup(
            p,
            req,
            controls,
            Embed {
                embedder,
                parent: &parent,
            },
        )
        .await
}

/// Looks up and, on a miss, stores `response` under the embedding the lookup made; returns what
/// the lookup said.
async fn ask_and_store(
    cache: &TestSemantic,
    embedder: &Scripted,
    p: &Principal,
    req: CacheRequest<'_>,
    response: &litellm_app::cache::CachedResponse,
) -> SemanticLookup {
    let controls = CacheControls::default();
    let found = lookup(cache, embedder, p, req, &controls).await;
    if let Some(query) = &found.embedded {
        cache.store(p, req, &controls, query, response).await;
    }
    found
}

fn chat(text: &str) -> Value {
    json!({"model": "m", "temperature": 0.2, "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": text},
    ]})
}

/// Two questions that are the same question to the embedder, and one that is not.
fn embedder() -> Scripted {
    Scripted::with(&[
        ("how do I reset my password", vec![1.0, 0.0, 0.0]),
        ("how can I reset my password", vec![0.999, 0.04, 0.0]),
        ("what is the weather", vec![0.0, 1.0, 0.0]),
    ])
}

#[tokio::test]
async fn semantic_hit_is_reauthorized_against_requested_served_group_and_deployment() {
    bounded(async {
        let rig = Rig::open("semantic_reauthorize").await;
        let mut world = rig.world();
        let (primary, _) = caching_group(&mut world, "primary");
        let (fallback, deployment) = caching_group(&mut world, "fallback");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, primary, embedding, 900);
        let x = world.principal();
        world.allowed = AllowedModels::Only([primary, embedding].into());
        let y = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(primary, fallback, deployment, &[primary, fallback]);

        let first = chat("how do I reset my password");
        let second = chat("how can I reset my password");
        let first_req = request(primary, &first);
        let second_req = request(primary, &second);
        let found = ask_and_store(&cache, &embedder, &x, first_req, &stored).await;
        assert_eq!(miss(&found.decision), Some(MissReason::NotFound));
        assert_eq!(store.count(), 1);

        let controls = CacheControls::default();
        match lookup(&cache, &embedder, &x, second_req, &controls)
            .await
            .decision
        {
            CacheDecision::Hit {
                served_group,
                deployment: served_deployment,
                entry,
                ..
            } => {
                assert_eq!((served_group, served_deployment), (fallback, deployment));
                assert_eq!(*entry, stored);
            }
            other => panic!("a similar question is a hit: {other:?}"),
        }
        let narrowed = lookup(&cache, &embedder, &y, second_req, &controls).await;
        assert_eq!(
            miss(&narrowed.decision),
            Some(MissReason::NotFound),
            "a caller not allowed the serving group gets no content"
        );
        assert!(!format!("{:?}", narrowed.decision).contains(SECRET_ANSWER));
    })
    .await;
}

#[tokio::test]
async fn semantic_namespace_isolates_teams_groups_and_config_versions() {
    bounded(async {
        let rig = Rig::open("semantic_namespaces").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (other_group, other_deployment) = caching_group(&mut world, "other");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        set_semantic(&mut world, other_group, embedding, 900);
        let team_a = world.principal();
        world.team = rig.team_b;
        let team_b = world.principal();
        world.team = rig.team_a;
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        let similar = chat("how can I reset my password");
        let controls = CacheControls::default();
        ask_and_store(&cache, &embedder, &team_a, request(group, &body), &stored).await;

        let hit = lookup(
            &cache,
            &embedder,
            &team_a,
            request(group, &similar),
            &controls,
        )
        .await;
        assert!(matches!(hit.decision, CacheDecision::Hit { .. }));
        let foreign_team = lookup(
            &cache,
            &embedder,
            &team_b,
            request(group, &similar),
            &controls,
        )
        .await;
        assert_eq!(miss(&foreign_team.decision), Some(MissReason::NotFound));

        let other = answer(other_group, other_group, other_deployment, &[other_group]);
        let other_miss = ask_and_store(
            &cache,
            &embedder,
            &team_a,
            request(other_group, &body),
            &other,
        )
        .await;
        assert_eq!(miss(&other_miss.decision), Some(MissReason::NotFound));
        assert_eq!(store.count(), 2);

        let routing = CacheRequest {
            routing_version: 2,
            ..request(group, &similar)
        };
        let plugins = CacheRequest {
            plugin_policy_version: 2,
            ..request(group, &similar)
        };
        for changed in [routing, plugins] {
            let found = lookup(&cache, &embedder, &team_a, changed, &controls).await;
            assert_eq!(miss(&found.decision), Some(MissReason::NotFound));
        }
        let namespaces = store.searched.lock().unwrap().clone();
        let distinct: std::collections::BTreeSet<_> =
            namespaces.iter().map(|ns| (ns.team, ns.digest)).collect();
        assert!(distinct.len() >= 5, "{} namespaces", distinct.len());
    })
    .await;
}

#[tokio::test]
async fn controls_that_change_the_output_partition_the_namespace() {
    bounded(async {
        let rig = Rig::open("semantic_controls").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        let similar = chat("how can I reset my password");
        ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
        let controls = CacheControls::default();

        let mut tagged = KeyedControls::default();
        tagged.tags = vec!["gold".to_owned()];
        let mut shaped = KeyedControls::default();
        shaped
            .response
            .insert("merge_reasoning".to_owned(), json!(true));
        for different in [&tagged, &shaped] {
            let found = lookup(
                &cache,
                &embedder,
                &p,
                with_controls(group, &similar, different),
                &controls,
            )
            .await;
            assert_eq!(miss(&found.decision), Some(MissReason::NotFound));
        }
        let mut hotter = similar.clone();
        hotter["temperature"] = json!(1.0);
        let found = lookup(&cache, &embedder, &p, request(group, &hotter), &controls).await;
        assert_eq!(
            miss(&found.decision),
            Some(MissReason::NotFound),
            "a different sampling parameter is another namespace"
        );
        let same = lookup(
            &cache,
            &embedder,
            &p,
            with_controls(group, &similar, &NO_CONTROLS),
            &controls,
        )
        .await;
        assert!(matches!(same.decision, CacheDecision::Hit { .. }));
    })
    .await;
}

#[tokio::test]
async fn score_at_the_threshold_hits_and_just_below_misses() {
    bounded(async {
        let rig = Rig::open("semantic_threshold").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 950);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
        let similar = chat("how can I reset my password");
        let threshold = ThresholdMilli::try_from(950).unwrap().score();
        let table = [
            (threshold, true),
            (threshold + 0.0001, true),
            (1.0, true),
            (threshold - 0.0001, false),
            (0.5, false),
        ];
        for (score, hits) in table {
            *store.forced_score.lock().unwrap() = Some(score);
            let found = lookup(
                &cache,
                &embedder,
                &p,
                request(group, &similar),
                &CacheControls::default(),
            )
            .await;
            assert_eq!(
                matches!(found.decision, CacheDecision::Hit { .. }),
                hits,
                "score {score}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn group_without_a_threshold_never_uses_the_semantic_layer() {
    bounded(async {
        let rig = Rig::open("semantic_no_policy").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        let found = ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
        assert_eq!(miss(&found.decision), Some(MissReason::NotEnabled));
        assert!(found.embedded.is_none());
        assert_eq!(
            embedder.calls.load(Ordering::SeqCst),
            0,
            "nothing is embedded or billed"
        );
        assert_eq!(store.count(), 0);
        assert!(store.searched.lock().unwrap().is_empty());

        let inert = lookup_inert(&p, group, &body).await;
        assert_eq!(miss(&inert.decision), Some(MissReason::NotEnabled));
    })
    .await;
}

async fn lookup_inert(p: &Principal, group: ModelGroupId, body: &Value) -> SemanticLookup {
    let embedder = embedder();
    let parent = parent(p);
    NoSemantic
        .lookup(
            p,
            request(group, body),
            &CacheControls::default(),
            Embed {
                embedder: &embedder,
                parent: &parent,
            },
        )
        .await
}

#[tokio::test]
async fn embedding_failure_or_dimension_mismatch_is_a_miss_not_an_error() {
    bounded(async {
        let rig = Rig::open("semantic_embedding_failure").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
        let similar = chat("how can I reset my password");
        let controls = CacheControls::default();

        embedder.fail.store(true, Ordering::SeqCst);
        let failed = lookup(&cache, &embedder, &p, request(group, &similar), &controls).await;
        assert_eq!(miss(&failed.decision), Some(MissReason::StoreUnavailable));
        assert!(
            failed.embedded.is_none(),
            "nothing is stored under a failed embedding"
        );
        embedder.fail.store(false, Ordering::SeqCst);

        embedder.wrong_count.store(true, Ordering::SeqCst);
        let two = lookup(&cache, &embedder, &p, request(group, &similar), &controls).await;
        assert_eq!(miss(&two.decision), Some(MissReason::StoreUnavailable));
        embedder.wrong_count.store(false, Ordering::SeqCst);

        embedder
            .vectors
            .lock()
            .unwrap()
            .insert("how can I reset my password".to_owned(), vec![1.0, 0.0]);
        let narrower = lookup(&cache, &embedder, &p, request(group, &similar), &controls).await;
        assert_eq!(
            miss(&narrower.decision),
            Some(MissReason::NotFound),
            "a vector of another dimension matches nothing"
        );
    })
    .await;
}

#[tokio::test]
async fn zero_retention_means_no_semantic_put() {
    bounded(async {
        let rig = Rig::open("semantic_zero_retention").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        let embedder = embedder();
        for retention in [
            Retention::of(Ok(limits(Some(0), None))),
            Retention::of(Ok(limits(None, Some(0)))),
            Retention::of(Err(litellm_ports::cache::RetentionError::Unavailable)),
        ] {
            let cache = layer(&rig, &world, &store, retention.clone()).await;
            ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
            assert_eq!(retention.asked(), 1);
            assert_eq!(store.count(), 0);
        }
    })
    .await;
}

#[tokio::test]
async fn ttl_is_the_minimum_of_cache_ttl_log_retention_and_body_retention() {
    bounded(async {
        let rig = Rig::open("semantic_ttl").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let stored = answer(group, group, deployment, &[group]);
        let embedder = embedder();
        let table = [
            (limits(None, None), 600),
            (limits(Some(300), None), 300),
            (limits(None, Some(200)), 200),
            (limits(Some(300), Some(100)), 100),
            (limits(Some(900), Some(800)), 600),
        ];
        for (index, (limit, expected)) in table.into_iter().enumerate() {
            let store = Arc::new(MemStore::default());
            let cache = layer(&rig, &world, &store, Retention::of(Ok(limit))).await;
            let body = chat(&format!("question {index}"));
            ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
            assert_eq!(store.only().1.ttl.get(), expected, "row {index}");
        }
    })
    .await;
}

#[tokio::test]
async fn payload_is_sealed_with_the_team_dek_and_never_plaintext_in_the_store() {
    bounded(async {
        let rig = Rig::open("semantic_sealed").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
        let (_, entry) = store.only();
        let contains = |needle: &str| {
            entry
                .payload
                .windows(needle.len())
                .any(|window| window == needle.as_bytes())
        };
        assert!(!contains(SECRET_ANSWER));
        assert!(!contains("authorized_groups"));
        assert!(!contains("how do I reset my password"));
        assert!(
            !format!("{entry:?}").contains(SECRET_ANSWER),
            "the debug form omits the payload"
        );
    })
    .await;
}

#[tokio::test]
async fn backend_unavailable_is_a_miss_and_the_main_call_continues() {
    bounded(async {
        let rig = Rig::open("semantic_backend_down").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        store.unavailable.store(true, Ordering::SeqCst);
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let stored = answer(group, group, deployment, &[group]);
        let body = chat("how do I reset my password");
        let found = ask_and_store(&cache, &embedder, &p, request(group, &body), &stored).await;
        assert_eq!(miss(&found.decision), Some(MissReason::StoreUnavailable));
        assert_eq!(store.count(), 0);
    })
    .await;
}

#[tokio::test]
async fn poisoned_entry_with_a_foreign_provenance_is_a_miss() {
    bounded(async {
        let rig = Rig::open("semantic_poisoned").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (foreign, foreign_deployment) = caching_group(&mut world, "foreign");
        let (embedding, _) = caching_group(&mut world, "embed");
        set_semantic(&mut world, group, embedding, 900);
        let p = world.principal();
        let store = Arc::new(MemStore::default());
        let cache = layer(&rig, &world, &store, Arc::new(super::NoLimits)).await;
        let embedder = embedder();
        let body = chat("how do I reset my password");
        let similar = chat("how can I reset my password");
        let controls = CacheControls::default();

        let foreign_answer = answer(foreign, foreign, foreign_deployment, &[foreign]);
        ask_and_store(
            &cache,
            &embedder,
            &p,
            request(group, &body),
            &foreign_answer,
        )
        .await;
        assert_eq!(store.count(), 1);
        let found = lookup(&cache, &embedder, &p, request(group, &similar), &controls).await;
        assert_eq!(miss(&found.decision), Some(MissReason::NotFound));

        store.entries.lock().unwrap().clear();
        let honest = answer(group, group, deployment, &[group]);
        ask_and_store(&cache, &embedder, &p, request(group, &body), &honest).await;
        let (ns, mut moved) = store.only();
        moved.id = EntryId([9; 16]);
        store.entries.lock().unwrap().push((ns, moved));
        let still = lookup(&cache, &embedder, &p, request(group, &similar), &controls).await;
        assert!(
            matches!(still.decision, CacheDecision::Hit { .. }),
            "the honest entry is still served past the entry moved to another id"
        );
        store
            .entries
            .lock()
            .unwrap()
            .retain(|(_, entry)| entry.id == EntryId([9; 16]));
        let only_moved = lookup(&cache, &embedder, &p, request(group, &similar), &controls).await;
        assert_eq!(
            miss(&only_moved.decision),
            Some(MissReason::NotFound),
            "a payload sealed for one id does not open under another"
        );
    })
    .await;
}

#[test]
fn only_a_text_final_user_turn_has_a_semantic_form() {
    let chat_body = chat("hello there");
    let split = split_query(Protocol::Chat, &chat_body).unwrap();
    assert_eq!(split.query, "hello there");
    assert_eq!(split.context["messages"][1]["content"], Value::Null);
    assert_eq!(split.context["messages"][0]["content"], "be brief");

    let parts = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]});
    assert_eq!(
        split_query(Protocol::Messages, &parts).unwrap().query,
        "a\nb"
    );

    let image = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x"}}]}]});
    let prefill = json!({"messages": [{"role": "user", "content": "q"},
        {"role": "assistant", "content": "sure"}]});
    let blank = json!({"messages": [{"role": "user", "content": "   "}]});
    let tool = json!({"messages": [{"role": "tool", "content": "r"}]});
    for refused in [&image, &prefill, &blank, &tool] {
        assert_eq!(split_query(Protocol::Chat, refused), None, "{refused}");
    }
    assert_eq!(split_query(Protocol::Embeddings, &chat_body), None);
    assert_eq!(
        split_query(Protocol::Responses, &json!({"input": "q", "model": "m"}))
            .unwrap()
            .query,
        "q"
    );
    assert_eq!(
        split_query(Protocol::TextCompletion, &json!({"prompt": "q"}))
            .unwrap()
            .context["prompt"],
        Value::Null
    );
}
