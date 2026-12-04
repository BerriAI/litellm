//! The authorized exact response cache over the real stack: Redis for L2, PostgreSQL for team
//! data keys and the ledger, a real key ring, and configuration published through the real
//! reloader (design §8.5, §11, A.3.13.2).

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_app::auth::Principal;
use litellm_app::billing::Pricing;
use litellm_app::billing::settle_item_cache_hit;
use litellm_app::cache::key::cache_key;
use litellm_app::cache::{
    Bypass, CacheControls, CacheDecision, CacheProvenance, CacheRequest, CachedResponse,
    KeyedControls, MissReason, ResponseCache,
};
use litellm_app::secrets::TeamSealer;
use litellm_domain::admission::scopes::AllowedModels;
use litellm_domain::billing::{BillingOpState, SettlementBasis};
use litellm_domain::cache::{CachePolicy, RetentionLimits, cache_ttl};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::ids::{DeploymentId, InstanceId, ModelGroupId, OrgId, TeamId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_cache_memory::MemoryCache;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_redis::{KeySpace, RedisCache};
use litellm_infra_secrets::KeyRing;
use litellm_ports::billing::{BillingError, BillingRepo, SettleOutcome};
use litellm_ports::cache::{CacheEntry, CacheKey, CacheStore, RetentionError, RetentionSource};
use litellm_ports::provider::Protocol;
use litellm_ports::secrets::{KekId, KekState, KekStore, RewrapPhase};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::app::router::fixture::{FixedClock, World};
use crate::infra_postgres::billing::{Ledger, gpt4o, money, monthly, settle_item, settlement};
use crate::infra_redis::limiter::connect;
use crate::support::{bounded, capture_logs};

const KEK: &str = "cache-kek";
const SECRET_ANSWER: &str = "top-secret-completion";
const T0_MS: i64 = 1_800_000_000_000;

type TestCache = ResponseCache<MemoryCache, RedisCache, KeyRing, PgTeamDekRepo>;

fn kek_id() -> KekId {
    KekId(KEK.to_owned())
}

/// The shared stores of one test: L2 on Redis, team keys in a fresh database with two teams, a
/// settable clock. Caches are built over them for a published world.
struct Rig {
    _db: TestDb,
    pools: PgPools,
    redis: TestRedis,
    l1: Arc<MemoryCache>,
    l2: Arc<RedisCache>,
    clock: Arc<FixedClock>,
    material: String,
    team_a: TeamId,
    team_b: TeamId,
}

impl Rig {
    async fn open(case: &str) -> Rig {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        pool.close().await;
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(30),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-cache".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        PgKekStore::new(&pools).initialize(&kek_id()).await.unwrap();
        let redis = TestRedis::new(case).unwrap();
        let l2 = Arc::new(RedisCache::new(
            connect(&redis).await,
            KeySpace::new(redis.prefix()),
        ));
        let mut material = [0u8; 32];
        OsRng.fill_bytes(&mut material);
        let team_of = |tenant: FixtureIds| TeamId::new(tenant.team);
        Rig {
            _db: db,
            pools,
            redis,
            l1: Arc::new(MemoryCache::new(1 << 20)),
            l2,
            clock: FixedClock::at_ms(T0_MS),
            material: STANDARD.encode(material),
            team_a: team_of(a),
            team_b: team_of(b),
        }
    }

    fn world(&self) -> World {
        let mut world = World::new();
        world.team = self.team_a;
        world.kek = Some(KekState {
            active: kek_id(),
            target: None,
            phase: RewrapPhase::Idle,
        });
        world
    }

    async fn cache(&self, world: &World) -> TestCache {
        self.cache_with(world, Arc::new(NoLimits)).await
    }

    /// A cache with the same L2 and an empty L1, as another instance would have.
    async fn cold_cache(&self, world: &World) -> TestCache {
        self.cold_cache_with_l1(world).await.0
    }

    async fn cold_cache_with_l1(&self, world: &World) -> (TestCache, Arc<MemoryCache>) {
        let l1 = Arc::new(MemoryCache::new(1 << 20));
        (
            self.build(world, Arc::clone(&l1), Arc::new(NoLimits)).await,
            l1,
        )
    }

    async fn cache_with(&self, world: &World, retention: Arc<dyn RetentionSource>) -> TestCache {
        self.build(world, Arc::clone(&self.l1), retention).await
    }

    async fn build(
        &self,
        world: &World,
        l1: Arc<MemoryCache>,
        retention: Arc<dyn RetentionSource>,
    ) -> TestCache {
        let snapshot = world.publish().await;
        let ring =
            KeyRing::from_material(kek_id(), SecretValue::new(self.material.clone())).unwrap();
        let sealer = TeamSealer::new(
            ring,
            PgTeamDekRepo::new(&self.pools),
            snapshot.clone(),
            Duration::from_secs(60),
            16,
        );
        ResponseCache::new(
            l1,
            Arc::clone(&self.l2),
            Arc::new(sealer),
            snapshot,
            self.clock.clone(),
            retention,
        )
    }

    fn raw_key(&self, key: &CacheKey) -> String {
        KeySpace::new(self.redis.prefix()).cache(&key.team.to_string(), &key.digest_hex())
    }

    async fn raw_value(&self, key: &CacheKey) -> Option<Vec<u8>> {
        let mut conn = self.redis.connection().await.unwrap();
        redis::cmd("GET")
            .arg(self.raw_key(key))
            .query_async(&mut conn)
            .await
            .unwrap()
    }

    async fn pttl_ms(&self, key: &CacheKey) -> i64 {
        let mut conn = self.redis.connection().await.unwrap();
        redis::cmd("PTTL")
            .arg(self.raw_key(key))
            .query_async(&mut conn)
            .await
            .unwrap()
    }
}

fn set_cache(world: &mut World, group: ModelGroupId, enabled: bool) {
    let row = world.groups.iter_mut().find(|row| row.id == group).unwrap();
    row.settings.as_mut().unwrap().cache = CachePolicy {
        enabled,
        ttl_s: NonZeroU32::new(600).unwrap(),
        ..CachePolicy::default()
    };
}

fn set_enabled(world: &mut World, deployment: DeploymentId, enabled: bool) {
    let row = world
        .deployments
        .iter_mut()
        .find(|row| row.id == deployment)
        .unwrap();
    row.enabled = enabled;
}

/// A global group granted to the organization, with one deployment, caching on.
fn caching_group(world: &mut World, name: &str) -> (ModelGroupId, DeploymentId) {
    let group = world.group(name, RoutingPolicy::default());
    let deployment = world.deployment(group, "openai");
    set_cache(world, group, true);
    (group, deployment)
}

fn prompt(text: &str) -> Value {
    json!({"model": "m", "messages": [{"role": "user", "content": text}]})
}

static NO_CONTROLS: KeyedControls = KeyedControls {
    drop_params: None,
    drop: Vec::new(),
    upstream_headers: BTreeMap::new(),
    response: BTreeMap::new(),
    search_tool: None,
    deployment_id: None,
    region: None,
    tags: Vec::new(),
    fallbacks: BTreeMap::new(),
    semantic_filter: BTreeMap::new(),
    min_quality_tier: None,
    router_group: None,
};

type ControlEdit = Box<dyn Fn(&mut KeyedControls)>;

static NO_INFLUENCE: BTreeMap<String, String> = BTreeMap::new();

fn request(group: ModelGroupId, normalized: &Value) -> CacheRequest<'_> {
    with_controls(group, normalized, &NO_CONTROLS)
}

fn with_controls<'a>(
    group: ModelGroupId,
    normalized: &'a Value,
    controls: &'a KeyedControls,
) -> CacheRequest<'a> {
    CacheRequest {
        protocol: Protocol::Chat,
        group,
        captured: None,
        routing_version: 1,
        plugin_policy_version: 1,
        normalized,
        controls,
        plugin_influence: &NO_INFLUENCE,
        bypass: Bypass::default(),
    }
}

fn answer(
    requested: ModelGroupId,
    served: ModelGroupId,
    deployment: DeploymentId,
    path: &[ModelGroupId],
) -> CachedResponse {
    CachedResponse {
        provenance: CacheProvenance {
            requested_group: requested,
            served_group: served,
            deployment,
            authorized_groups: path.to_vec(),
            router_group: None,
        },
        usage: Usage::default(),
        body: json!({"choices": [{"message": {"content": SECRET_ANSWER}}]}),
        complete: true,
    }
}

fn applied() -> SettleOutcome {
    SettleOutcome::Applied {
        state: BillingOpState::Settled,
        amount: Money::ZERO,
    }
}

async fn put(
    cache: &TestCache,
    p: &Principal,
    req: &CacheRequest<'_>,
    controls: &CacheControls,
    response: &CachedResponse,
) {
    cache
        .store_after_commit(p, req, controls, response, async { Ok::<_, ()>(applied()) })
        .await
        .unwrap();
}

fn key_of(team: TeamId, req: &CacheRequest<'_>) -> CacheKey {
    cache_key(team, req)
}

fn miss(decision: &CacheDecision) -> Option<MissReason> {
    match decision {
        CacheDecision::Miss(reason) => Some(*reason),
        CacheDecision::Hit { .. } => None,
    }
}

mod semantic;

#[test]
fn key_ignores_stream_options_and_litellm() {
    let team = TeamId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let key = |body: &Value| cache_key(team, &request(group, body)).digest;
    let base = json!({
        "model": "m",
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "hi", "name": "n"}],
    });
    let reordered = json!({
        "messages": [{"name": "n", "content": "hi", "role": "user"}],
        "temperature": 0.2,
        "model": "m",
    });
    assert_eq!(key(&base), key(&reordered));

    let mut delivery_only = base.clone();
    delivery_only["stream"] = json!(true);
    delivery_only["stream_options"] = json!({"include_usage": true});
    delivery_only["user"] = json!("end-user-7");
    delivery_only["litellm"] = json!({
        "cache": {"ttl": 5},
        "trace": {"name": "t"},
        "metadata": {"k": "v"},
        "spend_metadata": {"k": "v"},
        "logging": {"level": "debug"},
        "end_user": "e",
        "session_id": "s",
        "timeout": 30,
        "stream_timeout": 5,
        "keepalive_seconds": 10,
        "priority": "high",
        "num_retries": 2,
    });
    assert_eq!(key(&base), key(&delivery_only));

    for different in [
        json!({"model": "m", "temperature": 0.3, "messages": base["messages"]}),
        json!({"model": "m", "temperature": 0.2, "messages": [{"role": "user", "content": "hi!"}]}),
    ] {
        assert_ne!(key(&base), key(&different), "{different}");
    }
}

#[test]
fn result_affecting_controls_and_context_are_part_of_the_key() {
    let team = TeamId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let body = prompt("same body");
    let reference = cache_key(team, &request(group, &body)).digest;
    let with = |edit: &dyn Fn(&mut KeyedControls)| {
        let mut controls = KeyedControls::default();
        edit(&mut controls);
        cache_key(team, &with_controls(group, &body, &controls)).digest
    };
    let fallback = ModelGroupId::new(Ulid::new());
    let edits: Vec<ControlEdit> = vec![
        Box::new(|c| c.drop_params = Some(true)),
        Box::new(|c| c.drop = vec!["tools".to_owned()]),
        Box::new(|c| {
            c.upstream_headers
                .insert("x-route".to_owned(), "a".to_owned());
        }),
        Box::new(|c| {
            c.response.insert("merge_reasoning".to_owned(), json!(true));
        }),
        Box::new(|c| c.search_tool = Some("web".to_owned())),
        Box::new(|c| c.deployment_id = Some(DeploymentId::new(Ulid::new()))),
        Box::new(|c| c.region = Some("eu".to_owned())),
        Box::new(|c| c.tags = vec!["gold".to_owned()]),
        Box::new(move |c| {
            c.fallbacks.insert("fallbacks".to_owned(), vec![fallback]);
        }),
        Box::new(|c| {
            c.semantic_filter
                .insert("x-litellm-semantic-filter".to_owned(), "on".to_owned());
        }),
        Box::new(|c| c.min_quality_tier = Some("high".to_owned())),
    ];
    for edit in &edits {
        assert_ne!(reference, with(edit.as_ref()));
    }
    assert_eq!(
        with(&|c| c.drop = vec!["b".to_owned(), "a".to_owned(), "a".to_owned()]),
        with(&|c| c.drop = vec!["a".to_owned(), "b".to_owned()])
    );

    let digest = |team, protocol, group, captured: Option<&str>, routing, plugins| {
        let req = CacheRequest {
            protocol,
            captured,
            routing_version: routing,
            plugin_policy_version: plugins,
            ..request(group, &body)
        };
        cache_key(team, &req).digest
    };
    let other_group = ModelGroupId::new(Ulid::new());
    let other_team = TeamId::new(Ulid::new());
    for different in [
        digest(other_team, Protocol::Chat, group, None, 1, 1),
        digest(team, Protocol::Messages, group, None, 1, 1),
        digest(team, Protocol::Chat, other_group, None, 1, 1),
        digest(team, Protocol::Chat, group, Some("gpt-x"), 1, 1),
        digest(team, Protocol::Chat, group, None, 2, 1),
        digest(team, Protocol::Chat, group, None, 1, 2),
    ] {
        assert_ne!(reference, different);
    }
}

/// User ruling 2026-12-04 (design §8.5): Responses `metadata` annotates the stored response and
/// is not part of the key; chat `metadata` still is.
#[test]
fn responses_metadata_is_not_part_of_the_key() {
    let team = TeamId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let key = |protocol, body: &Value| {
        cache_key(
            team,
            &CacheRequest {
                protocol,
                ..request(group, body)
            },
        )
        .digest
    };
    let a = json!({"model": "m", "input": "hi", "store": true, "metadata": {"n": "a"}});
    let b = json!({"model": "m", "input": "hi", "store": true, "metadata": {"n": "b"}});
    let none = json!({"model": "m", "input": "hi", "store": true});
    assert_eq!(key(Protocol::Responses, &a), key(Protocol::Responses, &b));
    assert_eq!(
        key(Protocol::Responses, &a),
        key(Protocol::Responses, &none)
    );
    assert_ne!(
        key(Protocol::Responses, &a),
        key(
            Protocol::Responses,
            &json!({"model": "m", "input": "hi!", "store": true, "metadata": {"n": "a"}})
        )
    );
    let chat = |n: &str| json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "metadata": {"n": n}});
    assert_ne!(
        key(Protocol::Chat, &chat("a")),
        key(Protocol::Chat, &chat("b"))
    );
}

#[test]
fn plugin_influence_has_its_own_slot_in_the_key() {
    let team = TeamId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let plain = prompt("same body");
    let influence = BTreeMap::from([("tenant_prefix".to_owned(), "u7".to_owned())]);
    let influenced = cache_key(
        team,
        &CacheRequest {
            plugin_influence: &influence,
            ..request(group, &plain)
        },
    )
    .digest;
    assert_ne!(influenced, cache_key(team, &request(group, &plain)).digest);

    let mut forged = plain.clone();
    forged["plugin_influence"] = json!({"tenant_prefix": "u7"});
    assert_ne!(influenced, cache_key(team, &request(group, &forged)).digest);
    let other = BTreeMap::from([("tenant_prefix".to_owned(), "u8".to_owned())]);
    let other_influence = cache_key(
        team,
        &CacheRequest {
            plugin_influence: &other,
            ..request(group, &plain)
        },
    )
    .digest;
    assert_ne!(influenced, other_influence);
}

#[tokio::test]
async fn l2_value_is_ciphertext() {
    bounded(async {
        let rig = Rig::open("cache_l2_ciphertext").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let normalized = prompt("my secret prompt text");
        let req = request(group, &normalized);
        let stored = answer(group, group, deployment, &[group]);
        put(&cache, &p, &req, &CacheControls::default(), &stored).await;

        let key = key_of(rig.team_a, &req);
        let raw = rig.raw_value(&key).await.unwrap();
        let contains = |haystack: &[u8], needle: &str| {
            haystack
                .windows(needle.len())
                .any(|window| window == needle.as_bytes())
        };
        assert!(!contains(&raw, SECRET_ANSWER));
        assert!(!contains(&raw, "authorized_groups"));
        let in_l1 = rig.l1.get(&key).await.unwrap().unwrap();
        assert!(contains(&in_l1.payload, SECRET_ANSWER));

        let cold = rig.cold_cache(&world).await;
        match cold.lookup(&p, &req, &CacheControls::default()).await {
            CacheDecision::Hit { entry, .. } => assert_eq!(*entry, stored),
            other => panic!("expected a hit through L2, got {other:?}"),
        }
    })
    .await;
}

#[tokio::test]
async fn other_team_cannot_open_l2() {
    bounded(async {
        let rig = Rig::open("cache_other_team").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let team_a_principal = world.principal();
        world.team = rig.team_b;
        let team_b_principal = world.principal();
        let cache = rig.cache(&world).await;
        let normalized = prompt("shared words");
        let req = request(group, &normalized);
        let stored = answer(group, group, deployment, &[group]);
        put(
            &cache,
            &team_a_principal,
            &req,
            &CacheControls::default(),
            &stored,
        )
        .await;

        let key_a = key_of(rig.team_a, &req);
        let key_b = key_of(rig.team_b, &req);
        let planted = rig.l2.get(&key_a).await.unwrap().unwrap();
        rig.l2.put(&key_b, planted).await.unwrap();

        let (logs, _guard) = capture_logs();
        let cold = rig.cold_cache(&world).await;
        let decision = cold
            .lookup(&team_b_principal, &req, &CacheControls::default())
            .await;
        assert_eq!(miss(&decision), Some(MissReason::Undecryptable));
        let text = logs.text();
        assert!(text.contains("WARN"), "{text}");
        assert!(
            text.contains("cannot be opened with the team key"),
            "{text}"
        );
        assert!(!text.contains(SECRET_ANSWER));
        let own = cold
            .lookup(&team_a_principal, &req, &CacheControls::default())
            .await;
        assert!(matches!(own, CacheDecision::Hit { .. }));
    })
    .await;
}

#[tokio::test]
async fn cache_entry_from_unauthorized_fallback_is_a_miss() {
    bounded(async {
        let rig = Rig::open("cache_unauthorized_fallback").await;
        let mut world = rig.world();
        let (group_a, _) = caching_group(&mut world, "primary");
        let (group_b, deployment_b) = caching_group(&mut world, "fallback");
        let x = world.principal();
        world.allowed = AllowedModels::Only([group_a].into());
        let y = world.principal();
        let cache = rig.cache(&world).await;
        let normalized = prompt("fell back");
        let req = request(group_a, &normalized);
        let stored = answer(group_a, group_b, deployment_b, &[group_a, group_b]);
        let controls = CacheControls::default();
        put(&cache, &x, &req, &controls, &stored).await;

        match cache.lookup(&x, &req, &controls).await {
            CacheDecision::Hit {
                served_group,
                deployment,
                entry,
                ..
            } => {
                assert_eq!((served_group, deployment), (group_b, deployment_b));
                assert_eq!(entry.provenance.requested_group, group_a);
            }
            other => panic!("the first key is authorized for the whole path: {other:?}"),
        }
        let second = cache.lookup(&y, &req, &controls).await;
        assert_eq!(miss(&second), Some(MissReason::Unauthorized));
        assert!(!format!("{second:?}").contains(SECRET_ANSWER));

        let grants = world.grants.clone();
        world.grants.retain(|grant| grant.model_group_id != group_b);
        let after_revoke = rig.cache(&world).await.lookup(&x, &req, &controls).await;
        assert_eq!(miss(&after_revoke), Some(MissReason::Unauthorized));
        world.grants = grants;

        set_enabled(&mut world, deployment_b, false);
        let after_disable = rig.cache(&world).await.lookup(&x, &req, &controls).await;
        assert_eq!(miss(&after_disable), Some(MissReason::Unauthorized));
        set_enabled(&mut world, deployment_b, true);

        let groups = world.groups.clone();
        world.groups.retain(|row| row.id != group_b);
        let after_delete = rig.cache(&world).await.lookup(&x, &req, &controls).await;
        assert_eq!(miss(&after_delete), Some(MissReason::Unauthorized));
        world.groups = groups;

        let again = cache.lookup(&x, &req, &controls).await;
        assert!(matches!(again, CacheDecision::Hit { .. }));
    })
    .await;
}

#[tokio::test]
async fn byok_disables_cache() {
    bounded(async {
        let rig = Rig::open("cache_byok").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (silent, silent_deployment) = caching_group(&mut world, "silent");
        set_cache(&mut world, silent, false);
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let controls = CacheControls::default();
        let stored = answer(group, group, deployment, &[group]);

        let first = prompt("stored normally");
        let plain = request(group, &first);
        put(&cache, &p, &plain, &controls, &stored).await;
        let bypasses = [
            Bypass {
                credentials: true,
                ..Bypass::default()
            },
            Bypass {
                mock: true,
                ..Bypass::default()
            },
            Bypass {
                fault_injection: true,
                ..Bypass::default()
            },
        ];
        for bypass in bypasses {
            let read = cache
                .lookup(&p, &CacheRequest { bypass, ..plain }, &controls)
                .await;
            assert_eq!(miss(&read), Some(MissReason::Bypass), "{bypass:?}");
        }

        for (i, bypass) in bypasses.into_iter().enumerate() {
            let body = prompt(&format!("bypassing request {i}"));
            let skipped = CacheRequest {
                bypass,
                ..request(group, &body)
            };
            put(&cache, &p, &skipped, &controls, &stored).await;
            let ordinary = request(group, &body);
            let seen = cache.lookup(&p, &ordinary, &controls).await;
            assert_eq!(miss(&seen), Some(MissReason::NotFound), "{bypass:?}");
            let key = key_of(rig.team_a, &ordinary);
            assert!(rig.raw_value(&key).await.is_none(), "{bypass:?}");
            assert!(rig.l1.get(&key).await.unwrap().is_none(), "{bypass:?}");
        }

        let third = prompt("group without cache");
        let uncached = request(silent, &third);
        put(
            &cache,
            &p,
            &uncached,
            &controls,
            &answer(silent, silent, silent_deployment, &[silent]),
        )
        .await;
        let read = cache.lookup(&p, &uncached, &controls).await;
        assert_eq!(miss(&read), Some(MissReason::NotEnabled));
        let key = key_of(rig.team_a, &uncached);
        assert!(rig.raw_value(&key).await.is_none());
        assert!(rig.l1.get(&key).await.unwrap().is_none());
    })
    .await;
}

#[tokio::test]
async fn no_cache_no_store_ttl_max_age() {
    bounded(async {
        let rig = Rig::open("cache_controls").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let stored = answer(group, group, deployment, &[group]);
        let default = CacheControls::default();
        let secs = |n: u32| NonZeroU32::new(n);

        let base = prompt("controls");
        let req = request(group, &base);
        put(&cache, &p, &req, &default, &stored).await;
        assert!(matches!(
            cache.lookup(&p, &req, &default).await,
            CacheDecision::Hit { .. }
        ));
        let no_cache = CacheControls {
            no_cache: true,
            ..default
        };
        assert_eq!(
            miss(&cache.lookup(&p, &req, &no_cache).await),
            Some(MissReason::NoCache)
        );

        let skipped = prompt("not stored");
        let skipped_req = request(group, &skipped);
        let no_store = CacheControls {
            no_store: true,
            ..default
        };
        put(&cache, &p, &skipped_req, &no_store, &stored).await;
        assert_eq!(
            miss(&cache.lookup(&p, &skipped_req, &default).await),
            Some(MissReason::NotFound)
        );
        assert!(
            rig.raw_value(&key_of(rig.team_a, &skipped_req))
                .await
                .is_none()
        );

        let short = prompt("short ttl");
        let short_req = request(group, &short);
        let narrowed = CacheControls {
            ttl: secs(30),
            ..default
        };
        put(&cache, &p, &short_req, &narrowed, &stored).await;
        let narrowed_ms = rig.pttl_ms(&key_of(rig.team_a, &short_req)).await;
        assert!((20_000..=30_000).contains(&narrowed_ms), "{narrowed_ms}");

        let long = prompt("ttl above the group's");
        let long_req = request(group, &long);
        let widened = CacheControls {
            ttl: secs(100_000),
            ..default
        };
        put(&cache, &p, &long_req, &widened, &stored).await;
        let capped_ms = rig.pttl_ms(&key_of(rig.team_a, &long_req)).await;
        assert!((590_000..=600_000).contains(&capped_ms), "{capped_ms}");

        rig.clock.set_ms(T0_MS + 5_000);
        let young_enough = CacheControls {
            max_age: secs(10),
            ..default
        };
        assert!(matches!(
            cache.lookup(&p, &req, &young_enough).await,
            CacheDecision::Hit { .. }
        ));
        let too_old = CacheControls {
            max_age: secs(3),
            ..default
        };
        assert_eq!(
            miss(&cache.lookup(&p, &req, &too_old).await),
            Some(MissReason::TooOld)
        );
    })
    .await;
}

#[tokio::test]
async fn store_only_after_commit() {
    bounded(async {
        let rig = Rig::open("cache_after_commit").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let controls = CacheControls::default();
        let normalized = prompt("settlement fails");
        let req = request(group, &normalized);
        let stored = answer(group, group, deployment, &[group]);
        let key = key_of(rig.team_a, &req);

        let failed = cache
            .store_after_commit(&p, &req, &controls, &stored, async {
                Err::<SettleOutcome, &str>("ledger unavailable")
            })
            .await;
        assert_eq!(failed, Err("ledger unavailable"));
        assert_eq!(
            miss(&cache.lookup(&p, &req, &controls).await),
            Some(MissReason::NotFound)
        );
        assert!(rig.raw_value(&key).await.is_none());

        let dropped = tokio::time::timeout(
            Duration::from_millis(50),
            cache.store_after_commit(
                &p,
                &req,
                &controls,
                &stored,
                std::future::pending::<Result<SettleOutcome, ()>>(),
            ),
        )
        .await;
        assert!(dropped.is_err());
        assert!(rig.raw_value(&key).await.is_none());
        assert!(rig.l1.get(&key).await.unwrap().is_none());

        let already_final = SettleOutcome::Existing {
            state: BillingOpState::Settled,
            amount: Some(Money::ZERO),
        };
        let existing = cache
            .store_after_commit(&p, &req, &controls, &stored, async {
                Ok::<_, ()>(already_final)
            })
            .await;
        assert_eq!(existing, Ok(already_final));
        assert!(rig.raw_value(&key).await.is_none());
        assert!(rig.l1.get(&key).await.unwrap().is_none());

        let unfinished = CachedResponse {
            complete: false,
            ..stored.clone()
        };
        put(&cache, &p, &req, &controls, &unfinished).await;
        assert!(rig.raw_value(&key).await.is_none());
        assert!(rig.l1.get(&key).await.unwrap().is_none());

        let committed = cache
            .store_after_commit(&p, &req, &controls, &stored, async {
                Ok::<_, &str>(applied())
            })
            .await;
        assert_eq!(committed, Ok(applied()));
        assert!(matches!(
            cache.lookup(&p, &req, &controls).await,
            CacheDecision::Hit { .. }
        ));
    })
    .await;
}

#[tokio::test]
async fn result_affecting_controls_do_not_share_entries() {
    bounded(async {
        let rig = Rig::open("cache_controls_keyed").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let controls = CacheControls::default();
        let body = prompt("same body");
        let plain = request(group, &body);
        let plain_answer = answer(group, group, deployment, &[group]);
        put(&cache, &p, &plain, &controls, &plain_answer).await;

        let dropping = KeyedControls {
            drop: vec!["tools".to_owned()],
            ..KeyedControls::default()
        };
        let variant = with_controls(group, &body, &dropping);
        assert_eq!(
            miss(&cache.lookup(&p, &variant, &controls).await),
            Some(MissReason::NotFound)
        );
        let variant_answer = CachedResponse {
            body: json!("variant"),
            ..plain_answer.clone()
        };
        put(&cache, &p, &variant, &controls, &variant_answer).await;

        for (req, expected) in [(&plain, &plain_answer), (&variant, &variant_answer)] {
            match cache.lookup(&p, req, &controls).await {
                CacheDecision::Hit { entry, .. } => assert_eq!(*entry, *expected),
                other => panic!("expected a hit, got {other:?}"),
            }
        }
    })
    .await;
}

#[tokio::test]
async fn entries_of_different_router_groups_never_mix_and_the_entry_records_its_router_group() {
    bounded(async {
        let rig = Rig::open("cache_router_group_keyed").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let controls = CacheControls::default();
        let body = prompt("same body");
        let first_router = ModelGroupId::new(Ulid::new());
        let second_router = ModelGroupId::new(Ulid::new());
        let routed = |router: ModelGroupId| KeyedControls {
            router_group: Some(router),
            ..KeyedControls::default()
        };
        let first_controls = routed(first_router);
        let second_controls = routed(second_router);
        let by_first = with_controls(group, &body, &first_controls);
        let by_second = with_controls(group, &body, &second_controls);
        let direct = request(group, &body);
        let mut first_answer = answer(group, group, deployment, &[group]);
        first_answer.provenance.router_group = Some(first_router);
        put(&cache, &p, &by_first, &controls, &first_answer).await;

        assert_eq!(
            miss(&cache.lookup(&p, &by_second, &controls).await),
            Some(MissReason::NotFound)
        );
        assert_eq!(
            miss(&cache.lookup(&p, &direct, &controls).await),
            Some(MissReason::NotFound)
        );
        match cache.lookup(&p, &by_first, &controls).await {
            CacheDecision::Hit { entry, .. } => {
                assert_eq!(entry.provenance.router_group, Some(first_router));
            }
            other => panic!("expected a hit, got {other:?}"),
        }
    })
    .await;
}

#[tokio::test]
async fn pinned_deployment_region_and_tags_are_rechecked_on_hit() {
    bounded(async {
        let rig = Rig::open("cache_pins").await;
        let mut world = rig.world();
        let group = world.group("gpt", RoutingPolicy::default());
        set_cache(&mut world, group, true);
        let d1 = world.deployment_with(group, "openai", |row| {
            row.region = Some("us".to_owned());
            row.tags = vec!["a".to_owned()];
        });
        let d2 = world.deployment_with(group, "openai", |row| {
            row.region = Some("eu".to_owned());
            row.tags = vec!["b".to_owned()];
        });
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let controls = CacheControls::default();
        let from_d1 = answer(group, group, d1, &[group]);

        let pinned = |edit: &dyn Fn(&mut KeyedControls)| {
            let mut pins = KeyedControls::default();
            edit(&mut pins);
            pins
        };
        let cases = [
            (pinned(&|c| c.deployment_id = Some(d2)), false),
            (pinned(&|c| c.region = Some("eu".to_owned())), false),
            (pinned(&|c| c.tags = vec!["b".to_owned()]), false),
            (pinned(&|c| c.deployment_id = Some(d1)), true),
            (pinned(&|c| c.region = Some("us".to_owned())), true),
            (
                pinned(&|c| c.tags = vec!["x".to_owned(), "a".to_owned()]),
                true,
            ),
        ];
        for (i, (pins, serves)) in cases.iter().enumerate() {
            let body = prompt(&format!("pinned {i}"));
            let req = with_controls(group, &body, pins);
            put(&cache, &p, &req, &controls, &from_d1).await;
            match cache.lookup(&p, &req, &controls).await {
                CacheDecision::Hit { provider, .. } => {
                    assert!(*serves, "case {i} was served from the wrong deployment");
                    assert_eq!(provider, "openai");
                }
                CacheDecision::Miss(reason) => {
                    assert!(!*serves, "case {i}: {reason:?}");
                    assert_eq!(reason, MissReason::Unauthorized, "case {i}");
                }
            }
        }
    })
    .await;
}

#[tokio::test]
async fn unusable_stored_entries_are_misses() {
    bounded(async {
        let rig = Rig::open("cache_unusable").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let (other, _) = caching_group(&mut world, "other");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let controls = CacheControls::default();

        let wrong_group = prompt("entry of another group");
        let req = request(group, &wrong_group);
        put(
            &cache,
            &p,
            &req,
            &controls,
            &answer(other, group, deployment, &[other, group]),
        )
        .await;
        assert_eq!(
            miss(&cache.lookup(&p, &req, &controls).await),
            Some(MissReason::NoProvenance)
        );

        let no_served = prompt("served group missing from the path");
        let req = request(group, &no_served);
        put(
            &cache,
            &p,
            &req,
            &controls,
            &answer(group, other, deployment, &[group]),
        )
        .await;
        assert_eq!(
            miss(&cache.lookup(&p, &req, &controls).await),
            Some(MissReason::NoProvenance)
        );

        let garbage_l1 = prompt("garbage in L1");
        let req = request(group, &garbage_l1);
        rig.l1
            .put(
                &key_of(rig.team_a, &req),
                CacheEntry {
                    payload: bytes::Bytes::from_static(b"not json"),
                    stored_at_ms: u64::try_from(T0_MS).unwrap(),
                    ttl_s: NonZeroU32::new(60).unwrap(),
                },
            )
            .await
            .unwrap();
        assert_eq!(
            miss(&cache.lookup(&p, &req, &controls).await),
            Some(MissReason::Corrupt)
        );

        let garbage_l2 = prompt("garbage in L2");
        let req = request(group, &garbage_l2);
        let mut conn = rig.redis.connection().await.unwrap();
        redis::cmd("SET")
            .arg(rig.raw_key(&key_of(rig.team_a, &req)))
            .arg(&b"abc"[..])
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
        assert_eq!(
            miss(
                &rig.cold_cache(&world)
                    .await
                    .lookup(&p, &req, &controls)
                    .await
            ),
            Some(MissReason::Corrupt)
        );
    })
    .await;
}

#[tokio::test]
async fn l2_hit_is_promoted_with_the_lifetime_it_has_left() {
    bounded(async {
        let rig = Rig::open("cache_promotion").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let cache = rig.cache(&world).await;
        let body = prompt("promoted");
        let req = request(group, &body);
        let short = CacheControls {
            ttl: NonZeroU32::new(3),
            ..CacheControls::default()
        };
        put(
            &cache,
            &p,
            &req,
            &short,
            &answer(group, group, deployment, &[group]),
        )
        .await;

        tokio::time::sleep(Duration::from_millis(1300)).await;
        let (cold, l1) = rig.cold_cache_with_l1(&world).await;
        let read = cold.lookup(&p, &req, &CacheControls::default()).await;
        assert!(matches!(read, CacheDecision::Hit { .. }));
        let promoted = l1.get(&key_of(rig.team_a, &req)).await.unwrap().unwrap();
        assert!(promoted.ttl_s.get() <= 2, "{}", promoted.ttl_s);
        assert_eq!(promoted.stored_at_ms, u64::try_from(T0_MS).unwrap());
    })
    .await;
}

fn pricing_for<'a>(
    entry: &'a litellm_domain::cost::catalog::CatalogEntry,
    price_version: litellm_domain::cost::version::PriceVersion,
) -> Pricing<'a> {
    Pricing {
        prices: &entry.lowered.prices,
        adjustments: &entry.lowered.adjustments,
        ctx: PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version,
        },
    }
}

#[test]
fn cache_hit_settlement_accepts_only_cache_hit_model_calls() {
    let entry = gpt4o();
    let version = litellm_domain::cost::version::PriceVersion {
        catalog: litellm_domain::ids::CatalogVersionId::new(Ulid::new()),
        overrides: litellm_domain::cost::version::OverridesRevision(0),
    };
    let pricing = pricing_for(&entry, version);
    let op = litellm_domain::ids::OperationId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let llm = |cache_hit| UsageDetail::Llm {
        requested_group: group,
        served_group: group,
        deployment: DeploymentId::new(Ulid::new()),
        provider: "openai".to_owned(),
        captured_model: None,
        usage: Usage::default(),
        cache_hit,
    };
    assert!(settle_item_cache_hit(op, llm(true), &pricing).is_ok());
    assert!(matches!(
        settle_item_cache_hit(op, llm(false), &pricing),
        Err(BillingError::InvalidBatch(_))
    ));
    let operation = UsageDetail::Operation {
        resource: litellm_domain::resource::ResourceRef::ModelGroup(group),
        deployment: None,
        provider: None,
    };
    assert!(matches!(
        settle_item_cache_hit(op, operation, &pricing),
        Err(BillingError::InvalidBatch(_))
    ));
}

#[tokio::test]
async fn ordinary_llm_settlement_records_groups_without_cache_hit() {
    bounded(async {
        let l = Ledger::open("cache_ordinary_settle", 2).await;
        let admitted = l
            .repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("1.00"))], "0.40"))
            .await
            .unwrap()
            .ops[0]
            .clone();
        let lease = l
            .repo
            .dispatch(&[admitted.id], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let item = settlement(
            &l,
            admitted.id,
            money("0.10"),
            SettlementBasis::Authoritative,
        );
        settle_item(&l, Some(lease), item).await.unwrap();
        let event = sqlx::query!(
            "SELECT cache_hit, requested_group_id, served_group_id
               FROM spend_events WHERE operation_id = $1",
            to_uuid(admitted.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert!(!event.cache_hit);
        assert_eq!(event.requested_group_id, Some(to_uuid(l.group.ulid())));
        assert_eq!(event.served_group_id, Some(to_uuid(l.group.ulid())));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn hit_settles_zero_cost_operation() {
    bounded(async {
        let l = Ledger::open("cache_hit_settle", 2).await;
        let admitted = l
            .repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("1.00"))], "0.40"))
            .await
            .unwrap()
            .ops[0]
            .clone();
        assert_eq!(l.reserved(ScopeKind::Team).await, money("0.40").amount());

        let requested = l.group;
        let served = ModelGroupId::new(Ulid::new());
        let origin = DeploymentId::new(Ulid::new());
        let hit = answer(requested, served, origin, &[requested, served]);
        let entry = gpt4o();
        let mut pricing = pricing_for(&entry, l.price);
        pricing.ctx.at = admitted.event_at;
        let item = hit.settle_item(admitted.id, "openai", &pricing).unwrap();

        let outcome = settle_item(&l, None, item).await.unwrap();
        assert_eq!(outcome, applied());
        let event = sqlx::query!(
            "SELECT cache_hit, cost, settlement_basis, requested_group_id, served_group_id
               FROM spend_events WHERE operation_id = $1",
            to_uuid(admitted.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert!(event.cache_hit);
        assert_eq!(event.cost, money("0").amount());
        assert_eq!(event.settlement_basis.as_deref(), Some("proven_zero"));
        assert_eq!(event.requested_group_id, Some(to_uuid(requested.ulid())));
        assert_eq!(event.served_group_id, Some(to_uuid(served.ulid())));
        assert_eq!(l.reserved(ScopeKind::Team).await, money("0").amount());
        l.close().await;
    })
    .await;
}

#[test]
fn debug_of_a_cached_response_hides_the_body() {
    let group = ModelGroupId::new(Ulid::new());
    let shown = format!(
        "{:?}",
        answer(group, group, DeploymentId::new(Ulid::new()), &[group])
    );
    assert!(shown.contains("complete"));
    assert!(!shown.contains(SECRET_ANSWER));
}

#[test]
fn every_protocol_and_body_shape_has_its_own_key() {
    let team = TeamId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let body = prompt("one body");
    let digests: std::collections::BTreeSet<[u8; 32]> = Protocol::ALL
        .into_iter()
        .map(|protocol| {
            let req = CacheRequest {
                protocol,
                ..request(group, &body)
            };
            cache_key(team, &req).digest
        })
        .collect();
    assert_eq!(digests.len(), Protocol::ALL.len());

    let shapes = [json!(["a", "b"]), json!("a"), json!(7), json!(null)];
    let keyed: std::collections::BTreeSet<[u8; 32]> = shapes
        .iter()
        .map(|shape| cache_key(team, &request(group, shape)).digest)
        .collect();
    assert_eq!(keyed.len(), shapes.len());
}

fn limits(org: Option<u64>, team: Option<u64>) -> RetentionLimits {
    RetentionLimits {
        org: org.map(Duration::from_secs),
        team: team.map(Duration::from_secs),
    }
}

struct Retention {
    limits: Result<RetentionLimits, RetentionError>,
    asked: std::sync::atomic::AtomicUsize,
}

impl Retention {
    fn of(limits: Result<RetentionLimits, RetentionError>) -> Arc<Retention> {
        Arc::new(Retention {
            limits,
            asked: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn asked(&self) -> usize {
        self.asked.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl RetentionSource for Retention {
    fn limits<'a>(
        &'a self,
        _org: OrgId,
        _team: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let limits = self.limits.clone();
        Box::pin(async move { limits })
    }
}

struct NoLimits;

impl RetentionSource for NoLimits {
    fn limits<'a>(
        &'a self,
        _org: OrgId,
        _team: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        Box::pin(async { Ok(RetentionLimits::default()) })
    }
}

struct NeverAsked;

impl RetentionSource for NeverAsked {
    fn limits<'a>(
        &'a self,
        _org: OrgId,
        _team: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        panic!("the read path must not ask for retention limits")
    }
}

#[test]
fn the_cache_ttl_is_the_shortest_of_the_configured_ttl_and_the_retention_limits() {
    let configured = Duration::from_secs(600);
    let ttl = |org, team| cache_ttl(configured, &limits(org, team));
    assert_eq!(
        ttl(None, None),
        Some(configured),
        "no limit does not narrow"
    );
    assert_eq!(ttl(Some(300), None), Some(Duration::from_secs(300)));
    assert_eq!(ttl(None, Some(200)), Some(Duration::from_secs(200)));
    assert_eq!(ttl(Some(300), Some(100)), Some(Duration::from_secs(100)));
    assert_eq!(ttl(Some(100), Some(300)), Some(Duration::from_secs(100)));
    assert_eq!(
        ttl(Some(900), Some(800)),
        Some(configured),
        "a longer limit does not widen"
    );
    assert_eq!(ttl(Some(0), None), None, "zero retention is no cache");
    assert_eq!(ttl(None, Some(0)), None);
    assert_eq!(ttl(Some(300), Some(0)), None);
    assert_eq!(cache_ttl(Duration::ZERO, &RetentionLimits::default()), None);
    let unbounded = RetentionLimits {
        org: Some(Duration::MAX),
        team: Some(Duration::MAX),
    };
    assert_eq!(cache_ttl(configured, &unbounded), Some(configured));
    assert_eq!(
        cache_ttl(Duration::MAX, &limits(None, Some(5))),
        Some(Duration::from_secs(5))
    );
}

#[tokio::test]
async fn retention_limits_shorten_the_entry_and_leave_other_entries_alone() {
    bounded(async {
        let rig = Rig::open("cache_retention_ttl").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let stored = answer(group, group, deployment, &[group]);
        let default = CacheControls::default();
        let secs = |n: u32| NonZeroU32::new(n);
        let ttl_ms = |source: Result<RetentionLimits, RetentionError>,
                      controls: CacheControls,
                      text: &'static str| {
            let (rig, world, p, stored) = (&rig, &world, &p, &stored);
            async move {
                let cache = rig.cache_with(world, Retention::of(source)).await;
                let body = prompt(text);
                let req = request(group, &body);
                put(&cache, p, &req, &controls, stored).await;
                rig.pttl_ms(&key_of(rig.team_a, &req)).await
            }
        };

        let org = ttl_ms(Ok(limits(Some(120), None)), default, "org").await;
        assert!((110_000..=120_000).contains(&org), "{org}");
        let team = ttl_ms(Ok(limits(Some(120), Some(60))), default, "team").await;
        assert!((50_000..=60_000).contains(&team), "{team}");
        let unlimited = ttl_ms(Ok(limits(None, None)), default, "none").await;
        assert!((590_000..=600_000).contains(&unlimited), "{unlimited}");
        let longer = ttl_ms(Ok(limits(Some(900), Some(900))), default, "longer").await;
        assert!((590_000..=600_000).contains(&longer), "{longer}");
        let shorter_request = CacheControls {
            ttl: secs(30),
            ..default
        };
        let own = ttl_ms(Ok(limits(Some(120), None)), shorter_request, "own").await;
        assert!((20_000..=30_000).contains(&own), "{own}");
    })
    .await;
}

#[tokio::test]
async fn a_retention_of_zero_or_unreadable_retention_writes_nothing() {
    bounded(async {
        let rig = Rig::open("cache_retention_zero").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let stored = answer(group, group, deployment, &[group]);
        let controls = CacheControls::default();
        let sources = [
            ("org zero", Ok(limits(Some(0), None))),
            ("team zero", Ok(limits(Some(300), Some(0)))),
            (
                "below a second",
                Ok(RetentionLimits {
                    org: Some(Duration::from_millis(900)),
                    team: None,
                }),
            ),
            ("unreadable", Err(RetentionError::Unavailable)),
        ];
        for (text, source) in sources {
            let source = Retention::of(source);
            let cache = rig
                .cache_with(&world, Arc::clone(&source) as Arc<dyn RetentionSource>)
                .await;
            let body = prompt(text);
            let req = request(group, &body);
            let key = key_of(rig.team_a, &req);
            put(&cache, &p, &req, &controls, &stored).await;
            assert_eq!(source.asked(), 1, "{text}");
            assert!(rig.raw_value(&key).await.is_none(), "{text}: L2");
            assert!(rig.l1.get(&key).await.unwrap().is_none(), "{text}: L1");
            assert_eq!(
                miss(&cache.lookup(&p, &req, &controls).await),
                Some(MissReason::NotFound),
                "{text}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn the_read_path_never_asks_for_retention_limits() {
    bounded(async {
        let rig = Rig::open("cache_retention_read").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let stored = answer(group, group, deployment, &[group]);
        let controls = CacheControls::default();
        let body = prompt("read only");
        let req = request(group, &body);
        let writer = rig
            .cache_with(&world, Retention::of(Ok(limits(Some(120), None))))
            .await;
        put(&writer, &p, &req, &controls, &stored).await;

        let reader = rig
            .build(
                &world,
                Arc::new(MemoryCache::new(1 << 20)),
                Arc::new(NeverAsked),
            )
            .await;
        assert!(matches!(
            reader.lookup(&p, &req, &controls).await,
            CacheDecision::Hit { .. }
        ));
        let absent = prompt("absent");
        assert_eq!(
            miss(&reader.lookup(&p, &request(group, &absent), &controls).await),
            Some(MissReason::NotFound)
        );
    })
    .await;
}

#[tokio::test]
async fn an_unfinished_response_is_dropped_before_retention_is_consulted() {
    bounded(async {
        let rig = Rig::open("cache_retention_unfinished").await;
        let mut world = rig.world();
        let (group, deployment) = caching_group(&mut world, "gpt");
        let p = world.principal();
        let source = Retention::of(Ok(RetentionLimits::default()));
        let cache = rig
            .cache_with(&world, Arc::clone(&source) as Arc<dyn RetentionSource>)
            .await;
        let unfinished = CachedResponse {
            complete: false,
            ..answer(group, group, deployment, &[group])
        };
        let body = prompt("continued stream");
        let req = request(group, &body);
        put(&cache, &p, &req, &CacheControls::default(), &unfinished).await;
        assert_eq!(source.asked(), 0);
        assert!(rig.raw_value(&key_of(rig.team_a, &req)).await.is_none());
        assert!(
            rig.l1
                .get(&key_of(rig.team_a, &req))
                .await
                .unwrap()
                .is_none()
        );
    })
    .await;
}
