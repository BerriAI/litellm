//! The authorized exact response cache over the real stack: Redis for L2, PostgreSQL for team
//! data keys and the ledger, a real key ring, and configuration published through the real
//! reloader (design §8.5, §11, A.3.13.2).

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_app::auth::Principal;
use litellm_app::billing::Pricing;
use litellm_app::cache::key::cache_key;
use litellm_app::cache::{
    CacheControls, CacheDecision, CacheProvenance, CacheRequest, CachedResponse, MissReason,
    ResponseCache,
};
use litellm_app::secrets::TeamSealer;
use litellm_domain::admission::scopes::AllowedModels;
use litellm_domain::billing::BillingOpState;
use litellm_domain::cache::CachePolicy;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::ids::{DeploymentId, ModelGroupId, TeamId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_domain::usage::Usage;
use litellm_infra_cache_memory::MemoryCache;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_redis::{KeySpace, RedisCache};
use litellm_infra_secrets::KeyRing;
use litellm_ports::billing::{BillingRepo, SettleOutcome};
use litellm_ports::cache::{CacheKey, CacheStore};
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
use crate::infra_postgres::billing::{Ledger, gpt4o, money, monthly, settle_item};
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
        self.build(world, Arc::clone(&self.l1)).await
    }

    /// A cache with the same L2 and an empty L1, as another instance would have.
    async fn cold_cache(&self, world: &World) -> TestCache {
        self.build(world, Arc::new(MemoryCache::new(1 << 20))).await
    }

    async fn build(&self, world: &World, l1: Arc<MemoryCache>) -> TestCache {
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

fn request(group: ModelGroupId, normalized: &Value) -> CacheRequest<'_> {
    CacheRequest {
        protocol: Protocol::Chat,
        group,
        captured: None,
        routing_version: 1,
        plugin_policy_version: 1,
        normalized,
        byok: false,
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
            provider: "openai".to_owned(),
            authorized_groups: path.to_vec(),
        },
        usage: Usage::default(),
        body: json!({"choices": [{"message": {"content": SECRET_ANSWER}}]}),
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
        .store_after_commit(p, req, controls, response, async { Ok::<(), ()>(()) })
        .await
        .unwrap();
}

fn key_of(team: TeamId, req: &CacheRequest<'_>) -> CacheKey {
    cache_key(
        team,
        req.protocol,
        req.group,
        req.captured,
        req.routing_version,
        req.plugin_policy_version,
        req.normalized,
    )
}

fn miss(decision: &CacheDecision) -> Option<MissReason> {
    match decision {
        CacheDecision::Miss(reason) => Some(*reason),
        CacheDecision::Hit { .. } => None,
    }
}

#[test]
fn key_ignores_stream_options_and_litellm() {
    let team = TeamId::new(Ulid::new());
    let group = ModelGroupId::new(Ulid::new());
    let key =
        |normalized: &Value| cache_key(team, Protocol::Chat, group, None, 1, 1, normalized).digest;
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

    let delivery = json!({
        "model": "m",
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "hi", "name": "n"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "litellm": {"cache": {"ttl": 5}},
        "user": "end-user-7",
    });
    assert_eq!(key(&base), key(&delivery));

    let changed = [
        json!({"model": "m", "temperature": 0.3, "messages": base["messages"]}),
        json!({"model": "m", "temperature": 0.2, "messages": [{"role": "user", "content": "hi!"}]}),
        json!({"model": "m", "temperature": 0.2, "messages": base["messages"], "plugin_user": "end-user-7"}),
    ];
    for other in &changed {
        assert_ne!(key(&base), key(other), "{other}");
    }

    let digest = |team, protocol, group, captured: Option<&str>, routing, plugins| {
        cache_key(team, protocol, group, captured, routing, plugins, &base).digest
    };
    let reference = digest(team, Protocol::Chat, group, None, 1, 1);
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

        let first = prompt("stored normally");
        let plain = request(group, &first);
        put(
            &cache,
            &p,
            &plain,
            &controls,
            &answer(group, group, deployment, &[group]),
        )
        .await;
        let own_credentials = CacheRequest {
            byok: true,
            ..plain
        };
        let read = cache.lookup(&p, &own_credentials, &controls).await;
        assert_eq!(miss(&read), Some(MissReason::Byok));

        let second = prompt("byok only");
        let byok = CacheRequest {
            byok: true,
            ..request(group, &second)
        };
        put(
            &cache,
            &p,
            &byok,
            &controls,
            &answer(group, group, deployment, &[group]),
        )
        .await;
        let not_byok = request(group, &second);
        let seen = cache.lookup(&p, &not_byok, &controls).await;
        assert_eq!(miss(&seen), Some(MissReason::NotFound));
        assert!(
            rig.raw_value(&key_of(rig.team_a, &not_byok))
                .await
                .is_none()
        );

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
        assert!(
            rig.raw_value(&key_of(rig.team_a, &uncached))
                .await
                .is_none()
        );
        assert!(
            rig.l1
                .get(&key_of(rig.team_a, &uncached))
                .await
                .unwrap()
                .is_none()
        );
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

        let failed = cache
            .store_after_commit(&p, &req, &controls, &stored, async {
                Err::<(), &str>("ledger unavailable")
            })
            .await;
        assert_eq!(failed, Err("ledger unavailable"));
        assert_eq!(
            miss(&cache.lookup(&p, &req, &controls).await),
            Some(MissReason::NotFound)
        );
        assert!(rig.raw_value(&key_of(rig.team_a, &req)).await.is_none());

        let committed = cache
            .store_after_commit(&p, &req, &controls, &stored, async { Ok::<u8, &str>(7) })
            .await;
        assert_eq!(committed, Ok(7));
        assert!(matches!(
            cache.lookup(&p, &req, &controls).await,
            CacheDecision::Hit { .. }
        ));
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
        let item = hit
            .settle_item(
                admitted.id,
                &Pricing {
                    prices: &entry.lowered.prices,
                    adjustments: &entry.lowered.adjustments,
                    ctx: PricingContext {
                        at: admitted.event_at,
                        explicit_cache: false,
                        price_version: l.price,
                    },
                },
            )
            .unwrap();

        let outcome = settle_item(&l, None, item).await.unwrap();
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: Money::ZERO
            }
        );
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
