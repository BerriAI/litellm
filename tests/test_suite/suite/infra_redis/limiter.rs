//! `RedisLimiter` (per-scope Lua, compensation, settlement, permits; plan Task 17) and the
//! in-process degraded counters of `LocalLimiter` (D34), on the shared Redis under the case prefix.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr};
use std::time::{Duration, Instant};

use litellm_app::admission::degrade::LocalLimiter;
use litellm_domain::admission::priority::class_limit;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::keys::KeyPrefix;
use litellm_domain::limits::{Enforce, LimitScope, RateLimits, ScopeKind, TpmBasis};
use litellm_domain::ratelimit::{
    self, InputTokens, LimitCheck, RetryAfter, SettleTarget, SlidingCounts, WindowSpec,
};
use litellm_domain::resource::ResourceRef;
use litellm_infra_redis::keys::hash_tag;
use litellm_infra_redis::limiter::keys::{
    ScopeKeys, auth_failure_key, iterations_key, pressure_key,
};
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisConfig, RedisLimiter, RedisMode, RedisStatus,
};
use litellm_ports::limits::{
    AdmitOutcome, AdmitRequest, AuthFailureScope, ConcurrencyLimiter, LimitKind, LimiterError,
    PriorityCheck, RateLimiter, ScopeGrant, ScopeRequest,
};
use litellm_test_suite::env::TestEnv;
use litellm_test_suite::redis::{TestRedis, kill_client};
use litellm_util::secret::SecretValue;
use redis::aio::MultiplexedConnection;
use rust_decimal::Decimal;
use tokio::sync::watch;
use ulid::Ulid;

const MINUTE: WindowSpec = WindowSpec::MINUTE;
pub(super) const WINDOW_MS: u64 = 60_000;
pub(super) const PERMIT_TTL: Duration = Duration::from_secs(30);

/// A client whose production key prefix is the case prefix, once it is up.
pub(crate) async fn connect(t: &TestRedis) -> RedisClient {
    let url = TestEnv::get().unwrap().redis_url.clone();
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(url),
    });
    cfg.key_prefix = t.prefix().to_owned();
    let client = RedisClient::connect_lazy(cfg);
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.status() != RedisStatus::Up {
        assert!(Instant::now() < deadline, "client never came up");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    client
}

pub(super) async fn limiter(t: &TestRedis, permit_ttl: Duration) -> RedisLimiter {
    RedisLimiter::new(connect(t).await, KeySpace::new(t.prefix()), permit_ttl)
}

/// Redis `TIME` in milliseconds.
pub(super) async fn redis_now_ms(conn: &mut MultiplexedConnection) -> u64 {
    let (secs, micros): (u64, u64) = redis::cmd("TIME").query_async(conn).await.unwrap();
    secs * 1_000 + micros / 1_000
}

/// Sleeps until the Redis clock is `from..until` ms into a minute window.
pub(super) async fn wait_until_elapsed(conn: &mut MultiplexedConnection, from: u64, until: u64) {
    loop {
        let elapsed = redis_now_ms(conn).await % WINDOW_MS;
        if (from..until).contains(&elapsed) {
            return;
        }
        let wait = (from + WINDOW_MS - elapsed) % WINDOW_MS;
        tokio::time::sleep(Duration::from_millis(wait.max(1))).await;
    }
}

/// Keeps a case that compares Redis state before and after from straddling a window boundary.
pub(super) async fn away_from_window_end(conn: &mut MultiplexedConnection) {
    wait_until_elapsed(conn, 0, 50_000).await;
}

pub(super) fn key_scope(id: &str) -> LimitScope {
    LimitScope::owner(ScopeKind::Key, id)
}

pub(super) fn rates(
    rpm: Option<u64>,
    tpm: Option<u64>,
    tpd: Option<u64>,
    conc: Option<u32>,
) -> RateLimits {
    RateLimits {
        rpm,
        tpm,
        tpd,
        max_concurrency: conc,
        ..RateLimits::default()
    }
}

pub(super) fn scope_req(
    scope: LimitScope,
    limits: RateLimits,
    tpm_cost: u64,
    take_permit: bool,
) -> ScopeRequest {
    ScopeRequest {
        scope,
        limits,
        rpm_cost: 1,
        tpm_cost,
        take_permit,
        priority: None,
    }
}

pub(super) fn request(scopes: Vec<ScopeRequest>) -> AdmitRequest {
    AdmitRequest {
        request_token: Ulid::new().to_string(),
        scopes,
        precheck_only: false,
        upstream_pressure: false,
    }
}

pub(super) fn granted(outcome: AdmitOutcome) -> Vec<ScopeGrant> {
    match outcome {
        AdmitOutcome::Admitted(grants) => grants,
        other => panic!("expected an admission, got {other:?}"),
    }
}

/// `(w, cur, prev)` of a windowed counter hash.
pub(super) async fn window(conn: &mut MultiplexedConnection, key: &str) -> (Option<u64>, u64, u64) {
    let fields: Vec<Option<u64>> = redis::cmd("HMGET")
        .arg(key)
        .arg("w")
        .arg("cur")
        .arg("prev")
        .query_async(conn)
        .await
        .unwrap();
    (fields[0], fields[1].unwrap_or(0), fields[2].unwrap_or(0))
}

pub(super) async fn exists(conn: &mut MultiplexedConnection, key: &str) -> bool {
    redis::cmd("EXISTS")
        .arg(key)
        .query_async::<i64>(conn)
        .await
        .unwrap()
        == 1
}

async fn hash_all(conn: &mut MultiplexedConnection, key: &str) -> BTreeMap<String, String> {
    redis::cmd("HGETALL")
        .arg(key)
        .query_async(conn)
        .await
        .unwrap()
}

pub(super) async fn get_u64(conn: &mut MultiplexedConnection, key: &str) -> Option<u64> {
    redis::cmd("GET").arg(key).query_async(conn).await.unwrap()
}

pub(super) async fn permits(conn: &mut MultiplexedConnection, key: &str) -> Vec<(String, f64)> {
    redis::cmd("ZRANGE")
        .arg(key)
        .arg(0)
        .arg(-1)
        .arg("WITHSCORES")
        .query_async(conn)
        .await
        .unwrap()
}

pub(super) fn utc_day(ms: u64) -> jiff::civil::Date {
    jiff::Timestamp::from_millisecond(i64::try_from(ms).unwrap())
        .unwrap()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date()
}

#[tokio::test]
async fn rpm_sliding_window_matches_d_w1() {
    let t = TestRedis::new("limiter_d_w1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let limits = rates(Some(10), None, None, None);
    let one = || request(vec![scope_req(key_scope("k1"), limits, 0, false)]);

    // Second 59 of window 0.
    wait_until_elapsed(&mut raw, 59_000, 59_400).await;
    let first_window = redis_now_ms(&mut raw).await / WINDOW_MS;
    for _ in 0..10 {
        granted(limiter.admit(&one()).await.unwrap());
    }
    // Second 1 of window 1.
    wait_until_elapsed(&mut raw, 1_000, 1_400).await;
    let before = redis_now_ms(&mut raw).await;
    let outcome = limiter.admit(&one()).await.unwrap();
    let after = redis_now_ms(&mut raw).await;
    assert_eq!(before / WINDOW_MS, first_window + 1);
    assert_eq!(after / WINDOW_MS, first_window + 1);

    let expected = |now: u64| {
        let counts = SlidingCounts {
            previous: 10,
            current: 0,
            elapsed_in_current_ms: now % WINDOW_MS,
        };
        match ratelimit::check(10, 1, MINUTE, counts) {
            LimitCheck::Rejected { retry_after_ms } => {
                retry_after_ms.map(RetryAfter::from_millis_ceil)
            }
            other => panic!("domain admits D-W1: {other:?}"),
        }
    };
    assert_eq!(expected(before), expected(after));
    assert_eq!(
        outcome,
        AdmitOutcome::Rejected {
            scope: key_scope("k1"),
            kind: LimitKind::Requests,
            retry_after: expected(before),
            limit_is_zero: false,
            compensated: true,
        }
    );
    assert_eq!(expected(before), Some(RetryAfter { secs: 5 }));
}

#[tokio::test]
async fn tpm_reserves_input_plus_capped_output() {
    let t = TestRedis::new("limiter_d_t1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let tokens = ratelimit::reserved_tokens(
        TpmBasis::Total,
        false,
        InputTokens {
            uncached: 900,
            cache_read: 0,
        },
        500,
        1,
    )
    .unwrap();
    assert_eq!(tokens, 1_400);

    let limits = rates(Some(100), Some(1_000), None, None);
    let outcome = limiter
        .admit(&request(vec![scope_req(
            key_scope("k1"),
            limits,
            tokens,
            false,
        )]))
        .await
        .unwrap();

    assert_eq!(
        outcome,
        AdmitOutcome::Rejected {
            scope: key_scope("k1"),
            kind: LimitKind::Tokens,
            retry_after: None,
            limit_is_zero: false,
            compensated: true,
        }
    );
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    assert!(
        !exists(&mut raw, &keys.rpm).await,
        "a rejected scope wrote rpm"
    );
    assert!(
        !exists(&mut raw, &keys.tpm).await,
        "a rejected scope wrote tpm"
    );
}

#[tokio::test]
async fn cross_scope_failure_compensates() {
    let t = TestRedis::new("limiter_d_c2").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let team_scope = LimitScope::owner(ScopeKind::Team, "t1");
    let key = scope_req(
        key_scope("k1"),
        rates(Some(100), Some(10_000), Some(100_000), Some(5)),
        10,
        true,
    );
    let team = scope_req(
        team_scope.clone(),
        rates(Some(1), None, None, None),
        10,
        false,
    );
    away_from_window_end(&mut raw).await;
    let first = granted(
        limiter
            .admit(&request(vec![key.clone(), team.clone()]))
            .await
            .unwrap(),
    );
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let tpd = keys.tpd(first[0].day);
    let snapshot = (
        hash_all(&mut raw, &keys.rpm).await,
        hash_all(&mut raw, &keys.tpm).await,
        get_u64(&mut raw, &tpd).await,
        permits(&mut raw, &keys.conc).await,
    );
    assert_eq!(snapshot.0.get("cur").map(String::as_str), Some("1"));
    assert_eq!(snapshot.3.len(), 1);

    let outcome = limiter.admit(&request(vec![key, team])).await.unwrap();

    let AdmitOutcome::Rejected {
        scope,
        kind,
        limit_is_zero,
        compensated,
        ..
    } = outcome
    else {
        panic!("the full team scope admitted: {outcome:?}");
    };
    assert_eq!(
        (scope, kind, limit_is_zero, compensated),
        (team_scope, LimitKind::Requests, false, true)
    );
    let restored = (
        hash_all(&mut raw, &keys.rpm).await,
        hash_all(&mut raw, &keys.tpm).await,
        get_u64(&mut raw, &tpd).await,
        permits(&mut raw, &keys.conc).await,
    );
    assert_eq!(restored, snapshot);
}

#[tokio::test]
async fn limit_zero_is_flagged() {
    let t = TestRedis::new("limiter_d_z1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    for (limits, kind) in [
        (rates(Some(0), None, None, None), LimitKind::Requests),
        (rates(None, Some(0), None, None), LimitKind::Tokens),
        (rates(None, None, Some(0), None), LimitKind::DailyTokens),
        (rates(None, None, None, Some(0)), LimitKind::Concurrency),
    ] {
        let outcome = limiter
            .admit(&request(vec![scope_req(key_scope("k1"), limits, 1, true)]))
            .await
            .unwrap();
        assert_eq!(
            outcome,
            AdmitOutcome::Rejected {
                scope: key_scope("k1"),
                kind,
                retry_after: None,
                limit_is_zero: true,
                compensated: true,
            }
        );
    }
}

#[tokio::test]
async fn permit_ttl_and_token_checked_renew() {
    let t = TestRedis::new("limiter_d_c1").unwrap();
    let limiter = limiter(&t, Duration::from_millis(1_500)).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let scopes = [key_scope("k1")];
    let one = || {
        request(vec![scope_req(
            key_scope("k1"),
            rates(None, None, None, Some(2)),
            0,
            true,
        )])
    };
    let (r1, r2, r3) = (one(), one(), one());

    assert!(granted(limiter.admit(&r1).await.unwrap())[0].permit);
    assert!(granted(limiter.admit(&r2).await.unwrap())[0].permit);
    assert_eq!(
        limiter.admit(&r3).await.unwrap(),
        AdmitOutcome::Rejected {
            scope: key_scope("k1"),
            kind: LimitKind::Concurrency,
            retry_after: None,
            limit_is_zero: false,
            compensated: true,
        }
    );

    let ttl = Duration::from_secs(3);
    assert_eq!(limiter.renew(&scopes, "not-a-token", ttl).await.unwrap(), 0);
    let held = permits(&mut raw, &keys.conc).await;
    assert_eq!(held.len(), 2, "a foreign token renewed or added a permit");
    let score = |held: &[(String, f64)], token: &str| {
        held.iter()
            .find(|(member, _)| member == token)
            .map(|(_, score)| *score)
    };
    let before = score(&held, &r1.request_token).unwrap();
    assert_eq!(
        limiter
            .renew(&scopes, &r1.request_token, ttl)
            .await
            .unwrap(),
        1
    );
    let after = score(&permits(&mut raw, &keys.conc).await, &r1.request_token).unwrap();
    assert!(after > before, "renew did not extend: {before} -> {after}");

    // r2 is never renewed: once its TTL passes, its slot frees up for r3.
    tokio::time::sleep(Duration::from_millis(1_800)).await;
    assert!(granted(limiter.admit(&r3).await.unwrap())[0].permit);

    limiter.release(&scopes, &r1.request_token).await.unwrap();
    let left: Vec<String> = permits(&mut raw, &keys.conc)
        .await
        .into_iter()
        .map(|(member, _)| member)
        .collect();
    assert_eq!(left, vec![r3.request_token.clone()]);
}

#[tokio::test]
async fn settle_adjusts_reservation_window() {
    let t = TestRedis::new("limiter_settle").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let limits = rates(None, Some(100_000), Some(1_000_000), None);
    away_from_window_end(&mut raw).await;

    let grants = granted(
        limiter
            .admit(&request(vec![scope_req(
                key_scope("k1"),
                limits,
                1_400,
                false,
            )]))
            .await
            .unwrap(),
    );
    assert_eq!(grants[0].reserved_tokens, 1_400);
    let reserved_window = grants[0].window_index;
    limiter.settle(&grants, 600).await.unwrap();
    let (w, cur, prev) = window(&mut raw, &keys.tpm).await;
    assert_eq!(
        (w, cur),
        (Some(reserved_window), 600),
        "same window: 1400 - 800"
    );
    assert_eq!(get_u64(&mut raw, &keys.tpd(grants[0].day)).await, Some(600));

    // The reservation window slid out two windows ago: only the under-estimate is charged now.
    let stale = ScopeGrant {
        window_index: reserved_window - 2,
        ..grants[0].clone()
    };
    assert_eq!(
        ratelimit::settle_delta(stale.window_index, reserved_window, 1_400, 2_000),
        Ok(SettleTarget::CurrentWindow { add: 600 })
    );
    limiter.settle(&[stale], 2_000).await.unwrap();
    assert_eq!(window(&mut raw, &keys.tpm).await, (w, 1_200, prev));
}

/// Settlement judges the reservation's window and day by Redis `TIME` (D-W2), like admission.
/// `RedisLimiter` has no clock seam (it must not take one), so an instance clock cannot be
/// skewed here; the case pins that the settled keys are those of the Redis-TIME window and day:
/// a reservation dated the previous UTC day charges its under-estimate to the Redis day's key
/// and leaves its own day's key alone.
#[tokio::test]
async fn settle_takes_window_and_day_from_redis_time() {
    let t = TestRedis::new("limiter_settle_time").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let limits = rates(None, Some(100_000), Some(1_000_000), None);
    away_from_window_end(&mut raw).await;
    let grants = granted(
        limiter
            .admit(&request(vec![scope_req(
                key_scope("k1"),
                limits,
                100,
                false,
            )]))
            .await
            .unwrap(),
    );
    let now = redis_now_ms(&mut raw).await;
    let (redis_window, redis_day) = (now / WINDOW_MS, utc_day(now));
    assert_eq!(
        (grants[0].window_index, grants[0].day),
        (redis_window, redis_day)
    );
    let yesterday = redis_day.yesterday().unwrap();
    let stale_day = ScopeGrant {
        day: yesterday,
        ..grants[0].clone()
    };
    assert_eq!(
        ratelimit::settle_daily(yesterday, redis_day, 100, 250),
        Ok(SettleTarget::CurrentWindow { add: 150 })
    );

    limiter.settle(&[stale_day], 250).await.unwrap();

    assert_eq!(
        window(&mut raw, &keys.tpm).await.1,
        250,
        "the Redis-TIME window was not the reservation window"
    );
    assert_eq!(
        get_u64(&mut raw, &keys.tpd(redis_day)).await,
        Some(100 + 150)
    );
    assert!(!exists(&mut raw, &keys.tpd(yesterday)).await);
}

#[tokio::test]
async fn tpd_uses_utc_day_key() {
    let t = TestRedis::new("limiter_tpd").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let before = utc_day(redis_now_ms(&mut raw).await);

    let grants = granted(
        limiter
            .admit(&request(vec![scope_req(
                key_scope("k1"),
                rates(None, None, Some(100_000), None),
                50,
                false,
            )]))
            .await
            .unwrap(),
    );
    let after = utc_day(redis_now_ms(&mut raw).await);

    let day = grants[0].day;
    assert!(
        day == before || day == after,
        "{day} is not the Redis UTC day"
    );
    let name = format!("{}", day.strftime("%Y-%m-%d"));
    let key = KeySpace::new(t.prefix()).scoped("rl", "key", "k1", &["tpd", &name]);
    assert_eq!(
        ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1")).tpd(day),
        key
    );
    assert_eq!(get_u64(&mut raw, &key).await, Some(50));
    let pttl: i64 = redis::cmd("PTTL")
        .arg(&key)
        .query_async(&mut raw)
        .await
        .unwrap();
    assert!(pttl > 0 && pttl <= 172_800_000, "pttl {pttl}");
}

#[tokio::test]
async fn priority_share_only_when_saturated() {
    let t = TestRedis::new("limiter_d_p").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let share = Decimal::new(2_174, 4);
    let priority = PriorityCheck {
        class: "default".to_owned(),
        share,
        saturation_threshold: Decimal::new(50, 2),
        capacity_rpm: None,
        capacity_tpm: Some(1_000),
    };
    let limits = rates(None, Some(1_000), None, None);
    let group = || {
        LimitScope::owner(
            ScopeKind::ModelGroup,
            ModelGroupId::new(Ulid::new()).to_string(),
        )
    };
    let call = |scope: &LimitScope, tokens: u64, priority: Option<PriorityCheck>| {
        request(vec![ScopeRequest {
            priority,
            ..scope_req(scope.clone(), limits, tokens, false)
        }])
    };
    away_from_window_end(&mut raw).await;

    // 400 / 1000 = 40 % < 50 %: shares are not enforced, the class may use the whole group.
    let quiet = group();
    granted(limiter.admit(&call(&quiet, 400, None)).await.unwrap());
    granted(
        limiter
            .admit(&call(&quiet, 600, Some(priority.clone())))
            .await
            .unwrap(),
    );

    // 600 / 1000 = 60 %: the default class is held to floor(1000 x 0.2174) = 217.
    let busy = group();
    granted(limiter.admit(&call(&busy, 600, None)).await.unwrap());
    let class_cap = class_limit(1_000, share);
    assert_eq!(class_cap, 217);
    let over = limiter
        .admit(&call(&busy, class_cap + 1, Some(priority.clone())))
        .await
        .unwrap();
    assert!(
        matches!(
            over,
            AdmitOutcome::Rejected {
                kind: LimitKind::PriorityShare,
                limit_is_zero: false,
                ..
            }
        ),
        "{over:?}"
    );
    granted(
        limiter
            .admit(&call(&busy, class_cap, Some(priority)))
            .await
            .unwrap(),
    );
}

#[tokio::test]
async fn keys_share_one_slot_per_scope() {
    let t = TestRedis::new("limiter_slots").unwrap();
    let ks = KeySpace::new(t.prefix());
    let p = t.prefix();
    let mg = ModelGroupId::new(Ulid::new());
    let day = jiff::civil::date(2026, 11, 1);
    let cases = [
        (key_scope("k1"), "key:k1".to_owned()),
        (
            LimitScope::owner(ScopeKind::Team, "t1"),
            "team:t1".to_owned(),
        ),
        (LimitScope::owner(ScopeKind::Tag, "g1"), "tag:g1".to_owned()),
        (
            LimitScope::owner(ScopeKind::ModelGroup, mg.to_string()),
            format!("mg:{mg}"),
        ),
        (
            key_scope("k1").with_resource(ResourceRef::ModelGroup(mg)),
            format!("key_mg:k1:{mg}"),
        ),
    ];
    for (scope, tag) in &cases {
        let keys = ScopeKeys::new(&ks, scope);
        assert_eq!(keys.rpm, format!("{p}rl:{{{tag}}}:rpm"));
        assert_eq!(keys.tpm, format!("{p}rl:{{{tag}}}:tpm"));
        assert_eq!(keys.conc, format!("{p}conc:{{{tag}}}"));
        assert_eq!(keys.tpd(day), format!("{p}rl:{{{tag}}}:tpd:2026-11-01"));
        assert_eq!(
            keys.class_rpm("high"),
            format!("{p}rl:{{{tag}}}:class:high:rpm")
        );
        assert_eq!(
            keys.class_tpm("high"),
            format!("{p}rl:{{{tag}}}:class:high:tpm")
        );
        for key in [
            keys.rpm.clone(),
            keys.tpm.clone(),
            keys.conc.clone(),
            keys.tpd(day),
            keys.class_rpm("high"),
            keys.class_tpm("high"),
        ] {
            assert_eq!(hash_tag(&key), Some(tag.as_str()), "{key}");
        }
    }
    let org = OrgId::new(Ulid::new());
    assert_eq!(
        iterations_key(&ks, org, "s1"),
        format!("{p}iter:{{{org}:s1}}")
    );
    let ip = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 7));
    assert_eq!(
        auth_failure_key(&ks, &AuthFailureScope::Ip(ip)),
        format!("{p}authfail:{{ip:10.0.0.7}}")
    );
    let prefix = KeyPrefix::parse("Ab12Cd34").unwrap();
    assert_eq!(
        auth_failure_key(&ks, &AuthFailureScope::KeyPrefix(prefix)),
        format!("{p}authfail_prefix:{{prefix:Ab12Cd34}}")
    );
    let deployment = DeploymentId::new(Ulid::new());
    assert_eq!(
        pressure_key(&ks, deployment),
        format!("{p}hs:{{deployment:{deployment}}}:fail")
    );

    // Every scope in one admission, the group with a priority class: no script is refused by
    // the cross-slot guard.
    let limiter = limiter(&t, PERMIT_TTL).await;
    let scopes = cases
        .iter()
        .map(|(scope, _)| ScopeRequest {
            priority: (scope.kind == ScopeKind::ModelGroup).then(|| PriorityCheck {
                class: "high".to_owned(),
                share: Decimal::new(5, 1),
                saturation_threshold: Decimal::new(5, 1),
                capacity_rpm: Some(100),
                capacity_tpm: Some(10_000),
            }),
            ..scope_req(
                scope.clone(),
                rates(Some(100), Some(10_000), Some(100_000), Some(5)),
                10,
                true,
            )
        })
        .collect();
    let grants = granted(limiter.admit(&request(scopes)).await.unwrap());
    assert_eq!(grants.len(), cases.len());
}

#[tokio::test]
async fn redis_down_fails_closed_by_default() {
    let t = TestRedis::new("limiter_down").unwrap();
    let client = connect(&t).await;
    let limiter = RedisLimiter::new(client.clone(), KeySpace::new(t.prefix()), PERMIT_TTL);
    let id = client.connection_id().await.unwrap();
    kill_client(&t, id).await.unwrap();

    let outcome = limiter
        .admit(&request(vec![scope_req(
            key_scope("k1"),
            rates(Some(10), None, None, Some(2)),
            0,
            true,
        )]))
        .await;

    assert_eq!(outcome, Err(LimiterError::Unavailable));
}

#[tokio::test]
async fn fail_open_uses_domain_share() {
    let (_live, instances) = watch::channel(4_u32);
    let local = LocalLimiter::new(instances);
    let limits = rates(Some(10), None, None, None);
    let share = 10_u64.div_ceil(4);
    assert_eq!(share, 3);

    let mut admitted = 0;
    let rejected = loop {
        match local.admit(&request(vec![scope_req(key_scope("k1"), limits, 0, false)])) {
            AdmitOutcome::Admitted(grants) => {
                assert!(
                    !grants[0].permit,
                    "degraded admission never grants a permit"
                );
                admitted += 1;
            }
            rejected => break rejected,
        }
        assert!(admitted <= 10, "the per-instance share is never enforced");
    };

    assert_eq!(admitted, share);
    assert!(
        matches!(
            rejected,
            AdmitOutcome::Rejected {
                kind: LimitKind::Requests,
                limit_is_zero: false,
                ..
            }
        ),
        "{rejected:?}"
    );
}

#[tokio::test]
async fn on_upstream_pressure_counts_without_enforcing() {
    let t = TestRedis::new("limiter_d39").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let limits = RateLimits {
        enforce: Enforce::OnUpstreamPressure,
        ..rates(Some(1), None, None, None)
    };
    let call = |pressure: bool| AdmitRequest {
        upstream_pressure: pressure,
        ..request(vec![scope_req(key_scope("k1"), limits, 0, false)])
    };
    away_from_window_end(&mut raw).await;

    granted(limiter.admit(&call(false)).await.unwrap());
    granted(limiter.admit(&call(false)).await.unwrap());
    let keys = ScopeKeys::new(&ks, &key_scope("k1"));
    assert_eq!(window(&mut raw, &keys.rpm).await.1, 2, "still counted");
    assert!(matches!(
        limiter.admit(&call(true)).await.unwrap(),
        AdmitOutcome::Rejected {
            kind: LimitKind::Requests,
            ..
        }
    ));

    // The signal: at least one upstream failure per minute in `hs:{deployment}`.
    let deployment = DeploymentId::new(Ulid::new());
    assert!(!limiter.upstream_pressure(deployment).await.unwrap());
    let now_window = redis_now_ms(&mut raw).await / WINDOW_MS;
    redis::cmd("HSET")
        .arg(pressure_key(&ks, deployment))
        .arg("w")
        .arg(now_window)
        .arg("cur")
        .arg(1)
        .arg("prev")
        .arg(0)
        .query_async::<i64>(&mut raw)
        .await
        .unwrap();
    assert!(limiter.upstream_pressure(deployment).await.unwrap());
}

#[tokio::test]
async fn auth_failures_and_iterations_use_their_own_counters() {
    let t = TestRedis::new("limiter_counters").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    away_from_window_end(&mut raw).await;

    let ip = AuthFailureScope::Ip(IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_eq!(
        limiter.hit_counter(&ip, 2).await.unwrap(),
        LimitCheck::Admit
    );
    assert_eq!(
        limiter.hit_counter(&ip, 2).await.unwrap(),
        LimitCheck::Admit
    );
    assert!(matches!(
        limiter.hit_counter(&ip, 2).await.unwrap(),
        LimitCheck::Rejected {
            retry_after_ms: Some(_)
        }
    ));
    assert_eq!(window(&mut raw, &auth_failure_key(&ks, &ip)).await.1, 2);
    assert_eq!(
        limiter.hit_counter(&ip, 0).await.unwrap(),
        LimitCheck::LimitIsZero
    );

    // D-I1: one session id in two organizations counts separately.
    let (a, b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    for _ in 0..3 {
        assert_eq!(
            limiter.incr_iterations(a, "s1", 3).await.unwrap(),
            LimitCheck::Admit
        );
    }
    assert_eq!(
        limiter.incr_iterations(a, "s1", 3).await.unwrap(),
        LimitCheck::Rejected {
            retry_after_ms: None
        }
    );
    assert_eq!(
        limiter.incr_iterations(b, "s1", 3).await.unwrap(),
        LimitCheck::Admit
    );
    assert_eq!(
        get_u64(&mut raw, &iterations_key(&ks, a, "s1")).await,
        Some(3)
    );
}

/// Every counter and permit of one scope (`class`: its priority class counters too).
#[derive(Debug, PartialEq)]
pub(super) struct ScopeState {
    rpm: BTreeMap<String, String>,
    tpm: BTreeMap<String, String>,
    tpd: Option<u64>,
    permits: Vec<(String, f64)>,
    class_rpm: BTreeMap<String, String>,
    class_tpm: BTreeMap<String, String>,
}

pub(super) async fn scope_state(
    conn: &mut MultiplexedConnection,
    keys: &ScopeKeys,
    day: jiff::civil::Date,
    class: &str,
) -> ScopeState {
    ScopeState {
        rpm: hash_all(conn, &keys.rpm).await,
        tpm: hash_all(conn, &keys.tpm).await,
        tpd: get_u64(conn, &keys.tpd(day)).await,
        permits: permits(conn, &keys.conc).await,
        class_rpm: hash_all(conn, &keys.class_rpm(class)).await,
        class_tpm: hash_all(conn, &keys.class_tpm(class)).await,
    }
}

fn priority_high() -> PriorityCheck {
    PriorityCheck {
        class: "high".to_owned(),
        share: Decimal::new(5, 1),
        saturation_threshold: Decimal::new(5, 1),
        capacity_rpm: Some(100),
        capacity_tpm: Some(10_000),
    }
}

#[tokio::test]
async fn compensate_restores_counters_and_permits() {
    let t = TestRedis::new("limiter_compensate").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let group = LimitScope::owner(
        ScopeKind::ModelGroup,
        ModelGroupId::new(Ulid::new()).to_string(),
    );
    let limits = rates(Some(100), Some(10_000), Some(100_000), Some(5));
    let call = || {
        request(vec![
            scope_req(key_scope("k1"), limits, 10, true),
            ScopeRequest {
                priority: Some(priority_high()),
                ..scope_req(group.clone(), limits, 10, true)
            },
        ])
    };
    away_from_window_end(&mut raw).await;
    let baseline = granted(limiter.admit(&call()).await.unwrap());
    let day = baseline[0].day;
    let (key_keys, group_keys) = (
        ScopeKeys::new(&ks, &key_scope("k1")),
        ScopeKeys::new(&ks, &group),
    );
    let before = (
        scope_state(&mut raw, &key_keys, day, "high").await,
        scope_state(&mut raw, &group_keys, day, "high").await,
    );
    assert_eq!(
        before.1.class_tpm.get("cur").map(String::as_str),
        Some("10")
    );

    let second = call();
    let grants = granted(limiter.admit(&second).await.unwrap());
    assert!(
        grants
            .iter()
            .all(|grant| grant.permit && grant.rpm_cost == 1)
    );
    assert!(grants[1].priority.is_some());
    limiter
        .compensate(&grants, &second.request_token)
        .await
        .unwrap();

    let after = (
        scope_state(&mut raw, &key_keys, day, "high").await,
        scope_state(&mut raw, &group_keys, day, "high").await,
    );
    assert_eq!(
        after, before,
        "a compensated request still counts somewhere"
    );
}

#[tokio::test]
async fn compensate_after_a_window_rotation_takes_back_from_the_previous_window() {
    let t = TestRedis::new("limiter_compensate_rotated").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let one = || {
        request(vec![scope_req(
            key_scope("k1"),
            rates(Some(100), Some(10_000), None, None),
            10,
            false,
        )])
    };

    wait_until_elapsed(&mut raw, 58_000, 59_000).await;
    let reserved_window = redis_now_ms(&mut raw).await / WINDOW_MS;
    granted(limiter.admit(&one()).await.unwrap());
    let rolled_back = one();
    let grants = granted(limiter.admit(&rolled_back).await.unwrap());
    assert_eq!(grants[0].rpm_window, reserved_window);
    // The next window: a third request rotates the counters.
    wait_until_elapsed(&mut raw, 500, 5_000).await;
    granted(limiter.admit(&one()).await.unwrap());

    limiter
        .compensate(&grants, &rolled_back.request_token)
        .await
        .unwrap();

    let next = Some(reserved_window + 1);
    assert_eq!(window(&mut raw, &keys.rpm).await, (next, 1, 1));
    assert_eq!(window(&mut raw, &keys.tpm).await, (next, 10, 10));
}

#[tokio::test]
async fn an_errored_scope_rolls_back_the_others_and_releases_its_permit() {
    let t = TestRedis::new("limiter_errored").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let (good, bad) = (
        ScopeKeys::new(&ks, &key_scope("k1")),
        ScopeKeys::new(&ks, &key_scope("k2")),
    );
    let limits = rates(Some(100), Some(10_000), Some(100_000), Some(5));
    away_from_window_end(&mut raw).await;
    let baseline = granted(
        limiter
            .admit(&request(vec![scope_req(key_scope("k1"), limits, 10, true)]))
            .await
            .unwrap(),
    );
    let before = scope_state(&mut raw, &good, baseline[0].day, "none").await;
    // A counter of the wrong type makes k2's script fail (WRONGTYPE) before it writes anything.
    redis::cmd("SET")
        .arg(&bad.rpm)
        .arg("not a hash")
        .query_async::<()>(&mut raw)
        .await
        .unwrap();

    let failed = limiter
        .admit(&request(vec![
            scope_req(key_scope("k1"), limits, 10, true),
            scope_req(key_scope("k2"), limits, 10, true),
        ]))
        .await;

    assert!(
        matches!(failed, Err(LimiterError::Command(_))),
        "{failed:?}"
    );
    assert_eq!(
        scope_state(&mut raw, &good, baseline[0].day, "none").await,
        before
    );
    assert!(permits(&mut raw, &bad.conc).await.is_empty());
}

#[tokio::test]
async fn out_of_range_costs_are_refused_before_anything_is_written() {
    let t = TestRedis::new("limiter_invalid").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let limits = rates(Some(100), Some(10_000), None, None);
    let max = litellm_domain::limits::RATE_LIMIT_MAX;

    for req in [
        ScopeRequest {
            rpm_cost: 2,
            ..scope_req(key_scope("k1"), limits, 10, false)
        },
        scope_req(key_scope("k1"), limits, max + 1, false),
    ] {
        let outcome = limiter
            .admit(&request(vec![
                scope_req(key_scope("k0"), limits, 1, false),
                req,
            ]))
            .await;
        assert!(
            matches!(outcome, Err(LimiterError::InvalidRequest(_))),
            "{outcome:?}"
        );
    }
    assert!(!exists(&mut raw, &keys.rpm).await);
    let other = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k0"));
    assert!(
        !exists(&mut raw, &other.rpm).await,
        "a valid scope of the request was sent"
    );
}

#[tokio::test]
async fn degraded_admission_rejects_permits_and_compensates() {
    let (_live, instances) = watch::channel(4_u32);
    let local = LocalLimiter::new(instances);
    let permits = local.admit(&request(vec![scope_req(
        key_scope("k1"),
        rates(Some(10), None, None, Some(2)),
        0,
        true,
    )]));
    assert_eq!(
        permits,
        AdmitOutcome::Rejected {
            scope: key_scope("k1"),
            kind: LimitKind::Concurrency,
            retry_after: None,
            limit_is_zero: false,
            compensated: true,
        }
    );

    // share ceil(10 / 4) = 3: the third admission is rolled back, so a third fits again.
    let limits = rates(Some(10), Some(10_000), Some(100_000), None);
    let one = || request(vec![scope_req(key_scope("k2"), limits, 100, false)]);
    granted(local.admit(&one()));
    granted(local.admit(&one()));
    let third = granted(local.admit(&one()));
    assert!(matches!(local.admit(&one()), AdmitOutcome::Rejected { .. }));
    local.compensate(&third);
    granted(local.admit(&one()));
    assert!(matches!(
        local.admit(&one()),
        AdmitOutcome::Rejected {
            kind: LimitKind::Requests,
            ..
        }
    ));
}
