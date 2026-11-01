//! The `scope_admit` Lua against domain `ratelimit::{check, check_daily}` (plan D12, roadmap
//! Review Focus 4): the same counter state and clock must give the same decision, and a rejection
//! the same `Retry-After` once Rust maps the returned counter through domain.
//!
//! Redis `TIME` cannot be set, so the production script is run with its single
//! `redis.call('TIME')` replaced by the two trailing arguments; everything else (keys, arguments,
//! reply decoding, the domain mapping) is the production code path.

use litellm_domain::limits::{LimitScope, RATE_LIMIT_MAX, RateLimits, ScopeKind};
use litellm_domain::ratelimit::{self, LimitCheck, RetryAfter, SlidingCounts, WindowSpec};
use litellm_infra_redis::limiter::keys::ScopeKeys;
use litellm_infra_redis::limiter::scripts::{self, AdmitMode, SCOPE_ADMIT_LUA, ScopeOutcome};
use litellm_infra_redis::{KeySpace, Script};
use litellm_ports::limits::{LimitKind, ScopeRequest};
use litellm_test_suite::redis::TestRedis;
use redis::aio::MultiplexedConnection;

use super::limiter::{connect, redis_now_ms};

const WINDOW_MS: u64 = 60_000;
const DAY_MS: u64 = 86_400_000;
const R: u64 = RATE_LIMIT_MAX;
const TIME_CALL: &str = "redis.call('TIME')";

/// `(limit, cost, previous, current, elapsed_ms)`.
const WINDOW_ROWS: [(u64, u64, u64, u64, u64); 48] = [
    // limit 0
    (0, 1, 0, 0, 0),
    (0, 0, 0, 0, 30_000),
    (0, 1, 5, 5, 59_999),
    // cost above the limit
    (10, 11, 0, 0, 0),
    (1, 2, 0, 0, 59_999),
    (R - 1, R, 0, 0, 0),
    // exactly at the limit
    (10, 10, 0, 0, 0),
    (10, 10, 0, 1, 0),
    (10, 1, 0, 9, 0),
    (10, 1, 0, 10, 0),
    (1, 1, 0, 0, 0),
    (1, 1, 0, 1, 59_999),
    // previous weight full (t = 0) and zero (previous empty)
    (10, 1, 10, 0, 0),
    (10, 1, 9, 0, 0),
    (10, 1, 0, 0, 0),
    (10, 1, 0, 0, 59_999),
    (1, 1, 1, 0, 0),
    // D-W1 and its neighbourhood
    (10, 1, 10, 0, 1_000),
    (10, 1, 10, 0, 5_999),
    (10, 1, 10, 0, 6_000),
    (10, 1, 10, 0, 6_001),
    // end of the window
    (10, 1, 10, 0, 59_999),
    (10, 1, 9, 0, 59_999),
    (10, 1, 10, 9, 59_999),
    (10, 1, 1, 9, 59_999),
    (1, 1, 1, 0, 59_999),
    // partial weights
    (10, 5, 10, 5, 30_000),
    (10, 5, 10, 4, 30_000),
    (100, 50, 100, 0, 30_000),
    (100, 50, 100, 0, 29_999),
    (100, 1, 100, 99, 0),
    (7, 3, 5, 2, 12_345),
    (7, 3, 5, 1, 12_345),
    (60_000, 1, 60_000, 0, 1),
    (60_000, 1, 59_999, 0, 0),
    // D-T1 shape
    (1_000, 1_400, 0, 0, 0),
    (1_000, 600, 400, 0, 0),
    (1_000, 600, 400, 1, 0),
    (1_000, 999, 1_000, 0, 59_940),
    (1_000, 999, 1_000, 0, 59_941),
    // RATE_LIMIT_MAX: every intermediate stays below 2^53
    (R, R, 0, 0, 0),
    (R, 1, R, 0, 0),
    (R, 1, R, 0, 59_999),
    (R, 1, 0, R - 1, 59_999),
    (R, 1, 0, R, 0),
    (R, R, R, R, 59_999),
    (R, 1, R - 1, 0, 1),
    (R - 1, 1, R, R, 30_000),
];

/// `(limit, cost, used, elapsed_in_day_ms)`.
const DAY_ROWS: [(u64, u64, u64, u64); 10] = [
    (0, 1, 0, 0),
    (100, 100, 0, 0),
    (100, 101, 0, 0),
    (100, 1, 99, 0),
    (100, 1, 100, 0),
    (100, 1, 100, DAY_MS - 1),
    (50, 10, 41, 1_000),
    (50, 10, 40, 1_000),
    (R, R, 0, 43_200_000),
    (R, 1, R, 1),
];

#[derive(Clone, Copy, Debug)]
enum Dim {
    Rpm,
    Tpm,
}

/// The production `scope_admit` with its clock read from the last two arguments.
fn fixed_clock_script() -> Script {
    assert_eq!(SCOPE_ADMIT_LUA.matches(TIME_CALL).count(), 1);
    let source = SCOPE_ADMIT_LUA.replacen(TIME_CALL, "{ARGV[#ARGV - 1], ARGV[#ARGV]}", 1);
    Script::new(Box::leak(source.into_boxed_str()))
}

fn utc_day(ms: u64) -> jiff::civil::Date {
    jiff::Timestamp::from_millisecond(i64::try_from(ms).unwrap())
        .unwrap()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date()
}

/// Runs the script for `req` at `now_ms`; precheck only, so nothing is written.
async fn run(
    client: &litellm_infra_redis::RedisClient,
    script: &Script,
    keys: &ScopeKeys,
    req: &ScopeRequest,
    now_ms: u64,
) -> ScopeOutcome {
    let mode = AdmitMode {
        token: "equivalence",
        precheck: true,
        upstream_pressure: false,
        permit_ttl: std::time::Duration::from_secs(30),
        local_now_ms: now_ms,
    };
    let call = scripts::admit_call(keys, req, &mode).unwrap();
    let mut args = call.args;
    args.push((now_ms / 1_000).to_string().into_bytes());
    args.push(((now_ms % 1_000) * 1_000).to_string().into_bytes());
    let reply = client.eval(script, &call.keys, &args).await.unwrap();
    scripts::outcome(req, &reply).unwrap()
}

/// Asserts the Lua outcome is the domain decision, including the Rust-side `Retry-After`.
fn assert_same(domain: LimitCheck, lua: &ScopeOutcome, kind: LimitKind, row: &str) {
    match (domain, lua) {
        (LimitCheck::Admit, ScopeOutcome::Admitted(_)) => {}
        (LimitCheck::LimitIsZero, ScopeOutcome::Rejected(r)) => {
            assert_eq!(
                (r.kind, r.limit_is_zero, r.retry_after),
                (kind, true, None),
                "{row}"
            );
        }
        (LimitCheck::Rejected { retry_after_ms }, ScopeOutcome::Rejected(r)) => {
            assert_eq!(
                (r.kind, r.limit_is_zero, r.retry_after),
                (
                    kind,
                    false,
                    retry_after_ms.map(RetryAfter::from_millis_ceil)
                ),
                "{row}"
            );
        }
        (domain, lua) => panic!("{row}: domain {domain:?}, lua {lua:?}"),
    }
}

async fn hset_window(conn: &mut MultiplexedConnection, key: &str, w: u64, cur: u64, prev: u64) {
    redis::cmd("HSET")
        .arg(key)
        .arg("w")
        .arg(w)
        .arg("cur")
        .arg(cur)
        .arg("prev")
        .arg(prev)
        .query_async::<i64>(conn)
        .await
        .unwrap();
}

#[tokio::test]
async fn domain_and_lua_agree() {
    let t = TestRedis::new("limiter_equivalence").unwrap();
    let client = connect(&t).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let script = fixed_clock_script();
    let window = redis_now_ms(&mut raw).await / WINDOW_MS;

    for (i, (limit, cost, previous, current, elapsed)) in WINDOW_ROWS.into_iter().enumerate() {
        // A request counts 0 or 1 in rpm (larger costs are refused before EVALSHA).
        let dims: &[Dim] = if cost <= 1 {
            &[Dim::Rpm, Dim::Tpm]
        } else {
            &[Dim::Tpm]
        };
        for &dim in dims {
            let row =
                format!("row {i} {dim:?} ({limit}, {cost}, {previous}, {current}, {elapsed})");
            let scope = LimitScope::owner(ScopeKind::Key, format!("w{i}{dim:?}"));
            let keys = ScopeKeys::new(&ks, &scope);
            let (key, limits, rpm_cost, tpm_cost, kind) = match dim {
                Dim::Rpm => (
                    &keys.rpm,
                    RateLimits {
                        rpm: Some(limit),
                        ..RateLimits::default()
                    },
                    cost,
                    0,
                    LimitKind::Requests,
                ),
                Dim::Tpm => (
                    &keys.tpm,
                    RateLimits {
                        tpm: Some(limit),
                        ..RateLimits::default()
                    },
                    0,
                    cost,
                    LimitKind::Tokens,
                ),
            };
            hset_window(&mut raw, key, window, current, previous).await;
            let req = ScopeRequest {
                scope,
                limits,
                rpm_cost,
                tpm_cost,
                take_permit: false,
                priority: None,
            };

            let lua = run(&client, &script, &keys, &req, window * WINDOW_MS + elapsed).await;

            let counts = SlidingCounts {
                previous,
                current,
                elapsed_in_current_ms: elapsed,
            };
            let domain = ratelimit::check(limit, cost, WindowSpec::MINUTE, counts);
            assert_same(domain, &lua, kind, &row);
            let stored: Vec<Option<u64>> = redis::cmd("HMGET")
                .arg(key)
                .arg("w")
                .arg("cur")
                .arg("prev")
                .query_async(&mut raw)
                .await
                .unwrap();
            assert_eq!(
                stored,
                vec![Some(window), Some(current), Some(previous)],
                "{row}: precheck wrote"
            );
        }
    }

    let today_start = window * WINDOW_MS / DAY_MS * DAY_MS;
    for (i, (limit, cost, used, elapsed)) in DAY_ROWS.into_iter().enumerate() {
        let row = format!("day row {i} ({limit}, {cost}, {used}, {elapsed})");
        let scope = LimitScope::owner(ScopeKind::Key, format!("d{i}"));
        let keys = ScopeKeys::new(&ks, &scope);
        let now = today_start + elapsed;
        let key = keys.tpd(utc_day(now));
        redis::cmd("SET")
            .arg(&key)
            .arg(used)
            .query_async::<()>(&mut raw)
            .await
            .unwrap();
        let req = ScopeRequest {
            scope,
            limits: RateLimits {
                tpd: Some(limit),
                ..RateLimits::default()
            },
            rpm_cost: 0,
            tpm_cost: cost,
            take_permit: false,
            priority: None,
        };

        let lua = run(&client, &script, &keys, &req, now).await;

        let domain = ratelimit::check_daily(limit, cost, used, elapsed);
        assert_same(domain, &lua, LimitKind::DailyTokens, &row);
        let stored: Option<u64> = redis::cmd("GET")
            .arg(&key)
            .query_async(&mut raw)
            .await
            .unwrap();
        assert_eq!(stored, Some(used), "{row}: precheck wrote");
    }
}
