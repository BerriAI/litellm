//! Pure logic of the G3 outbox ingress injector (adr_007 §4, plan rulings E-T31-2 ②, E-T31-3):
//! argument parsing, the target database check and the batch schedule. The injector itself is the
//! test-suite binary `bench_outbox`, so xtask stays free of compile-checked SQL. It tops the outbox
//! ingress up to the benchmark's 5,000 events/s total, so its default rate is 5,000 minus the
//! settlement rows of the G3 traffic itself (150 hot + 2 x 500 background billed req/s = 1,150).
//!
//! It only writes to a benchmark database named `litellm_bench_<suffix>` (suffix of lowercase
//! letters, digits and `_`, at most 49 characters), given explicitly with `--db-url`. It never
//! reads the test environment, refuses the maintenance database `litellm_rust_test` and every
//! name of the shared test namespace. Only the library entry with
//! [`TargetPolicy::OwnedTestCase`] accepts a per-case test database, for the test that created it.
//! The URL is never printed.

use std::time::Duration;

use url::Url;

use crate::XtaskError;
use crate::db::is_case_name;

/// Usage line of `bench_outbox`.
pub const USAGE: &str = "usage: bench_outbox --db-url URL [--rate N] --duration DUR (database must be named litellm_bench_<suffix>, default rate 3850)";

/// Default events per second: 5,000 total ingress minus the G3 traffic's own 1,150 settlement rows.
pub const DEFAULT_RATE: u32 = 3850;

/// Highest accepted `--rate` (events per second).
pub const MAX_RATE: u32 = 100_000;

const TICKS_PER_SECOND: u64 = 100;
const MAINTENANCE_DB: &str = "litellm_rust_test";
const BENCH_PREFIX: &str = "litellm_bench_";
const BENCH_SUFFIX_MAX: usize = 49;

fn bench_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(message.to_string())
}

/// Which databases a caller may write to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetPolicy {
    /// `litellm_bench_<suffix>` only. The command line always uses this.
    BenchDatabase,
    /// A per-case test database (`litellm_rust_<tag>_t_<ulid>`) created by the calling test.
    OwnedTestCase,
}

/// Input of `bench_outbox`. Holds a secret, so it has no `Debug`.
#[derive(Clone)]
pub struct OutboxArgs {
    /// Connection URL of the benchmark database.
    pub db_url: Url,
    /// Events per second.
    pub rate: u32,
    /// How long to inject.
    pub duration: Duration,
}

impl OutboxArgs {
    /// Parses the flags after the subcommand name.
    pub fn parse(flags: &[String]) -> Result<Self, XtaskError> {
        let mut db_url = None;
        let mut rate = None;
        let mut duration = None;
        let mut iter = flags.iter();
        while let Some(flag) = iter.next() {
            let value = iter
                .next()
                .ok_or_else(|| bench_error(format!("`{flag}` needs a value")))?;
            let taken = match flag.as_str() {
                "--db-url" => db_url
                    .replace(Url::parse(value).map_err(|_| bench_error("`--db-url` is not a URL"))?)
                    .is_some(),
                "--rate" => rate.replace(parse_rate(value)?).is_some(),
                "--duration" => duration.replace(parse_duration(value)?).is_some(),
                other => return Err(bench_error(format!("unknown flag `{other}`"))),
            };
            if taken {
                return Err(bench_error(format!("`{flag}` given twice")));
            }
        }
        let missing = |name: &str| bench_error(format!("missing `{name}`"));
        Ok(Self {
            db_url: db_url.ok_or_else(|| missing("--db-url"))?,
            rate: rate.unwrap_or(DEFAULT_RATE),
            duration: duration.ok_or_else(|| missing("--duration"))?,
        })
    }
}

fn parse_rate(value: &str) -> Result<u32, XtaskError> {
    value
        .parse::<u32>()
        .map_err(|_| bench_error(format!("`{value}` is not a positive rate")))
        .and_then(validate_rate)
}

/// Accepts 1..=[`MAX_RATE`] events per second.
pub fn validate_rate(rate: u32) -> Result<u32, XtaskError> {
    if (1..=MAX_RATE).contains(&rate) {
        return Ok(rate);
    }
    Err(bench_error(format!(
        "rate {rate} is outside 1..={MAX_RATE} events/s"
    )))
}

fn parse_duration(value: &str) -> Result<Duration, XtaskError> {
    match humantime::parse_duration(value) {
        Ok(duration) if !duration.is_zero() => Ok(duration),
        Ok(_) => Err(bench_error("duration must be positive")),
        Err(err) => Err(bench_error(format!("invalid duration `{value}`: {err}"))),
    }
}

/// Returns the database name of `url` when `policy` allows writing to it.
pub fn check_target(url: &Url, policy: TargetPolicy) -> Result<String, XtaskError> {
    let name = url.path().trim_start_matches('/');
    if name.is_empty() || name.contains('/') {
        return Err(bench_error("`--db-url` must name exactly one database"));
    }
    if name == MAINTENANCE_DB {
        return Err(XtaskError::ForeignDatabase(name.to_owned()));
    }
    let allowed = match policy {
        TargetPolicy::BenchDatabase => is_bench_name(name),
        TargetPolicy::OwnedTestCase => is_case_name(name),
    };
    if allowed {
        Ok(name.to_owned())
    } else {
        Err(XtaskError::ForeignDatabase(name.to_owned()))
    }
}

fn is_bench_name(name: &str) -> bool {
    name.strip_prefix(BENCH_PREFIX).is_some_and(|suffix| {
        (1..=BENCH_SUFFIX_MAX).contains(&suffix.len())
            && suffix
                .bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_'))
    })
}

/// Result of one injection run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboxReport {
    /// Database written to.
    pub database: String,
    /// Rows inserted.
    pub inserted: u64,
    /// From the first scheduled batch to the last committed one.
    pub elapsed: Duration,
}

impl OutboxReport {
    /// Whether the run kept at least 99% of the target rate over `duration`.
    pub fn kept_rate(&self, rate: u32, duration: Duration) -> bool {
        let target = u128::from(rate) * duration.as_millis();
        u128::from(self.inserted) * 1000 * 100 >= target * 99
            && self.elapsed.as_millis() * 100 <= duration.as_millis() * 101
    }
}

/// Time between two injected batches.
pub const TICK_PERIOD: Duration = Duration::from_millis(1000 / TICKS_PER_SECOND);

/// Number of batches in `duration`.
pub fn tick_count(duration: Duration) -> Result<u64, XtaskError> {
    u64::try_from(duration.as_nanos() / TICK_PERIOD.as_nanos()).map_err(bench_error)
}

/// Events that must have been inserted once batch `tick` (1-based) is done. Cumulative, so a
/// late batch is caught up by the next ones instead of shifting the schedule.
pub fn due_after(tick: u64, rate: u32) -> u64 {
    tick * u64::from(rate) / TICKS_PER_SECOND
}
