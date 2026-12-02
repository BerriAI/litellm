//! Pure logic of the G6 outbox sequencer driver (adr_007 G6, plan D31): argument parsing and the
//! stable report format. The driver itself is the test-suite binary `bench_sequencer`, so xtask
//! stays free of compile-checked SQL. It prefills `event_outbox` of an explicitly given
//! `litellm_bench_<suffix>` database with the rows of the G3 outbox injector and drains it with
//! the production sequencing transaction. The URL is never printed.

use std::time::Duration;

use url::Url;

use crate::XtaskError;
use crate::bench_outbox::{due_after, tick_count, validate_rate};

/// Usage line of `bench_sequencer`.
pub const USAGE: &str = "usage: bench_sequencer --db-url URL --prefill N [--inject-rate N --inject-duration DUR [--readback-batch N] [--memory-ceiling-mib N]] (database must be named litellm_bench_<suffix>; with injection N may be 0)";

/// Highest accepted `--prefill` (rows).
pub const MAX_PREFILL: u64 = 50_000_000;

/// Rows of `event_log` read back per query in the mixed mode.
pub const DEFAULT_READBACK_BATCH: u32 = 50_000;
/// Largest `--readback-batch`.
pub const MAX_READBACK_BATCH: u32 = 1_000_000;
/// Memory the injector and the lag read-back may hold for the injected events, in MiB.
pub const DEFAULT_MEMORY_CEILING_MIB: u64 = 1024;
/// Upper estimate of the memory one injected event takes: its entry in the injector's list and
/// in the read-back map, with hash table overhead.
pub const INJECTED_EVENT_BYTES: u64 = 96;

fn bench_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(message.to_string())
}

/// Concurrent ingress of the mixed mode (adr_007 G6c): `rate` events per second for `duration`,
/// on the open-loop schedule of the G3 outbox injector, while the sequencer drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Injection {
    pub rate: u32,
    pub duration: Duration,
    /// Rows of `event_log` read per query when the lags are read back.
    pub readback_batch: u32,
    /// Memory ceiling for the injected events; a longer injection is refused.
    pub memory_ceiling_mib: u64,
}

impl Injection {
    /// A window at the default read-back batch and memory ceiling.
    pub fn new(rate: u32, duration: Duration) -> Injection {
        Injection {
            rate,
            duration,
            readback_batch: DEFAULT_READBACK_BATCH,
            memory_ceiling_mib: DEFAULT_MEMORY_CEILING_MIB,
        }
    }

    /// Events the window injects.
    pub fn events(&self) -> Result<u64, XtaskError> {
        Ok(due_after(tick_count(self.duration)?, self.rate))
    }

    /// Refuses a window whose events would not fit the memory ceiling, before anything runs.
    pub fn check_memory(&self) -> Result<(), XtaskError> {
        let events = self.events()?;
        let needed = events.saturating_mul(INJECTED_EVENT_BYTES);
        let ceiling = self.memory_ceiling_mib.saturating_mul(1 << 20);
        if needed > ceiling {
            return Err(bench_error(format!(
                "the injection of {events} events needs about {} MiB, over the ceiling of {} MiB (--memory-ceiling-mib); shorten the window or lower the rate",
                needed.div_ceil(1 << 20),
                self.memory_ceiling_mib
            )));
        }
        Ok(())
    }
}

/// Input of `bench_sequencer`. Holds a secret, so it has no `Debug`.
#[derive(Clone)]
pub struct SequencerArgs {
    /// Connection URL of the benchmark database.
    pub db_url: Url,
    /// Rows written to `event_outbox` before draining.
    pub prefill: u64,
    /// Injection running during the drain; `None` is the prefill-and-drain mode (G6a, G6b).
    pub injection: Option<Injection>,
}

impl SequencerArgs {
    /// Parses the flags after the program name.
    pub fn parse(flags: &[String]) -> Result<Self, XtaskError> {
        let mut db_url = None;
        let mut prefill = None;
        let mut rate = None;
        let mut duration = None;
        let mut batch = None;
        let mut ceiling = None;
        let mut iter = flags.iter();
        while let Some(flag) = iter.next() {
            let value = iter
                .next()
                .ok_or_else(|| bench_error(format!("`{flag}` needs a value")))?;
            let taken = match flag.as_str() {
                "--db-url" => db_url
                    .replace(Url::parse(value).map_err(|_| bench_error("`--db-url` is not a URL"))?)
                    .is_some(),
                "--prefill" => prefill.replace(parse_prefill(value)?).is_some(),
                "--inject-rate" => rate
                    .replace(validate_rate(parse_count(value, "an event rate")?)?)
                    .is_some(),
                "--inject-duration" => duration.replace(parse_duration(value)?).is_some(),
                "--readback-batch" => batch.replace(parse_readback_batch(value)?).is_some(),
                "--memory-ceiling-mib" => ceiling.replace(parse_ceiling(value)?).is_some(),
                other => return Err(bench_error(format!("unknown flag `{other}`"))),
            };
            if taken {
                return Err(bench_error(format!("`{flag}` given twice")));
            }
        }
        let missing = |name: &str| bench_error(format!("missing `{name}`"));
        let prefill = prefill.ok_or_else(|| missing("--prefill"))?;
        let injection = match (rate, duration) {
            (Some(rate), Some(duration)) => Some(Injection {
                rate,
                duration,
                readback_batch: batch.unwrap_or(DEFAULT_READBACK_BATCH),
                memory_ceiling_mib: ceiling.unwrap_or(DEFAULT_MEMORY_CEILING_MIB),
            }),
            (None, None) if batch.is_none() && ceiling.is_none() => None,
            (None, None) => {
                return Err(bench_error(
                    "`--readback-batch` and `--memory-ceiling-mib` need an injection",
                ));
            }
            _ => {
                return Err(bench_error(
                    "`--inject-rate` and `--inject-duration` go together",
                ));
            }
        };
        if prefill == 0 && injection.is_none() {
            return Err(bench_error("prefill 0 needs an injection"));
        }
        if let Some(injection) = &injection {
            injection.check_memory()?;
        }
        Ok(Self {
            db_url: db_url.ok_or_else(|| missing("--db-url"))?,
            prefill,
            injection,
        })
    }
}

fn parse_count(value: &str, what: &str) -> Result<u32, XtaskError> {
    value
        .parse::<u32>()
        .map_err(|_| bench_error(format!("`{value}` is not {what}")))
}

fn parse_duration(value: &str) -> Result<Duration, XtaskError> {
    match humantime::parse_duration(value) {
        Ok(duration) if !duration.is_zero() => Ok(duration),
        Ok(_) => Err(bench_error("duration must be positive")),
        Err(err) => Err(bench_error(format!("invalid duration `{value}`: {err}"))),
    }
}

fn parse_readback_batch(value: &str) -> Result<u32, XtaskError> {
    match parse_count(value, "a row count")? {
        rows @ 1..=MAX_READBACK_BATCH => Ok(rows),
        rows => Err(bench_error(format!(
            "read-back batch {rows} is outside 1..={MAX_READBACK_BATCH} rows"
        ))),
    }
}

fn parse_ceiling(value: &str) -> Result<u64, XtaskError> {
    match value.parse::<u64>() {
        Ok(mib) if mib >= 1 => Ok(mib),
        _ => Err(bench_error(format!("`{value}` is not a ceiling in MiB"))),
    }
}

fn parse_prefill(value: &str) -> Result<u64, XtaskError> {
    match value.parse::<u64>() {
        Ok(rows) if rows <= MAX_PREFILL => Ok(rows),
        Ok(rows) => Err(bench_error(format!(
            "prefill {rows} is outside 0..={MAX_PREFILL} rows"
        ))),
        Err(_) => Err(bench_error(format!("`{value}` is not a row count"))),
    }
}

/// One `outbox.sequencer_batch` span: a batch that moved or dropped at least one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSample {
    /// Outbox rows the batch consumed (moved plus deduplicated).
    pub rows: u64,
    pub deduplicated: u64,
    /// The watermark after the batch.
    pub high: u64,
    pub elapsed_ms: u64,
}

/// Outbox lag of the mixed mode: per event, the `event_log` sequencing time minus the outbox
/// insert time, both `clock_timestamp()` of the primary (adr_007 G6c), as nearest-rank quantiles
/// of the raw values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lag {
    pub events: u64,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

/// Quantiles of raw lags in microseconds. An empty set is an error, never a zero.
pub fn lag_quantiles(micros: &mut [u64]) -> Result<Lag, XtaskError> {
    if micros.is_empty() {
        return Err(bench_error("no event was injected, so there is no lag"));
    }
    micros.sort_unstable();
    let at = |permille: usize| {
        let rank = (micros.len() * permille).div_ceil(1000).max(1);
        micros.get(rank - 1).copied().unwrap_or_default() as f64 / 1000.0
    };
    Ok(Lag {
        events: micros.len() as u64,
        p50_ms: at(500),
        p99_ms: at(990),
    })
}

/// Result of one drain run.
#[derive(Debug, Clone, PartialEq)]
pub struct SequencerReport {
    pub database: String,
    pub prefill: u64,
    pub samples: Vec<BatchSample>,
    /// From the first batch to the last committed one.
    pub elapsed: Duration,
    /// The lag of the injected events; `None` without an injection.
    pub lag: Option<Lag>,
}

impl SequencerReport {
    /// Rows consumed over all batches.
    pub fn rows(&self) -> u64 {
        self.samples.iter().map(|sample| sample.rows).sum()
    }

    /// Consumed rows per second over [`Self::elapsed`].
    pub fn events_per_second(&self) -> u64 {
        let micros = self.elapsed.as_micros().max(1);
        u64::try_from(u128::from(self.rows()) * 1_000_000 / micros).unwrap_or(u64::MAX)
    }

    /// The report as text: one `batch` line per sample in batch order, one `summary` line, and in
    /// the mixed mode a final `lag` line.
    /// Field names and order are fixed so that `bench-verdict` can parse it.
    pub fn render(&self) -> String {
        let mut out = String::new();
        for (index, sample) in self.samples.iter().enumerate() {
            out.push_str(&format!(
                "batch index={} rows={} deduplicated={} high={} elapsed_ms={}\n",
                index + 1,
                sample.rows,
                sample.deduplicated,
                sample.high,
                sample.elapsed_ms
            ));
        }
        out.push_str(&format!(
            "summary database={} prefill={} batches={} rows={} elapsed_ms={} events_per_s={}\n",
            self.database,
            self.prefill,
            self.samples.len(),
            self.rows(),
            self.elapsed.as_millis(),
            self.events_per_second()
        ));
        if let Some(lag) = self.lag {
            out.push_str(&format!(
                "lag events={} p50_ms={:.3} p99_ms={:.3}\n",
                lag.events, lag.p50_ms, lag.p99_ms
            ));
        }
        out
    }
}
