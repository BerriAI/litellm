//! Deadlines (§8.3): the four per-attempt timeouts and the request-wide budget that bounds
//! retries, fallbacks and continuity waits together.

use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// `ttft` runs to the first content event, `idle` between two stream events; `total_non_stream`
/// bounds one non-streaming attempt. Streams have no total limit. Persisted as whole milliseconds
/// (`connect_ms`, ...); a missing field takes its default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Timeouts {
    #[serde(rename = "connect_ms", with = "millis")]
    pub connect: Duration,
    #[serde(rename = "ttft_ms", with = "millis")]
    pub ttft: Duration,
    #[serde(rename = "idle_ms", with = "millis")]
    pub idle: Duration,
    #[serde(rename = "total_non_stream_ms", with = "millis")]
    pub total_non_stream: Duration,
}

/// The design fixes no values (§8.3): `connect` is a TCP+TLS handshake budget, the other three
/// follow the 600 s request timeout of the official OpenAI SDKs. Task 45 writes them back.
impl Default for Timeouts {
    fn default() -> Timeouts {
        Timeouts {
            connect: Duration::from_secs(10),
            ttft: Duration::from_secs(600),
            idle: Duration::from_secs(600),
            total_non_stream: Duration::from_secs(600),
        }
    }
}

impl Timeouts {
    /// Every timeout must be positive: a zero budget fails each attempt before it starts.
    pub fn all_positive(&self) -> bool {
        [self.connect, self.ttft, self.idle, self.total_non_stream]
            .iter()
            .all(|t| !t.is_zero())
    }
}

mod millis {
    use super::{Deserialize, Deserializer, Duration, Serializer};

    pub(super) fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        u64::deserialize(d).map(Duration::from_millis)
    }
}

/// Absolute end of the request budget, on the caller's millisecond clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestBudget {
    pub deadline_ms: u64,
}

/// `ttft × (1 + max_retries)`, saturating.
pub fn request_budget(ttft_ms: u64, max_retries: u32) -> u64 {
    ttft_ms.saturating_mul(u64::from(max_retries).saturating_add(1))
}

/// Whether the next attempt, started after `next_delay`, still begins before the deadline.
pub fn budget_allows(now_ms: u64, budget: RequestBudget, next_delay: Duration) -> bool {
    let start = u128::from(now_ms) + next_delay.as_nanos().div_ceil(1_000_000);
    start < u128::from(budget.deadline_ms)
}
