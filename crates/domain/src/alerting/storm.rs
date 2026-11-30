//! Storm control (§8.22.3): digest aggregation, token-bucket rate limiting and silences.

use std::time::Duration;

use jiff::Timestamp;

use crate::alerting::route::{Alert, AlertPattern, RouteScope};
use crate::alerting::types::AlertType;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DigestKey {
    pub alert_type: AlertType,
    pub group_key: String,
}

/// Alerts sharing a [`DigestKey`] inside a digest interval collapse into the first message,
/// the span they covered and how many there were.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigestWindow {
    pub key: DigestKey,
    pub first_message: String,
    pub started_at: Timestamp,
    pub last_at: Timestamp,
    pub count: u32,
}

impl DigestWindow {
    pub fn open(key: DigestKey, first_message: String, at: Timestamp) -> DigestWindow {
        DigestWindow {
            key,
            first_message,
            started_at: at,
            last_at: at,
            count: 1,
        }
    }

    pub fn absorb(self, at: Timestamp) -> DigestWindow {
        DigestWindow {
            last_at: self.last_at.max(at),
            count: self.count.saturating_add(1),
            ..self
        }
    }

    /// Whether the summary is due: `interval` has elapsed since the first alert.
    pub fn due(&self, interval: Duration, now: Timestamp) -> bool {
        now.checked_sub(interval)
            .is_ok_and(|cutoff| self.started_at <= cutoff)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenBucket {
    pub capacity: u32,
    pub refill_per_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BucketState {
    pub tokens: f64,
    pub updated_at: Timestamp,
}

impl BucketState {
    pub fn full(b: &TokenBucket, now: Timestamp) -> BucketState {
        BucketState {
            tokens: f64::from(b.capacity),
            updated_at: now,
        }
    }
}

/// Refills for the time elapsed (a clock that went backwards refills nothing), then takes one
/// token if available.
pub fn take(b: &TokenBucket, s: BucketState, now: Timestamp) -> (BucketState, bool) {
    let elapsed = now.duration_since(s.updated_at).as_secs_f64().max(0.0);
    let refilled = elapsed
        .mul_add(b.refill_per_s.max(0.0), s.tokens)
        .min(f64::from(b.capacity));
    let updated_at = now.max(s.updated_at);
    if refilled >= 1.0 {
        (
            BucketState {
                tokens: refilled - 1.0,
                updated_at,
            },
            true,
        )
    } else {
        (
            BucketState {
                tokens: refilled,
                updated_at,
            },
            false,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Silence {
    pub pattern: AlertPattern,
    pub scope: RouteScope,
    /// CEL source; evaluated by the caller through the `filter_ok` hook.
    pub filter: Option<String>,
    pub starts_at: Timestamp,
    pub ends_at: Timestamp,
}

/// Whether any silence active at `now` covers the alert by type, scope and filter.
pub fn silenced(
    silences: &[Silence],
    a: &Alert,
    now: Timestamp,
    filter_ok: &dyn Fn(&str, &Alert) -> bool,
) -> bool {
    silences.iter().any(|s| {
        s.starts_at <= now
            && now < s.ends_at
            && s.pattern.covers(a.alert_type)
            && s.scope.covers(a)
            && s.filter.as_deref().is_none_or(|f| filter_ok(f, a))
    })
}
