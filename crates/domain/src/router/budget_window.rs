//! Budget windows of provider budget routing (§8.24.8, `litellm/router_strategy/budget_limiter.py`).
//!
//! A budget is a limit over a calendar-aligned window. The window a moment falls into is a pure
//! function of the period and the moment, so every instance names the same Redis counter without
//! storing a start: a window ends by the clock reaching the next boundary, and the next window
//! starts at zero. This is a routing preference, never the hard budget of §8.2.

use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;

use jiff::tz::TimeZone;
use jiff::{Timestamp, civil};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

const SECS_PER_MINUTE: i64 = 60;
const SECS_PER_HOUR: i64 = 3_600;
const SECS_PER_DAY: i64 = 86_400;
/// The longest month a window of `n` months can contain, for the lifetime of its counter.
const MAX_SECS_PER_MONTH: i64 = 31 * SECS_PER_DAY;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PeriodError {
    #[error("a budget period is a positive number followed by s, m, h, d or mo")]
    Invalid,
    #[error("the window of the moment cannot be computed")]
    OutOfRange,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PeriodUnit {
    Second,
    Minute,
    Hour,
    Day,
    Month,
}

/// `<n>s`, `<n>m`, `<n>h`, `<n>d` or `<n>mo`: the form `provider_budgets.time_period` stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BudgetPeriod {
    pub count: NonZeroU32,
    pub unit: PeriodUnit,
}

impl FromStr for BudgetPeriod {
    type Err = PeriodError;

    fn from_str(text: &str) -> Result<BudgetPeriod, PeriodError> {
        let (digits, unit) = match text.strip_suffix("mo") {
            Some(digits) => (digits, PeriodUnit::Month),
            None => {
                let unit = match text.chars().last() {
                    Some('s') => PeriodUnit::Second,
                    Some('m') => PeriodUnit::Minute,
                    Some('h') => PeriodUnit::Hour,
                    Some('d') => PeriodUnit::Day,
                    _ => return Err(PeriodError::Invalid),
                };
                (text.get(..text.len().saturating_sub(1)).unwrap_or(""), unit)
            }
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(PeriodError::Invalid);
        }
        let count = digits
            .parse::<u32>()
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(PeriodError::Invalid)?;
        Ok(BudgetPeriod { count, unit })
    }
}

impl fmt::Display for BudgetPeriod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let unit = match self.unit {
            PeriodUnit::Second => "s",
            PeriodUnit::Minute => "m",
            PeriodUnit::Hour => "h",
            PeriodUnit::Day => "d",
            PeriodUnit::Month => "mo",
        };
        write!(f, "{}{unit}", self.count)
    }
}

impl Serialize for BudgetPeriod {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for BudgetPeriod {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<BudgetPeriod, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

impl BudgetPeriod {
    /// The seconds a fixed-length window lasts; a month window counts 31 days per month so the
    /// result is an upper bound.
    pub fn max_secs(&self) -> i64 {
        let count = i64::from(self.count.get());
        let unit = match self.unit {
            PeriodUnit::Second => 1,
            PeriodUnit::Minute => SECS_PER_MINUTE,
            PeriodUnit::Hour => SECS_PER_HOUR,
            PeriodUnit::Day => SECS_PER_DAY,
            PeriodUnit::Month => MAX_SECS_PER_MONTH,
        };
        count.saturating_mul(unit)
    }
}

/// The start of the window of `period` that `now` falls into. Fixed units align to the Unix
/// epoch in UTC; `n` months align to calendar months counted from January 1970, so the window
/// of `1mo` starts on the first of the month.
pub fn window_start(period: &BudgetPeriod, now: Timestamp) -> Result<Timestamp, PeriodError> {
    let secs = now.as_second();
    let fixed = |unit_secs: i64| -> Result<Timestamp, PeriodError> {
        let length = i64::from(period.count.get()).saturating_mul(unit_secs);
        let start = secs.saturating_sub(secs.rem_euclid(length));
        Timestamp::from_second(start).map_err(|_| PeriodError::OutOfRange)
    };
    match period.unit {
        PeriodUnit::Second => fixed(1),
        PeriodUnit::Minute => fixed(SECS_PER_MINUTE),
        PeriodUnit::Hour => fixed(SECS_PER_HOUR),
        PeriodUnit::Day => fixed(SECS_PER_DAY),
        PeriodUnit::Month => {
            let civil = now.to_zoned(TimeZone::UTC).date();
            let months = (i64::from(civil.year()) - 1970)
                .saturating_mul(12)
                .saturating_add(i64::from(civil.month()) - 1);
            let start = months.saturating_sub(months.rem_euclid(i64::from(period.count.get())));
            let year = i16::try_from(1970 + start.div_euclid(12))
                .map_err(|_| PeriodError::OutOfRange)?;
            let month = i8::try_from(start.rem_euclid(12) + 1)
                .map_err(|_| PeriodError::OutOfRange)?;
            civil::date(year, month, 1)
                .to_zoned(TimeZone::UTC)
                .map(|zoned| zoned.timestamp())
                .map_err(|_| PeriodError::OutOfRange)
        }
    }
}

/// Whether the window's spend reached its limit. No limit is an unlimited budget: it never
/// excludes a deployment (the legacy code dropped the deployment instead, a defect).
pub fn exceeded(spent: Decimal, limit: Option<Decimal>) -> bool {
    limit.is_some_and(|limit| spent >= limit)
}

/// A budget of one deployment, kept in its settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingBudget {
    pub max_budget: Decimal,
    pub period: BudgetPeriod,
}

impl RoutingBudget {
    /// A budget must be positive: a zero limit would exclude the deployment for good.
    pub fn is_valid(&self) -> bool {
        self.max_budget > Decimal::ZERO
    }
}

/// What a counter counts: a provider budget (scope-qualified), one deployment, or one tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BudgetKind {
    Provider,
    Deployment,
    Tag,
}

impl BudgetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BudgetKind::Provider => "provider",
            BudgetKind::Deployment => "deployment",
            BudgetKind::Tag => "tag",
        }
    }
}

/// One counter of one window: `id` names the scope (`global:<provider>`, `<org>:<provider>` or
/// the deployment id) so that counters of two scopes never share a key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CounterKey {
    pub kind: BudgetKind,
    pub id: String,
    pub window_start: i64,
}
