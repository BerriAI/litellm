//! Pure decision rules behind the scheduled `alert_detector` tasks (§8.22.2).

use std::time::Duration;

use jiff::civil::Date;
use jiff::{Span, Timestamp};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;

use crate::alerting::types::Level;

pub const MINOR_OUTAGE_ERRORS: u32 = 5;
pub const MAJOR_OUTAGE_ERRORS: u32 = 10;
const DEPRECATION_HORIZON_DAYS: i64 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Minor,
    Major,
}

/// Errors (408 or 5xx) seen inside one outage window: 5 is a minor outage, 10 a major one.
pub fn outage_tier(errors_in_window: u32) -> Option<Tier> {
    if errors_in_window >= MAJOR_OUTAGE_ERRORS {
        Some(Tier::Major)
    } else if errors_in_window >= MINOR_OUTAGE_ERRORS {
        Some(Tier::Minor)
    } else {
        None
    }
}

/// Today's spend is anomalous when it reaches `min_spend` and the baseline daily average is
/// zero or exceeded by more than `multiplier` times.
pub fn spend_anomaly(
    today: Decimal,
    baseline_daily_avg: Decimal,
    multiplier: Decimal,
    min_spend: Decimal,
) -> bool {
    if today < min_spend {
        return false;
    }
    baseline_daily_avg <= Decimal::ZERO
        || baseline_daily_avg
            .checked_mul(multiplier)
            .is_some_and(|limit| today > limit)
}

pub fn slow_request(elapsed: Duration, threshold: Duration) -> bool {
    elapsed > threshold
}

/// Operations dispatched before this instant have been in flight longer than `threshold`.
pub fn hanging_cutoff(now: Timestamp, threshold: Duration) -> Timestamp {
    now.checked_sub(threshold).unwrap_or(Timestamp::MIN)
}

/// The date the hard limit is reached if the period keeps spending at its average daily rate,
/// or `None` when the limit is already reached, nothing was spent, or the projection stays
/// within the limit until the period ends. `days_elapsed` counts the days that produced
/// `period_spend`.
pub fn projected_limit_exceeded(
    period_start: Date,
    period_spend: Decimal,
    days_elapsed: u32,
    days_in_period: u32,
    hard_limit: Decimal,
) -> Option<Date> {
    if days_elapsed == 0 || period_spend <= Decimal::ZERO || period_spend >= hard_limit {
        return None;
    }
    let daily = period_spend.checked_div(Decimal::from(days_elapsed))?;
    let days_to_limit = hard_limit.checked_div(daily)?;
    if days_to_limit >= Decimal::from(days_in_period) {
        return None;
    }
    let day_reached = days_to_limit.ceil().to_i64()?;
    period_start
        .checked_add(Span::new().try_days(day_reached - 1).ok()?)
        .ok()
}

/// A model already past its deprecation date is High, one deprecating within 30 days Medium.
pub fn deprecation_tier(today: Date, deprecation: Date) -> Option<Level> {
    if deprecation <= today {
        return Some(Level::High);
    }
    let horizon = today
        .checked_add(Span::new().try_days(DEPRECATION_HORIZON_DAYS).ok()?)
        .ok()?;
    (deprecation <= horizon).then_some(Level::Medium)
}

pub const PAGERDUTY_FAILURE_RATE: &str = "pagerduty_failure_rate";
pub const PAGERDUTY_HANGING: &str = "pagerduty_hanging";

/// The thresholds of the two legacy PagerDuty rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagerDutyArgs {
    pub failure_threshold: u32,
    pub failure_window: Duration,
    pub hanging_after: Duration,
    pub hanging_threshold: u32,
    pub hanging_window: Duration,
}

impl Default for PagerDutyArgs {
    fn default() -> PagerDutyArgs {
        PagerDutyArgs {
            failure_threshold: 60,
            failure_window: Duration::from_secs(60),
            hanging_after: Duration::from_secs(60),
            hanging_threshold: 60,
            hanging_window: Duration::from_secs(600),
        }
    }
}

/// A detector rule: `min_count` events inside `window` raise the alert. `item_age` is how long
/// a request must have been pending to count as an event (hanging requests only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RulePreset {
    pub name: &'static str,
    pub min_count: u32,
    pub window: Duration,
    pub item_age: Option<Duration>,
}

pub fn pagerduty_presets(args: &PagerDutyArgs) -> [RulePreset; 2] {
    [
        RulePreset {
            name: PAGERDUTY_FAILURE_RATE,
            min_count: args.failure_threshold,
            window: args.failure_window,
            item_age: None,
        },
        RulePreset {
            name: PAGERDUTY_HANGING,
            min_count: args.hanging_threshold,
            window: args.hanging_window,
            item_age: Some(args.hanging_after),
        },
    ]
}

/// Whether `count` events inside the window meet the preset.
pub fn preset_fires(preset: &RulePreset, count: u32) -> bool {
    count >= preset.min_count
}
