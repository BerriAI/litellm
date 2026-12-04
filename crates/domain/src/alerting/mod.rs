//! Alert model (§8.22): types and default levels, dedup rules, route selection, storm control
//! and the pure detector rules.

pub mod dedup;
pub mod detectors;
pub mod events;
pub mod route;
pub mod storm;
pub mod types;

pub use dedup::{
    AlertFacts, DedupWindow, UserSpendPeriod, dedup_key, dedup_window, exception_class,
    outbox_dedup_window,
};
pub use detectors::{
    PAGERDUTY_FAILURE_RATE, PAGERDUTY_HANGING, PagerDutyArgs, RulePreset, Tier, deprecation_tier,
    hanging_cutoff, outage_tier, pagerduty_presets, preset_fires, projected_limit_exceeded,
    slow_request, spend_anomaly,
};
pub use events::{AlertEvent, BudgetScope, alert_of};
pub use route::{
    Alert, AlertPattern, AlertRoute, RouteActor, RouteForbidden, RouteScope, matches, may_route,
    select,
};
pub use storm::{BucketState, DigestKey, DigestWindow, Silence, TokenBucket, silenced, take};
pub use types::{AlertType, Category, Level};
