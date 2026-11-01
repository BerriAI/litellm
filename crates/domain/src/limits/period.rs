//! UTC calendar-aligned budget periods (spec §8.2).

use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::{Span, Timestamp};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetPeriod {
    Day,
    Week,
    Month,
    Total,
}

fn utc_date(at: Timestamp) -> Date {
    at.to_zoned(TimeZone::UTC).date()
}

/// First calendar day (UTC) of the period containing `at`; `Total` starts at 1970-01-01.
pub fn period_start(period: BudgetPeriod, at: Timestamp) -> Date {
    let date = utc_date(at);
    match period {
        BudgetPeriod::Day => date,
        BudgetPeriod::Week => {
            let back = i64::from(date.weekday().to_monday_zero_offset());
            // Never saturates: the earliest UTC date reachable from a Timestamp is -9999-01-02,
            // a Tuesday (offset 1), so the result stays within the representable range.
            date.saturating_sub(Span::new().days(back))
        }
        BudgetPeriod::Month => date.first_of_month(),
        BudgetPeriod::Total => Date::constant(1970, 1, 1),
    }
}

/// Stable identifier of the period: `YYYY-MM-DD`, `YYYY-Www` (ISO year), `YYYY-MM` or `total`.
pub fn period_id(period: BudgetPeriod, at: Timestamp) -> String {
    let date = utc_date(at);
    match period {
        BudgetPeriod::Day => date.to_string(),
        BudgetPeriod::Week => {
            let iso = date.iso_week_date();
            format!("{:04}-W{:02}", iso.year(), iso.week())
        }
        BudgetPeriod::Month => format!("{:04}-{:02}", date.year(), date.month()),
        BudgetPeriod::Total => "total".to_string(),
    }
}

persisted_names!(BudgetPeriod, name, {
    Day => "day",
    Week => "week",
    Month => "month",
    Total => "total",
});
