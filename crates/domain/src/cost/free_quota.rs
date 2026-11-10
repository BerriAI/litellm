//! The free request quota of an entry (`search_free_requests`, spec §6.4, §8.23.9): the units a
//! call takes from it and the price of the call without them. The quota is counted per
//! `(credential, shared group, period)` and only the settlement transaction writes the count.

use jiff::Timestamp;
use jiff::tz::TimeZone;
use rust_decimal::Decimal;

use crate::cost::apply::{CostBreakdown, CostError, CostLine};
use crate::cost::meter::Meter;
use crate::cost::price::{FreePeriod, FreeRequests};
use crate::ids::CredentialId;
use crate::money::{Money, Quantity};

/// What one settled call takes from a free quota: `units` of `meter` counted against `allowance`
/// in the counter row `(credential, group, period_start)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeQuotaClaim {
    pub credential: CredentialId,
    pub group: String,
    pub period_start: Timestamp,
    pub allowance: u64,
    pub units: u64,
    pub meter: Meter,
}

/// The units of a call that the quota pays for: `max(0, min(units, allowance - (total_after -
/// units)))`, where `total_after` is the counter after the call's units were added.
pub fn freed_units(allowance: u64, units: u64, total_after: u64) -> u64 {
    let before = total_after.saturating_sub(units);
    units.min(allowance.saturating_sub(before))
}

/// The start of the UTC day or month that contains `at`.
pub fn period_start(period: FreePeriod, at: Timestamp) -> Result<Timestamp, jiff::Error> {
    let date = at.to_zoned(TimeZone::UTC).date();
    let first = match period {
        FreePeriod::Day => date,
        FreePeriod::Month => date.first_of_month(),
    };
    first.to_zoned(TimeZone::UTC).map(|start| start.timestamp())
}

/// The counter group of a quota: its `shared_group`, else the catalog model id (the quota is the
/// model's own).
pub fn group_key(free: &FreeRequests, model: &str) -> String {
    free.shared_group
        .clone()
        .unwrap_or_else(|| model.to_owned())
}

/// `breakdown` with `freed` units of `meter` not charged: that line's quantity, amount and the
/// total shrink together, so the three always agree.
pub fn discount(
    breakdown: CostBreakdown,
    freed: u64,
    meter: &Meter,
) -> Result<CostBreakdown, CostError> {
    let lines = breakdown
        .lines
        .into_iter()
        .map(|line| {
            if line.meter != *meter {
                return Ok(line);
            }
            let kept = line
                .quantity
                .value()
                .checked_sub(Decimal::from(freed))
                .map_or(Decimal::ZERO, |left| left.max(Decimal::ZERO));
            let quantity = Quantity::new(kept)?;
            Ok(CostLine {
                amount: line.unit_price.times(quantity)?,
                quantity,
                ..line
            })
        })
        .collect::<Result<Vec<_>, CostError>>()?;
    let total = lines
        .iter()
        .try_fold(Money::ZERO, |sum, line| sum.checked_add(line.amount))?;
    Ok(CostBreakdown {
        total,
        lines,
        ..breakdown
    })
}
