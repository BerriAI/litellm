//! The daily fixed cost of a provisioned-throughput (PTU) deployment (D30).

use jiff::Timestamp;
use rust_decimal::Decimal;

use crate::money::Money;

/// What a PTU deployment is charged for one UTC day.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DailyCharge {
    pub hours: u64,
    pub amount: Money,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PtuChargeError {
    #[error("ptu charge overflow")]
    Overflow,
}

/// The charge of the UTC day `[day_start, day_end)` (D30): active hours
/// `ceil((day_end − max(day_start, created_at)) / 1 h)` times `ptu_count × cost_per_ptu_per_hour`,
/// while the deployment is enabled now (the admin-state history is not replayed). A disabled
/// deployment, or one created at or after `day_end`, is charged nothing (`None`).
pub fn daily_charge(
    day_start: Timestamp,
    day_end: Timestamp,
    created_at: Timestamp,
    enabled: bool,
    ptu_count: u32,
    cost_per_ptu_per_hour: Decimal,
) -> Result<Option<DailyCharge>, PtuChargeError> {
    let from = day_start.max(created_at);
    if !enabled || from >= day_end {
        return Ok(None);
    }
    let active = day_end.duration_since(from);
    let whole = u64::try_from(active.as_secs()).map_err(|_| PtuChargeError::Overflow)?;
    let hours = whole / 3600 + u64::from(whole % 3600 != 0 || active.subsec_nanos() != 0);
    let amount = Decimal::from(ptu_count)
        .checked_mul(cost_per_ptu_per_hour)
        .and_then(|per_hour| per_hour.checked_mul(Decimal::from(hours)))
        .ok_or(PtuChargeError::Overflow)?;
    Ok(Some(DailyCharge {
        hours,
        amount: Money::new(amount),
    }))
}
