//! The provider-accounting (O2) reconciliation formulas of adr_010 section 5.

const ESTIMATED_USAGE_TOLERANCE: f64 = 0.05;
const COST_RELATIVE_TOLERANCE: f64 = 0.001;
const ESTIMATED_COST_TOLERANCE: f64 = 0.05;
const MIN_RECONCILED_COST_USD: f64 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum O2Outcome {
    Within,
    Outside,
    NotReconcilable,
}

impl O2Outcome {
    fn from_bool(within: bool) -> O2Outcome {
        if within {
            O2Outcome::Within
        } else {
            O2Outcome::Outside
        }
    }
}

/// `|sum_gw - provider_total| <= granularity * lines`, for upstream-reported meters.
pub fn usage_within(sum_gw: f64, provider_total: f64, granularity: f64, lines: u64) -> bool {
    (sum_gw - provider_total).abs() <= granularity * lines as f64
}

/// `|sum_est - provider_total| <= 0.05 * provider_total`, for estimated meters.
pub fn estimated_usage_within(sum_est: f64, provider_total: f64) -> bool {
    (sum_est - provider_total).abs() <= ESTIMATED_USAGE_TOLERANCE * provider_total
}

/// `|d * sum_gw - c_bill| <= lines * quantum / 2 + 0.001 * c_bill + 0.05 * estimated_cost_sum`.
/// A bill under USD 5.00 is not reconciled.
pub fn cost_within(
    d: f64,
    sum_gw: f64,
    c_bill: f64,
    lines: u64,
    quantum: f64,
    estimated_cost_sum: f64,
) -> O2Outcome {
    if c_bill < MIN_RECONCILED_COST_USD {
        return O2Outcome::NotReconcilable;
    }
    let tolerance = lines as f64 * quantum / 2.0
        + COST_RELATIVE_TOLERANCE * c_bill
        + ESTIMATED_COST_TOLERANCE * estimated_cost_sum;
    O2Outcome::from_bool((d * sum_gw - c_bill).abs() <= tolerance)
}
