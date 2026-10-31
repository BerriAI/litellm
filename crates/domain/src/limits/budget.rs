//! Budget admission and alert-threshold decisions (spec §6.1, §8.2, §8.22.2).

use rust_decimal::Decimal;

use crate::money::Money;

/// Mirror of a `budget_accounts` row (§9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccountBalance {
    pub hard_limit: Option<Money>,
    pub soft_limit: Option<Money>,
    pub settled: Money,
    pub reserved: Money,
    pub adjustments: Money,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetDecision {
    Admit,
    Exceeded { available: Money },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AlertThreshold {
    SoftLimit,
    Pct85,
    Pct95,
    Pct100,
}

/// `hard_limit = 0` forbids calls and adjustments never reopen it; arithmetic overflow fails closed.
pub fn check_reservation(balance: &AccountBalance, upper_bound: Money) -> BudgetDecision {
    let Some(hard) = balance.hard_limit else {
        return BudgetDecision::Admit;
    };
    if hard == Money::ZERO {
        return BudgetDecision::Exceeded {
            available: Money::ZERO,
        };
    }
    let Some(remaining) = remaining_budget(balance, hard) else {
        return BudgetDecision::Exceeded {
            available: Money::ZERO,
        };
    };
    if upper_bound.is_negative() || upper_bound > remaining {
        return BudgetDecision::Exceeded {
            available: remaining.max(Money::ZERO),
        };
    }
    BudgetDecision::Admit
}

/// `hard + adjustments - settled - reserved`; negative when overspent; `None` on overflow.
fn remaining_budget(balance: &AccountBalance, hard: Money) -> Option<Money> {
    let effective = hard.checked_add(balance.adjustments).ok()?;
    let committed = balance.settled.checked_add(balance.reserved).ok()?;
    effective.checked_sub(committed).ok()
}

/// Thresholds `t` with `settled_before < t <= settled_after`, in `AlertThreshold` order.
/// Percentage thresholds apply to `E = hard_limit + adjustments`; they are skipped when there
/// is no hard limit, when `hard_limit = 0` (disabled), or when `E` is not positive.
pub fn crossed_thresholds(
    balance: &AccountBalance,
    settled_before: Money,
    settled_after: Money,
) -> Vec<AlertThreshold> {
    let crossed = |t: Money| settled_before < t && t <= settled_after;
    let mut out = Vec::new();
    if balance.soft_limit.is_some_and(crossed) {
        out.push(AlertThreshold::SoftLimit);
    }
    let effective = match balance.hard_limit {
        Some(hard) if hard != Money::ZERO => hard.checked_add(balance.adjustments).ok(),
        _ => None,
    };
    if let Some(e) = effective.filter(|e| e.amount() > Decimal::ZERO) {
        for (pct, which) in [
            (Decimal::new(85, 2), AlertThreshold::Pct85),
            (Decimal::new(95, 2), AlertThreshold::Pct95),
            (Decimal::ONE, AlertThreshold::Pct100),
        ] {
            if e.amount()
                .checked_mul(pct)
                .is_some_and(|t| crossed(Money::new(t)))
            {
                out.push(which);
            }
        }
    }
    out
}
