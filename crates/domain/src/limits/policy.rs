//! Declarative limit policy stored as JSONB (spec §6.1).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::period::BudgetPeriod;
use crate::money::Money;
use crate::resource::ResourceRef;
use crate::router::budget_window::RoutingBudget;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LimitPolicyError {
    #[error("{field} must not be negative")]
    NegativeLimit { field: &'static str },
    #[error("soft_limit must not exceed hard_limit")]
    SoftAboveHard,
    #[error("{field} exceeds the supported maximum")]
    RateTooLarge { field: &'static str },
    #[error("routing_budget must be greater than zero")]
    RoutingBudget,
    #[error("routing_budget is only a setting of a tag")]
    RoutingBudgetNotForThisScope,
}

/// `hard_limit = 0` means calls are forbidden; `None` means unlimited.
/// Deserialization rejects unknown fields and runs `validate`, so a stored policy with a
/// misspelled or invalid budget fails to load instead of silently admitting calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "BudgetShape")]
pub struct Budget {
    pub hard_limit: Option<Money>,
    pub soft_limit: Option<Money>,
    pub period: BudgetPeriod,
}

/// The wire shape of `Budget` before validation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BudgetShape {
    hard_limit: Option<Money>,
    soft_limit: Option<Money>,
    period: BudgetPeriod,
}

impl TryFrom<BudgetShape> for Budget {
    type Error = LimitPolicyError;

    fn try_from(shape: BudgetShape) -> Result<Budget, LimitPolicyError> {
        let budget = Budget {
            hard_limit: shape.hard_limit,
            soft_limit: shape.soft_limit,
            period: shape.period,
        };
        budget.validate()?;
        Ok(budget)
    }
}

impl Budget {
    pub fn validate(&self) -> Result<(), LimitPolicyError> {
        if self.hard_limit.is_some_and(|m| m.is_negative()) {
            return Err(LimitPolicyError::NegativeLimit {
                field: "hard_limit",
            });
        }
        if self.soft_limit.is_some_and(|m| m.is_negative()) {
            return Err(LimitPolicyError::NegativeLimit {
                field: "soft_limit",
            });
        }
        match (self.soft_limit, self.hard_limit) {
            (Some(soft), Some(hard)) if soft > hard => Err(LimitPolicyError::SoftAboveHard),
            _ => Ok(()),
        }
    }

    /// At least as tight as `parent`: when `parent` has a hard limit, this budget has one in the
    /// same period and it is no larger (a different period is never within: fail closed).
    pub fn within(&self, parent: &Budget) -> bool {
        match parent.hard_limit {
            None => true,
            Some(limit) => {
                self.period == parent.period && self.hard_limit.is_some_and(|own| own <= limit)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TpmBasis {
    Input,
    Output,
    #[default]
    Total,
}

/// Largest `rpm`/`tpm`/`tpd`: keeps every limiter intermediate below 2^53, which the Redis Lua
/// doubles represent exactly (the window is a fixed 60 000 ms).
pub const RATE_LIMIT_MAX: u64 = 10_000_000_000;

/// Largest `max_concurrency`.
pub const MAX_CONCURRENCY_MAX: u32 = 1_000_000;

/// When a rate limit applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Enforce {
    #[default]
    Always,
    OnUpstreamPressure,
}

impl Enforce {
    /// Whether a scope's rpm/tpm limits are judged for this request (plan D39); the counters are
    /// kept either way.
    pub fn applies(self, upstream_pressure: bool) -> bool {
        match self {
            Enforce::Always => true,
            Enforce::OnUpstreamPressure => upstream_pressure,
        }
    }
}

/// Deserialization rejects values above `RATE_LIMIT_MAX` / `MAX_CONCURRENCY_MAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(try_from = "RateLimitsShape")]
pub struct RateLimits {
    pub rpm: Option<u64>,
    pub tpm: Option<u64>,
    pub tpm_basis: TpmBasis,
    pub max_concurrency: Option<u32>,
    pub tpd: Option<u64>,
    pub enforce: Enforce,
    pub count_cache_read: bool,
    /// Tokens the scope may have queued in batches at once (design §8.18.6.4); `None` is unlimited.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enqueued_tokens: Option<u64>,
}

/// The wire shape of `RateLimits` before validation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RateLimitsShape {
    rpm: Option<u64>,
    tpm: Option<u64>,
    #[serde(default)]
    tpm_basis: TpmBasis,
    max_concurrency: Option<u32>,
    tpd: Option<u64>,
    #[serde(default)]
    enforce: Enforce,
    #[serde(default)]
    count_cache_read: bool,
    enqueued_tokens: Option<u64>,
}

impl TryFrom<RateLimitsShape> for RateLimits {
    type Error = LimitPolicyError;

    fn try_from(shape: RateLimitsShape) -> Result<RateLimits, LimitPolicyError> {
        let rates = RateLimits {
            rpm: shape.rpm,
            tpm: shape.tpm,
            tpm_basis: shape.tpm_basis,
            max_concurrency: shape.max_concurrency,
            tpd: shape.tpd,
            enforce: shape.enforce,
            count_cache_read: shape.count_cache_read,
            enqueued_tokens: shape.enqueued_tokens,
        };
        rates.validate()?;
        Ok(rates)
    }
}

impl RateLimits {
    pub fn validate(&self) -> Result<(), LimitPolicyError> {
        for (field, value) in [
            ("rpm", self.rpm),
            ("tpm", self.tpm),
            ("tpd", self.tpd),
            ("enqueued_tokens", self.enqueued_tokens),
        ] {
            if value.is_some_and(|v| v > RATE_LIMIT_MAX) {
                return Err(LimitPolicyError::RateTooLarge { field });
            }
        }
        if self
            .max_concurrency
            .is_some_and(|v| v > MAX_CONCURRENCY_MAX)
        {
            return Err(LimitPolicyError::RateTooLarge {
                field: "max_concurrency",
            });
        }
        Ok(())
    }

    /// At least as tight as `parent` on every limit `parent` sets (a limit that is unset here
    /// while `parent` sets it is wider), and the same basis for token limits.
    pub fn within(&self, parent: &RateLimits) -> bool {
        fn tight<T: PartialOrd>(own: Option<T>, parent: Option<T>) -> bool {
            parent.is_none_or(|limit| own.is_some_and(|own| own <= limit))
        }
        tight(self.rpm, parent.rpm)
            && tight(self.tpm, parent.tpm)
            && tight(self.tpd, parent.tpd)
            && tight(self.max_concurrency, parent.max_concurrency)
            && tight(self.enqueued_tokens, parent.enqueued_tokens)
            && (parent.tpm.is_none() || self.tpm_basis == parent.tpm_basis)
    }
}

/// Every invariant of a policy is a budget invariant, and each `Budget` validates while it
/// deserializes, so a deserialized policy is always valid.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitPolicy {
    #[serde(default)]
    pub budget: Option<Budget>,
    #[serde(default)]
    pub rate: Option<RateLimits>,
    /// JSON has no non-string map keys, so this is a sequence of `[ref, budget]` pairs.
    #[serde(default, with = "crate::serde_pairs")]
    pub resource_budgets: BTreeMap<ResourceRef, Budget>,
    /// Per-resource (model-level) rate limits, same pair shape as `resource_budgets`.
    #[serde(default, with = "crate::serde_pairs")]
    pub resource_rates: BTreeMap<ResourceRef, RateLimits>,
    /// The routing budget of a tag (§8.24.8): above it the deployments carrying the tag are left
    /// out of routing for the rest of the window. Only a tag may set it; it is a routing
    /// preference, not a hard budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_budget: Option<RoutingBudget>,
}

impl LimitPolicy {
    /// Checks every budget and rate limit of a policy built in memory (a deserialized policy
    /// is already valid); the management write paths call it before storing (§6.1).
    pub fn validate(&self) -> Result<(), LimitPolicyError> {
        if self.routing_budget.is_some() {
            return Err(LimitPolicyError::RoutingBudgetNotForThisScope);
        }
        self.validate_limits()
    }

    /// [`LimitPolicy::validate`] for the policy of a tag, which may carry a routing budget.
    pub fn validate_for_tag(&self) -> Result<(), LimitPolicyError> {
        if self
            .routing_budget
            .as_ref()
            .is_some_and(|budget| !budget.is_valid())
        {
            return Err(LimitPolicyError::RoutingBudget);
        }
        self.validate_limits()
    }

    fn validate_limits(&self) -> Result<(), LimitPolicyError> {
        let budgets = self.budget.iter().chain(self.resource_budgets.values());
        for budget in budgets {
            budget.validate()?;
        }
        let rates = self.rate.iter().chain(self.resource_rates.values());
        for rate in rates {
            rate.validate()?;
        }
        Ok(())
    }

    /// Whether this policy binds at least as tightly as `parent` on everything `parent` limits:
    /// a hard budget of the same period and no larger, every rate limit set and no larger, and
    /// the same for each per-resource entry. What `parent` leaves unlimited is free.
    pub fn within(&self, parent: &LimitPolicy) -> bool {
        let budget_ok = parent
            .budget
            .is_none_or(|p| self.budget.is_some_and(|c| c.within(&p)));
        let rate_ok = parent
            .rate
            .is_none_or(|p| self.rate.is_some_and(|c| c.within(&p)));
        budget_ok
            && rate_ok
            && parent.resource_budgets.iter().all(|(resource, p)| {
                self.resource_budgets
                    .get(resource)
                    .is_some_and(|c| c.within(p))
            })
            && parent.resource_rates.iter().all(|(resource, p)| {
                self.resource_rates
                    .get(resource)
                    .is_some_and(|c| c.within(p))
            })
    }
}
