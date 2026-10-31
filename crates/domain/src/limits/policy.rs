//! Declarative limit policy stored as JSONB (spec §6.1).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::period::BudgetPeriod;
use crate::money::Money;
use crate::resource::ResourceRef;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LimitPolicyError {
    #[error("{field} must not be negative")]
    NegativeLimit { field: &'static str },
    #[error("soft_limit must not exceed hard_limit")]
    SoftAboveHard,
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
    fn validate(&self) -> Result<(), LimitPolicyError> {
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TpmBasis {
    Input,
    Output,
    #[default]
    Total,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimits {
    pub rpm: Option<u64>,
    pub tpm: Option<u64>,
    #[serde(default)]
    pub tpm_basis: TpmBasis,
    pub max_concurrency: Option<u32>,
    pub tpd: Option<u64>,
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
    #[serde(default, with = "resource_budget_pairs")]
    pub resource_budgets: BTreeMap<ResourceRef, Budget>,
}

impl LimitPolicy {
    pub fn validate(&self) -> Result<(), LimitPolicyError> {
        if let Some(budget) = &self.budget {
            budget.validate()?;
        }
        self.resource_budgets
            .values()
            .try_for_each(Budget::validate)
    }
}

mod resource_budget_pairs {
    use std::collections::BTreeMap;

    use serde::de::Error;
    use serde::{Deserialize, Deserializer, Serializer};

    use super::Budget;
    use crate::resource::ResourceRef;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<ResourceRef, Budget>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(map.iter())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<ResourceRef, Budget>, D::Error> {
        let pairs = Vec::<(ResourceRef, Budget)>::deserialize(deserializer)?;
        let mut map = BTreeMap::new();
        for (resource, budget) in pairs {
            if map.insert(resource, budget).is_some() {
                return Err(D::Error::custom("duplicate resource in resource_budgets"));
            }
        }
        Ok(map)
    }
}
