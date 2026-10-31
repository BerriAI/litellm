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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    pub hard_limit: Option<Money>,
    pub soft_limit: Option<Money>,
    pub period: BudgetPeriod,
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
pub struct RateLimits {
    pub rpm: Option<u64>,
    pub tpm: Option<u64>,
    #[serde(default)]
    pub tpm_basis: TpmBasis,
    pub max_concurrency: Option<u32>,
    pub tpd: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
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
