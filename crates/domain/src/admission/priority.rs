//! Model-group priority shares (design §8.24.8, appendix A.3.3.1 priority row; plan D14).

use std::collections::BTreeMap;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

/// Admission settings of one model group, stored as `model_groups.admission` JSONB (D14).
/// Missing fields take the v3 defaults; deserialization rejects unknown fields, so a
/// misspelled stored setting fails to load instead of silently taking its default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GroupAdmission {
    /// Reserved share of the group's rpm/tpm per priority class label.
    pub priority_reservation: BTreeMap<String, Decimal>,
    /// Share of requests without a reserved class (default 0.25).
    pub default_priority: Decimal,
    /// Group saturation at or above which the shares are enforced (default 0.50).
    pub saturation_threshold: Decimal,
    /// Output budget injected when a request sets no `max_tokens` (appendix A.3.3.1 D-T3).
    pub default_max_output_tokens: Option<u64>,
}

impl Default for GroupAdmission {
    fn default() -> GroupAdmission {
        GroupAdmission {
            priority_reservation: BTreeMap::new(),
            default_priority: Decimal::new(25, 2),
            saturation_threshold: Decimal::new(50, 2),
            default_max_output_tokens: None,
        }
    }
}
