//! Bridges B1–B10 request direction and target selection (§7.5, D18): the client requests are
//! written here; every expected target body is written out independently of the bridge code.

mod b1_b6;
mod b7_b10;
mod select;

use litellm_app::bridge::{BridgeCx, BridgeError, EffortTable, Fidelity, LossyReport, ModelCaps};
use litellm_domain::router::policy::UnsupportedPolicy;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

pub(crate) const MODEL: &str = "target-model";

pub(crate) fn parse<T: DeserializeOwned>(value: Value) -> T {
    serde_json::from_value(value).unwrap()
}

pub(crate) fn json<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

pub(crate) fn cx<'a>(
    table: &'a EffortTable,
    caps: ModelCaps,
    policy: UnsupportedPolicy,
) -> BridgeCx<'a> {
    BridgeCx {
        target_model: MODEL,
        target_model_caps: caps,
        same_provider_family: false,
        unsupported: policy,
        catalog_max_output: Some(8192),
        effort_table: table,
    }
}

pub(crate) fn has(report: &LossyReport, field: &str, fidelity: Fidelity) -> bool {
    report
        .fields
        .iter()
        .any(|(name, seen)| name == field && *seen == fidelity)
}

pub(crate) fn unsupported(field: &str) -> BridgeError {
    BridgeError::Unsupported {
        field: field.to_owned(),
    }
}
