//! The `metadata` of a key or a team that the Rust app reads, an allowlist both rows share.

use std::collections::BTreeMap;

use litellm_python_compat::{Value, json};
use litellm_redis_store::auth_cache::Bag;
use serde::Deserialize;
use serde_json::Map;

/// The `metadata` the Rust app honors: the row's own limit for each model it names one for,
/// which `/key/generate` and `/team/new` store from `model_rpm_limit` and `model_tpm_limit`, and
/// the priority class `dynamic_rate_limiter_v3` counts the row under, when it is written as text.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Metadata {
    #[serde(default)]
    pub(super) model_rpm_limit: BTreeMap<String, i64>,
    #[serde(default)]
    pub(super) model_tpm_limit: BTreeMap<String, i64>,
    pub(super) priority: Option<String>,
}

/// What LiteLLM writes in a key's `metadata` to say where the key came from. Python logs each with
/// the rest of the metadata and reads none of them for an inference call: `service_account_id` is
/// only read under `service_account_settings`, a setting `admit` leaves to Python. A team's
/// metadata has no such list, since Python logs it beside the key's and the Rust app does not.
const KEY_LABELS: &[&str] = &[
    "service_account_id",
    "auto_registered",
    "jwt_claim_field",
    "jwt_claim_value",
    "created_via",
    "moyai_url",
    "connected_by",
];

impl Metadata {
    /// `None` when `metadata` holds anything else, or a limit that is not a whole number.
    pub(super) fn read(metadata: &Bag) -> Option<Self> {
        Self::of(metadata.entries().to_vec())
    }

    /// [`Self::read`] of a key's `metadata`, which may hold [`KEY_LABELS`] too.
    pub(super) fn read_for_key(metadata: &Bag) -> Option<Self> {
        let entries = metadata
            .entries()
            .iter()
            .filter(|(name, _)| !matches!(name, Value::Str(name) if KEY_LABELS.contains(&name.as_str())))
            .cloned()
            .collect();
        Self::of(entries)
    }

    fn of(entries: Vec<(Value, Value)>) -> Option<Self> {
        if entries.is_empty() {
            return Some(Self::default());
        }
        let text = json::dumps(&Value::Dict(entries)).ok()?;
        serde_json::from_str(&text).ok()
    }
}

/// `metadata` as a JSON object in the order it was written, which the proxy's
/// `strip_callback_config` leaves whole for a row whose [`Metadata`] was read.
pub(super) fn to_logged_json(metadata: &Bag) -> Map<String, serde_json::Value> {
    match json::to_json(&Value::Dict(metadata.entries().to_vec())) {
        Ok(serde_json::Value::Object(entries)) => entries,
        _ => Map::new(),
    }
}
