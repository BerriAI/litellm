use std::collections::BTreeMap;

use serde_json::Value;

/// Fields a protocol type does not name. Used with `#[serde(flatten)]` so they round-trip.
pub type Extra = BTreeMap<String, Value>;
