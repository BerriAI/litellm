//! Bridges B1–B10 request direction and target selection (§7.5, D18): the client requests are
//! written here; every expected target body is written out independently of the bridge code.

mod audio_speech;
mod b1_b6;
mod b7_b10;
mod recorded_b1_b5;
mod recorded_b6_b10;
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

#[test]
fn bridge_lossy_counter_counts_lossy_fields_only() {
    use litellm_app::bridge::Bridge;
    use litellm_infra_telemetry::metrics::MetricsRegistry;

    let registry = MetricsRegistry::new(std::collections::BTreeSet::new()).unwrap();
    let report = LossyReport {
        fields: vec![
            ("metadata".to_owned(), Fidelity::Lossy),
            ("messages.name".to_owned(), Fidelity::Lossy),
            ("top_k".to_owned(), Fidelity::Unsupported),
            ("stop".to_owned(), Fidelity::Mapped),
            ("model".to_owned(), Fidelity::Exact),
        ],
        omitted: 0,
    };
    report.record(Bridge::B3, &registry);
    report.record(Bridge::B3, &registry);
    let text = registry.render();
    assert!(
        text.contains(r#"litellm_bridge_lossy_total{bridge="b3",field="metadata"} 2"#),
        "{text}"
    );
    assert!(
        text.contains(r#"litellm_bridge_lossy_total{bridge="b3",field="messages.name"} 2"#),
        "{text}"
    );
    for not_counted in ["top_k", "stop", "model"] {
        assert!(!text.contains(not_counted), "{text}");
    }
}

#[test]
fn image_urls_are_refused_for_a_vision_flag_that_is_false_and_for_one_the_catalog_omits() {
    use litellm_domain::cost::catalog::Capabilities;
    let flags = |supports: &[&str], unsupported: &[&str]| Capabilities {
        supports: supports.iter().map(|s| (*s).to_owned()).collect(),
        unsupported: unsupported.iter().map(|s| (*s).to_owned()).collect(),
        ..Capabilities::default()
    };
    assert!(ModelCaps::of_catalog(&flags(&["vision"], &[])).image_url_source);
    assert!(
        !ModelCaps::of_catalog(&flags(&[], &["vision"])).image_url_source,
        "stated false"
    );
    assert!(
        !ModelCaps::of_catalog(&flags(&["tool_choice"], &[])).image_url_source,
        "unknown stays fail-closed"
    );
}
