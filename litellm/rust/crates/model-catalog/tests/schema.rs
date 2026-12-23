#![cfg(feature = "schema")]

use litellm_model_catalog::{
    BUNDLED_REGISTRY, Catalog, model_entry_json_schema, registry_json_schema,
};
use rstest::rstest;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

fn schema() -> Value {
    serde_json::to_value(model_entry_json_schema()).expect("generated schema serializes")
}

fn checked_in_catalog() -> Value {
    serde_json::from_slice(BUNDLED_REGISTRY).unwrap()
}

fn registry_validator() -> jsonschema::Validator {
    let schema = serde_json::to_value(registry_json_schema()).unwrap();
    jsonschema::options()
        .should_validate_formats(true)
        .build(&schema)
        .expect("generated registry schema is valid")
}

#[test]
fn generated_registry_schema_validates_checked_in_catalog() {
    let catalog = checked_in_catalog();
    let validator = registry_validator();
    let errors: Vec<_> = validator
        .iter_errors(&catalog)
        .map(|error| error.to_string())
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
}

#[rstest]
#[case(json!({"example": {"litellm_provider": "test"}}))]
#[case(json!({"example": {"litellm_provider": "test", "future_field": true}}))]
#[case(json!({"sample_spec": {"litellm_provider": "placeholder"}}))]
#[case(json!({"example": {"litellm_provider": "test"}, "example-latest": {"alias_of": "example"}}))]
fn generated_registry_schema_keeps_reader_compatibility(#[case] document: Value) {
    assert!(registry_validator().is_valid(&document));
}

#[rstest]
#[case::missing_provider(json!({"mode": "chat"}))]
#[case::negative_cost(json!({"litellm_provider": "test", "input_cost_per_token": -1}))]
#[case::negative_guardrail_cost(json!({"litellm_provider": "test", "guardrail_cost_per_unit": {"unit": -1}}))]
#[case::negative_search_cost(json!({"litellm_provider": "test", "search_context_cost_per_query": {"search_context_size_low": -1}}))]
#[case::negative_tier_cost(json!({"litellm_provider": "test", "tiered_pricing": [{"input_cost_per_token": -1}]}))]
#[case::negative_tier_range(json!({"litellm_provider": "test", "tiered_pricing": [{"range": [-1, 2]}]}))]
#[case::low_uplift(json!({"litellm_provider": "test", "regional_endpoint_uplift_multiplier": 0.5}))]
#[case::nullable_cost(json!({"litellm_provider": "test", "input_cost_per_token": null}))]
#[case::invalid_mode(json!({"litellm_provider": "test", "mode": "telepathy"}))]
#[case::invalid_date(json!({"litellm_provider": "test", "deprecation_date": "2026-02-31"}))]
#[case::invalid_hours(json!({"litellm_provider": "test", "off_peak_pricing": {"hours_utc": "25:00-01:00"}}))]
#[case::empty_windows(json!({"litellm_provider": "test", "off_peak_pricing": {"windows": []}}))]
#[case::invalid_weekday(json!({"litellm_provider": "test", "off_peak_pricing": {"windows": [{"hours_utc": "00:00-01:00", "weekdays": [0]}]}}))]
#[case::invalid_aliases(json!({"litellm_provider": "test", "aliases": "wrong"}))]
#[case::alias_of_on_a_model(json!({"litellm_provider": "test", "alias_of": "other"}))]
#[case::alias_row_with_other_fields(json!({"alias_of": "other", "mode": "chat"}))]
#[case::alias_of_not_a_string(json!({"alias_of": 4}))]
#[case::non_object_model(json!(4))]
fn generated_registry_schema_rejects_invalid_entries(#[case] entry: Value) {
    assert!(!registry_validator().is_valid(&json!({"example": entry})));
}

#[test]
fn generated_schema_covers_catalog_fields() {
    let catalog = checked_in_catalog();
    let schema = schema();
    let any_value = |keys: &Value| -> Map<String, Value> {
        keys.as_object()
            .expect("schema keys are an object")
            .keys()
            .map(|key| (key.clone(), json!({})))
            .collect()
    };
    let keys_only = json!({
        "type": "object",
        "properties": any_value(&schema["properties"]),
        "patternProperties": any_value(&schema["patternProperties"]),
        "additionalProperties": false,
    });
    let registry = serde_json::to_value(registry_json_schema()).unwrap();
    let sections = registry["properties"]
        .as_object()
        .expect("registry has sections");
    let fields: Map<String, Value> = catalog
        .as_object()
        .expect("catalog is an object")
        .iter()
        .filter(|(name, _)| !sections.contains_key(*name))
        .flat_map(|(_, entry)| entry.as_object().expect("model entry is an object").keys())
        .map(|name| (name.clone(), Value::Null))
        .collect();
    let missing: Vec<_> = jsonschema::validator_for(&keys_only)
        .unwrap()
        .iter_errors(&Value::Object(fields))
        .map(|error| error.to_string())
        .collect();

    assert!(
        missing.is_empty(),
        "fields missing from schema: {missing:?}"
    );
}

#[test]
fn the_schema_and_the_guard_take_the_same_scheduled_keys() {
    let catalog = checked_in_catalog();
    let schema = schema();
    let registry = serde_json::to_value(registry_json_schema()).unwrap();
    let sections = registry["properties"]
        .as_object()
        .expect("registry has sections");
    let named_by_schema = [
        &schema["properties"],
        &schema["$defs"]["ScheduledPriceChange"]["properties"],
    ]
    .into_iter()
    .flat_map(|properties| {
        properties
            .as_object()
            .expect("properties are an object")
            .keys()
    });
    let written_in_catalog = catalog
        .as_object()
        .expect("catalog is an object")
        .iter()
        .filter(|(name, _)| !sections.contains_key(*name))
        .flat_map(|(_, entry)| entry.as_object().expect("model entry is an object").keys());
    let keys: BTreeSet<&str> = named_by_schema
        .chain(written_in_catalog)
        .map(String::as_str)
        .chain(["input_cost_per_tokne"])
        .collect();
    let validator = jsonschema::validator_for(&schema).unwrap();
    let removing = |key: &str| {
        let entry: Map<String, Value> = [
            (key.to_owned(), Value::Null),
            ("effective_at".to_owned(), json!("2027-01-01T00:00:00Z")),
        ]
        .into_iter()
        .collect();
        let Value::Object(row) =
            json!({"litellm_provider": "openai", "scheduled_pricing": [entry]})
        else {
            unreachable!("a row is an object")
        };
        row
    };
    let taken_by_guard: BTreeSet<&str> = keys
        .iter()
        .copied()
        .filter(|key| Catalog::row_errors("m", &removing(key)).is_empty())
        .collect();
    let taken_by_schema: BTreeSet<&str> = keys
        .iter()
        .copied()
        .filter(|key| validator.is_valid(&Value::Object(removing(key))))
        .collect();

    assert_eq!(taken_by_guard, taken_by_schema);
    assert!(
        ["input_cost_per_token", "tiered_pricing", "off_peak_pricing"]
            .iter()
            .all(|key| taken_by_guard.contains(key)),
        "{taken_by_guard:?}"
    );
}

#[rstest]
#[case("Mode", "chat")]
#[case("EffortLevel", "high")]
#[case("InputModality", "image")]
fn generated_schema_includes_enum_values(#[case] definition: &str, #[case] value: &str) {
    let schema = schema();
    let variants = schema["$defs"][definition]["enum"]
        .as_array()
        .expect("enum definition has variants");

    assert!(variants.iter().any(|variant| variant == value));
}

#[test]
fn generated_schema_includes_nested_pricing_types() {
    let schema = schema();
    let definitions = schema["$defs"].as_object().expect("schema has definitions");

    assert!(definitions.contains_key("OffPeakPricing"));
    assert!(definitions.contains_key("TieredRate"));
    assert!(definitions.contains_key("UtcHours"));
}
