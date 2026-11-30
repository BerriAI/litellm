//! The configuration check generated from the manifest (design §8.19.6): which fields a kind
//! accepts, with the path of the first one it refuses.

use litellm_domain::integrations::IntegrationKind;
use litellm_infra_integrations_core::schema::{ManifestSchemas, validate};
use litellm_ports::integration::ConfigSchemas;
use serde_json::{Value, json};

fn schemas() -> ManifestSchemas {
    ManifestSchemas::load().unwrap()
}

fn refused(config: &Value) -> Option<String> {
    schemas().check(IntegrationKind::GenericApi, config).err()
}

#[test]
fn every_kind_has_a_schema_that_refuses_unknown_fields() {
    let schemas = schemas();
    for kind in IntegrationKind::ALL {
        let (documented, surprising) = match kind {
            IntegrationKind::Internal => (
                json!({"consumer": "probe"}),
                json!({"consumer": "probe", "surprise": true}),
            ),
            _ => (
                json!({"endpoint": "https://hooks.example.com/x"}),
                json!({"surprise": true}),
            ),
        };
        assert_eq!(schemas.check(kind, &documented), Ok(()), "{kind:?}");
        assert_eq!(
            schemas.check(kind, &surprising),
            Err("surprise".to_owned()),
            "{kind:?}"
        );
    }
}

#[test]
fn generic_api_accepts_its_documented_fields() {
    let config = json!({
        "endpoint": "https://hooks.example.com/x",
        "headers": {"X-Tenant": "a", "X-Region": "eu"},
        "log_format": "ndjson",
        "event_kinds": ["usage", "usage_failed"],
        "signing": {"secret_ref": "cred", "secret_next_ref": "cred2"},
        "template": "sumologic"
    });
    assert_eq!(refused(&config), None);
}

#[test]
fn the_path_names_the_first_refused_field() {
    let cases = [
        (json!({"endpoint": 5}), "endpoint"),
        (json!({"endpoint": null}), "endpoint"),
        (json!({"headers": {"X-A": 1}}), "headers.X-A"),
        (json!({"headers": ["a"]}), "headers"),
        (json!({"log_format": "xml"}), "log_format"),
        (json!({"log_format": 3}), "log_format"),
        (json!({"event_kinds": ["usage", 3]}), "event_kinds[1]"),
        (json!({"event_kinds": "usage"}), "event_kinds"),
        (json!({"signing": {"surprise": 1}}), "signing.surprise"),
        (
            json!({"signing": {"secret_ref": false}}),
            "signing.secret_ref",
        ),
        (json!({"signing": "x"}), "signing"),
    ];
    for (config, path) in cases {
        assert_eq!(refused(&config), Some(path.to_owned()), "{config}");
    }
}

#[test]
fn a_config_that_is_not_an_object_is_refused_at_the_root() {
    for config in [json!(null), json!([]), json!("x"), json!(1)] {
        assert_eq!(refused(&config), Some(String::new()), "{config}");
    }
}

#[test]
fn the_vocabulary_checks_required_integers_and_closed_objects() {
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["name"],
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "on": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "object", "additionalProperties": false, "properties": {"k": {"type": "string"}}}}
        }
    });
    let ok = json!({"name": "a", "count": 3, "ratio": 0.5, "on": true, "tags": [{"k": "v"}]});
    assert_eq!(validate(&schema, &ok), Ok(()));
    let cases = [
        (json!({}), "name"),
        (json!({"name": "a", "count": 1.5}), "count"),
        (json!({"name": "a", "count": "3"}), "count"),
        (json!({"name": "a", "ratio": "x"}), "ratio"),
        (json!({"name": "a", "on": 1}), "on"),
        (
            json!({"name": "a", "tags": [{"k": "v"}, {"z": 1}]}),
            "tags[1].z",
        ),
        (json!({"name": "a", "extra": 1}), "extra"),
    ];
    for (config, path) in cases {
        assert_eq!(validate(&schema, &config), Err(path.to_owned()), "{config}");
    }
}

#[test]
fn a_schema_without_a_known_type_refuses_everything() {
    assert_eq!(validate(&json!({}), &json!({})), Err(String::new()));
    assert_eq!(
        validate(&json!({"type": "null"}), &json!(null)),
        Err(String::new())
    );
}
