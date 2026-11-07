//! The configuration check of a destination (§8.19.6): the JSON Schema the manifest generates
//! for every kind, applied to what an admin writes. The schema vocabulary is the closed set the
//! generator accepts (type, properties, additionalProperties, items, enum, required), so a
//! keyword the checker would not enforce never reaches a schema.

use std::collections::BTreeMap;

use litellm_domain::integrations::IntegrationKind;
use litellm_ports::integration::ConfigSchemas;
use serde_json::{Map, Value};

use crate::schema_table_gen::SCHEMAS;

#[derive(Debug, thiserror::Error)]
pub enum SchemaLoadError {
    #[error("the generated schema of {kind} is not valid JSON")]
    Unparsable { kind: &'static str },
}

/// The schemas of every kind, parsed once.
pub struct ManifestSchemas {
    schemas: BTreeMap<IntegrationKind, Value>,
}

impl ManifestSchemas {
    pub fn load() -> Result<Self, SchemaLoadError> {
        let schemas = SCHEMAS
            .iter()
            .map(|(kind, text)| {
                serde_json::from_str(text)
                    .map(|schema| (*kind, schema))
                    .map_err(|_| SchemaLoadError::Unparsable { kind: kind.id() })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { schemas })
    }
}

impl ConfigSchemas for ManifestSchemas {
    fn check(&self, kind: IntegrationKind, config: &Value) -> Result<(), String> {
        let schema = self.schemas.get(&kind).ok_or_else(String::new)?;
        validate(schema, config)
    }

    fn schema(&self, kind: IntegrationKind) -> Option<Value> {
        self.schemas.get(&kind).cloned()
    }
}

/// `Err` carries the path of the first field the schema refuses, empty for the value itself.
pub fn validate(schema: &Value, value: &Value) -> Result<(), String> {
    walk(schema, value, "")
}

fn child(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

fn type_matches(kind: &str, value: &Value) -> bool {
    match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        _ => false,
    }
}

fn walk(schema: &Value, value: &Value, path: &str) -> Result<(), String> {
    let kind = schema
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !type_matches(kind, value) {
        return Err(path.to_owned());
    }
    match value {
        Value::Object(map) => walk_object(schema, map, path),
        Value::Array(items) => items.iter().enumerate().try_for_each(|(index, item)| {
            let at = format!("{path}[{index}]");
            match schema.get("items") {
                Some(items_schema) => walk(items_schema, item, &at),
                None => Err(at),
            }
        }),
        Value::String(text) => match schema.get("enum").and_then(Value::as_array) {
            Some(allowed) if !allowed.iter().any(|name| name.as_str() == Some(text)) => {
                Err(path.to_owned())
            }
            _ => Ok(()),
        },
        _ => Ok(()),
    }
}

fn walk_object(schema: &Value, map: &Map<String, Value>, path: &str) -> Result<(), String> {
    let properties = schema.get("properties").and_then(Value::as_object);
    let extra = schema.get("additionalProperties");
    if let Some(missing) = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .find(|name| !map.contains_key(*name))
    {
        return Err(child(path, missing));
    }
    map.iter().try_for_each(|(key, value)| {
        let at = child(path, key);
        match (properties.and_then(|known| known.get(key)), extra) {
            (Some(property), _) => walk(property, value, &at),
            (None, Some(extra_schema @ Value::Object(_))) => walk(extra_schema, value, &at),
            (None, _) => Err(at),
        }
    })
}
