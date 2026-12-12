use litellm_llms_types::formats::messages::CacheControl;
use litellm_python_compat::{
    lenient::{LaxInt, Lenient},
    truthy::json_truthy,
};
use serde::{Deserialize, Deserializer, de::Error as _};
use serde_json::Value;
use serde_with::serde_as;

/// A deployment's `cache_control_injection_points`, as Python's hook reads them: a value that is
/// no list holds no points, and an entry the hook would not read as a point is left out.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(from = "Lenient<Vec<Lenient<CacheControlInjectionPoint>>>")]
pub struct CacheControlInjectionPoints(pub Box<[CacheControlInjectionPoint]>);

impl From<Lenient<Vec<Lenient<CacheControlInjectionPoint>>>> for CacheControlInjectionPoints {
    fn from(written: Lenient<Vec<Lenient<CacheControlInjectionPoint>>>) -> Self {
        let entries: Vec<Lenient<CacheControlInjectionPoint>> = match written {
            Lenient::Valid(entries) => entries,
            Lenient::Malformed => Vec::new(),
        };
        Self(
            entries
                .into_iter()
                .filter_map(|entry| match entry {
                    Lenient::Valid(point) => Some(point),
                    Lenient::Malformed => None,
                })
                .collect(),
        )
    }
}

/// One entry of a deployment's `cache_control_injection_points`: where LiteLLM puts a
/// `cache_control` breakpoint the caller did not send. Python's `CacheControlInjectionPoint`.
#[serde_as]
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "location")]
pub enum CacheControlInjectionPoint {
    /// A breakpoint on the system prompt (`role: system`), on the message at `index`, counted
    /// from the end when negative, or on every message of `role`.
    #[serde(rename = "message")]
    Message {
        #[serde(default)]
        role: Option<String>,
        #[serde_as(as = "LaxInt")]
        #[serde(default)]
        index: Option<i64>,
        #[serde(default, deserialize_with = "message_control")]
        control: Option<CacheControl>,
    },
    /// A breakpoint on the last tool the provider caches.
    #[serde(rename = "tool_config")]
    ToolConfig {
        #[serde(default, deserialize_with = "tool_control")]
        control: Option<CacheControl>,
    },
}

fn message_control<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<CacheControl>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    json_truthy(&value)
        .then(|| serde_json::from_value(value).map_err(D::Error::custom))
        .transpose()
}

fn tool_control<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<CacheControl>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    value
        .is_object()
        .then(|| serde_json::from_value(value).map_err(D::Error::custom))
        .transpose()
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::{formats::messages::CacheTtl, recognized::Recognized};
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::{CacheControl, CacheControlInjectionPoint, CacheControlInjectionPoints};

    fn message(role: Option<&str>, index: Option<i64>) -> CacheControlInjectionPoint {
        CacheControlInjectionPoint::Message {
            role: role.map(str::to_owned),
            index,
            control: None,
        }
    }

    #[rstest]
    #[case::a_role(json!([{"location": "message", "role": "system"}]), vec![message(Some("system"), None)])]
    #[case::a_false_control(json!([{"location": "message", "role": "system", "control": false}]), vec![message(Some("system"), None)])]
    #[case::an_empty_control_object(json!([{"location": "message", "role": "system", "control": {}}]), vec![message(Some("system"), None)])]
    #[case::an_empty_control_list(json!([{"location": "message", "index": -1, "control": []}]), vec![message(None, Some(-1))])]
    #[case::an_index(json!([{"location": "message", "index": -1}]), vec![message(None, Some(-1))])]
    #[case::an_index_as_text(json!([{"location": "message", "index": "-1"}]), vec![message(None, Some(-1))])]
    #[case::an_index_int_refuses(json!([{"location": "message", "role": "user", "index": "last"}]), vec![message(Some("user"), None)])]
    #[case::a_tool_config(json!([{"location": "tool_config"}]), vec![CacheControlInjectionPoint::ToolConfig { control: None }])]
    #[case::a_tool_config_with_false_control(json!([{"location": "tool_config", "control": false}]), vec![CacheControlInjectionPoint::ToolConfig { control: None }])]
    #[case::a_tool_config_with_text_control(json!([{"location": "tool_config", "control": "ephemeral"}]), vec![CacheControlInjectionPoint::ToolConfig { control: None }])]
    #[case::a_tool_config_with_list_control(json!([{"location": "tool_config", "control": []}]), vec![CacheControlInjectionPoint::ToolConfig { control: None }])]
    #[case::a_tool_config_with_a_ttl(json!([{"location": "tool_config", "control": {"type": "ephemeral", "ttl": "1h"}}]), vec![CacheControlInjectionPoint::ToolConfig { control: Some(CacheControl { cache_type: Some(Recognized::Known("ephemeral".into())), ttl: Some(Recognized::Known(CacheTtl::OneHour)), ..CacheControl::default() }) }])]
    #[case::a_fractional_index(json!([{"location": "message", "index": 1.5}]), vec![])]
    #[case::a_control_that_is_no_object(json!([{"location": "message", "role": "system", "control": "ephemeral"}]), vec![])]
    #[case::another_location(json!([{"location": "tools"}, {"location": "tool_config"}]), vec![CacheControlInjectionPoint::ToolConfig { control: None }])]
    #[case::no_location(json!([{"role": "system"}]), vec![])]
    #[case::an_entry_that_is_no_object(json!(["message"]), vec![])]
    #[case::no_list(json!({"location": "tool_config"}), vec![])]
    #[case::null(json!(null), vec![])]
    fn points_are_the_entries_pythons_hook_reads(
        #[case] written: Value,
        #[case] points: Vec<CacheControlInjectionPoint>,
    ) {
        assert_eq!(
            serde_json::from_value::<CacheControlInjectionPoints>(written).unwrap(),
            CacheControlInjectionPoints(points.into())
        );
    }
}
