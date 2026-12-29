use serde_json::{Map, Value};

/// Python's `DecisionsJSON`: text, or a JSON object or array, never a number, a boolean or null
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum DecisionsJson {
    Text(String),
    Object(Map<String, Value>),
    Array(Vec<Value>),
}

impl DecisionsJson {
    /// The text itself, or the JSON written the way Python's `json.dumps` writes it
    pub fn text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            other => String::from_utf8(
                litellm_python_compat::json::dumps_serde(other).expect("JSON values serialize"),
            )
            .expect("json.dumps writes ASCII"),
        }
    }
}

impl From<&str> for DecisionsJson {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<String> for DecisionsJson {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::text(json!("hi"))]
    #[case::object(json!({"a": [1, null]}))]
    #[case::array(json!(["a", {"b": true}]))]
    fn text_objects_and_arrays_read_and_write_back_unchanged(#[case] value: Value) {
        let read: DecisionsJson = serde_json::from_value(value.clone()).unwrap();

        assert_eq!(serde_json::to_value(read).unwrap(), value);
    }

    #[rstest]
    #[case::integer(json!(1))]
    #[case::float(json!(0.5))]
    #[case::boolean(json!(true))]
    #[case::null(json!(null))]
    fn a_scalar_other_than_text_is_refused(#[case] value: Value) {
        assert!(serde_json::from_value::<DecisionsJson>(value).is_err());
    }

    #[rstest]
    #[case::text(json!("a \"b\""), "a \"b\"")]
    #[case::object(json!({"high": 1, "list": [1, "x"]}), r#"{"high": 1, "list": [1, "x"]}"#)]
    #[case::non_ascii(json!(["é"]), "[\"\\u00e9\"]")]
    fn text_is_the_value_or_pythons_json_dumps(#[case] value: Value, #[case] text: &str) {
        let read: DecisionsJson = serde_json::from_value(value).unwrap();

        assert_eq!(read.text(), text);
    }
}
