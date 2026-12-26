//! The end user a request names, read from the places `get_end_user_id_from_request_body` reads,
//! in its order: the customer headers, then the body's `user`, `litellm_metadata.user`,
//! `metadata.user_id` and `safety_identifier`.

use std::borrow::Cow;

use axum::http::HeaderMap;
use litellm_python_compat::unicode::isspace;
use serde_json::{Map, Value};

/// `STANDARD_CUSTOMER_ID_HEADERS`, the first one that names somebody winning.
pub(super) const CUSTOMER_HEADERS: [&str; 2] = ["x-litellm-customer-id", "x-litellm-end-user-id"];

const LITELLM_METADATA: &str = "litellm_metadata";
const USER: &str = "user";

/// The end user `headers` and `fields` name, trimmed of whitespace, and nobody when no place holds
/// a usable id.
pub(in crate::admit) fn end_user_id<'a>(
    headers: &'a HeaderMap,
    fields: &'a Map<String, Value>,
) -> Option<Cow<'a, str>> {
    CUSTOMER_HEADERS
        .iter()
        .filter_map(|name| trimmed(headers.get(*name)?.to_str().ok()?))
        .next()
        .map(Cow::Borrowed)
        .or_else(|| body_ids(fields).into_iter().flatten().find_map(usable))
}

/// Where a body names its end user, in the order the proxy reads them.
fn body_ids(fields: &Map<String, Value>) -> [Option<&Value>; 4] {
    let within = |object: &str, key: &str| fields.get(object)?.get(key);
    [
        fields.get(USER),
        within(LITELLM_METADATA, USER),
        within("metadata", "user_id"),
        fields.get("safety_identifier"),
    ]
}

/// The first of the body's own keys that the Rust app would read an end user from otherwise than
/// the proxy: a `litellm_metadata` holding more than the end user, a number that is no 64-bit
/// integer, or text with a NUL, which PostgreSQL does not store and the proxy strips.
pub(super) fn unread_source(fields: &Map<String, Value>) -> Option<&'static str> {
    let [user, metadata_user, _, safety_identifier] = body_ids(fields);
    let is_unread = |id: Option<&Value>| match id {
        Some(Value::Number(id)) => id.is_f64(),
        Some(Value::String(id)) => id.contains('\0'),
        _ => false,
    };
    let names_more = match fields.get(LITELLM_METADATA) {
        None | Some(Value::Null) => false,
        Some(Value::Object(metadata)) => metadata.keys().any(|key| key != USER),
        Some(_) => true,
    };
    [
        (USER, is_unread(user)),
        (LITELLM_METADATA, names_more || is_unread(metadata_user)),
        ("safety_identifier", is_unread(safety_identifier)),
    ]
    .into_iter()
    .find(|(_, unread)| *unread)
    .map(|(key, _)| key)
}

/// `_coerce_user_id_to_str`: text without the whitespace around it or an integer as text, and
/// nobody for a flag, a list, an object or blank text.
fn usable(id: &Value) -> Option<Cow<'_, str>> {
    match id {
        Value::String(text) => trimmed(text).map(Cow::Borrowed),
        Value::Number(number) => Some(Cow::Owned(number.to_string())),
        _ => None,
    }
}

fn trimmed(text: &str) -> Option<&str> {
    Some(text.trim_matches(isspace)).filter(|id| !id.is_empty())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn named(sent: &[(&'static str, &'static str)], body: Value) -> Option<String> {
        let headers = sent
            .iter()
            .map(|(name, value)| (name.parse().unwrap(), value.parse().unwrap()))
            .collect();
        end_user_id(&headers, body.as_object().unwrap()).map(Cow::into_owned)
    }

    #[rstest]
    #[case::text("eu-1", Some("eu-1"))]
    #[case::text_inside_whitespace(" \u{1c}\u{85}eu-1\u{3000}\n", Some("eu-1"))]
    #[case::space_alone(" \u{1f}\t", None)]
    #[case::empty_text("", None)]
    fn an_end_user_is_the_text_trimmed_of_whitespace(
        #[case] sent: &str,
        #[case] end_user: Option<&str>,
        #[values("user", "litellm_metadata", "metadata", "safety_identifier")] place: &str,
    ) {
        let body = match place {
            "litellm_metadata" => json!({"litellm_metadata": {"user": sent}}),
            "metadata" => json!({"metadata": {"user_id": sent}}),
            key => json!({key: sent}),
        };
        assert_eq!(named(&[], body).as_deref(), end_user);
    }

    #[rstest]
    #[case::an_integer(json!(7), Some("7"))]
    #[case::a_negative_integer(json!(-7), Some("-7"))]
    #[case::a_flag(json!(true), None)]
    #[case::null(json!(null), None)]
    #[case::an_object(json!({"id": "eu-1"}), None)]
    #[case::a_list(json!(["eu-1"]), None)]
    fn an_id_that_is_no_text_names_somebody_only_as_an_integer(
        #[case] sent: Value,
        #[case] end_user: Option<&str>,
    ) {
        assert_eq!(named(&[], json!({"user": sent})).as_deref(), end_user);
    }

    const EVERY_HEADER: [(&str, &str); 2] = [
        ("x-litellm-end-user-id", "from-end-user-header"),
        ("x-litellm-customer-id", "from-customer-header"),
    ];
    const BLANK_CUSTOMER: [(&str, &str); 2] = [
        ("x-litellm-end-user-id", "from-end-user-header"),
        ("x-litellm-customer-id", " "),
    ];

    #[rstest]
    #[case::the_customer_header(&EVERY_HEADER, "user", "from-customer-header")]
    #[case::the_end_user_header(&BLANK_CUSTOMER, "user", "from-end-user-header")]
    #[case::the_bodys_user(&[], "user", "from-user")]
    #[case::the_litellm_metadata(&[], "litellm_metadata", "from-litellm-metadata")]
    #[case::the_metadata(&[], "metadata", "from-metadata")]
    #[case::the_safety_identifier(&[], "safety_identifier", "from-safety-identifier")]
    fn the_first_place_that_names_somebody_wins(
        #[case] sent: &'static [(&'static str, &'static str)],
        #[case] first_key: &str,
        #[case] end_user: &str,
    ) {
        let places = [
            ("user", json!("from-user")),
            ("litellm_metadata", json!({"user": "from-litellm-metadata"})),
            ("metadata", json!({"user_id": "from-metadata"})),
            ("safety_identifier", json!("from-safety-identifier")),
        ];
        let body = places
            .into_iter()
            .skip_while(|(key, _)| *key != first_key)
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        assert_eq!(named(sent, Value::Object(body)).as_deref(), Some(end_user));
    }

    #[rstest]
    #[case::a_float(json!({"user": 1.5}), Some("user"))]
    #[case::an_integer_past_64_bits(
        serde_json::from_str(r#"{"user":123456789012345678901}"#).unwrap(),
        Some("user")
    )]
    #[case::a_nul_in_the_user(json!({"user": "eu\u{0}1"}), Some("user"))]
    #[case::a_nul_in_the_litellm_metadata(
        json!({"litellm_metadata": {"user": "eu\u{0}1"}}),
        Some("litellm_metadata")
    )]
    #[case::a_nul_in_the_safety_identifier(
        json!({"safety_identifier": "eu\u{0}1"}),
        Some("safety_identifier")
    )]
    #[case::litellm_metadata_with_tags(
        json!({"litellm_metadata": {"user": "eu-1", "tags": ["a"]}}),
        Some("litellm_metadata")
    )]
    #[case::litellm_metadata_as_text(
        json!({"litellm_metadata": "{\"user\":\"eu-1\"}"}),
        Some("litellm_metadata")
    )]
    #[case::plain_ids(
        json!({"user": "eu-1", "litellm_metadata": {"user": 2}, "safety_identifier": "eu-3"}),
        None
    )]
    #[case::nothing_in_the_litellm_metadata(json!({"litellm_metadata": {}}), None)]
    #[case::keys_sent_as_null(json!({"user": null, "litellm_metadata": null}), None)]
    fn a_source_the_rust_app_would_read_otherwise_is_named(
        #[case] body: Value,
        #[case] unread: Option<&str>,
    ) {
        assert_eq!(unread_source(body.as_object().unwrap()), unread);
    }
}
