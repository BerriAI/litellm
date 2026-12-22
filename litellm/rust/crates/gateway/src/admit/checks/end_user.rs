//! The end user a request names, read from the places `get_end_user_id_from_request_body` reads,
//! in its order: the customer headers, the header the config names, then the body's `user`,
//! `litellm_metadata.user`, `metadata.user_id` and `safety_identifier`.

use std::borrow::Cow;

use axum::http::{HeaderMap, HeaderValue};
use litellm_config::{GeneralSettings, LitellmRole};
use litellm_python_compat::unicode::isspace;
use serde_json::{Map, Value};

/// `STANDARD_CUSTOMER_ID_HEADERS`, the first one that names somebody winning.
pub(super) const CUSTOMER_HEADERS: [&str; 2] = ["x-litellm-customer-id", "x-litellm-end-user-id"];

const LITELLM_METADATA: &str = "litellm_metadata";
const USER: &str = "user";

/// The headers `general_settings` maps to `role`, in the order it lists them.
fn mapped(settings: &GeneralSettings, role: LitellmRole) -> impl Iterator<Item = &str> {
    settings
        .user_header_mappings
        .iter()
        .filter(move |mapping| mapping.litellm_user_role == role && !mapping.header_name.is_empty())
        .map(|mapping| mapping.header_name.as_str())
}

/// The headers that name the end user: those `user_header_mappings` maps to the customer role, else
/// `user_header_name`.
fn configured(settings: &GeneralSettings) -> impl Iterator<Item = &str> {
    let is_mapped = mapped(settings, LitellmRole::Customer).next().is_some();
    mapped(settings, LitellmRole::Customer).chain(
        settings
            .user_header_name
            .as_deref()
            .filter(|name| !is_mapped && !name.trim_matches(isspace).is_empty()),
    )
}

/// The last value `headers` hold for `name`, the one `clean_headers` leaves of a repeated header.
fn last<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a HeaderValue> {
    headers.get_all(name).iter().next_back()
}

/// The header `user_header_name` names, whatever `user_header_mappings` says.
fn named_header<'a>(settings: &GeneralSettings, headers: &'a HeaderMap) -> Option<&'a HeaderValue> {
    last(headers, settings.user_header_name.as_deref()?)
}

/// The setting that reads a header of this request the Rust app does not read as the proxy does:
/// one mapped to the internal user, whom the proxy charges in place of the key's own user, or one
/// that is not ASCII.
pub(super) fn unread_header(
    settings: &GeneralSettings,
    headers: &HeaderMap,
) -> Option<&'static str> {
    let charges_another_user = mapped(settings, LitellmRole::InternalUser)
        .next()
        .and_then(|name| last(headers, name))
        .is_some_and(|user| !user.is_empty());
    let is_unread = |name: &str| {
        headers
            .get_all(name)
            .iter()
            .any(|user| user.to_str().is_err())
    };
    if charges_another_user || mapped(settings, LitellmRole::Customer).any(is_unread) {
        return Some("general_settings.user_header_mappings");
    }
    settings
        .user_header_name
        .as_deref()
        .is_some_and(is_unread)
        .then_some("general_settings.user_header_name")
}

/// What `user_header_name`'s header adds to a body that sends no `user`, as `get_user_from_headers`
/// gives the call that header's value, which a cached answer is then keyed by.
pub(in crate::admit) fn user_from_header(
    settings: &GeneralSettings,
    headers: &HeaderMap,
    fields: &Map<String, Value>,
) -> Option<(String, Value)> {
    let user = named_header(settings, headers)?.to_str().ok()?;
    (!fields.contains_key(USER)).then(|| (USER.to_owned(), Value::from(user)))
}

/// The end user the request names, trimmed of whitespace, and nobody when no place holds a usable
/// id. `user_header_name` is read last as well, since the proxy falls back to it for a request that
/// names nobody even when `user_header_mappings` takes its place.
pub(in crate::admit) fn end_user_id<'a>(
    settings: &GeneralSettings,
    headers: &'a HeaderMap,
    fields: &'a Map<String, Value>,
) -> Option<Cow<'a, str>> {
    let read = |user: &'a HeaderValue| trimmed(user.to_str().ok()?).map(Cow::Borrowed);
    CUSTOMER_HEADERS
        .into_iter()
        .chain(configured(settings))
        .filter_map(|name| read(headers.get(name)?))
        .next()
        .or_else(|| body_ids(fields).into_iter().flatten().find_map(usable))
        .or_else(|| read(named_header(settings, headers)?))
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

    fn headers(sent: &[(&'static str, &'static str)]) -> HeaderMap {
        sent.iter()
            .map(|(name, value)| (name.parse().unwrap(), value.parse().unwrap()))
            .collect()
    }

    fn named(sent: &[(&'static str, &'static str)], body: Value) -> Option<String> {
        named_under("{}", sent, body)
    }

    fn settings(yaml: &str) -> GeneralSettings {
        litellm_config::Config::from_yaml(&format!("general_settings: {yaml}"))
            .unwrap()
            .general_settings
    }

    fn named_under(
        yaml: &str,
        sent: &[(&'static str, &'static str)],
        body: Value,
    ) -> Option<String> {
        end_user_id(&settings(yaml), &headers(sent), body.as_object().unwrap()).map(Cow::into_owned)
    }

    const BY_NAME: &str = "{user_header_name: X-App-User}";
    const MAPPED: &str = "{user_header_name: X-App-User, user_header_mappings: [\
        {header_name: X-Staff, litellm_user_role: internal_user}, \
        {header_name: X-First, litellm_user_role: customer}, \
        {header_name: X-Second, litellm_user_role: customer}]}";

    #[rstest]
    #[case::the_named_header_over_the_body(BY_NAME, &[("x-app-user", " eu-1 ")], Some("eu-1"))]
    #[case::a_blank_named_header(BY_NAME, &[("x-app-user", "")], Some("from-body"))]
    #[case::a_customer_header_over_the_named_one(
        BY_NAME,
        &[("x-app-user", "eu-1"), ("x-litellm-customer-id", "eu-2")],
        Some("eu-2")
    )]
    #[case::the_first_mapping_listed(
        MAPPED,
        &[("x-second", "eu-2"), ("x-first", "eu-1")],
        Some("eu-1")
    )]
    #[case::a_blank_mapping_before_another(
        MAPPED,
        &[("x-second", "eu-2"), ("x-first", "")],
        Some("eu-2")
    )]
    #[case::the_body_over_a_named_header_a_mapping_replaces(
        MAPPED,
        &[("x-app-user", "eu-1")],
        Some("from-body")
    )]
    #[case::an_internal_users_header(MAPPED, &[("x-staff", "eu-1")], Some("from-body"))]
    fn the_header_the_config_names_is_read_before_the_body(
        #[case] yaml: &str,
        #[case] sent: &'static [(&'static str, &'static str)],
        #[case] end_user: Option<&str>,
    ) {
        let body = json!({"user": "from-body"});
        assert_eq!(named_under(yaml, sent, body).as_deref(), end_user);
    }

    #[test]
    fn a_named_header_a_mapping_replaces_still_names_a_request_that_names_nobody() {
        assert_eq!(
            named_under(MAPPED, &[("x-app-user", "eu-1")], json!({})).as_deref(),
            Some("eu-1")
        );
    }

    #[rstest]
    #[case::an_internal_user(
        MAPPED,
        &[("x-staff", "u-1")],
        Some("general_settings.user_header_mappings")
    )]
    #[case::a_blank_internal_user(MAPPED, &[("x-staff", "")], None)]
    #[case::an_internal_user_after_a_blank_one(
        MAPPED,
        &[("x-staff", ""), ("x-staff", "u-1")],
        Some("general_settings.user_header_mappings")
    )]
    #[case::a_customer(MAPPED, &[("x-first", "eu-1")], None)]
    #[case::a_customer_that_is_not_ascii(
        MAPPED,
        &[("x-second", "\u{e9}")],
        Some("general_settings.user_header_mappings")
    )]
    #[case::a_named_header_that_is_not_ascii(
        BY_NAME,
        &[("x-app-user", "\u{e9}")],
        Some("general_settings.user_header_name")
    )]
    #[case::a_repeated_named_header_that_ends_in_no_ascii(
        BY_NAME,
        &[("x-app-user", "eu-1"), ("x-app-user", "\u{e9}")],
        Some("general_settings.user_header_name")
    )]
    #[case::a_header_no_setting_names("{}", &[("x-staff", "u-1")], None)]
    fn a_header_the_rust_app_would_read_otherwise_is_named(
        #[case] yaml: &str,
        #[case] sent: &'static [(&'static str, &'static str)],
        #[case] unread: Option<&str>,
    ) {
        assert_eq!(unread_header(&settings(yaml), &headers(sent)), unread);
    }

    #[rstest]
    #[case::no_user_in_the_body(BY_NAME, json!({}), Some("eu-1"))]
    #[case::beside_a_mapping(MAPPED, json!({}), Some("eu-1"))]
    #[case::a_user_in_the_body(BY_NAME, json!({"user": null}), None)]
    #[case::no_setting("{}", json!({}), None)]
    fn the_named_header_is_the_user_of_a_body_that_sends_none(
        #[case] yaml: &str,
        #[case] body: Value,
        #[case] user: Option<&str>,
    ) {
        assert_eq!(
            user_from_header(
                &settings(yaml),
                &headers(&[("x-app-user", "eu-1")]),
                body.as_object().unwrap()
            ),
            user.map(|user| ("user".to_owned(), Value::from(user)))
        );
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
