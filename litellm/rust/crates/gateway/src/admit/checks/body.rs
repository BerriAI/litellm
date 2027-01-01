//! What a Messages request carries in its body.

use litellm_gateway_inference::messages::REQUEST_SETTINGS;
use litellm_llms_types::formats::messages::MessagesOptionalParams;
use litellm_python_compat::{flags::lax_bool, json::from_json, unicode::isspace};
use serde_json::{Map, Value};

use super::{Admit, Reason, Refused};

const REQUIRED: [&str; 2] = ["model", "messages"];
const HOSTED_TOOLS: [&str; 2] = ["mcp", "advisor_20260301"];

/// A key the Messages request type does not name is sent on to the provider by the Rust route,
/// and the proxy reads its own (`user`, `tags`, `timeout`, `fallbacks`). The Rust route reads
/// the request's messages settings (`drop_params`, `additional_drop_params`) as the proxy does.
/// The rest are Messages params the proxy acts on before the provider sees them. `thread` and
/// `diagnostics` can each name an earlier message, and the proxy keeps which key each message was
/// answered to (`MessageThreadOwnership`).
pub(in crate::admit) fn fields(_: &Admit, fields: &Map<String, Value>) -> Option<Reason> {
    let sent = |key: &str| fields.get(key).filter(|value| !value.is_null());
    let is_read = |key: &str| {
        REQUIRED.contains(&key)
            || REQUEST_SETTINGS.contains(&key)
            || MessagesOptionalParams::fields().any(|name| name == key)
    };
    [
        (
            "unreadable",
            !fields.get("model").is_some_and(Value::is_string),
        ),
        ("unread_key", fields.keys().any(|key| !is_read(key))),
        ("cache_control", sent("cache_control").is_some()),
        ("thread", sent("thread").is_some()),
        ("diagnostics", sent("diagnostics").is_some()),
        (
            "skills",
            sent("container").is_some_and(|container| container.get("skills").is_some()),
        ),
        (
            "metadata",
            sent("metadata").is_some_and(|metadata| !is_a_user_id(metadata)),
        ),
        (
            "additional_drop_params",
            sent("additional_drop_params").is_some_and(|paths| !is_a_list_of_text(paths))
                && !sent("drop_params").is_some_and(turns_drops_on),
        ),
        ("hosted_tool", names_a_hosted_tool(fields)),
    ]
    .into_iter()
    .find(|(_, found)| *found)
    .map(|(over, _)| Reason::new(Refused::Body, over))
}

/// The proxy's MCP gateway and the advisor are tools the proxy answers itself.
fn names_a_hosted_tool(fields: &Map<String, Value>) -> bool {
    fields
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("type")?.as_str())
        .any(|kind| HOSTED_TOOLS.contains(&kind))
}

/// The end user a body's `metadata.user_id` names (`get_end_user_id_from_request_body`), trimmed
/// of whitespace (`isspace`), and nobody when nothing is left. Every other place the proxy reads an
/// end user from is a key or a header an earlier check sends to Python.
pub(in crate::admit) fn end_user_id(fields: &Map<String, Value>) -> Option<&str> {
    let named = fields.get("metadata")?.get("user_id")?.as_str()?;
    Some(named.trim_matches(isspace)).filter(|end_user_id| !end_user_id.is_empty())
}

/// Any other `metadata` is in a shape the proxy rewrites before the provider sees it.
fn is_a_user_id(metadata: &Value) -> bool {
    metadata.as_object().is_some_and(|fields| {
        fields
            .iter()
            .all(|(key, value)| key == "user_id" && value.is_string())
    })
}

/// The request's own `drop_params` read as Python reads it, `lax_bool(value) is True`. The Rust
/// route then keeps the text entries of a malformed drop list, as Python drops the rest.
fn turns_drops_on(value: &Value) -> bool {
    lax_bool(&from_json(value.clone())) == Some(true)
}

fn is_a_list_of_text(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(Value::is_string))
}

#[cfg(test)]
mod tests {
    use litellm_config::Config;
    use rstest::rstest;

    use super::*;

    fn named(body: &str) -> Option<String> {
        let admit = Admit::over(&Config::default(), vec![]);
        let sent: Map<String, Value> = serde_json::from_str(body).unwrap();
        fields(&admit, &sent).map(|reason| reason.over.into())
    }

    fn named_with(rest: &str) -> Option<String> {
        named(&format!(r#"{{"model":"claude","messages":[]{rest}}}"#))
    }

    #[rstest]
    #[case::a_user_id(r#","metadata":{"user_id":"user_1_account__session_2"}"#)]
    #[case::empty_metadata(r#","metadata":{}"#)]
    #[case::a_tool_the_provider_runs(
        r#","tools":[{"name":"get_weather","input_schema":{"type":"object"}},{"type":"web_search_20250305","name":"web_search"}]"#
    )]
    #[case::a_container_by_id(r#","container":"container_1""#)]
    #[case::safeguards_the_provider_answers(
        r#","safeguards":[{"type":"dangerous_tool_use","classifier_context":{"v":1}}]"#
    )]
    #[case::a_param_sent_as_null(r#","thread":null,"diagnostics":null,"metadata":null"#)]
    #[case::the_requests_messages_settings(
        r#","drop_params":"yes","additional_drop_params":["metadata.user_id"]"#
    )]
    #[case::an_empty_additional_drop_params_list(r#","additional_drop_params":[]"#)]
    #[case::additional_drop_params_sent_as_null(r#","additional_drop_params":null"#)]
    #[case::a_malformed_drop_list_the_request_drops(
        r#","drop_params":true,"additional_drop_params":7"#
    )]
    #[case::a_mixed_drop_list_the_request_drops(
        r#","drop_params":"yes","additional_drop_params":["stop_sequences",5]"#
    )]
    fn a_body_of_messages_params_is_kept(#[case] rest: &str) {
        assert_eq!(named_with(rest), None);
    }

    #[rstest]
    #[case::an_unknown_param(r#","not_a_param":1"#, "unread_key")]
    #[case::cache_control(r#","cache_control":{"type":"ephemeral"}"#, "cache_control")]
    #[case::thread(r#","thread":{"type":"create"}"#, "thread")]
    #[case::diagnostics_of_an_earlier_message(
        r#","diagnostics":{"previous_message_id":"msg_1"}"#,
        "diagnostics"
    )]
    #[case::the_first_of_the_compared_messages(
        r#","diagnostics":{"previous_message_id":null}"#,
        "diagnostics"
    )]
    #[case::skills(
        r#","container":{"skills":[{"skill_id":"litellm_skill_1"}]}"#,
        "skills"
    )]
    #[case::a_user_id_the_proxy_rewrites(
        r#","metadata":{"user_id":{"session_id":"abc"}}"#,
        "metadata"
    )]
    #[case::metadata_beyond_the_user_id(r#","metadata":{"user_id":"u","trace":"t"}"#, "metadata")]
    #[case::metadata_as_text(r#","metadata":"{\"user_id\":\"u\"}""#, "metadata")]
    #[case::the_advisor(
        r#","tools":[{"type":"advisor_20260301","name":"advisor","model":"claude-opus-5-5"}]"#,
        "hosted_tool"
    )]
    #[case::additional_drop_params_as_a_number(
        r#","additional_drop_params":7"#,
        "additional_drop_params"
    )]
    #[case::additional_drop_params_as_a_flag(
        r#","additional_drop_params":true"#,
        "additional_drop_params"
    )]
    #[case::additional_drop_params_as_text(
        r#","additional_drop_params":"temperature""#,
        "additional_drop_params"
    )]
    #[case::additional_drop_params_as_an_object(
        r#","additional_drop_params":{"temperature":true}"#,
        "additional_drop_params"
    )]
    #[case::additional_drop_params_with_a_number_in_the_list(
        r#","additional_drop_params":["temperature",5]"#,
        "additional_drop_params"
    )]
    #[case::a_malformed_drop_list_with_drops_off(
        r#","drop_params":false,"additional_drop_params":7"#,
        "additional_drop_params"
    )]
    fn a_body_with_something_the_proxy_reads_is_named(#[case] rest: &str, #[case] over: &str) {
        assert_eq!(named_with(rest).as_deref(), Some(over));
    }

    #[rstest]
    #[case::text(r#"{"user_id":"eu-1"}"#, Some("eu-1"))]
    #[case::text_inside_whitespace(r#"{"user_id":" \u001c\u0085eu-1\u3000\n"}"#, Some("eu-1"))]
    #[case::space_alone(r#"{"user_id":" \u001f\t"}"#, None)]
    #[case::empty_text(r#"{"user_id":""}"#, None)]
    #[case::no_user_id("{}", None)]
    fn the_end_user_is_the_user_id_trimmed_of_whitespace(
        #[case] metadata: &str,
        #[case] end_user: Option<&str>,
    ) {
        let sent: Map<String, Value> =
            serde_json::from_str(&format!(r#"{{"metadata":{metadata}}}"#)).unwrap();
        assert_eq!(end_user_id(&sent), end_user);
    }

    #[rstest]
    #[case::no_model(r#"{"messages":[]}"#)]
    #[case::a_model_that_is_not_a_name(r#"{"model":7,"messages":[]}"#)]
    fn a_body_that_names_no_model_is_unreadable(#[case] sent: &str) {
        assert_eq!(named(sent).as_deref(), Some("unreadable"));
    }
}
