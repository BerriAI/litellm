//! What a request carries in its body, read by the API it is written in.

use litellm_gateway_inference::decisions::{self, CallerFormat};
use serde_json::{Map, Value};

use super::{Admit, Api, Reason, Refused};

const HOSTED_TOOLS: [&str; 2] = ["mcp", "advisor_20260301"];

/// A key the route does not read is one the proxy reads itself (`user`, `metadata`, `tags`,
/// `timeout`, `fallbacks`) or one the Messages route would send on to the provider. Beyond those,
/// each API names what the proxy acts on before the provider sees it.
pub(in crate::admit) fn fields(_: &Admit, api: Api, fields: &Map<String, Value>) -> Option<Reason> {
    [
        (
            "unreadable",
            !fields.get("model").is_some_and(Value::is_string),
        ),
        ("unread_key", fields.keys().any(|key| !api.reads(key))),
    ]
    .into_iter()
    .chain(match api {
        Api::Messages => messages(fields),
        Api::Decisions => decisions(fields, CallerFormat::OpenAi),
        Api::SystemOne => decisions(fields, CallerFormat::SystemOne),
    })
    .find(|(_, found)| *found)
    .map(|(over, _)| Reason::new(Refused::Body, over))
}

/// The Messages params the proxy acts on before the provider sees them.
fn messages(fields: &Map<String, Value>) -> Vec<(&'static str, bool)> {
    let sent = |key: &str| fields.get(key).filter(|value| !value.is_null());
    vec![
        ("cache_control", sent("cache_control").is_some()),
        ("thread", sent("thread").is_some()),
        (
            "skills",
            sent("container").is_some_and(|container| container.get("skills").is_some()),
        ),
        (
            "metadata",
            sent("metadata").is_some_and(|metadata| !is_a_user_id(metadata)),
        ),
        ("hosted_tool", names_a_hosted_tool(fields)),
    ]
}

/// A `safety_identifier` that is not text names the end user to the proxy as its `str()`, which
/// the Rust app does not read, and `extra_headers` Python refuses or thins out the route would
/// send whole. A body the route cannot read as its request type is Python's too, since Python
/// drops a value of the wrong type from a field it checks after routing when params are dropped,
/// where the route refuses the body.
fn decisions(fields: &Map<String, Value>, format: CallerFormat) -> Vec<(&'static str, bool)> {
    vec![
        (
            "safety_identifier",
            fields
                .get("safety_identifier")
                .is_some_and(|named| !named.is_null() && !named.is_string()),
        ),
        (
            "extra_headers",
            fields
                .get("extra_headers")
                .is_some_and(|headers| !decisions::sends_headers_as_python(headers)),
        ),
        ("unreadable", !decisions::reads_body(format, fields)),
    ]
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

/// Any other `metadata` is in a shape the proxy rewrites before the provider sees it.
fn is_a_user_id(metadata: &Value) -> bool {
    metadata.as_object().is_some_and(|fields| {
        fields
            .iter()
            .all(|(key, value)| key == "user_id" && value.is_string())
    })
}

#[cfg(test)]
mod tests {
    use litellm_config::Config;
    use rstest::rstest;

    use super::*;

    fn named_in(api: Api, body: &str) -> Option<String> {
        let admit = Admit::over(&Config::default(), vec![]);
        let sent: Map<String, Value> = serde_json::from_str(body).unwrap();
        fields(&admit, api, &sent).map(|reason| reason.over.into())
    }

    fn named(body: &str) -> Option<String> {
        named_in(Api::Messages, body)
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
    #[case::a_param_sent_as_null(r#","thread":null,"metadata":null"#)]
    #[case::the_requests_messages_settings(
        r#","drop_params":"yes","additional_drop_params":["metadata.user_id"]"#
    )]
    fn a_body_of_messages_params_is_kept(#[case] rest: &str) {
        assert_eq!(named_with(rest), None);
    }

    #[rstest]
    #[case::an_unknown_param(r#","not_a_param":1"#, "unread_key")]
    #[case::cache_control(r#","cache_control":{"type":"ephemeral"}"#, "cache_control")]
    #[case::thread(r#","thread":{"type":"create"}"#, "thread")]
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
    fn a_body_with_something_the_proxy_reads_is_named(#[case] rest: &str, #[case] over: &str) {
        assert_eq!(named_with(rest).as_deref(), Some(over));
    }

    #[rstest]
    #[case::no_model(r#"{"messages":[]}"#)]
    #[case::a_model_that_is_not_a_name(r#"{"model":7,"messages":[]}"#)]
    fn a_body_that_names_no_model_is_unreadable(#[case] sent: &str) {
        assert_eq!(named(sent).as_deref(), Some("unreadable"));
    }

    #[rstest]
    #[case::decisions(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"safety_identifier":"u","prompt_cache_key":"k","prompt_cache_options":null,"audio":[],"videos":[],"documents":[],"drop_params":true,"extra_headers":{}}"#,
        None
    )]
    #[case::systemone(
        Api::SystemOne,
        r#"{"model":"judge","state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"images":[],"assets":{},"audio":null,"videos":[],"documents":null,"drop_params":true,"extra_headers":{}}"#,
        None
    )]
    #[case::decisions_with_a_system_one_field(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"state":"s"}"#,
        Some("unread_key")
    )]
    #[case::systemone_with_a_safety_identifier(
        Api::SystemOne,
        r#"{"model":"judge","state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"safety_identifier":"u"}"#,
        Some("unread_key")
    )]
    #[case::decisions_with_a_proxy_key(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"metadata":{"user_id":"u"}}"#,
        Some("unread_key")
    )]
    #[case::decisions_with_messages_settings(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"additional_drop_params":["audio"]}"#,
        Some("unread_key")
    )]
    #[case::decisions_streamed(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"stream":true}"#,
        None
    )]
    #[case::systemone_streamed(
        Api::SystemOne,
        r#"{"model":"judge","state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"stream":"yes"}"#,
        None
    )]
    #[case::provider_options_in_an_openai_body(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"mode":"fast","documents":[],"signals":{}}"#,
        None
    )]
    #[case::provider_options_in_a_system_one_body(
        Api::SystemOne,
        r#"{"model":"judge","state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"mode":"fast","documents":[],"signals":{}}"#,
        None
    )]
    #[case::a_safety_identifier_that_is_no_text(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"safety_identifier":7}"#,
        Some("safety_identifier")
    )]
    #[case::a_safety_identifier_sent_as_null(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"safety_identifier":null}"#,
        None
    )]
    #[case::headers_of_text(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[{"type":"predicate","instructions":"i"}],"extra_headers":{"x-a":"b"}}"#,
        None
    )]
    #[case::a_header_that_is_no_text(
        Api::SystemOne,
        r#"{"model":"judge","state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"extra_headers":{"x-a":123}}"#,
        Some("extra_headers")
    )]
    #[case::decisions_without_a_model(
        Api::Decisions,
        r#"{"input":"s","questions":[{"type":"predicate","instructions":"i"}]}"#,
        Some("unreadable")
    )]
    #[case::decisions_with_no_question(
        Api::Decisions,
        r#"{"model":"judge","input":"s","questions":[]}"#,
        Some("unreadable")
    )]
    #[case::systemone_with_no_question(
        Api::SystemOne,
        r#"{"model":"judge","state":"s","questions":{}}"#,
        Some("unreadable")
    )]
    fn a_decisions_body_is_kept_only_with_the_keys_its_route_reads(
        #[case] api: Api,
        #[case] sent: &str,
        #[case] over: Option<&str>,
    ) {
        assert_eq!(named_in(api, sent).as_deref(), over);
    }
}
