//! What a Messages call or its deployment asks for that only some routes serve: a message `thread`,
//! `diagnostics` and `model_info.deferred_tools`. A call that asks where it is not served is refused,
//! or sent without it under `drop_params`.

use litellm_inference::Error;
use litellm_llms::{ErrorDetail, anthropic::messages::transformation::continues_message_thread};
use litellm_llms_types::formats::messages::{MessagesOptionalParams, MessagesRequest};
use serde_json::{Value, json};

use crate::{
    MessagesCall, MessagesRoute, MessagesSettings, MessagesShaping, ResolvedProvider,
    common_utils::MessagesProvider,
};

const DIAGNOSTICS: &str = "diagnostics";
/// The `error_code` clients read to resend the whole conversation.
const THREAD_NOT_FOUND: &str = "thread_not_found";
const THREAD_UNSUPPORTED: &str = "thread_unsupported_request";

/// `call` as its provider serves it. A mocked call and one the host's MCP gateway answers never
/// reach the provider, so they keep every field.
pub(super) fn settle(call: MessagesCall) -> Result<MessagesCall, Error> {
    let settings = &call.shaping.settings;
    if settings.mock_response.is_some() || settings.mcp_gateway {
        return Ok(call);
    }
    let ResolvedProvider { config, .. } = MessagesRoute::provider(&call)?;
    let drops = settings.drops_unsupported_params;
    let thread = refused_thread(config, &call.body.params, drops)?;
    let diagnostics = !settings
        .additional_drop_params
        .iter()
        .any(|path| path == DIAGNOSTICS)
        && refused_diagnostics(config, &call.body, drops)?;
    if let Some(setting) = &settings.deferred_tools {
        refuse_deferred_tools(config, setting, drops)?;
    }
    let params = call.body.params;
    Ok(MessagesCall {
        body: MessagesRequest {
            params: MessagesOptionalParams {
                thread: params.thread.filter(|_| !thread),
                diagnostics: params.diagnostics.filter(|_| !diagnostics),
                ..params
            },
            ..call.body
        },
        shaping: MessagesShaping {
            settings: MessagesSettings {
                deferred_tools: None,
                ..call.shaping.settings
            },
            ..call.shaping
        },
        ..call
    })
}

/// Whether the call goes on without its `thread`. A `continue` is refused even under
/// `drop_params`, since the messages it leaves out are only in the thread.
fn refused_thread(
    provider: MessagesProvider,
    params: &MessagesOptionalParams,
    drops: bool,
) -> Result<bool, Error> {
    if params.thread.is_none() || provider.config().supports_message_threads() {
        return Ok(false);
    }
    let name = provider.as_str();
    if continues_message_thread(params) {
        return Err(thread_refusal(
            404,
            "not_found_error",
            THREAD_NOT_FOUND,
            format!(
                "message threads are not supported for provider {name}, so this thread cannot be continued. Send the full conversation to start over"
            ),
        ));
    }
    if !drops {
        return Err(thread_refusal(
            400,
            "invalid_request_error",
            THREAD_UNSUPPORTED,
            format!(
                "message threads are not supported for provider {name}. Send the request without thread, or set drop_params to serve it without a server-side thread"
            ),
        ));
    }
    tracing::warn!(
        "Dropping thread for provider {name}: message threads are not supported there, so the request is served without a server-side thread"
    );
    Ok(true)
}

/// The answer Anthropic's own API gives a thread it cannot serve, which clients handle by its code.
fn thread_refusal(status: u16, kind: &str, code: &str, message: String) -> Error {
    let body = json!({
        "type": "error",
        "error": {"type": kind, "message": message, "details": {"error_code": code}},
    });
    litellm_http::Error::upstream(status, body.to_string()).into()
}

fn refused_diagnostics(
    provider: MessagesProvider,
    request: &MessagesRequest,
    drops: bool,
) -> Result<bool, Error> {
    if request.params.diagnostics.is_none() || provider.config().supports_diagnostics() {
        return Ok(false);
    }
    let name = provider.as_str();
    if !drops {
        return Err(Error::invalid_request(ErrorDetail::UnservedMessagesField {
            field: DIAGNOSTICS,
            provider: name,
            model: request.model.clone(),
        }));
    }
    tracing::warn!("Dropping diagnostics for provider {name}: it rejects the field");
    Ok(true)
}

/// Every provider here takes `/v1/messages` natively and gets deferred tools as the caller sent them,
/// which only `passthrough` asks for.
fn refuse_deferred_tools(
    provider: MessagesProvider,
    setting: &Value,
    drops: bool,
) -> Result<(), Error> {
    let name = provider.as_str();
    let refusal = match setting.as_str() {
        Some("passthrough") => return Ok(()),
        Some(mode @ ("native" | "emulate" | "drop")) => format!(
            "model_info.deferred_tools {mode} applies only where LiteLLM translates /v1/messages to another API. Provider {name} takes /v1/messages natively and gets deferred tools as sent, so remove the setting or set it to passthrough, or set drop_params to ignore it"
        ),
        _ => format!(
            "model_info.deferred_tools must be one of passthrough, native, emulate, drop, got {}. Fix the deployment, or set drop_params to send deferred tools the default drop way",
            litellm_python_compat::json::loaded_repr(setting)
        ),
    };
    if !drops {
        return Err(litellm_http::Error::upstream(400, refusal).into());
    }
    tracing::warn!("drop_params is on, so LiteLLM falls back instead of answering 400: {refusal}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::{Map, Value, json};

    use super::*;

    #[fixture]
    fn call() -> MessagesCall {
        MessagesCall {
            body: serde_json::from_value(json!({
                "model": "claude-opus-5-5",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "thread": {"type": "create"},
                "diagnostics": {"previous_message_id": "msg_1"}
            }))
            .unwrap(),
            api_key: None,
            api_base: None,
            custom_llm_provider: None,
            litellm_params: Default::default(),
            extra_headers: None,
            provider_specific_header: None,
            timeout: None,
            shaping: MessagesShaping::default(),
        }
    }

    fn sent(call: MessagesCall, model: &str, thread: Value, diagnostics: Value) -> MessagesCall {
        MessagesCall {
            body: MessagesRequest {
                model: model.into(),
                params: MessagesOptionalParams {
                    thread: serde_json::from_value(thread).unwrap(),
                    diagnostics: serde_json::from_value(diagnostics).unwrap(),
                    ..call.body.params
                },
                ..call.body
            },
            ..call
        }
    }

    fn under(call: MessagesCall, settings: MessagesSettings) -> MessagesCall {
        MessagesCall {
            shaping: MessagesShaping {
                settings,
                ..call.shaping
            },
            ..call
        }
    }

    fn fields(call: &MessagesCall) -> (bool, bool) {
        (
            call.body.params.thread.is_some(),
            call.body.params.diagnostics.is_some(),
        )
    }

    fn dropping() -> MessagesSettings {
        MessagesSettings {
            drops_unsupported_params: true,
            ..Default::default()
        }
    }

    #[rstest]
    #[case::anthropic("anthropic/claude-opus-5-5", (true, true))]
    #[case::anthropic_google_cloud("anthropic_google_cloud/claude-opus-5-5", (true, true))]
    #[case::azure_ai("azure_ai/claude-opus-5-5", (true, true))]
    #[case::bedrock_claude_platform("bedrock/claude_platform/claude-opus-5-5", (true, true))]
    #[case::bedrock_invoke("bedrock/anthropic.claude-opus-5-5-v1:0", (false, false))]
    #[case::bedrock_mantle("bedrock_mantle/anthropic.claude-opus-5-5", (false, false))]
    #[case::vertex_ai("vertex_ai/claude-opus-5-5", (false, false))]
    #[case::aiand("aiand/any-model", (false, true))]
    #[case::deepseek("deepseek/deepseek-chat", (false, true))]
    #[case::opencode_go("opencode_go/minimax-m3", (false, true))]
    fn drop_params_leaves_a_provider_the_fields_it_serves(
        call: MessagesCall,
        #[case] model: &str,
        #[case] kept: (bool, bool),
    ) {
        let call = sent(
            call,
            model,
            json!({"type": "create"}),
            json!({"previous_message_id": "msg_1"}),
        );

        assert_eq!(fields(&settle(under(call, dropping())).unwrap()), kept);
    }

    #[rstest]
    #[case::create(json!({"type": "create"}), MessagesSettings::default(), 400, THREAD_UNSUPPORTED)]
    #[case::continue_(json!({"type": "continue", "previous_message_id": "msg_1"}), MessagesSettings::default(), 404, THREAD_NOT_FOUND)]
    #[case::continue_under_drop_params(json!({"type": "continue", "previous_message_id": "msg_1"}), dropping(), 404, THREAD_NOT_FOUND)]
    fn a_thread_bedrock_does_not_keep_is_refused_with_the_code_clients_read(
        call: MessagesCall,
        #[case] thread: Value,
        #[case] settings: MessagesSettings,
        #[case] status: u16,
        #[case] code: &str,
    ) {
        let call = sent(
            call,
            "bedrock/anthropic.claude-opus-5-5-v1:0",
            thread,
            Value::Null,
        );

        let refusal = settle(under(call, settings)).err().unwrap();
        let (answered, body) = refusal.upstream_response().unwrap();
        let body: Value = serde_json::from_str(body).unwrap();
        assert_eq!(answered, status);
        assert_eq!(body["error"]["details"]["error_code"], code);
    }

    #[rstest]
    fn diagnostics_bedrock_rejects_are_refused_by_name(call: MessagesCall) {
        let call = sent(
            call,
            "bedrock/anthropic.claude-opus-5-5-v1:0",
            Value::Null,
            json!({"previous_message_id": "msg_1"}),
        );

        assert!(matches!(
            settle(call).err().unwrap(),
            Error::Llm(litellm_llms::Error::InvalidRequest(
                ErrorDetail::UnservedMessagesField {
                    field: DIAGNOSTICS,
                    provider: "bedrock",
                    ..
                }
            ))
        ));
    }

    #[rstest]
    #[case::mocked(MessagesSettings { mock_response: Some(Map::new()), ..Default::default() })]
    #[case::answered_by_the_mcp_gateway(MessagesSettings { mcp_gateway: true, ..Default::default() })]
    fn a_call_that_never_reaches_its_provider_keeps_every_field(
        call: MessagesCall,
        #[case] settings: MessagesSettings,
    ) {
        let call = sent(
            call,
            "bedrock/anthropic.claude-opus-5-5-v1:0",
            json!({"type": "create"}),
            json!({"previous_message_id": "msg_1"}),
        );

        assert_eq!(
            fields(&settle(under(call, settings)).unwrap()),
            (true, true)
        );
    }

    #[rstest]
    fn additional_drop_params_drop_diagnostics(call: MessagesCall) {
        let call = sent(
            call,
            "bedrock/anthropic.claude-opus-5-5-v1:0",
            Value::Null,
            json!({"previous_message_id": "msg_1"}),
        );
        let settings = MessagesSettings {
            additional_drop_params: vec!["diagnostics".into()],
            ..Default::default()
        };

        assert!(settle(under(call, settings)).is_ok());
    }

    fn deploying(setting: Value, settings: MessagesSettings) -> MessagesSettings {
        MessagesSettings {
            deferred_tools: Some(setting),
            ..settings
        }
    }

    #[rstest]
    #[case::native(json!("native"), "model_info.deferred_tools native applies only")]
    #[case::drop(json!("drop"), "model_info.deferred_tools drop applies only")]
    #[case::unknown(json!("lazy"), "got 'lazy'")]
    #[case::not_a_string(json!(true), "got True")]
    fn a_deferred_tools_setting_the_route_cannot_apply_is_refused_by_name(
        call: MessagesCall,
        #[case] setting: Value,
        #[case] named: &str,
    ) {
        let call = sent(call, "anthropic/claude-opus-5-5", Value::Null, Value::Null);

        let refusal = settle(under(call, deploying(setting, MessagesSettings::default())))
            .err()
            .unwrap();
        let (status, text) = refusal.upstream_response().unwrap();
        assert_eq!(status, 400);
        assert!(text.contains(named), "{text}");
    }

    #[rstest]
    #[case::passthrough(json!("passthrough"), MessagesSettings::default())]
    #[case::native_under_drop_params(json!("native"), dropping())]
    #[case::unknown_under_drop_params(json!("lazy"), dropping())]
    #[case::mocked(json!("native"), MessagesSettings { mock_response: Some(Map::new()), ..Default::default() })]
    fn a_deferred_tools_setting_that_changes_nothing_lets_the_call_through(
        call: MessagesCall,
        #[case] setting: Value,
        #[case] settings: MessagesSettings,
    ) {
        let call = sent(call, "anthropic/claude-opus-5-5", Value::Null, Value::Null);

        settle(under(call, deploying(setting, settings))).unwrap();
    }
}
