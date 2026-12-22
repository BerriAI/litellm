//! The breakpoints `litellm_settings.enable_anthropic_prompt_caching` puts on a call to a
//! deployment that sets no `cache_control_injection_points`, as Python's
//! `AnthropicCacheControlHook.get_default_injection_points` picks them.

use axum::http::{HeaderMap, header::USER_AGENT};
use litellm_config::LiteLlmSettings;
use litellm_llms::{
    anthropic::common_utils::{
        is_claude_code_subagent_attribution, strip_empty_raw_content_blocks,
    },
    prompt_cache::Policy,
};
use litellm_llms_types::{
    formats::messages::{CacheControl, CacheTtl},
    recognized::Recognized,
};
use litellm_model_catalog::Model;
use litellm_python_compat::{flags::lax_bool, json::from_json};
use litellm_router_core::Deployment;
use litellm_router_types::{CacheControlInjectionPoint, CacheControlInjectionPoints};
use serde_json::{Map, Value};

/// The providers whose Claude models read `cache_control`.
const PROVIDERS: [&str; 5] = [
    "anthropic",
    "anthropic_google_cloud",
    "bedrock",
    "vertex_ai",
    "azure_ai",
];
const SUPPORTS_PROMPT_CACHING: &str = "supports_prompt_caching";
const CLAUDE_CODE: [&str; 2] = ["claude-cli/", "claude-code/"];
/// The keys that mark a cache breakpoint in a client's request.
const MARKS: [&str; 2] = ["cache_control", "prompt_cache_breakpoint"];

/// A breakpoint on the system prompt and one on the last message, for the lifetime
/// `anthropic_prompt_caching_ttl` names.
#[derive(Clone, Debug, PartialEq)]
pub struct DefaultCaching(Policy);

impl DefaultCaching {
    /// `None` while `enable_anthropic_prompt_caching` is off. A ttl other than `5m` and `1h` is
    /// passed over.
    pub fn configured(settings: &LiteLlmSettings) -> Option<Self> {
        (settings.enable_anthropic_prompt_caching == Some(true)).then(|| {
            let ttl = match settings.anthropic_prompt_caching_ttl.as_deref() {
                Some("5m") => Some(CacheTtl::FiveMinutes),
                Some("1h") => Some(CacheTtl::OneHour),
                _ => None,
            };
            let control = CacheControl {
                cache_type: Some(Recognized::Known("ephemeral".to_owned())),
                ttl: ttl.map(Recognized::Known),
                ..CacheControl::default()
            };
            let point = |role: Option<&str>, index| CacheControlInjectionPoint::Message {
                role: role.map(str::to_owned),
                index,
                control: Some(control.clone()),
            };
            Self(Policy::from(&CacheControlInjectionPoints(Box::new([
                point(Some("system"), None),
                point(None, Some(-1)),
            ]))))
        })
    }

    /// The breakpoints for a call to `deployment`: `None` where the deployment sets its own, or is
    /// no Claude model that caches prompts. `row` reads the cost map row of a model name.
    pub(crate) fn for_deployment(
        &self,
        deployment: &Deployment,
        row: impl FnOnce(&str) -> Option<Model>,
    ) -> Option<&Self> {
        let params = &deployment.params;
        let model = identified_model(deployment);
        let declared = deployment
            .model_info
            .raw
            .get(SUPPORTS_PROMPT_CACHING)
            .and_then(|declared| lax_bool(&from_json(declared.clone())));
        (params.cache_control_injection_points.0.is_empty()
            && PROVIDERS.contains(&deployment.provider())
            && is_claude(model)
            && declared.unwrap_or_else(|| {
                row(model)
                    .is_some_and(|row| row.capabilities.get(SUPPORTS_PROMPT_CACHING) == Some(&true))
            }))
        .then_some(self)
    }

    /// The breakpoints for a call sending `body`: `None` for a client that marks its own, and for
    /// a Claude Code subagent asked one question, whose prefix no later call reads.
    pub(crate) fn for_request(
        &self,
        body: &Map<String, Value>,
        headers: &HeaderMap,
    ) -> Option<&Policy> {
        (!is_marked_by_client(body) && !is_one_shot_subagent(body, headers)).then_some(&self.0)
    }
}

fn is_claude(model: &str) -> bool {
    model.to_lowercase().contains("claude")
}

/// The model `deployment` is known by. The ARN of a Bedrock application inference profile does not
/// say which model it calls, so its `model_info.base_model` does.
fn identified_model(deployment: &Deployment) -> &str {
    let called = &*deployment.params.model;
    let base_model = deployment
        .model_info
        .raw
        .get("base_model")
        .and_then(Value::as_str)
        .filter(|_| !is_claude(called) && deployment.provider() == "bedrock");
    base_model.unwrap_or(called)
}

fn list<'a>(fields: &'a Map<String, Value>, key: &str) -> &'a [Value] {
    fields
        .get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn is_marked(block: &Value) -> bool {
    MARKS
        .iter()
        .any(|mark| block.get(mark).is_some_and(|mark| !mark.is_null()))
}

fn is_marked_by_client(body: &Map<String, Value>) -> bool {
    let messages = list(body, "messages");
    body.get("cache_control")
        .is_some_and(|mark| !mark.is_null())
        || list(body, "system").iter().any(is_marked)
        || list(body, "tools")
            .iter()
            .any(|tool| is_marked(tool) || tool.get("function").is_some_and(is_marked))
        || messages
            .iter()
            .filter(|message| is_marked_message(message))
            .any(|message| {
                strip_empty_raw_content_blocks(message.clone())
                    .is_some_and(|sent| is_marked_message(&sent))
            })
}

fn is_marked_message(message: &Value) -> bool {
    is_marked(message)
        || message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|content| content.iter().any(is_marked))
}

fn is_one_shot_subagent(body: &Map<String, Value>, headers: &HeaderMap) -> bool {
    let is_claude_code = headers.get(USER_AGENT).is_some_and(|agent| {
        CLAUDE_CODE
            .iter()
            .any(|name| agent.as_bytes().starts_with(name.as_bytes()))
    });
    let [message] = list(body, "messages") else {
        return false;
    };
    is_claude_code
        && list(body, "tools").is_empty()
        && message.get("role").and_then(Value::as_str) == Some("user")
        && body
            .get("system")
            .is_some_and(is_claude_code_subagent_attribution)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::deployment;

    const SUBAGENT: &str = "x-anthropic-billing-header: cc_version=2.1.350; cc_is_subagent=true";

    const PROFILE: &str =
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123";

    fn defaults(settings: Value) -> Option<DefaultCaching> {
        DefaultCaching::configured(&serde_json::from_value(settings).unwrap())
    }

    fn points(written: Value) -> DefaultCaching {
        DefaultCaching(Policy::from(&serde_json::from_value(written).unwrap()))
    }

    #[rstest]
    #[case::unset(json!({}), None)]
    #[case::off(json!({"enable_anthropic_prompt_caching": false, "anthropic_prompt_caching_ttl": "1h"}), None)]
    #[case::on_written_as_text(json!({"enable_anthropic_prompt_caching": "true"}), None)]
    #[case::on_written_as_a_number(json!({"enable_anthropic_prompt_caching": 1}), None)]
    #[case::no_ttl(json!({"enable_anthropic_prompt_caching": true}), Some(json!({"type": "ephemeral"})))]
    #[case::an_hour(
        json!({"enable_anthropic_prompt_caching": true, "anthropic_prompt_caching_ttl": "1h"}),
        Some(json!({"type": "ephemeral", "ttl": "1h"}))
    )]
    #[case::five_minutes(
        json!({"enable_anthropic_prompt_caching": true, "anthropic_prompt_caching_ttl": "5m"}),
        Some(json!({"type": "ephemeral", "ttl": "5m"}))
    )]
    #[case::a_ttl_no_provider_takes(
        json!({"enable_anthropic_prompt_caching": true, "anthropic_prompt_caching_ttl": "2h"}),
        Some(json!({"type": "ephemeral"}))
    )]
    fn the_settings_mark_the_system_prompt_and_the_last_message(
        #[case] settings: Value,
        #[case] control: Option<Value>,
    ) {
        assert_eq!(
            defaults(settings),
            control.map(|control| points(json!([
                {"location": "message", "role": "system", "control": control},
                {"location": "message", "index": -1, "control": control},
            ])))
        );
    }

    #[rstest]
    #[case::claude(json!({"model": "anthropic/claude-haiku-5-5"}), json!({}), Some(true), true)]
    #[case::claude_on_bedrock(json!({"model": "bedrock/us.anthropic.claude-haiku-5-5-v1:0"}), json!({}), Some(true), true)]
    #[case::another_provider(json!({"model": "openrouter/anthropic/claude-haiku-5.5"}), json!({}), Some(true), false)]
    #[case::another_model(json!({"model": "bedrock/amazon.nova-pro-v1:0"}), json!({}), Some(true), false)]
    #[case::a_bedrock_profile_of_a_claude_model(json!({"model": format!("bedrock/{PROFILE}")}), json!({"base_model": "anthropic.claude-haiku-5-5-v1:0"}), Some(true), true)]
    #[case::a_bedrock_profile_of_a_model_that_does_not_cache(json!({"model": format!("bedrock/{PROFILE}")}), json!({"base_model": "anthropic.claude-haiku-5-5-v1:0"}), None, false)]
    #[case::a_bedrock_profile_of_another_model(json!({"model": format!("bedrock/{PROFILE}")}), json!({"base_model": "amazon.nova-pro-v1:0"}), Some(true), false)]
    #[case::a_bedrock_profile_that_names_no_model(json!({"model": format!("bedrock/{PROFILE}")}), json!({}), Some(true), false)]
    #[case::a_base_model_outside_bedrock(json!({"model": "azure_ai/mine"}), json!({"base_model": "claude-haiku-5-5"}), Some(true), false)]
    #[case::a_model_that_does_not_cache(json!({"model": "anthropic/claude-haiku-5-5"}), json!({}), None, false)]
    #[case::declared_by_the_deployment(json!({"model": "anthropic/claude-mine"}), json!({"supports_prompt_caching": true}), None, true)]
    #[case::declared_as_text(json!({"model": "anthropic/claude-mine"}), json!({"supports_prompt_caching": "true"}), None, true)]
    #[case::declared_off(json!({"model": "anthropic/claude-haiku-5-5"}), json!({"supports_prompt_caching": false}), Some(true), false)]
    #[case::the_deployments_own_points(
        json!({"model": "anthropic/claude-haiku-5-5", "cache_control_injection_points": [{"location": "message", "role": "user"}]}),
        json!({}),
        Some(true),
        false
    )]
    fn a_claude_deployment_that_sets_no_points_takes_the_defaults(
        #[case] params: Value,
        #[case] model_info: Value,
        #[case] row: Option<bool>,
        #[case] taken: bool,
    ) {
        let deployment = deployment(params, model_info);
        let row = json!({"litellm_provider": "anthropic", "supports_prompt_caching": row});
        let row = Model::from_fields(row.as_object().unwrap()).unwrap();
        let defaults = defaults(json!({"enable_anthropic_prompt_caching": true})).unwrap();
        assert_eq!(
            defaults
                .for_deployment(&deployment, |_| Some(row))
                .is_some(),
            taken
        );
    }

    #[test]
    fn a_bedrock_profile_reads_the_row_of_its_base_model() {
        let base_model = "anthropic.claude-haiku-5-5-v1:0";
        let deployment = deployment(
            json!({"model": format!("bedrock/{PROFILE}")}),
            json!({"base_model": base_model}),
        );
        let defaults = defaults(json!({"enable_anthropic_prompt_caching": true})).unwrap();
        let read = std::cell::RefCell::new(None);
        defaults.for_deployment(&deployment, |model| {
            read.replace(Some(model.to_owned()));
            None
        });
        assert_eq!(read.take().as_deref(), Some(base_model));
    }

    #[rstest]
    #[case::no_marks(json!({"system": "s", "messages": [{"role": "user", "content": "hi"}]}), true)]
    #[case::null_marks(
        json!({"cache_control": null, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": null}]}]}),
        true
    )]
    #[case::automatic(json!({"cache_control": {"type": "ephemeral"}, "messages": []}), false)]
    #[case::system(json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": []}), false)]
    #[case::tool(json!({"tools": [{"name": "t", "cache_control": {"type": "ephemeral"}}], "messages": []}), false)]
    #[case::function_tool(json!({"tools": [{"function": {"name": "t", "cache_control": {"type": "ephemeral"}}}], "messages": []}), false)]
    #[case::message(json!({"messages": [{"role": "user", "content": "hi", "cache_control": {"type": "ephemeral"}}]}), false)]
    #[case::block(
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": "a"}]}),
        false
    )]
    #[case::a_blank_block_that_is_not_sent(
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": " ", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "hi"}]}]}),
        true
    )]
    #[case::a_blank_block_beside_a_marked_one(
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": " ", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}),
        false
    )]
    fn a_client_that_marks_its_own_breakpoints_gets_no_others(
        #[case] body: Value,
        #[case] marked: bool,
    ) {
        let defaults = defaults(json!({"enable_anthropic_prompt_caching": true})).unwrap();
        assert_eq!(
            defaults
                .for_request(body.as_object().unwrap(), &HeaderMap::new())
                .is_some(),
            marked
        );
    }

    #[rstest]
    #[case::one_question("claude-cli/2.1.350 (external, cli)", json!({}), false)]
    #[case::no_tools_in_a_list("claude-code/2.1.350", json!({"tools": []}), false)]
    #[case::another_client("curl/8", json!({}), true)]
    #[case::with_tools("claude-cli/2.1.350", json!({"tools": [{"name": "t"}]}), true)]
    #[case::a_conversation(
        "claude-cli/2.1.350",
        json!({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}),
        true
    )]
    #[case::the_main_agent("claude-cli/2.1.350", json!({"system": "x-anthropic-billing-header: cc_version=2.1.350"}), true)]
    #[case::a_system_prompt("claude-cli/2.1.350", json!({"system": "be terse"}), true)]
    fn a_claude_code_subagent_asked_one_question_is_left_uncached(
        #[case] agent: &'static str,
        #[case] over: Value,
        #[case] marked: bool,
    ) {
        let mut body = json!({"system": SUBAGENT, "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(over.as_object().unwrap().clone());
        let headers =
            HeaderMap::from_iter([(USER_AGENT, axum::http::HeaderValue::from_static(agent))]);
        let defaults = defaults(json!({"enable_anthropic_prompt_caching": true})).unwrap();
        assert_eq!(
            defaults
                .for_request(body.as_object().unwrap(), &headers)
                .is_some(),
            marked
        );
    }
}
