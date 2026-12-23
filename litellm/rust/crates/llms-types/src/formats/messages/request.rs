use serde_json::{Map, Value};
use struct_field_names_as_array::FieldNamesAsSlice;
use strum::IntoStaticStr;

use crate::formats::chat_completions::ReasoningEffort;
use crate::recognized::Recognized;

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[derive(
    Clone,
    Debug,
    PartialEq,
    Eq,
    strum::Display,
    strum::EnumString,
    serde_with::DeserializeFromStr,
    serde_with::SerializeDisplay,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schema", schemars(from = "String", into = "String"))]
pub enum ContentBlockType {
    #[strum(serialize = "text")]
    Text,
    #[strum(serialize = "thinking")]
    Thinking,
    #[strum(serialize = "redacted_thinking")]
    RedactedThinking,
    #[strum(serialize = "tool_use")]
    ToolUse,
    #[strum(serialize = "server_tool_use")]
    ServerToolUse,
    #[strum(serialize = "tool_result")]
    ToolResult,
    #[strum(serialize = "compaction")]
    Compaction,
    #[strum(serialize = "advisor_tool_result")]
    AdvisorToolResult,
    #[strum(serialize = "web_search_tool_result")]
    WebSearchToolResult,
    #[strum(default, transparent)]
    Other(String),
}

impl From<String> for ContentBlockType {
    fn from(value: String) -> Self {
        value.parse().unwrap_or_else(|never| match never {})
    }
}

impl From<ContentBlockType> for String {
    fn from(value: ContentBlockType) -> Self {
        value.to_string()
    }
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct ContentBlock {
    #[serde(
        rename = "type",
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::null_or_known"
    )]
    pub block_type: Option<Recognized<ContentBlockType>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::non_null"
    )]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_use_id: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present_value"
    )]
    pub input: Option<Value>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present_value"
    )]
    pub content: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_specific_fields: Option<Value>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::null_or_known"
    )]
    pub cache_control: Option<Recognized<CacheControl>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            block_type: Some(Recognized::Known(ContentBlockType::Text)),
            text: Some(text.into()),
            ..Self::default()
        }
    }

    pub fn known_type(&self) -> Option<&ContentBlockType> {
        self.block_type.as_ref().and_then(Recognized::as_known)
    }

    pub fn is_type(&self, block_type: ContentBlockType) -> bool {
        self.known_type() == Some(&block_type)
    }
}

/// How long a prompt cache entry lives, shortest first, so a prompt's breakpoints may only
/// shorten along it.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, PartialOrd, Ord, strum::VariantArray)]
pub enum CacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct CacheControl {
    #[serde(
        rename = "type",
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present"
    )]
    pub cache_type: Option<Recognized<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present"
    )]
    pub ttl: Option<Recognized<CacheTtl>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_with::rust::double_option"
    )]
    pub scope: Option<Option<String>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct Message {
    pub role: String,
    pub content: MessageContent,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Hash, IntoStaticStr, Eq, strum::VariantArray)]
#[serde(rename_all = "lowercase")]
pub enum EffortLevel {
    #[strum(serialize = "low")]
    Low,
    #[strum(serialize = "medium")]
    Medium,
    #[strum(serialize = "high")]
    High,
    #[strum(serialize = "xhigh")]
    Xhigh,
    #[strum(serialize = "max")]
    Max,
}

impl From<EffortLevel> for ReasoningEffort {
    fn from(level: EffortLevel) -> Self {
        match level {
            EffortLevel::Low => Self::Low,
            EffortLevel::Medium => Self::Medium,
            EffortLevel::High => Self::High,
            EffortLevel::Xhigh => Self::Xhigh,
            EffortLevel::Max => Self::Max,
        }
    }
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, IntoStaticStr, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Speed {
    #[strum(serialize = "fast")]
    Fast,
    #[strum(serialize = "standard")]
    Standard,
}

/// The tools whose presence changes how the request is sent. Every other tool, custom or
/// server, deserializes as `Recognized::Unrecognized` and passes through verbatim.
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type")]
pub enum MessagesTool {
    #[serde(rename = "advisor_20260301")]
    Advisor {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    #[serde(rename = "tool_search_tool_regex_20251119")]
    ToolSearchRegex {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    #[serde(rename = "tool_search_tool_bm25_20251119")]
    ToolSearchBm25 {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContextTrigger {
    InputTokens {
        value: u64,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    ToolUses {
        value: u64,
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type")]
pub enum ContextEdit {
    #[serde(rename = "compact_20260112")]
    Compact {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    #[serde(rename = "clear_tool_uses_20250919")]
    ClearToolUses {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
    #[serde(rename = "clear_thinking_20251015")]
    ClearThinking {
        #[serde(flatten)]
        extra: Map<String, Value>,
    },
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct ContextManagement {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::null_or_known"
    )]
    pub edits: Option<Recognized<Vec<Recognized<ContextEdit>>>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct OutputConfig {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present"
    )]
    pub effort: Option<Recognized<EffortLevel>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present_value"
    )]
    pub format: Option<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl OutputConfig {
    pub fn is_empty(&self) -> bool {
        self.effort.is_none() && self.format.is_none() && self.extra.is_empty()
    }
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingDisplay {
    Summarized,
    Omitted,
    Updates,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct EnabledThinking {
    /// An explicit `null` stays `Unrecognized(Null)`: Python rejects it, but defaults a missing key to 0.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present"
    )]
    pub budget_tokens: Option<Recognized<u64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present"
    )]
    pub display: Option<Recognized<ThinkingDisplay>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct AdaptiveThinking {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::present"
    )]
    pub display: Option<Recognized<ThinkingDisplay>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
pub struct DisabledThinking {
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ThinkingConfig {
    Enabled(EnabledThinking),
    Adaptive(AdaptiveThinking),
    Disabled(DisabledThinking),
    #[serde(rename = "between_tools")]
    BetweenTools(DisabledThinking),
}

impl ThinkingConfig {
    pub fn with_budget(budget_tokens: u64) -> Self {
        Self::Enabled(EnabledThinking {
            budget_tokens: Some(Recognized::Known(budget_tokens)),
            ..EnabledThinking::default()
        })
    }

    pub fn adaptive(display: Option<ThinkingDisplay>) -> Self {
        Self::Adaptive(AdaptiveThinking {
            display: display.map(Recognized::Known),
            ..AdaptiveThinking::default()
        })
    }

    pub fn dropping_mismatched_blocks(self) -> Self {
        match self {
            Self::Enabled(thinking) => Self::Enabled(EnabledThinking {
                extra: with_drop_block_binding(thinking.extra),
                ..thinking
            }),
            Self::Adaptive(thinking) => Self::Adaptive(AdaptiveThinking {
                extra: with_drop_block_binding(thinking.extra),
                ..thinking
            }),
            other @ (Self::Disabled(_) | Self::BetweenTools(_)) => other,
        }
    }
}

fn with_drop_block_binding(extra: Map<String, Value>) -> Map<String, Value> {
    if extra.contains_key("block_binding") {
        return extra;
    }
    let drop_block = Map::from_iter([(
        "prefix_mismatch_behavior".to_owned(),
        Value::from("drop_block"),
    )]);
    extra
        .into_iter()
        .chain([("block_binding".to_owned(), Value::Object(drop_block))])
        .collect()
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<Recognized<Message>>,
    #[serde(flatten)]
    pub params: MessagesOptionalParams,
}

/// `deserialize_with` for `system`: a string or a list of blocks, kept as sent when one of its
/// blocks does not parse, or an object. A number or boolean is refused.
fn system_prompt_or_list<'de, D>(
    deserializer: D,
) -> Result<Option<Recognized<SystemPrompt>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match <Value as serde::Deserialize>::deserialize(deserializer)? {
        Value::Null => Ok(None),
        value @ (Value::String(_) | Value::Array(_) | Value::Object(_)) => {
            serde_json::from_value(value)
                .map(Some)
                .map_err(serde::de::Error::custom)
        }
        other => Err(serde::de::Error::custom(format!(
            "system must be a string or a list of content blocks, got {other}"
        ))),
    }
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default, FieldNamesAsSlice)]
pub struct MessagesOptionalParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<Recognized<u64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "system_prompt_or_list"
    )]
    pub system: Option<Recognized<SystemPrompt>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<Recognized<bool>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::exact_float"
    )]
    pub temperature: Option<Recognized<f64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::recognized::exact_float"
    )]
    pub top_p: Option<Recognized<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<Recognized<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Recognized<MessagesTool>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Recognized<ThinkingConfig>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_servers: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_management: Option<Recognized<ContextManagement>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_config: Option<Recognized<OutputConfig>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<Recognized<Speed>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<Recognized<ReasoningEffort>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compaction: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<Recognized<CacheControl>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safeguards: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thread: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Value>,
    #[serde(flatten)]
    #[field_names_as_slice(skip)]
    pub extra: Map<String, Value>,
}

impl MessagesOptionalParams {
    pub fn fields() -> impl Iterator<Item = &'static str> {
        Self::FIELD_NAMES_AS_SLICE.iter().copied()
    }

    pub fn streams(&self) -> bool {
        self.stream.as_ref().is_some_and(Recognized::is_truthy)
    }
}

impl Message {
    pub fn blocks(&self) -> &[ContentBlock] {
        match &self.content {
            MessageContent::Blocks(blocks) => blocks,
            MessageContent::Text(_) => &[],
        }
    }

    pub fn with_blocks(self, blocks: Vec<ContentBlock>) -> Self {
        Self {
            content: MessageContent::Blocks(blocks),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use serde_json::json;

    use crate::formats::messages::ContextTrigger;

    use crate::formats::messages::{ContentBlock, ContentBlockType};

    use crate::recognized::Recognized;

    use serde_json::{Map, Value};

    fn with_required_fields(params: &Value) -> Value {
        Value::Object(
            [
                ("model".to_string(), json!("m")),
                (
                    "messages".to_string(),
                    json!([{"role": "user", "content": "hi"}]),
                ),
            ]
            .into_iter()
            .chain(params.as_object().unwrap().clone())
            .collect(),
        )
    }

    fn round_trip<T: serde::de::DeserializeOwned + serde::Serialize>(value: &Value) -> Value {
        let parsed: T = serde_json::from_value(value.clone()).unwrap();
        serde_json::to_value(parsed).unwrap()
    }

    #[rstest]
    #[case::text(json!({"type": "text", "text": "hi"}))]
    #[case::text_with_citations_and_cache_control(json!({
        "type": "text",
        "text": "hi",
        "citations": [{"type": "char_location", "cited_text": "x"}],
        "cache_control": {"type": "ephemeral", "ttl": "1h", "scope": "global", "future": 1}
    }))]
    #[case::image(json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}))]
    #[case::thinking(json!({"type": "thinking", "thinking": "hmm", "signature": "sig"}))]
    #[case::redacted_thinking(json!({"type": "redacted_thinking", "data": "opaque"}))]
    #[case::tool_use(json!({"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"q": [1, null]}}))]
    #[case::tool_result_with_text(json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok", "is_error": false}))]
    #[case::tool_result_with_blocks(json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "ok"}]}))]
    #[case::web_search_result_with_nulls(json!({
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [{"type": "web_search_result", "url": "u", "page_age": null, "encrypted_content": ""}]
    }))]
    #[case::provider_specific_fields(json!({"type": "tool_use", "id": "t", "name": "f", "input": {}, "provider_specific_fields": {"x": 1}}))]
    #[case::untyped(json!({"unknown": {"nested": true}}))]
    #[case::null_cache_control_ttl(json!({"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": null}}))]
    #[case::null_cache_control(json!({"type": "text", "text": "hi", "cache_control": null}))]
    #[case::null_tool_result_content(json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": null}))]
    #[case::null_tool_use_input(json!({"type": "tool_use", "id": "toolu_1", "name": "f", "input": null}))]
    #[case::null_type(json!({"type": null, "text": "hi"}))]
    fn content_block_round_trips_unchanged(#[case] block: Value) {
        assert_eq!(round_trip::<ContentBlock>(&block), block);
    }

    #[rstest]
    fn request_splits_required_fields_from_optional_params() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "stream": true,
            "safeguards": [{"type": "dangerous_tool_use"}],
            "not_a_param": {"kept": true}
        });
        let request: MessagesRequest = serde_json::from_value(body.clone()).unwrap();

        assert_eq!(
            (
                request.params.max_tokens.clone(),
                request.params.stream.clone(),
                request.params.safeguards.clone(),
                request
                    .params
                    .extra
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            ),
            (
                Some(Recognized::Known(16_u64)),
                Some(Recognized::Known(true)),
                Some(json!([{"type": "dangerous_tool_use"}])),
                vec!["not_a_param"]
            )
        );
        assert_eq!(serde_json::to_value(request).unwrap(), body);
    }

    #[rstest]
    fn a_body_of_every_named_field_leaves_no_key_untyped() {
        let body: Map<String, Value> = MessagesOptionalParams::fields()
            .map(|name| (name.to_owned(), Value::Null))
            .chain([
                ("model".to_owned(), json!("m")),
                ("messages".to_owned(), json!([])),
            ])
            .collect();

        let request: MessagesRequest = serde_json::from_value(Value::Object(body)).unwrap();

        assert_eq!(request.params.extra, Map::new());
    }

    #[rstest]
    #[case::cache_control(json!({"cache_control": {"type": "ephemeral"}}))]
    #[case::safeguards(json!({"safeguards": [{"type": "dangerous_tool_use"}]}))]
    #[case::thread(json!({"thread": {"type": "continue", "previous_message_id": "msg_1"}}))]
    #[case::thread_of_any_shape(json!({"thread": "opaque"}))]
    fn a_typed_param_of_any_shape_is_sent_on_as_given(#[case] params: Value) {
        let body = with_required_fields(&params);

        let request: MessagesRequest = serde_json::from_value(body.clone()).unwrap();

        assert_eq!(
            (
                request.params.extra.clone(),
                serde_json::to_value(request).unwrap()
            ),
            (Map::new(), body)
        );
    }

    #[rstest]
    #[case::cache_control("cache_control")]
    #[case::safeguards("safeguards")]
    #[case::thread("thread")]
    fn a_null_param_is_left_out_of_the_body(#[case] name: &str) {
        let request: MessagesRequest =
            serde_json::from_value(with_required_fields(&json!({name: null}))).unwrap();

        assert_eq!(
            serde_json::to_value(request).unwrap(),
            with_required_fields(&json!({}))
        );
    }

    #[rstest]
    #[case::numeric_string(json!({"max_tokens": "1024", "temperature": "0.5", "top_p": "x", "top_k": "5"}))]
    #[case::string_stream(json!({"stream": "true"}))]
    #[case::integer_stream(json!({"stream": 0}))]
    #[case::floats(json!({"max_tokens": 1024.0, "top_k": 1.5}))]
    #[case::booleans(json!({"max_tokens": true, "temperature": false}))]
    #[case::wide_integers(json!({"max_tokens": 18_446_744_073_709_551_615_u64, "top_k": 9_223_372_036_854_775_808_u64}))]
    #[case::nested(json!({"temperature": [1], "top_p": {"p": 1}}))]
    fn scalar_params_of_any_type_round_trip_unchanged(#[case] params: Value) {
        let body = with_required_fields(&params);
        assert_eq!(round_trip::<MessagesRequest>(&body), body);
    }

    #[test]
    fn text_constructor_serializes_as_a_text_block() {
        assert_eq!(
            serde_json::to_value(ContentBlock::text("hello")).unwrap(),
            json!({"type": "text", "text": "hello"})
        );
    }

    #[rstest]
    #[case::string_content(json!({"role": "user", "content": "hi"}), vec![])]
    #[case::block_content(
        json!({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
        vec![ContentBlock::text("a"), ContentBlock::text("b")],
    )]
    fn message_blocks_list_only_block_content(
        #[case] message: Value,
        #[case] expected: Vec<ContentBlock>,
    ) {
        let message: Message = serde_json::from_value(message).unwrap();
        assert_eq!(message.blocks(), expected.as_slice());
    }

    #[rstest]
    #[case::replaces_string_content(json!({"role": "assistant", "content": "old", "name": "kept"}))]
    #[case::replaces_block_content(json!({"role": "assistant", "content": [{"type": "text", "text": "old"}], "name": "kept"}))]
    fn with_blocks_replaces_content_and_keeps_the_rest(#[case] message: Value) {
        let message: Message = serde_json::from_value(message).unwrap();
        assert_eq!(
            serde_json::to_value(message.with_blocks(vec![ContentBlock::text("new")])).unwrap(),
            json!({"role": "assistant", "content": [{"type": "text", "text": "new"}], "name": "kept"})
        );
    }

    #[rstest]
    #[case::minimal(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}))]
    #[case::reasoning_effort_compaction_and_unknown_fields(json!({
        "model": "m",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "max_tokens": 8,
        "reasoning_effort": "high",
        "compaction": {"type": "auto"},
        "safeguards": [{"type": "dangerous_tool_use", "classifier_context": {"v": 1}}],
        "metadata": {"user_id": "u"}
    }))]
    #[case::typed_thinking_and_output_config(json!({
        "model": "m",
        "messages": [],
        "thinking": {"type": "enabled", "budget_tokens": 2048, "display": "omitted", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
        "output_config": {"effort": "xhigh", "format": {"type": "json_schema", "schema": {}}, "task_budget": {"type": "tokens", "total": 4096}}
    }))]
    #[case::unrecognized_values_are_kept_verbatim(json!({
        "model": "m",
        "messages": [],
        "reasoning_effort": "turbo",
        "thinking": {"type": "adaptive", "display": "loud"},
        "output_config": {"effort": 5}
    }))]
    #[case::unrecognized_shapes_are_kept_verbatim(json!({
        "model": "m",
        "messages": [],
        "reasoning_effort": 3,
        "thinking": {"type": "future", "budget_tokens": 1},
        "output_config": "bogus"
    }))]
    #[case::tools_speed_and_context_management(json!({
        "model": "m",
        "messages": [],
        "speed": "fast",
        "tools": [
            {"name": "get_weather", "input_schema": {"type": "object"}},
            {"type": "custom", "name": "f", "input_schema": {}},
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
            {"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-4-6"},
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
            {"type": "tool_search_tool_bm25_20251119"}
        ],
        "context_management": {"edits": [
            {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 1000}},
            {"type": "clear_tool_uses_20250919", "keep": {"type": "tool_uses", "value": 3}},
            {"type": "clear_thinking_20251015"},
            {"type": "future_edit"},
            {}
        ], "future": true}
    }))]
    #[case::unrecognized_tools_speed_and_context_management_are_kept_verbatim(json!({
        "model": "m",
        "messages": [],
        "speed": "turbo",
        "tools": ["none", 5],
        "context_management": [{"type": "compaction", "compact_threshold": 5}]
    }))]
    #[case::explicit_nulls_in_nested_params(json!({
        "model": "m",
        "messages": [],
        "output_config": {"effort": null, "format": null},
        "thinking": {"type": "adaptive", "display": null},
        "context_management": {"edits": null}
    }))]
    #[case::explicit_null_display_on_enabled_thinking(json!({
        "model": "m",
        "messages": [],
        "thinking": {"type": "enabled", "budget_tokens": 1024, "display": null}
    }))]
    fn request_round_trips_unchanged(#[case] request: Value) {
        assert_eq!(round_trip::<MessagesRequest>(&request), request);
    }

    #[rstest]
    #[case::enabled(
        json!({"type": "enabled", "budget_tokens": 2048, "display": "omitted"}),
        ThinkingConfig::Enabled(EnabledThinking {
            budget_tokens: Some(Recognized::Known(2048)),
            display: Some(Recognized::Known(ThinkingDisplay::Omitted)),
            extra: Map::new(),
        })
    )]
    #[case::enabled_without_budget(
        json!({"type": "enabled"}),
        ThinkingConfig::Enabled(EnabledThinking::default())
    )]
    #[case::enabled_with_unrecognized_budget(
        json!({"type": "enabled", "budget_tokens": "lots"}),
        ThinkingConfig::Enabled(EnabledThinking {
            budget_tokens: Some(Recognized::Unrecognized(json!("lots"))),
            ..EnabledThinking::default()
        })
    )]
    #[case::adaptive_with_unrecognized_display(
        json!({"type": "adaptive", "display": "loud"}),
        ThinkingConfig::Adaptive(AdaptiveThinking {
            display: Some(Recognized::Unrecognized(json!("loud"))),
            extra: Map::new(),
        })
    )]
    #[case::disabled_keeps_extra_fields(
        json!({"type": "disabled", "future": true}),
        ThinkingConfig::Disabled(DisabledThinking {
            extra: Map::from_iter([("future".to_string(), json!(true))]),
        })
    )]
    fn thinking_config_parses_every_documented_type_leniently(
        #[case] thinking: Value,
        #[case] expected: ThinkingConfig,
    ) {
        assert_eq!(
            serde_json::from_value::<ThinkingConfig>(thinking).unwrap(),
            expected
        );
    }

    #[rstest]
    #[case::advisor(
        json!({"type": "advisor_20260301", "name": "advisor"}),
        Recognized::Known(MessagesTool::Advisor { extra: Map::from_iter([("name".to_string(), json!("advisor"))]) })
    )]
    #[case::regex_tool_search(
        json!({"type": "tool_search_tool_regex_20251119"}),
        Recognized::Known(MessagesTool::ToolSearchRegex { extra: Map::new() })
    )]
    #[case::bm25_tool_search(
        json!({"type": "tool_search_tool_bm25_20251119"}),
        Recognized::Known(MessagesTool::ToolSearchBm25 { extra: Map::new() })
    )]
    #[case::custom_tool_without_a_type(
        json!({"name": "advisor", "input_schema": {}}),
        Recognized::Unrecognized(json!({"name": "advisor", "input_schema": {}}))
    )]
    #[case::other_server_tool(
        json!({"type": "web_search_20250305", "name": "web_search"}),
        Recognized::Unrecognized(json!({"type": "web_search_20250305", "name": "web_search"}))
    )]
    #[case::not_an_object(json!("advisor_20260301"), Recognized::Unrecognized(json!("advisor_20260301")))]
    fn tools_are_recognized_by_their_exact_type(
        #[case] tool: Value,
        #[case] expected: Recognized<MessagesTool>,
    ) {
        assert_eq!(
            serde_json::from_value::<Recognized<MessagesTool>>(tool).unwrap(),
            expected
        );
    }

    #[rstest]
    #[case::compact(
        json!({"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 1}}),
        Recognized::Known(ContextEdit::Compact {
            extra: Map::from_iter([("trigger".to_string(), json!({"type": "input_tokens", "value": 1}))]),
        })
    )]
    #[case::clear_tool_uses(
        json!({"type": "clear_tool_uses_20250919"}),
        Recognized::Known(ContextEdit::ClearToolUses { extra: Map::new() })
    )]
    #[case::clear_thinking(
        json!({"type": "clear_thinking_20251015"}),
        Recognized::Known(ContextEdit::ClearThinking { extra: Map::new() })
    )]
    #[case::unknown_type(json!({"type": "future"}), Recognized::Unrecognized(json!({"type": "future"})))]
    #[case::no_type(json!({}), Recognized::Unrecognized(json!({})))]
    fn context_edits_are_recognized_by_their_exact_type(
        #[case] edit: Value,
        #[case] expected: Recognized<ContextEdit>,
    ) {
        assert_eq!(
            serde_json::from_value::<Recognized<ContextEdit>>(edit).unwrap(),
            expected
        );
    }

    #[rstest]
    #[case::edits(
        json!({"edits": [{"type": "compact_20260112"}]}),
        Recognized::Known(ContextManagement {
            edits: Some(Recognized::Known(vec![Recognized::Known(ContextEdit::Compact {
                extra: Map::new(),
            })])),
            extra: Map::new(),
        })
    )]
    #[case::object_without_edits(
        json!({"future": 1}),
        Recognized::Known(ContextManagement {
            edits: None,
            extra: Map::from_iter([("future".to_string(), json!(1))]),
        })
    )]
    #[case::openai_list(json!([{"type": "compaction"}]), Recognized::Unrecognized(json!([{"type": "compaction"}])))]
    #[case::edits_not_a_list(json!({"edits": 5}), Recognized::Unrecognized(json!({"edits": 5})))]
    #[case::scalar(json!("compaction"), Recognized::Unrecognized(json!("compaction")))]
    fn context_management_is_known_only_as_an_edits_object(
        #[case] value: Value,
        #[case] expected: Recognized<ContextManagement>,
    ) {
        assert_eq!(
            serde_json::from_value::<Recognized<ContextManagement>>(value).unwrap(),
            expected
        );
    }

    #[rstest]
    #[case::fast(json!("fast"), Recognized::Known(Speed::Fast))]
    #[case::standard(json!("standard"), Recognized::Known(Speed::Standard))]
    #[case::unknown(json!("turbo"), Recognized::Unrecognized(json!("turbo")))]
    #[case::wrong_case(json!("Fast"), Recognized::Unrecognized(json!("Fast")))]
    #[case::not_a_string(json!(1), Recognized::Unrecognized(json!(1)))]
    fn speed_is_known_only_as_a_documented_value(
        #[case] value: Value,
        #[case] expected: Recognized<Speed>,
    ) {
        assert_eq!(
            serde_json::from_value::<Recognized<Speed>>(value).unwrap(),
            expected
        );
    }

    #[rstest]
    fn speed_names_match_the_wire(#[values(Speed::Fast, Speed::Standard)] speed: Speed) {
        assert_eq!(
            serde_json::to_value(speed).unwrap(),
            json!(<&'static str>::from(speed))
        );
    }

    #[rstest]
    fn effort_level_names_match_the_wire(
        #[values(
            EffortLevel::Low,
            EffortLevel::Medium,
            EffortLevel::High,
            EffortLevel::Xhigh,
            EffortLevel::Max
        )]
        level: EffortLevel,
    ) {
        assert_eq!(
            serde_json::to_value(level).unwrap(),
            json!(<&'static str>::from(level))
        );
        assert_eq!(
            serde_json::to_value(ReasoningEffort::from(level)).unwrap(),
            json!(<&'static str>::from(level))
        );
    }

    #[rstest]
    #[case::null(json!(null))]
    #[case::number(json!(1))]
    #[case::boolean(json!(true))]
    #[case::array(json!(["tool_use"]))]
    #[case::object(json!({"type": "tool_use"}))]
    fn content_block_type_rejects_non_string_json(#[case] value: Value) {
        assert!(serde_json::from_value::<ContentBlockType>(value).is_err());
    }

    #[cfg(feature = "schema")]
    #[rstest]
    fn content_block_type_schema_remains_a_string() {
        let schema = schemars::schema_for!(ContentBlockType).to_value();
        assert_eq!(schema.get("type"), Some(&json!("string")));
        assert_eq!(
            schema.get("title"),
            Some(&json!(stringify!(ContentBlockType)))
        );
    }

    #[rstest]
    #[case::text("text", ContentBlockType::Text)]
    #[case::thinking("thinking", ContentBlockType::Thinking)]
    #[case::redacted_thinking("redacted_thinking", ContentBlockType::RedactedThinking)]
    #[case::tool_use("tool_use", ContentBlockType::ToolUse)]
    #[case::server_tool_use("server_tool_use", ContentBlockType::ServerToolUse)]
    #[case::tool_result("tool_result", ContentBlockType::ToolResult)]
    #[case::compaction("compaction", ContentBlockType::Compaction)]
    #[case::advisor_result("advisor_tool_result", ContentBlockType::AdvisorToolResult)]
    #[case::web_search_result("web_search_tool_result", ContentBlockType::WebSearchToolResult)]
    #[case::image("image", ContentBlockType::Other("image".into()))]
    #[case::document("document", ContentBlockType::Other("document".into()))]
    #[case::tool_addition("tool_addition", ContentBlockType::Other("tool_addition".into()))]
    #[case::tool_removal("tool_removal", ContentBlockType::Other("tool_removal".into()))]
    #[case::advisor("advisor_result", ContentBlockType::Other("advisor_result".into()))]
    #[case::web_search_error(
        "web_search_tool_result_error",
        ContentBlockType::Other("web_search_tool_result_error".into())
    )]
    #[case::future_block("future_block", ContentBlockType::Other("future_block".into()))]
    #[case::case_sensitive("Tool_Use", ContentBlockType::Other("Tool_Use".into()))]
    #[case::empty("", ContentBlockType::Other(String::new()))]
    fn block_type_is_typed_and_round_trips_with_extra_fields(
        #[case] wire: &str,
        #[case] expected: ContentBlockType,
    ) {
        let input = json!({"type": wire, "future_field": {"nested": [1, null]}});
        let block: ContentBlock = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(block.known_type(), Some(&expected));
        assert_eq!(serde_json::to_value(block).unwrap(), input);
    }

    #[rstest]
    #[case::number(json!(1))]
    #[case::boolean(json!(true))]
    #[case::array(json!(["text"]))]
    #[case::enum_object(json!({"text": null}))]
    fn block_type_rejects_non_string_values(#[case] value: Value) {
        assert!(serde_json::from_value::<ContentBlock>(json!({"type": value})).is_err());
    }

    #[rstest]
    #[case::null(json!(null))]
    #[case::number(json!(5))]
    #[case::object(json!({"value": "hi"}))]
    fn a_message_whose_block_text_is_not_a_string_stays_as_sent(#[case] text: Value) {
        let message = json!({"role": "user", "content": [{"type": "text", "text": text}]});
        assert!(
            serde_json::from_value::<ContentBlock>(json!({"type": "text", "text": text})).is_err()
        );
        assert_eq!(
            serde_json::from_value::<Recognized<Message>>(message.clone()).unwrap(),
            Recognized::Unrecognized(message)
        );
    }

    #[rstest]
    fn a_block_without_text_still_parses() {
        let block: ContentBlock = serde_json::from_value(json!({"type": "text"})).unwrap();
        assert_eq!(block.text, None);
    }

    #[rstest]
    #[case::same_type(json!({"type": "tool_use"}), ContentBlockType::ToolUse, true)]
    #[case::other_type(json!({"type": "tool_result"}), ContentBlockType::ToolUse, false)]
    #[case::unknown_type(json!({"type": "future_tool"}), ContentBlockType::ToolUse, false)]
    #[case::no_type(json!({"text": "x"}), ContentBlockType::Text, false)]
    fn is_type_matches_the_exact_block_type(
        #[case] block: Value,
        #[case] block_type: ContentBlockType,
        #[case] expected: bool,
    ) {
        let block: ContentBlock = serde_json::from_value(block).unwrap();
        assert_eq!(block.is_type(block_type), expected);
    }

    #[rstest]
    #[case::input_tokens("input_tokens", false)]
    #[case::tool_uses("tool_uses", true)]
    fn context_trigger_exposes_typed_threshold(#[case] tag: &str, #[case] tool_uses: bool) {
        let wire = json!({"type":tag,"value":1024,"extension":true});
        let trigger: ContextTrigger = serde_json::from_value(wire.clone()).unwrap();
        match &trigger {
            ContextTrigger::InputTokens { value, extra } => {
                assert!(!tool_uses);
                assert_eq!(*value, 1024);
                assert_eq!(extra.get("extension"), Some(&json!(true)));
            }
            ContextTrigger::ToolUses { value, extra } => {
                assert!(tool_uses);
                assert_eq!(*value, 1024);
                assert_eq!(extra.get("extension"), Some(&json!(true)));
            }
        }
        assert_eq!(serde_json::to_value(trigger).unwrap(), wire);
    }

    #[rstest]
    #[case::negative(json!({"type":"input_tokens","value":-1}))]
    #[case::wrong_shape(json!({"type":"input_tokens","value":"1024"}))]
    #[case::missing_value(json!({"type":"input_tokens"}))]
    #[case::null_value(json!({"type":"input_tokens","value":null}))]
    #[case::tool_uses_negative(json!({"type":"tool_uses","value":-1}))]
    #[case::tool_uses_fractional(json!({"type":"tool_uses","value":1.5}))]
    #[case::tool_uses_missing_value(json!({"type":"tool_uses"}))]
    #[case::missing_discriminator(json!({"value":1}))]
    #[case::unknown_discriminator(json!({"type":"other","value":1}))]
    fn token_threshold_requires_unsigned_integer(#[case] wire: Value) {
        assert!(serde_json::from_value::<ContextTrigger>(wire).is_err());
    }

    #[rstest]
    fn existing_content_blocks_preserve_opaque_nested_fields() {
        let wire =
            json!({"type":"tool_result","content":[{"type":"text","text":7}],"source":{"url":7}});
        let block: crate::formats::messages::ContentBlock =
            serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(block.content.as_ref(), wire.get("content"));
        assert_eq!(block.extra.get("source"), wire.get("source"));
        assert_eq!(serde_json::to_value(block).unwrap(), wire);
    }

    #[rstest]
    fn cache_control_round_trip_preserves_an_explicit_null_type() {
        let wire = json!({"cache_control": {"type": null}});
        assert_eq!(round_trip::<MessagesOptionalParams>(&wire), wire);
    }

    #[rstest]
    fn cache_control_round_trip_preserves_explicit_null_members() {
        let wire = json!({
            "cache_control": {
                "type": null,
                "ttl": null,
                "scope": null,
                "future_member": null
            }
        });
        assert_eq!(round_trip::<MessagesOptionalParams>(&wire), wire);
    }

    fn sent_system(system: Value) -> Result<Option<Recognized<SystemPrompt>>, serde_json::Error> {
        serde_json::from_value::<MessagesOptionalParams>(json!({"system": system}))
            .map(|params| params.system)
    }

    #[rstest]
    #[case::text(json!("be terse"), Some(Recognized::Known(SystemPrompt::Text("be terse".into()))))]
    #[case::blocks(
        json!([{"type": "text", "text": "be terse"}]),
        Some(Recognized::Known(SystemPrompt::Blocks(vec![ContentBlock::text("be terse")])))
    )]
    #[case::list_with_an_unparsed_block(
        json!([{"type": "text", "text": "be terse"}, 5]),
        Some(Recognized::Unrecognized(json!([{"type": "text", "text": "be terse"}, 5])))
    )]
    #[case::object(json!({"type": "text"}), Some(Recognized::Unrecognized(json!({"type": "text"}))))]
    #[case::null(Value::Null, None)]
    fn system_keeps_what_does_not_parse_as_sent(
        #[case] system: Value,
        #[case] expected: Option<Recognized<SystemPrompt>>,
    ) {
        assert_eq!(sent_system(system).unwrap(), expected);
    }

    #[rstest]
    #[case::number(json!(5))]
    #[case::boolean(json!(true))]
    fn system_refuses_a_scalar(#[case] system: Value) {
        assert!(sent_system(system).is_err());
    }
}
