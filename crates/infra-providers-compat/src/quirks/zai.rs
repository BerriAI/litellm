//! Z.ai (https://docs.z.ai/api-reference/llm/chat-completion, checked 2026-11-16) and BigModel
//! (https://docs.bigmodel.cn, the same chat API): `response_format` takes `text` and
//! `json_object` only, so for Z.ai a `json_schema` becomes `json_object` plus a closing user
//! message that carries the schema. BigModel reports a context overflow as business code 1261 and
//! a content policy refusal as 1301 in `error.code`. The two specs share this hook.
//!
//! BigModel also serves Messages and Responses (reference `litellm/llms/bigmodel/*`, read
//! 2026-12-04). A model the catalog marks `thinking_always_on` cannot be told to stop thinking, so
//! a request that disables thinking is sent with thinking on at the lowest effort: chat writes
//! `thinking = enabled` and `reasoning_effort = low` (the client's effort stays), Messages writes
//! `thinking = adaptive` and `output_config.effort = low`. The Responses answer is read through a
//! raw rewrite that gives its output items the shape the typed protocol holds (a message or
//! reasoning `content` object becomes a one-element list, a reasoning item gets an empty
//! `summary`, usage gets a total); an HTTP 200 body that is a business error envelope
//! (`success = false`) is the failure its code names (`business_failure`), never a success.

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::chat::{Content, Message, ResponseFormat};
use litellm_protocol::messages::ThinkingConfig;
use litellm_protocol::{Extra, chat};
use serde_json::{Map, Value, json};

use super::{
    BusinessFailure, CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut,
};

const CONTEXT_WINDOW_CODE: &str = "1261";
const CONTENT_POLICY_CODE: &str = "1301";
/// The status of the errors the two named business codes raise in the reference.
const NAMED_CODE_STATUS: u16 = 400;
const THINKING: &str = "thinking";
const DISABLED: &str = "disabled";
const LOWEST_EFFORT: &str = "low";
const ADAPTIVE: &str = "adaptive";
const SUCCESS: &str = "success";
const OUTPUT_CONFIG_EFFORT: &str = "effort";
const REASONING_EFFORT: &str = "reasoning_effort";

pub struct Zai {
    id: &'static str,
    schema_as_prompt: bool,
}

pub static ZAI: Zai = Zai {
    id: "zai",
    schema_as_prompt: true,
};
pub static BIGMODEL: Zai = Zai {
    id: "bigmodel",
    schema_as_prompt: false,
};

impl CompatQuirks for Zai {
    fn id(&self) -> &'static str {
        self.id
    }

    fn protocols(&self) -> ProtocolSet {
        let chat = ProtocolSet::EMPTY.with(Protocol::Chat);
        if self.schema_as_prompt {
            chat
        } else {
            chat.with(Protocol::Messages).with(Protocol::Responses)
        }
    }

    fn reads_flags(&self) -> bool {
        true
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        if !self.schema_as_prompt {
            return Ok(match &mut req.body {
                FrozenBody::Chat(body) if cx.flags.thinking_always_on => always_on_chat(body),
                FrozenBody::Messages(body) if cx.flags.thinking_always_on => {
                    always_on_messages(body)
                }
                _ => QuirkReport::NONE,
            });
        }
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        if cx.flags.response_schema {
            return Ok(QuirkReport::NONE);
        }
        let schema = body
            .response_format
            .as_ref()
            .filter(|format| format.kind == "json_schema")
            .and_then(|format| format.json_schema.as_ref())
            .and_then(|json| json.schema.as_ref())
            .map(|schema| schema.get().to_owned());
        let Some(schema) = schema else {
            return Ok(QuirkReport::NONE);
        };
        body.response_format = Some(ResponseFormat {
            kind: "json_object".to_owned(),
            json_schema: None,
            extra: Extra::new(),
        });
        let prompt = Message::new(
            "user",
            &Content::Text(format!(
                "Use this JSON schema: \n    ```json\n    {schema}\n    ```"
            )),
        )
        .map_err(|e| QuirkError {
            quirk: self.id,
            reason: format!("cannot encode the schema prompt: {e}"),
        })?;
        body.messages.push(prompt);
        Ok(QuirkReport {
            rewritten: vec!["response_format", "messages"],
            lossy: vec!["response_format"],
        })
    }

    fn rewrites_raw(&self, cx: &QuirkCx<'_>) -> bool {
        !self.schema_as_prompt && cx.protocol == Protocol::Responses
    }

    fn rewrite_raw(&self, _cx: &QuirkCx<'_>, body: &mut Value) -> Result<(), QuirkError> {
        if body.get(SUCCESS) == Some(&Value::Bool(false)) {
            return Err(QuirkError {
                quirk: self.id,
                reason: "the answer is a business error envelope, not a response".to_owned(),
            });
        }
        normalize_response(body);
        if let Some(response) = body.get_mut("response") {
            normalize_response(response);
        }
        if let Some(item) = body.get_mut("item") {
            normalize_output_item(item);
        }
        Ok(())
    }

    fn business_failure(&self, cx: &QuirkCx<'_>, body: &Value) -> Option<BusinessFailure> {
        if self.schema_as_prompt
            || cx.protocol != Protocol::Responses
            || body.get(SUCCESS) != Some(&Value::Bool(false))
        {
            return None;
        }
        let code = body.get("code");
        let text = match code {
            Some(Value::String(code)) => Some(code.clone()),
            Some(Value::Number(code)) => Some(code.to_string()),
            _ => None,
        };
        let class = match text.as_deref() {
            Some(CONTEXT_WINDOW_CODE) => Some(UpstreamErrorClass::ContextWindow),
            Some(CONTENT_POLICY_CODE) => Some(UpstreamErrorClass::ContentPolicy),
            _ => None,
        };
        // The two named codes raise the reference's ContextWindowExceededError and
        // ContentPolicyViolationError, both 400, whether the code came as a string or a number;
        // any other code takes the status the reference derives from it.
        let status = if class.is_some() {
            NAMED_CODE_STATUS
        } else {
            envelope_status(code)
        };
        Some(BusinessFailure {
            status,
            class,
            provider_code: text,
        })
    }

    fn answers_stream_with_json(&self, cx: &QuirkCx<'_>) -> bool {
        !self.schema_as_prompt && cx.protocol == Protocol::Responses
    }

    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        _status: u16,
        _headers: &HeaderMap,
        body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        if self.schema_as_prompt {
            return None;
        }
        let value: Value = serde_json::from_slice(body).ok()?;
        let code = match value.get("error")?.get("code")? {
            Value::String(code) => code.clone(),
            Value::Number(code) => code.to_string(),
            _ => return None,
        };
        match code.as_str() {
            CONTEXT_WINDOW_CODE => Some(UpstreamErrorClass::ContextWindow),
            CONTENT_POLICY_CODE => Some(UpstreamErrorClass::ContentPolicy),
            _ => None,
        }
    }
}

/// The HTTP status of a business error envelope as the reference derives it: an integer code in
/// 400..=599 is itself, a listed business code its status, anything else 500.
fn envelope_status(code: Option<&Value>) -> u16 {
    let Some(code) = code.and_then(Value::as_i64) else {
        return 500;
    };
    if (400..=599).contains(&code) {
        return u16::try_from(code).unwrap_or(500);
    }
    match code {
        1000 | 1001 | 1003 | 1005 => 401,
        1210..=1215 | 1221 | 1222 | 1261 | 1301 => 400,
        1220 => 403,
        1113 | 1302 | 1305 | 1308..=1311 | 1313..=1321 => 429,
        _ => 500,
    }
}

/// Whether `thinking` is exactly `{"type": "disabled"}`, the one form the reference rewrites.
fn is_disabled_thinking(thinking: &Value) -> bool {
    *thinking == json!({"type": DISABLED})
}

fn always_on_chat(body: &mut chat::Request) -> QuirkReport {
    if !body.extra.get(THINKING).is_some_and(is_disabled_thinking) {
        return QuirkReport::NONE;
    }
    body.reasoning_effort
        .get_or_insert_with(|| LOWEST_EFFORT.to_owned());
    body.extra
        .insert(THINKING.to_owned(), json!({"type": "enabled"}));
    QuirkReport {
        rewritten: vec![THINKING, REASONING_EFFORT],
        lossy: vec![THINKING],
    }
}

fn always_on_messages(body: &mut litellm_protocol::messages::Request) -> QuirkReport {
    let disabled = body.thinking.as_ref().is_some_and(|thinking| {
        thinking.kind == DISABLED && thinking.budget_tokens.is_none() && thinking.extra.is_empty()
    });
    if !disabled {
        return QuirkReport::NONE;
    }
    let mut output_config =
        Map::from_iter([(OUTPUT_CONFIG_EFFORT.to_owned(), json!(LOWEST_EFFORT))]);
    if let Some(Value::Object(requested)) = body.output_config.take() {
        output_config.extend(requested);
    }
    body.thinking = Some(ThinkingConfig {
        kind: ADAPTIVE.to_owned(),
        budget_tokens: None,
        extra: Extra::new(),
    });
    if !output_config.is_empty() {
        body.output_config = Some(Value::Object(output_config));
    }
    QuirkReport {
        rewritten: vec![THINKING, "output_config"],
        lossy: vec![THINKING],
    }
}

/// A message or reasoning item whose `content` is one object carries it as a one-element list; a
/// reasoning item without `summary` gets an empty one.
fn normalize_output_item(item: &mut Value) {
    let Some(fields) = item.as_object_mut() else {
        return;
    };
    let kind = fields.get("type").and_then(Value::as_str);
    if !matches!(kind, Some("message" | "reasoning")) {
        return;
    }
    if kind == Some("reasoning") {
        fields
            .entry("summary")
            .or_insert_with(|| Value::Array(Vec::new()));
    }
    if let Some(content) = fields.get_mut("content")
        && content.is_object()
    {
        *content = Value::Array(vec![content.take()]);
    }
}

/// The response object as the typed protocol holds it: every output item normalized, and a usage
/// object that has counts but no total gets the sum.
fn normalize_response(response: &mut Value) {
    let Some(fields) = response.as_object_mut() else {
        return;
    };
    if let Some(Value::Array(output)) = fields.get_mut("output") {
        output.iter_mut().for_each(normalize_output_item);
    }
    let Some(Value::Object(usage)) = fields.get_mut("usage") else {
        return;
    };
    let counts = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .zip(usage.get("output_tokens").and_then(Value::as_u64));
    if let Some((input, output)) = counts
        && let Some(total) = input.checked_add(output)
    {
        usage.entry("total_tokens").or_insert_with(|| json!(total));
    }
}
