//! The hooks of the built-in `compat_quirks` specs (§7.3.8 #8, #10–14) and the helpers they share.
//! The hook trait and its types live in `infra-providers-core`.

use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::FrozenBody;
use litellm_protocol::{Extra, Nullable, chat};
use serde_json::Value;
use serde_json::value::RawValue;

pub use litellm_infra_providers_core::quirks::*;

mod chatgpt;
mod codestral_fim;
mod deepinfra;
mod deepseek;
mod fireworks_ai;
mod flat_text;
mod friendliai;
mod github_copilot;
mod groq;
mod hosted_vllm;
mod mistral;
mod moonshot;
mod ovhcloud;
mod perplexity;
mod snowflake;
mod tencent;
mod together_ai;
mod xai;
mod zai;

pub use mistral::MAGISTRAL_REASONING_PROMPT;

/// The hooks of the built-in `compat_quirks` specs (§7.3.8 #8, #10–14).
pub static BUILTIN_QUIRKS: QuirkRegistry = phf::phf_map! {
    "mistral" => &mistral::MISTRAL,
    "deepseek" => &deepseek::DEEPSEEK,
    "xai" => &xai::XAI,
    "groq" => &groq::GROQ,
    "fireworks_ai" => &fireworks_ai::FIREWORKS_AI,
    "together_ai" => &together_ai::TOGETHER_AI,
    "friendliai" => &friendliai::FRIENDLIAI,
    "heroku" => &flat_text::HEROKU,
    "modelscope" => &flat_text::MODELSCOPE,
    "sambanova" => &flat_text::SAMBANOVA,
    "deepinfra" => &deepinfra::DEEPINFRA,
    "moonshot" => &moonshot::MOONSHOT,
    "docker_model_runner" => &flat_text::DOCKER_MODEL_RUNNER,
    "hosted_vllm" => &hosted_vllm::HOSTED_VLLM,
    "ovhcloud" => &ovhcloud::OVHCLOUD,
    "zai" => &zai::ZAI,
    "bigmodel" => &zai::BIGMODEL,
    "tencent" => &tencent::TENCENT,
    "perplexity" => &perplexity::PERPLEXITY,
    "snowflake" => &snowflake::SNOWFLAKE,
    "text-completion-codestral" => &codestral_fim::CODESTRAL_FIM,
    "github_copilot" => &github_copilot::GITHUB_COPILOT,
    "chatgpt" => &chatgpt::CHATGPT,
};

pub fn builtin_registry() -> &'static QuirkRegistry {
    &BUILTIN_QUIRKS
}

fn chat_mut(req: &mut UpstreamRequest) -> Option<&mut chat::Request> {
    match &mut req.body {
        FrozenBody::Chat(body) => Some(body),
        _ => None,
    }
}

fn content_of(quirk: &'static str, m: &chat::Message) -> Result<Option<chat::Content>, QuirkError> {
    m.parsed_content().map_err(|e| QuirkError {
        quirk,
        reason: format!("a {} message has unreadable content: {e}", m.role),
    })
}

fn set_content(
    quirk: &'static str,
    m: &mut chat::Message,
    content: &chat::Content,
) -> Result<(), QuirkError> {
    let raw = serde_json::value::to_raw_value(content).map_err(|e| QuirkError {
        quirk,
        reason: format!("cannot encode a {} message: {e}", m.role),
    })?;
    m.content = Nullable::Value(raw);
    Ok(())
}

/// Absent, `null`, `""` or `[]`.
fn is_falsy_content(m: &chat::Message) -> bool {
    match &m.content {
        Nullable::Absent | Nullable::Null => true,
        Nullable::Value(raw) => matches!(raw.get().trim(), "\"\"" | "[]"),
    }
}

/// The wire `type` of a content part.
fn part_type(part: &chat::ContentPart) -> &str {
    match part {
        chat::ContentPart::Text { .. } => "text",
        chat::ContentPart::ImageUrl { .. } => "image_url",
        chat::ContentPart::VideoUrl { .. } => "video_url",
        chat::ContentPart::InputAudio { .. } => "input_audio",
        chat::ContentPart::File { .. } => "file",
        chat::ContentPart::Document { .. } => "document",
        chat::ContentPart::Refusal { .. } => "refusal",
        chat::ContentPart::Other(value) => value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown"),
    }
}

/// Drops `strict` from every tool and its function; whether any was set.
fn without_strict(tools: Option<&mut [chat::Tool]>) -> bool {
    tools.into_iter().flatten().fold(false, |found, tool| {
        let on_tool = tool.extra.remove("strict").is_some();
        let on_function = tool
            .function
            .as_mut()
            .is_some_and(|function| function.strict.take().is_some());
        on_tool || on_function || found
    })
}

/// The reserved name of the tool a response format is sent as to an upstream that cannot take one.
const JSON_TOOL: &str = "litellm_json_response";

fn json_tool(schema: Box<RawValue>) -> chat::Tool {
    chat::Tool {
        kind: "function".to_owned(),
        function: Some(chat::FunctionDef {
            name: JSON_TOOL.to_owned(),
            description: None,
            parameters: Some(schema),
            strict: None,
            extra: Extra::new(),
        }),
        extra: Extra::new(),
    }
}

/// The chat response of an upstream response, if it is one.
fn chat_response(resp: &mut UpstreamResponse) -> Option<&mut chat::Response> {
    match resp {
        UpstreamResponse::Chat(resp) => Some(resp),
        _ => None,
    }
}

fn chat_chunk(chunk: &mut UpstreamChunk) -> Option<&mut chat::Chunk> {
    match chunk {
        UpstreamChunk::Chat(chunk) => Some(chunk),
        _ => None,
    }
}

const CONTEXT_MARKERS: [&str; 3] = [
    "maximum context length",
    "`inputs` tokens + `max_new_tokens` must be",
    "exceeds the available context size",
];

/// `ContextWindow` for a 400, 413 or 422 whose error names the context limit by code or by one of
/// the known phrases. Only the class leaves this function, nothing of the body does.
fn context_window_class(status: u16, body: &[u8]) -> Option<UpstreamErrorClass> {
    if !matches!(status, 400 | 413 | 422) {
        return None;
    }
    let value: Value = serde_json::from_slice(body).ok()?;
    let error = value.get("error")?;
    let code = error.get("code").and_then(Value::as_str);
    let message = error
        .as_str()
        .or_else(|| error.get("message").and_then(Value::as_str))
        .unwrap_or_default()
        .to_ascii_lowercase();
    let overflow = code == Some("context_length_exceeded")
        || CONTEXT_MARKERS
            .iter()
            .any(|marker| message.contains(marker));
    overflow.then_some(UpstreamErrorClass::ContextWindow)
}

/// A schema sent as the `litellm_json_response` tool comes back as that tool's call. When it is a
/// choice's only call, its arguments are the message content again.
fn restore_json_tool(resp: &mut chat::Response) -> bool {
    let mut restored = false;
    for choice in &mut resp.choices {
        let only_json_tool = matches!(
            choice.message.tool_calls.as_deref(),
            Some([call]) if call.function.name == JSON_TOOL
        );
        if !only_json_tool {
            continue;
        }
        let Some(call) = choice
            .message
            .tool_calls
            .take()
            .and_then(|calls| calls.into_iter().next())
        else {
            continue;
        };
        choice.message.content = Nullable::Value(call.function.arguments);
        if choice
            .finish_reason
            .value()
            .is_some_and(|reason| reason == "tool_calls")
        {
            choice.finish_reason = Nullable::Value("stop".to_owned());
        }
        restored = true;
    }
    restored
}

/// Moves a string `reasoning` field of a message or delta to `reasoning_content`.
fn reasoning_to_content(extra: &mut Extra, reasoning_content: &mut Option<String>) -> bool {
    let Some(Value::String(text)) = extra.remove("reasoning") else {
        return false;
    };
    if reasoning_content.is_none() {
        *reasoning_content = Some(text);
    }
    true
}

/// Removes the named upstream-only fields; whether any was there.
fn strip_fields(extra: &mut Extra, names: &[&str]) -> bool {
    names
        .iter()
        .filter(|name| extra.remove(**name).is_some())
        .count()
        > 0
}

fn value_mut<T>(field: &mut Nullable<T>) -> Option<&mut T> {
    match field {
        Nullable::Value(value) => Some(value),
        Nullable::Absent | Nullable::Null => None,
    }
}

/// A request that already uses the reserved response-format tool name is refused, so a response
/// carrying that tool is always the gateway's own.
fn refuse_reserved_tool(
    quirk: &'static str,
    tools: Option<&[chat::Tool]>,
) -> Result<(), QuirkError> {
    let taken = tools
        .into_iter()
        .flatten()
        .any(|tool| tool.function.as_ref().is_some_and(|f| f.name == JSON_TOOL));
    if taken {
        return Err(QuirkError {
            quirk,
            reason: format!("`{JSON_TOOL}` is reserved for the response format"),
        });
    }
    Ok(())
}
