//! The hooks of the built-in `compat_quirks` specs (§7.3.8 #8, #10–14) and the helpers they share.
//! The hook trait and its types live in `infra-providers-core`.

use litellm_ports::provider::FrozenBody;
use litellm_protocol::{Extra, Nullable, chat};
use serde_json::value::RawValue;

pub use litellm_infra_providers_core::quirks::*;

mod deepseek;
mod fireworks_ai;
mod groq;
mod mistral;
mod together_ai;
mod xai;

pub use mistral::MAGISTRAL_REASONING_PROMPT;

/// The hooks of the built-in `compat_quirks` specs (§7.3.8 #8, #10–14).
pub static BUILTIN_QUIRKS: QuirkRegistry = phf::phf_map! {
    "mistral" => &mistral::MISTRAL,
    "deepseek" => &deepseek::DEEPSEEK,
    "xai" => &xai::XAI,
    "groq" => &groq::GROQ,
    "fireworks_ai" => &fireworks_ai::FIREWORKS_AI,
    "together_ai" => &together_ai::TOGETHER_AI,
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

/// The tool a response format is sent as to an upstream that cannot take one (`json_tool_call`,
/// the reference's `RESPONSE_FORMAT_TOOL_NAME`).
const JSON_TOOL: &str = "json_tool_call";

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
