//! Moonshot (https://platform.kimi.ai/docs/guide/migrating-from-openai-to-kimi, checked
//! 2026-11-16): `temperature` runs from 0 to 1 and a value under 0.3 with `n` above 1 is refused,
//! so the temperature is capped at 1 and raised to 0.3 for `n > 1`. `tool_choice = "required"` is
//! not taken by the models other than kimi-k3.1-pro, it is sent as a closing user message that
//! asks for a tool. Text-only models take content as a string.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat::{Content, Message, ToolChoice};
use serde_json::Value;

use super::flat_text::flatten_text_lists;
use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut};

const ID: &str = "moonshot";
const MAX_TEMPERATURE: f64 = 1.0;
const MIN_TEMPERATURE_FOR_SEVERAL: f64 = 0.3;
const NATIVE_REQUIRED_MODEL: &str = "kimi-k3.1-pro";
const REQUIRED_PROMPT: &str = "Please select a tool to handle the current issue.";

pub struct Moonshot;

pub static MOONSHOT: Moonshot = Moonshot;

impl CompatQuirks for Moonshot {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn reads_flags(&self) -> bool {
        true
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        if cx.flags.reasoning {
            if body.temperature.take().is_some() {
                report.rewritten.push("temperature");
                report.lossy.push("temperature");
            }
            if fill_reasoning_content(&mut body.messages) {
                report.rewritten.push("messages.reasoning_content");
            }
        }
        if let Some(temperature) = body.temperature {
            let several = body.n.is_some_and(|n| n > 1);
            let capped = temperature.min(MAX_TEMPERATURE);
            let sent = if several && capped < MIN_TEMPERATURE_FOR_SEVERAL {
                MIN_TEMPERATURE_FOR_SEVERAL
            } else {
                capped
            };
            if sent != temperature {
                body.temperature = Some(sent);
                report.rewritten.push("temperature");
            }
        }
        let required =
            matches!(&body.tool_choice, Some(ToolChoice::Mode(mode)) if mode == "required");
        if required && !cx.model.contains(NATIVE_REQUIRED_MODEL) {
            body.tool_choice = None;
            let prompt =
                Message::new("user", &Content::Text(REQUIRED_PROMPT.to_owned())).map_err(|e| {
                    QuirkError {
                        quirk: ID,
                        reason: format!("cannot encode the tool prompt: {e}"),
                    }
                })?;
            body.messages.push(prompt);
            report.rewritten.extend(["tool_choice", "messages"]);
        }
        if flatten_text_lists(ID, &mut body.messages)? {
            report.rewritten.push("messages.content");
        }
        Ok(report)
    }
}

/// The smallest value the API accepts as the reasoning of a turn.
const REASONING_PLACEHOLDER: &str = " ";

/// A reasoning model wants `reasoning_content` on every assistant turn that has tool calls: the
/// one stored in `provider_specific_fields` from an earlier reply, else a placeholder.
fn fill_reasoning_content(messages: &mut [Message]) -> bool {
    messages
        .iter_mut()
        .filter(|message| {
            message.role == "assistant"
                && message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                && message
                    .reasoning_content
                    .as_deref()
                    .is_none_or(str::is_empty)
        })
        .map(|message| {
            let stored = stored_reasoning(message);
            message.reasoning_content =
                Some(stored.unwrap_or_else(|| REASONING_PLACEHOLDER.to_owned()));
        })
        .count()
        > 0
}

fn stored_reasoning(message: &mut Message) -> Option<String> {
    let Some(Value::Object(fields)) = message.extra.get_mut("provider_specific_fields") else {
        return None;
    };
    match fields.remove("reasoning_content") {
        Some(Value::String(text)) if !text.is_empty() => Some(text),
        _ => None,
    }
}
