//! DeepInfra (https://docs.deepinfra.com/chat/overview, checked 2026-11-16): the content list of
//! a tool message becomes a string, and Mistral-7B-Instruct-v0.1 takes no temperature of 0.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::Nullable;
use litellm_protocol::chat::{self, Content, ContentPart};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut, content_of,
    set_content,
};

const ID: &str = "deepinfra";
const NO_ZERO_TEMPERATURE_MODEL: &str = "mistralai/Mistral-7B-Instruct-v0.1";
const MIN_NON_ZERO_TEMPERATURE: f64 = 0.0001;

pub struct Deepinfra;

pub static DEEPINFRA: Deepinfra = Deepinfra;

impl CompatQuirks for Deepinfra {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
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
        if cx.model == NO_ZERO_TEMPERATURE_MODEL && body.temperature == Some(0.0) {
            body.temperature = Some(MIN_NON_ZERO_TEMPERATURE);
            report.rewritten.push("temperature");
        }
        let mut converted = false;
        for message in body.messages.iter_mut().filter(|m| m.role == "tool") {
            converted |= tool_content_to_string(message)?;
        }
        if converted {
            report.rewritten.push("messages.content");
        }
        Ok(report)
    }
}

fn tool_content_to_string(message: &mut chat::Message) -> Result<bool, QuirkError> {
    let Some(Content::Parts(parts)) = content_of(ID, message)? else {
        return Ok(false);
    };
    let text = match parts.as_slice() {
        [ContentPart::Text { text, .. }] => text.clone(),
        _ => match &message.content {
            Nullable::Value(raw) => raw.get().to_owned(),
            Nullable::Absent | Nullable::Null => return Ok(false),
        },
    };
    set_content(ID, message, &Content::Text(text))?;
    Ok(true)
}
