//! Friendli (https://friendli.ai/docs/openapi/serverless/chat-completions, checked 2026-11-16):
//! the documented message shapes do not take the fields the gateway attaches to a returned
//! message, so `thinking_blocks`, `reasoning_items` and `provider_specific_fields` (also on tool
//! calls) are removed before a reply is sent back.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut};

const ID: &str = "friendliai";
const RESPONSE_ONLY: [&str; 2] = ["reasoning_items", "provider_specific_fields"];
const PROVIDER_FIELDS: &str = "provider_specific_fields";

pub struct Friendliai;

pub static FRIENDLIAI: Friendliai = Friendliai;

impl CompatQuirks for Friendliai {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let stripped = body
            .messages
            .iter_mut()
            .map(strip)
            .filter(|stripped| *stripped)
            .count()
            > 0;
        Ok(if stripped {
            QuirkReport {
                rewritten: vec!["messages"],
                lossy: vec!["messages"],
            }
        } else {
            QuirkReport::NONE
        })
    }
}

fn strip(message: &mut chat::Message) -> bool {
    let blocks = message.thinking_blocks.take().is_some();
    let fields = RESPONSE_ONLY
        .iter()
        .filter(|name| message.extra.remove(**name).is_some())
        .count()
        > 0;
    let calls = message
        .tool_calls
        .iter_mut()
        .flatten()
        .fold(false, |found, call| {
            let on_call = call.extra.remove(PROVIDER_FIELDS).is_some();
            let on_function = call.function.extra.remove(PROVIDER_FIELDS).is_some();
            on_call || on_function || found
        });
    blocks || fields || calls
}
