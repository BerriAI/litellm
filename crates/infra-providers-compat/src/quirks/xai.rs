//! xAI (https://docs.x.ai/docs/api-reference): chat tools are sent without `strict`, and message
//! `name` fields are not sent. The Responses endpoint takes the request as it is. On the way back
//! xAI reports reasoning tokens beside `completion_tokens` (and `output_tokens`) while counting
//! them in `total_tokens`, so the usage shown to the client folds them in, and a finish reason it
//! leaves empty on a tool call is `tool_calls`.

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::{Nullable, chat, responses};

use super::{
    ChunkAction, CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamChunk, UpstreamRequest,
    UpstreamResponse, chat_chunk, chat_mut, context_window_class, value_mut, without_strict,
};

const ID: &str = "xai";
const TOOL_CALLS: &str = "tool_calls";

pub struct Xai;

pub static XAI: Xai = Xai;

impl CompatQuirks for Xai {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Responses)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        if without_strict(body.tools.as_deref_mut()) {
            report.rewritten.push("tools");
        }
        let named = body
            .messages
            .iter_mut()
            .map(|m| m.name.take().is_some())
            .filter(|named| *named)
            .count()
            > 0;
        if named {
            report.rewritten.push("messages.name");
            report.lossy.push("messages.name");
        }
        Ok(report)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        let mut report = QuirkReport::default();
        match resp {
            UpstreamResponse::Chat(resp) => {
                let fixed = resp
                    .choices
                    .iter_mut()
                    .map(|choice| {
                        fix_finish_reason(&mut choice.finish_reason, has_calls(&choice.message))
                    })
                    .filter(|fixed| *fixed)
                    .count();
                if fixed > 0 {
                    report.rewritten.push("finish_reason");
                }
                if value_mut(&mut resp.usage).is_some_and(fold_chat_usage) {
                    report.rewritten.push("usage.completion_tokens");
                }
            }
            UpstreamResponse::Responses(resp) => {
                if value_mut(&mut resp.usage).is_some_and(fold_responses_usage) {
                    report.rewritten.push("usage.output_tokens");
                }
            }
            _ => {}
        }
        Ok(report)
    }

    fn rewrite_chunk(
        &self,
        _cx: &QuirkCx<'_>,
        chunk: &mut UpstreamChunk,
    ) -> Result<ChunkAction, QuirkError> {
        let Some(chunk) = chat_chunk(chunk) else {
            return Ok(ChunkAction::Keep);
        };
        for choice in &mut chunk.choices {
            let calls = choice
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|c| !c.is_empty());
            fix_finish_reason(&mut choice.finish_reason, calls);
        }
        if let Some(usage) = value_mut(&mut chunk.usage) {
            fold_chat_usage(usage);
        }
        Ok(ChunkAction::Keep)
    }

    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        status: u16,
        _headers: &HeaderMap,
        body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        context_window_class(status, body)
    }
}

fn has_calls(message: &chat::AssistantMessage) -> bool {
    message
        .tool_calls
        .as_ref()
        .is_some_and(|calls| !calls.is_empty())
}

/// An empty finish reason beside tool calls is `tool_calls`.
fn fix_finish_reason(reason: &mut Nullable<String>, calls: bool) -> bool {
    let empty = reason.value().is_some_and(String::is_empty);
    if empty && calls {
        *reason = Nullable::Value(TOOL_CALLS.to_owned());
    }
    empty && calls
}

/// Reasoning tokens counted beside the output become part of it. Only a usage whose total is
/// exactly input + output + reasoning is changed, so a usage that already folds them (or one that
/// does not add up) is left as the upstream sent it.
fn fold(input: Option<u64>, output: &mut Option<u64>, total: Option<u64>, reasoning: u64) -> bool {
    let (Some(input_tokens), Some(output_tokens), Some(total)) = (input, *output, total) else {
        return false;
    };
    let separate = input_tokens
        .checked_add(output_tokens)
        .and_then(|sum| sum.checked_add(reasoning));
    if reasoning == 0 || separate != Some(total) {
        return false;
    }
    *output = output_tokens.checked_add(reasoning);
    output.is_some()
}

fn fold_chat_usage(usage: &mut chat::Usage) -> bool {
    let reasoning = usage
        .completion_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens)
        .unwrap_or_default();
    fold(
        usage.prompt_tokens,
        &mut usage.completion_tokens,
        usage.total_tokens,
        reasoning,
    )
}

fn fold_responses_usage(usage: &mut responses::Usage) -> bool {
    let reasoning = usage
        .output_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens)
        .unwrap_or_default();
    fold(
        usage.input_tokens,
        &mut usage.output_tokens,
        usage.total_tokens,
        reasoning,
    )
}
