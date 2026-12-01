//! Together AI (https://docs.together.ai/docs/inference/chat/reasoning,
//! https://docs.together.ai/reference/chat-completions, checked 2026-11-03): hybrid models switch
//! reasoning off with `reasoning.enabled = false`, GPT-OSS takes only low/medium/high efforts,
//! DeepSeek V4 Pro only high/max. `context_length_exceeded_behavior = "truncate"` would replace
//! `max_tokens` with the context length, so it is always sent as `error`. A `json_schema`
//! response format is the upstream's own shape and is sent as it is.

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::Extra;
use serde_json::{Value, json};

use super::{
    ChunkAction, CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamChunk, UpstreamRequest,
    UpstreamResponse, chat_chunk, chat_response, context_window_class, reasoning_to_content,
};

const ID: &str = "together_ai";
const OVERFLOW_FIELD: &str = "context_length_exceeded_behavior";
const OVERFLOW_ERROR: &str = "error";
const ADJUSTABLE_EFFORT: [&str; 2] = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"];
const HIGH_MAX_EFFORT_PREFIX: &str = "deepseek-ai/DeepSeek-V4-Pro";
/// The upstream's own default; the field is not sent.
const DEFAULT_EFFORT: &str = "default";

pub struct TogetherAi;

pub static TOGETHER_AI: TogetherAi = TogetherAi;

impl CompatQuirks for TogetherAi {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::TextCompletion)
            .with(Protocol::Embeddings)
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let mut report = QuirkReport::default();
        let extra = match &mut req.body {
            FrozenBody::Chat(body) => {
                if let Some(effort) = body.reasoning_effort.take() {
                    match reasoning(cx.model, &effort) {
                        Reasoning::Effort(level) => body.reasoning_effort = Some(level),
                        Reasoning::Off => {
                            body.extra
                                .insert("reasoning".to_owned(), json!({ "enabled": false }));
                        }
                        Reasoning::Default => {}
                    }
                    report.rewritten.push("reasoning_effort");
                }
                &mut body.extra
            }
            FrozenBody::Completions(body) => &mut body.extra,
            FrozenBody::Embeddings(_)
            | FrozenBody::Messages(_)
            | FrozenBody::Responses(_)
            | FrozenBody::GenerateContent(_)
            | FrozenBody::Interactions(_)
            | FrozenBody::Media(_)
            | FrozenBody::AssistantsRun(_) => {
                return Ok(report);
            }
        };
        if pin_overflow_error(extra) {
            report.rewritten.push(OVERFLOW_FIELD);
        }
        Ok(report)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(resp) = chat_response(resp) else {
            return Ok(QuirkReport::NONE);
        };
        let renamed = resp.choices.iter_mut().fold(false, |renamed, choice| {
            let message = &mut choice.message;
            reasoning_to_content(&mut message.extra, &mut message.reasoning_content) || renamed
        });
        let mut report = QuirkReport::default();
        if renamed {
            report.rewritten.push("reasoning_content");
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
            let delta = &mut choice.delta;
            reasoning_to_content(&mut delta.extra, &mut delta.reasoning_content);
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
        if status == GATEWAY_TIMEOUT {
            return Some(UpstreamErrorClass::Timeout);
        }
        context_window_class(status, body)
    }
}

const GATEWAY_TIMEOUT: u16 = 524;

fn pin_overflow_error(extra: &mut Extra) -> bool {
    let pinned = Value::String(OVERFLOW_ERROR.to_owned());
    let previous = extra.insert(OVERFLOW_FIELD.to_owned(), pinned.clone());
    previous != Some(pinned)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Reasoning {
    Effort(String),
    Off,
    Default,
}

fn reasoning(model: &str, effort: &str) -> Reasoning {
    if effort == DEFAULT_EFFORT {
        return Reasoning::Default;
    }
    if ADJUSTABLE_EFFORT.contains(&model) {
        let effort = if effort == "none" { "low" } else { effort };
        return Reasoning::Effort(translated(effort).to_owned());
    }
    if effort == "none" {
        return Reasoning::Off;
    }
    if model.starts_with(HIGH_MAX_EFFORT_PREFIX) {
        let level = match effort {
            "minimal" | "low" | "medium" => "high",
            "high" | "xhigh" => "max",
            other => other,
        };
        return Reasoning::Effort(level.to_owned());
    }
    Reasoning::Effort(translated(effort).to_owned())
}

fn translated(effort: &str) -> &str {
    match effort {
        "minimal" => "low",
        "xhigh" | "max" => "high",
        other => other,
    }
}
