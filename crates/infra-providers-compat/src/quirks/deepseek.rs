//! DeepSeek (https://api-docs.deepseek.com/guides/thinking_mode, .../guides/vision): thinking is
//! switched with `thinking.type`, thinking mode needs every assistant turn's `reasoning_content`
//! back, and only user turns of a vision model may carry images; other content lists are sent as
//! text. The Anthropic-shaped endpoint takes the request as it is.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat::{self, Content, ContentPart, MediaUrl};
use serde_json::{Value, json};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut, content_of,
    part_type, set_content,
};

const ID: &str = "deepseek";
const EFFORTS: [&str; 7] = ["minimal", "low", "medium", "high", "xhigh", "max", "ultra"];
const PSF: &str = "provider_specific_fields";
/// The shortest `reasoning_content` the API accepts for a turn whose reasoning was not kept.
const BLANK_REASONING: &str = " ";

pub struct DeepSeek;

pub static DEEPSEEK: DeepSeek = DeepSeek;

impl CompatQuirks for DeepSeek {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Messages)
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
        if let Some(tool) = body
            .tools
            .iter()
            .flatten()
            .find(|tool| tool.kind != "function")
        {
            return Err(QuirkError {
                quirk: ID,
                reason: format!(
                    "tool type `{}` is not supported; only function tools are",
                    tool.kind
                ),
            });
        }
        let thinking = switch_thinking(body);
        if thinking.is_some() {
            report.rewritten.extend(["reasoning_effort", "thinking"]);
        }
        if thinking == Some(true) {
            let blanks = backfill_reasoning(&mut body.messages);
            if blanks > 0 {
                report.lossy.push("reasoning_content");
            }
        }
        if fit_content(&mut body.messages, cx.spec.spec().capabilities.vision)? {
            report.rewritten.push("messages");
        }
        Ok(report)
    }
}

/// `reasoning_effort` becomes `thinking`: `none` turns it off, anything else on; a documented
/// effort is still sent beside it. Returns whether thinking is on.
fn switch_thinking(body: &mut chat::Request) -> Option<bool> {
    let effort = body.reasoning_effort.take()?;
    let enabled = effort != "none";
    let kind = if enabled { "enabled" } else { "disabled" };
    body.extra
        .insert("thinking".to_owned(), json!({ "type": kind }));
    if enabled && EFFORTS.contains(&effort.as_str()) {
        body.reasoning_effort = Some(effort);
    }
    Some(enabled)
}

/// Gives every assistant turn a `reasoning_content`: the one kept in `provider_specific_fields`,
/// else a blank. Returns how many blanks were sent.
fn backfill_reasoning(messages: &mut [chat::Message]) -> usize {
    let mut blanks = 0;
    for m in messages.iter_mut().filter(|m| m.role == "assistant") {
        if m.reasoning_content
            .as_deref()
            .is_some_and(|r| !r.is_empty())
        {
            continue;
        }
        let kept = m
            .extra
            .get_mut(PSF)
            .and_then(Value::as_object_mut)
            .and_then(|fields| fields.remove("reasoning_content"))
            .and_then(|value| value.as_str().filter(|r| !r.is_empty()).map(str::to_owned));
        m.reasoning_content = Some(kept.unwrap_or_else(|| {
            blanks += 1;
            BLANK_REASONING.to_owned()
        }));
    }
    blanks
}

fn forwards_with_images(m: &chat::Message, parts: &[ContentPart]) -> bool {
    let well_formed = parts.iter().all(|part| match part {
        ContentPart::Text { .. } => true,
        ContentPart::ImageUrl { image_url, .. } => match image_url {
            MediaUrl::Url(url) => !url.is_empty(),
            MediaUrl::Params(params) => !params.url.is_empty(),
        },
        _ => false,
    });
    let has_image = parts
        .iter()
        .any(|part| matches!(part, ContentPart::ImageUrl { .. }));
    m.role == "user" && well_formed && has_image
}

/// A user turn of text and images goes as it is to a vision model; every other content list must
/// be text only and is joined into a string. A part that would have to be dropped is refused.
fn fit_content(messages: &mut [chat::Message], vision: bool) -> Result<bool, QuirkError> {
    let mut changed = false;
    for m in messages.iter_mut() {
        let Some(Content::Parts(parts)) = content_of(ID, m)? else {
            continue;
        };
        if vision && forwards_with_images(m, &parts) {
            continue;
        }
        let text = parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text, .. } => Ok(text.as_str()),
                other => Err(QuirkError {
                    quirk: ID,
                    reason: format!(
                        "a {} message cannot carry a `{}` part for this model",
                        m.role,
                        part_type(other)
                    ),
                }),
            })
            .collect::<Result<String, QuirkError>>()?;
        set_content(ID, m, &Content::Text(text))?;
        changed = true;
    }
    Ok(changed)
}
