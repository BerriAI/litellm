//! DeepSeek (https://api-docs.deepseek.com/guides/thinking_mode, .../guides/vision): thinking is
//! switched with `thinking.type`, thinking mode needs every assistant turn's `reasoning_content`
//! back, and only user turns of a vision model may carry images; other content lists are sent as
//! text. Chat takes function tools only (others are dropped). The Anthropic-shaped endpoint refuses
//! the explicit custom-tool discriminator `type: "custom"`.

use std::collections::BTreeMap;

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::chat::{self, Content, ContentPart, MediaUrl, ToolChoice};
use litellm_protocol::messages;
use serde_json::value::RawValue;
use serde_json::{Value, json};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, UsageExtras, content_of,
    context_window_class, part_type, set_content,
};

const ID: &str = "deepseek";
/// The cache counters of the usage object and the meters they set, `hit + miss = prompt_tokens`.
const CACHE_METERS: [(&str, &str); 2] = [
    ("prompt_cache_hit_tokens", "cache_read"),
    ("prompt_cache_miss_tokens", "input_uncached"),
];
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
        let body = match &mut req.body {
            FrozenBody::Chat(body) => body,
            FrozenBody::Messages(body) => return Ok(untyped_custom_tools(body)),
            _ => return Ok(QuirkReport::NONE),
        };
        let mut report = QuirkReport::default();
        if drop_non_function_tools(body) {
            report.rewritten.push("tools");
            report.lossy.push("tools");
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

    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        status: u16,
        _headers: &HeaderMap,
        body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        context_window_class(status, body)
    }

    fn usage_extras(&self, raw: &RawValue) -> Result<UsageExtras, QuirkError> {
        let fields: BTreeMap<String, Value> =
            serde_json::from_str(raw.get()).map_err(|_| QuirkError {
                quirk: ID,
                reason: "the usage is not an object".to_owned(),
            })?;
        let counts = CACHE_METERS
            .iter()
            .map(|(field, meter)| {
                fields
                    .get(*field)
                    .map(|value| {
                        value
                            .as_u64()
                            .map(|count| ((*meter).to_owned(), count))
                            .ok_or_else(|| QuirkError {
                                quirk: ID,
                                reason: format!("`{field}` is not a token count"),
                            })
                    })
                    .transpose()
            })
            .collect::<Result<Option<_>, _>>()?
            .unwrap_or_default();
        Ok(UsageExtras { counts })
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

/// Drops tools other than functions (requests bridged from Responses can carry them); a
/// `tool_choice` naming a dropped tool goes too, and with no tool left so do the tool settings.
fn drop_non_function_tools(body: &mut chat::Request) -> bool {
    let Some(tools) = body.tools.as_mut() else {
        return false;
    };
    let before = tools.len();
    tools.retain(|tool| tool.kind == "function");
    if tools.len() == before {
        return false;
    }
    let empty = tools.is_empty();
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool.function.as_ref().map(|f| f.name.as_str()))
        .collect();
    let choice_kept = match &body.tool_choice {
        Some(ToolChoice::Named(named)) => {
            named.kind == "function" && names.contains(&named.function.name.as_str())
        }
        Some(ToolChoice::Other(_)) => false,
        Some(ToolChoice::Mode(_)) | None => true,
    };
    if empty {
        body.tools = None;
        body.tool_choice = None;
        body.parallel_tool_calls = None;
    } else if !choice_kept {
        body.tool_choice = None;
    }
    true
}

/// Custom tools are sent without their `type`.
fn untyped_custom_tools(body: &mut messages::Request) -> QuirkReport {
    let stripped = body
        .tools
        .iter_mut()
        .flatten()
        .map(|tool| {
            let custom = tool.kind.as_deref() == Some("custom");
            if custom {
                tool.kind = None;
            }
            custom
        })
        .filter(|custom| *custom)
        .count();
    let mut report = QuirkReport::default();
    if stripped > 0 {
        report.rewritten.push("tools");
    }
    report
}
