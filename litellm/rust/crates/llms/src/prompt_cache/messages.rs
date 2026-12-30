//! Reads a Messages request into its prompt, aims a policy's entries at it, and writes the
//! breakpoints the plan keeps. Messages requests carry `cache_control` whichever provider serves
//! them.

use litellm_llms_types::{
    formats::messages::{
        CacheControl, CacheTtl, ContentBlock, ContentBlockType, Message, MessageContent,
        MessagesOptionalParams, MessagesRequest, MessagesTool, SystemPrompt,
    },
    recognized::Recognized,
};
use litellm_python_compat::lenient::Lenient;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::{
    format::{CacheLimits, CacheModel, MarkFormat},
    lifetime::{Lifetime, Lifetimes},
    plan::{Candidate, Placement, plan},
    policy::{Mark, Policy, Target, named},
    prompt::{Block, Part, Prompt, Section},
};

const SYSTEM: &str = "system";
const CACHE_CONTROL: &str = "cache_control";

/// "By default, the cache has a 5-minute lifetime."
const UNNAMED: Lifetime = Lifetime::FiveMinutes;

impl From<CacheTtl> for Lifetime {
    fn from(ttl: CacheTtl) -> Self {
        match ttl {
            CacheTtl::FiveMinutes => Self::FiveMinutes,
            CacheTtl::OneHour => Self::OneHour,
        }
    }
}

/// A lifetime `cache_control` has no `ttl` for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoTtl;

impl TryFrom<Lifetime> for CacheTtl {
    type Error = NoTtl;

    fn try_from(lifetime: Lifetime) -> Result<Self, NoTtl> {
        match lifetime {
            Lifetime::FiveMinutes => Ok(Self::FiveMinutes),
            Lifetime::OneHour => Ok(Self::OneHour),
            Lifetime::ThirtyMinutes | Lifetime::TwelveHours => Err(NoTtl),
        }
    }
}

/// The breakpoint a `cache_control` field asks for: none for an absent or `null` one, and
/// `None` for one the provider refuses.
fn breakpoint(control: Option<&Recognized<CacheControl>>) -> Option<Option<Lifetime>> {
    match control {
        None | Some(Recognized::Unrecognized(Value::Null)) => Some(None),
        Some(Recognized::Known(control)) => named(control)
            .ok()
            .map(|lifetime| Some(lifetime.unwrap_or(UNNAMED))),
        Some(Recognized::Unrecognized(_)) => None,
    }
}

/// "Thinking blocks cannot be directly cached with cache_control", nor can "Empty text blocks".
fn takes_breakpoint(block: &ContentBlock) -> bool {
    match block.known_type() {
        Some(ContentBlockType::Thinking | ContentBlockType::RedactedThinking) => false,
        Some(ContentBlockType::Text) => block.text.as_deref().is_some_and(|text| !text.is_empty()),
        _ => true,
    }
}

fn text_block(text: &str) -> Block {
    Block {
        takes_breakpoint: !text.is_empty(),
        mark: None,
    }
}

fn content_block(block: &ContentBlock) -> Option<Block> {
    Some(Block {
        takes_breakpoint: takes_breakpoint(block),
        mark: breakpoint(block.cache_control.as_ref())?,
    })
}

fn blocks(blocks: &[ContentBlock]) -> Option<Vec<Block>> {
    blocks.iter().map(content_block).collect()
}

/// The fields of a tool the prompt reads.
#[derive(Deserialize)]
struct ToolFields {
    #[serde(default, deserialize_with = "litellm_llms_types::recognized::present")]
    cache_control: Option<Recognized<CacheControl>>,
    #[serde(default)]
    defer_loading: Option<Lenient<bool>>,
}

/// A tool search tool's transform drops cache marks, and Anthropic refuses a mark on a deferred
/// tool, so neither takes one. A mark the caller put there still holds a slot.
fn tool_block(tool: &Recognized<MessagesTool>) -> Option<Block> {
    let (fields, searches) = match tool {
        Recognized::Known(MessagesTool::Advisor { extra }) => {
            (ToolFields::deserialize(extra), false)
        }
        Recognized::Known(
            MessagesTool::ToolSearchRegex { extra } | MessagesTool::ToolSearchBm25 { extra },
        ) => (ToolFields::deserialize(extra), true),
        Recognized::Unrecognized(tool) => (ToolFields::deserialize(tool), false),
    };
    let fields = fields.ok()?;
    Some(Block {
        takes_breakpoint: !searches && fields.defer_loading != Some(Lenient::Valid(true)),
        mark: breakpoint(fields.cache_control.as_ref())?,
    })
}

fn system_blocks(system: &Recognized<SystemPrompt>) -> Option<Vec<Block>> {
    match system.as_known()? {
        SystemPrompt::Text(text) => Some(vec![text_block(text)]),
        SystemPrompt::Blocks(system) => blocks(system),
    }
}

fn message_part((index, message): (usize, &Recognized<Message>)) -> Option<Part<'_>> {
    let message = message.as_known()?;
    Some(Part {
        section: Section::Message(index),
        role: Some(&message.role),
        blocks: match &message.content {
            MessageContent::Text(text) => vec![text_block(text)],
            MessageContent::Blocks(content) => blocks(content)?,
        },
    })
}

/// A field that is absent, or `read` of the one that is present.
fn present<T, U>(field: Option<T>, read: impl FnOnce(T) -> Option<U>) -> Option<Option<U>> {
    match field {
        None => Some(None),
        Some(field) => read(field).map(Some),
    }
}

/// A request with a part that does not parse, whose breakpoints there are unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unparsed;

impl<'a> TryFrom<&'a MessagesRequest> for Prompt<'a> {
    type Error = Unparsed;

    /// Tools, then the system prompt, then the messages, as Anthropic renders them.
    fn try_from(request: &'a MessagesRequest) -> Result<Self, Unparsed> {
        let params = &request.params;
        let read = || -> Option<Self> {
            let tools = present(params.tools.as_deref(), |tools| {
                tools.iter().map(tool_block).collect()
            })?;
            let system = present(params.system.as_ref(), system_blocks)?;
            let messages = request
                .messages
                .iter()
                .enumerate()
                .map(message_part)
                .collect::<Option<Vec<_>>>()?;
            let sections = [(Section::Tools, tools), (Section::System, system)];
            Some(Self {
                parts: sections
                    .into_iter()
                    .filter_map(|(section, blocks)| {
                        Some(Part {
                            section,
                            role: None,
                            blocks: blocks?,
                        })
                    })
                    .chain(messages)
                    .collect(),
                automatic: breakpoint(params.cache_control.as_ref())?,
            })
        };
        read().ok_or(Unparsed)
    }
}

/// Where each entry lands on a Messages request, in the order Python's Messages hook spends the
/// slots: the tools, then the system prompt, which `role: system` names whatever its index, then
/// the messages in the order the config lists them, an index winning over a role. A tools or a
/// system entry also asks for the longest lifetime an entry ranked after it asks for, whether or
/// not that entry lands on this request, so the breakpoints on the tools and the system prompt
/// keep one lifetime on every turn. Message entries do not raise each other, since which message
/// comes later changes as a conversation grows.
fn candidates<'p>(policy: &'p Policy, prompt: &Prompt<'_>) -> Vec<Candidate<'p>> {
    let mut aimed: Vec<(u8, Vec<Section>, &Mark)> = policy
        .entries
        .iter()
        .map(|entry| {
            let (rank, sections) = match &entry.target {
                Target::Tools => (0, vec![Section::Tools]),
                Target::Message { role, .. } if role.as_deref() == Some(SYSTEM) => {
                    (1, vec![Section::System])
                }
                Target::Message {
                    index: Some(index), ..
                } => (2, prompt.message(*index).into_iter().collect()),
                Target::Message {
                    role: Some(role), ..
                } => (2, prompt.newest_of_role(role).collect()),
                Target::Message { .. } => (2, Vec::new()),
            };
            (rank, sections, &entry.mark)
        })
        .collect();
    aimed.sort_by_key(|(rank, ..)| *rank);
    let later = |rank: u8| {
        aimed
            .iter()
            .filter(|(other, ..)| *other > rank)
            .filter_map(|(_, _, mark)| mark.asked)
            .max()
    };
    aimed
        .iter()
        .flat_map(|(rank, sections, mark)| {
            let later = later(*rank);
            sections.iter().map(move |section| Candidate {
                section: *section,
                mark,
                later,
            })
        })
        .collect()
}

/// A breakpoint as `cache_control` writes it.
struct Written {
    section: Section,
    block: usize,
    control: CacheControl,
}

/// The deployment's control with the `ttl` of the lifetime the plan gave it. A control that
/// names no `ttl` is sent with none while the plan gives it the model's default. So is every
/// control on a model that offers its default alone, since Bedrock's guide says to "omit the
/// `ttl` field" there: "Including the field for these models can result in a
/// `ValidationException`". A lifetime `cache_control` has no `ttl` for writes nothing.
fn written(placed: &Placement<'_>, offered: Lifetimes) -> Option<Written> {
    let control = &placed.mark.control;
    let ttl = match (offered.longer, &control.ttl) {
        (None, _) => None,
        (Some(_), None) if placed.lifetime == offered.default => None,
        (Some(_), _) => Some(Recognized::Known(CacheTtl::try_from(placed.lifetime).ok()?)),
    };
    Some(Written {
        section: placed.section,
        block: placed.block,
        control: CacheControl {
            ttl,
            ..control.clone()
        },
    })
}

fn marked(blocks: Vec<ContentBlock>, placed: Option<&Written>) -> Vec<ContentBlock> {
    let Some(placed) = placed else {
        return blocks;
    };
    blocks
        .into_iter()
        .enumerate()
        .map(|(index, block)| match index == placed.block {
            true => ContentBlock {
                cache_control: Some(Recognized::Known(placed.control.clone())),
                ..block
            },
            false => block,
        })
        .collect()
}

fn as_blocks(content: MessageContent) -> Vec<ContentBlock> {
    match content {
        MessageContent::Text(text) => vec![ContentBlock::text(text)],
        MessageContent::Blocks(blocks) => blocks,
    }
}

/// Every message's text becomes one text block, marked or not, as Python's hook sends it.
fn message_with(message: Recognized<Message>, placed: Option<&Written>) -> Recognized<Message> {
    let Recognized::Known(message) = message else {
        return message;
    };
    Recognized::Known(Message {
        content: MessageContent::Blocks(marked(as_blocks(message.content), placed)),
        ..message
    })
}

/// A system prompt becomes blocks only when it is marked.
fn system_with(
    system: Recognized<SystemPrompt>,
    placed: Option<&Written>,
) -> Recognized<SystemPrompt> {
    match (system, placed) {
        (Recognized::Known(system), Some(placed)) => {
            let blocks = match system {
                SystemPrompt::Text(text) => vec![ContentBlock::text(text)],
                SystemPrompt::Blocks(blocks) => blocks,
            };
            Recognized::Known(SystemPrompt::Blocks(marked(blocks, Some(placed))))
        }
        (system, _) => system,
    }
}

fn with_control(fields: Map<String, Value>, control: Value) -> Map<String, Value> {
    fields
        .into_iter()
        .chain([(CACHE_CONTROL.to_owned(), control)])
        .collect()
}

fn tool_with(tool: Recognized<MessagesTool>, control: &Value) -> Recognized<MessagesTool> {
    match tool {
        Recognized::Known(MessagesTool::Advisor { extra }) => {
            Recognized::Known(MessagesTool::Advisor {
                extra: with_control(extra, control.clone()),
            })
        }
        Recognized::Unrecognized(Value::Object(fields)) => {
            Recognized::Unrecognized(Value::Object(with_control(fields, control.clone())))
        }
        tool => tool,
    }
}

fn tools_with(
    tools: Vec<Recognized<MessagesTool>>,
    placed: Option<&Written>,
) -> Vec<Recognized<MessagesTool>> {
    let Some((placed, control)) = placed.and_then(|placed| {
        serde_json::to_value(&placed.control)
            .ok()
            .map(|control| (placed, control))
    }) else {
        return tools;
    };
    tools
        .into_iter()
        .enumerate()
        .map(|(index, tool)| match index == placed.block {
            true => tool_with(tool, &control),
            false => tool,
        })
        .collect()
}

/// A request with the breakpoints a policy put on it.
#[derive(Debug, PartialEq)]
pub struct Placed {
    pub request: MessagesRequest,
    /// The breakpoints added, none of them the caller's.
    pub added: usize,
}

/// `request` with the breakpoints of `policy` the provider's rules and the model's `limits`
/// leave room for, each for the lifetime the model offers its ask.
pub fn place_messages(request: MessagesRequest, policy: &Policy, limits: CacheLimits) -> Placed {
    let unchanged = |request| Placed { request, added: 0 };
    if policy.is_empty() {
        return unchanged(request);
    }
    let Ok(prompt) = Prompt::try_from(&request) else {
        return unchanged(request);
    };
    let placements = plan(
        candidates(policy, &prompt),
        prompt,
        CacheModel {
            format: MarkFormat::CacheControl,
            limits,
        },
    );
    let writes: Vec<Written> = placements
        .iter()
        .filter_map(|placed| written(placed, limits.lifetimes))
        .collect();
    let placed = |section: Section| writes.iter().find(|write| write.section == section);
    let request = MessagesRequest {
        messages: request
            .messages
            .into_iter()
            .enumerate()
            .map(|(index, message)| message_with(message, placed(Section::Message(index))))
            .collect(),
        params: MessagesOptionalParams {
            system: request
                .params
                .system
                .map(|system| system_with(system, placed(Section::System))),
            tools: request
                .params
                .tools
                .map(|tools| tools_with(tools, placed(Section::Tools))),
            ..request.params
        },
        ..request
    };
    Placed {
        request,
        added: writes.len(),
    }
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::{CacheTtl, MessagesRequest};
    use proptest::prelude::*;
    use rstest::rstest;
    use serde_json::{Map, Value, json};

    use super::{NoTtl, place_messages};
    use crate::prompt_cache::{
        CacheLimits, Lifetime, Lifetimes, MarkFormat, Policy, Sections, format::CacheModel,
        prompt::Prompt, rules::broken,
    };

    const THIRTY_MINUTES_OR_TWELVE_HOURS: Lifetimes = Lifetimes {
        default: Lifetime::ThirtyMinutes,
        longer: Some(Lifetime::TwelveHours),
    };

    /// The Anthropic prompt caching docs, read 2026-12-04, give `cache_control` a five minute
    /// lifetime and `"ttl": "1h"`. Thirty minutes and twelve hours are OpenAI's.
    #[rstest]
    #[case::five_minutes(Lifetime::FiveMinutes, Ok(CacheTtl::FiveMinutes))]
    #[case::thirty_minutes(Lifetime::ThirtyMinutes, Err(NoTtl))]
    #[case::an_hour(Lifetime::OneHour, Ok(CacheTtl::OneHour))]
    #[case::twelve_hours(Lifetime::TwelveHours, Err(NoTtl))]
    fn cache_control_has_a_ttl_for_the_lifetimes_anthropic_takes(
        #[case] lifetime: Lifetime,
        #[case] ttl: Result<CacheTtl, NoTtl>,
    ) {
        assert_eq!(CacheTtl::try_from(lifetime), ttl);
    }

    fn policy(written: Value) -> Policy {
        Policy::from(&serde_json::from_value(written).unwrap())
    }

    fn with_model(fields: Value) -> Value {
        let Value::Object(fields) = fields else {
            panic!("case fields are an object")
        };
        Value::Object(
            [
                ("model".to_owned(), json!("test-model")),
                ("max_tokens".to_owned(), json!(64)),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        )
    }

    fn placed(request: &Value, written: &Value) -> Value {
        placed_under(request, written, CacheLimits::default())
    }

    fn placed_under(request: &Value, written: &Value, limits: CacheLimits) -> Value {
        let request: MessagesRequest = serde_json::from_value(request.clone()).unwrap();
        serde_json::to_value(place_messages(request, &policy(written.clone()), limits).request)
            .unwrap()
    }

    const SYSTEM_AND_LAST: &str = r#"[{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}]"#;
    const SYSTEM_THEN_AN_HOUR_ON_LAST: &str = r#"[{"location": "message", "role": "system"}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "1h"}}]"#;
    const TOOLS_THEN_AN_HOUR_ON_SYSTEM: &str = r#"[{"location": "tool_config", "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}]"#;

    /// Placements under the Anthropic prompt caching docs, read 2026-12-02.
    #[rstest]
    #[case::first_turn_text_system(
        SYSTEM_AND_LAST,
        json!({"system": "be terse", "messages": [{"role": "user", "content": "hi"}]}),
        json!({"system": [{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::continued_turn(
        SYSTEM_AND_LAST,
        json!({"system": "be terse", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "more"}]}),
        json!({"system": [{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}, {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}, {"role": "user", "content": [{"type": "text", "text": "more", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::no_system(
        SYSTEM_AND_LAST,
        json!({"messages": [{"role": "user", "content": "hi"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::block_system(
        SYSTEM_AND_LAST,
        json!({"system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}),
        json!({"system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::empty_block_system(
        SYSTEM_AND_LAST,
        json!({"system": [], "messages": [{"role": "user", "content": "hi"}]}),
        json!({"system": [], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::caller_marked_system(
        SYSTEM_AND_LAST,
        json!({"system": [{"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": "hi"}]}),
        json!({"system": [{"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::caller_marked_first_block_of_last_message(
        SYSTEM_AND_LAST,
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "y"}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "y"}]}]}),
    )]
    #[case::null_mark_is_no_mark(
        SYSTEM_AND_LAST,
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": null}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::four_caller_marks(
        SYSTEM_AND_LAST,
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "4", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": "q"}]}),
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "4", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::three_caller_marks_leave_one_slot(
        r#"[{"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::three_marked_tools_leave_one_slot(
        SYSTEM_AND_LAST,
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}, {"name": "b", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}, {"name": "c", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "tools": [{"name": "a", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}, {"name": "b", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}, {"name": "c", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::marked_server_tool_takes_a_slot(
        SYSTEM_AND_LAST,
        json!({"system": "s", "tools": [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "tools": [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}, {"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::automatic_caching_takes_a_slot(
        r#"[{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "role": "user"}]"#,
        json!({"system": "s", "cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "5"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "assistant", "content": [{"type": "text", "text": "2"}]}, {"role": "user", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "4"}]}, {"role": "user", "content": [{"type": "text", "text": "5", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::thinking_is_never_marked(
        SYSTEM_AND_LAST,
        json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "text", "text": "answer"}, {"type": "thinking", "thinking": "hm", "signature": "s"}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}, {"role": "assistant", "content": [{"type": "text", "text": "answer", "cache_control": {"type": "ephemeral", "ttl": "5m"}}, {"type": "thinking", "thinking": "hm", "signature": "s"}]}]}),
    )]
    #[case::only_thinking_is_left_unmarked(
        SYSTEM_AND_LAST,
        json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}]}),
    )]
    #[case::tool_result_is_marked(
        SYSTEM_AND_LAST,
        json!({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::empty_content_list(
        SYSTEM_AND_LAST,
        json!({"messages": [{"role": "user", "content": []}]}),
        json!({"messages": [{"role": "user", "content": []}]}),
    )]
    #[case::role_points_stop_at_the_limit(
        r#"[{"location": "message", "role": "user"}]"#,
        json!({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "5"}, {"role": "assistant", "content": "6"}, {"role": "user", "content": "7"}, {"role": "assistant", "content": "8"}, {"role": "user", "content": "9"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "assistant", "content": [{"type": "text", "text": "2"}]}, {"role": "user", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "4"}]}, {"role": "user", "content": [{"type": "text", "text": "5", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "6"}]}, {"role": "user", "content": [{"type": "text", "text": "7", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "8"}]}, {"role": "user", "content": [{"type": "text", "text": "9", "cache_control": {"type": "ephemeral"}}]}]}),
    )]
    #[case::index_wins_over_role(
        r#"[{"location": "message", "index": 1, "role": "user"}]"#,
        json!({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "assistant", "content": [{"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "3"}]}]}),
    )]
    #[case::index_out_of_range(
        r#"[{"location": "message", "index": 5}, {"location": "message", "index": -4}]"#,
        json!({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "assistant", "content": [{"type": "text", "text": "2"}]}, {"role": "user", "content": [{"type": "text", "text": "3"}]}]}),
    )]
    #[case::system_role_ignores_its_index(
        r#"[{"location": "message", "role": "system", "index": 0}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}]}),
    )]
    #[case::first_system_point_wins(
        r#"[{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}]}),
    )]
    #[case::no_control_is_ephemeral(
        r#"[{"location": "message", "role": "system"}, {"location": "message", "index": -1, "control": {}}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}]}),
    )]
    #[case::earlier_point_wins_a_message(
        r#"[{"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}]"#,
        json!({"messages": [{"role": "user", "content": "1"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
    )]
    #[case::empty_text_system(
        SYSTEM_AND_LAST,
        json!({"system": "", "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": "", "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::a_system_point_takes_the_longer_ask_of_a_message_point(
        SYSTEM_THEN_AN_HOUR_ON_LAST,
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
    )]
    #[case::a_tool_point_takes_the_longer_ask_of_a_system_point(
        TOOLS_THEN_AN_HOUR_ON_SYSTEM,
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::a_tool_point_takes_the_longer_ask_of_a_point_that_lands_nowhere(
        TOOLS_THEN_AN_HOUR_ON_SYSTEM,
        json!({"tools": [{"name": "a", "input_schema": {}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::a_system_point_is_shortened_under_a_shorter_caller_tool_mark(
        SYSTEM_AND_LAST,
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "tools": [{"name": "a", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::a_system_point_is_lengthened_under_a_longer_caller_mark(
        r#"[{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "5m"}}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
    )]
    #[case::a_point_on_the_block_automatic_caching_lands_on_takes_its_ttl(
        r#"[{"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "1"}]}),
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::automatic_caching_takes_the_same_ttl_on_its_block(
        r#"[{"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}]"#,
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "1"}]}),
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::tool_config_marks_the_last_tool(
        r#"[{"location": "tool_config"}]"#,
        json!({"tools": [{"name": "a", "input_schema": {}}, {"name": "b", "input_schema": {}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"tools": [{"name": "a", "input_schema": {}}, {"name": "b", "input_schema": {}, "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::tool_config_passes_deferred_and_tool_search_tools(
        r#"[{"location": "tool_config"}]"#,
        json!({"tools": [{"name": "a", "input_schema": {}}, {"name": "b", "input_schema": {}, "defer_loading": true}, {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral"}}, {"name": "b", "input_schema": {}, "defer_loading": true}, {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::a_caller_marked_tool_keeps_its_own(
        r#"[{"location": "tool_config"}]"#,
        json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}, {"name": "b", "input_schema": {}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}, {"name": "b", "input_schema": {}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::tools_and_system_take_the_slots_before_messages(
        r#"[{"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "tool_config", "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}, {"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::no_points_send_the_request_as_written(
        "[]",
        json!({"system": "s", "messages": [{"role": "user", "content": "hi"}]}),
        json!({"system": "s", "messages": [{"role": "user", "content": "hi"}]}),
    )]
    #[case::an_empty_text_block_is_never_marked(
        SYSTEM_AND_LAST,
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "text", "text": ""}]}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}, {"type": "text", "text": ""}]}]}),
    )]
    #[case::a_system_point_marks_the_system_prompt_and_not_a_system_message(
        r#"[{"location": "message", "role": "system"}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}, {"role": "system", "content": "be brief from now on"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "system", "content": [{"type": "text", "text": "be brief from now on"}]}]}),
    )]
    #[case::tool_config_marks_an_advisor_tool(
        r#"[{"location": "tool_config"}]"#,
        json!({"tools": [{"name": "a", "input_schema": {}}, {"type": "advisor_20260301", "name": "advisor", "model": "m"}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"tools": [{"name": "a", "input_schema": {}}, {"type": "advisor_20260301", "name": "advisor", "model": "m", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::a_tool_point_takes_the_longest_ask_of_the_points_after_it(
        r#"[{"location": "tool_config"}, {"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
    )]
    #[case::a_system_point_takes_the_ask_of_a_point_not_yet_in_range(
        r#"[{"location": "message", "role": "system"}, {"location": "message", "index": -2, "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}]}),
    )]
    #[case::a_raise_stands_when_the_later_point_is_shortened(
        SYSTEM_THEN_AN_HOUR_ON_LAST,
        json!({"system": "s", "cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::a_raised_system_point_falls_back_to_its_default_under_a_shorter_caller_tool_mark(
        SYSTEM_THEN_AN_HOUR_ON_LAST,
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::a_longer_message_point_is_shortened_under_an_earlier_message_point(
        r#"[{"location": "message", "index": 0, "control": {"type": "ephemeral", "ttl": "5m"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}, {"role": "assistant", "content": [{"type": "text", "text": "2"}]}, {"role": "user", "content": [{"type": "text", "text": "3", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::points_before_an_hour_of_automatic_caching_are_sent_for_the_hour(
        r#"[{"location": "message", "role": "system"}, {"location": "message", "index": -1}]"#,
        json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}, "system": "s", "messages": [{"role": "user", "content": "1"}]}),
        json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}, "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
    )]
    #[case::automatic_caching_walks_back_past_a_message_that_takes_no_mark(
        r#"[{"location": "message", "role": "user", "control": {"type": "ephemeral", "ttl": "1h"}}]"#,
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}]}),
        json!({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}]}),
    )]
    #[case::a_request_the_provider_already_refuses_gets_no_breakpoint(
        r#"[{"location": "message", "role": "system"}]"#,
        json!({"cache_control": {"type": "ephemeral"}, "system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
        json!({"cache_control": {"type": "ephemeral"}, "system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
    )]
    #[case::role_points_listed_first_leave_the_last_message_out(
        r#"[{"location": "message", "role": "assistant"}, {"location": "message", "index": -1}]"#,
        json!({"messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "5"}, {"role": "assistant", "content": "6"}, {"role": "user", "content": "7"}, {"role": "assistant", "content": "8"}, {"role": "user", "content": "9"}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "assistant", "content": [{"type": "text", "text": "2", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "3"}]}, {"role": "assistant", "content": [{"type": "text", "text": "4", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "5"}]}, {"role": "assistant", "content": [{"type": "text", "text": "6", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "7"}]}, {"role": "assistant", "content": [{"type": "text", "text": "8", "cache_control": {"type": "ephemeral"}}]}, {"role": "user", "content": [{"type": "text", "text": "9"}]}]}),
    )]
    fn a_request_is_sent_with_the_breakpoints_the_rules_leave_room_for(
        #[case] points: &str,
        #[case] request: Value,
        #[case] sent: Value,
    ) {
        assert_eq!(
            placed(&with_model(request), &serde_json::from_str(points).unwrap()),
            with_model(sent)
        );
    }

    /// A model whose cost map entry states fewer breakpoints, or none on its tools, gives the slot
    /// to the next candidate the order prefers.
    #[rstest]
    #[case::one_slot_goes_to_the_tools(
        CacheLimits { most_marks: 1, ..CacheLimits::default() },
        json!({"system": "s", "tools": [{"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    #[case::tools_that_take_no_mark_pass_the_slot_to_the_system_prompt(
        CacheLimits { sections: Sections { tools: false, ..Sections::ALL }, ..CacheLimits::default() },
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "tools": [{"name": "a", "input_schema": {}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]}]}),
    )]
    fn a_request_is_sent_with_the_breakpoints_its_model_leaves_room_for(
        #[case] limits: CacheLimits,
        #[case] sent: Value,
    ) {
        let points =
            json!([{"location": "message", "role": "system"}, {"location": "tool_config"}]);
        let request = json!({"system": "s", "tools": [{"name": "a", "input_schema": {}}], "messages": [{"role": "user", "content": "q"}]});

        assert_eq!(
            placed_under(&with_model(request), &points, limits),
            with_model(sent)
        );
    }

    /// The Bedrock prompt caching guide, read 2026-12-04: "For models that support only the
    /// 5-minute TTL, omit the `ttl` field." An ask such a model cannot cover is sent for its
    /// default with no `ttl`. `a_system_point_takes_the_longer_ask_of_a_message_point` is the
    /// same request on a model that offers the hour.
    #[rstest]
    #[case::an_hour_asked_of_five_minutes_alone(
        Lifetimes::FIVE_MINUTES_ALONE,
        SYSTEM_THEN_AN_HOUR_ON_LAST,
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}]}),
    )]
    #[case::a_written_five_minutes_asked_of_five_minutes_alone(
        Lifetimes::FIVE_MINUTES_ALONE,
        SYSTEM_AND_LAST,
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral"}}]}]}),
    )]
    #[case::lifetimes_cache_control_has_no_ttl_for(
        THIRTY_MINUTES_OR_TWELVE_HOURS,
        SYSTEM_AND_LAST,
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}]}),
    )]
    #[case::no_ttl_takes_the_default_whatever_it_is(
        THIRTY_MINUTES_OR_TWELVE_HOURS,
        r#"[{"location": "message", "role": "system"}]"#,
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}]}),
    )]
    fn a_breakpoint_is_sent_for_the_lifetime_its_model_offers(
        #[case] lifetimes: Lifetimes,
        #[case] points: &str,
        #[case] sent: Value,
    ) {
        let request = json!({"system": "s", "messages": [{"role": "user", "content": "1"}]});
        let limits = CacheLimits {
            lifetimes,
            ..CacheLimits::default()
        };

        assert_eq!(
            placed_under(
                &with_model(request),
                &serde_json::from_str(points).unwrap(),
                limits
            ),
            with_model(sent)
        );
    }

    #[rstest]
    fn a_system_only_point_marks_a_text_prompt() {
        let request = json!({
            "system": "s",
            "messages": [{"role": "user", "content": "q"}]
        });
        let point = json!([{
            "location": "message",
            "role": "system",
            "control": {"type": "ephemeral", "ttl": "1h"}
        }]);
        let sent = json!({
            "system": [{
                "type": "text",
                "text": "s",
                "cache_control": {"type": "ephemeral", "ttl": "1h"}
            }],
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "q"}]
            }]
        });

        assert_eq!(placed(&with_model(request), &point), with_model(sent));
    }

    #[derive(Clone, Default)]
    struct Warnings(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl litellm_tracing::Sink for Warnings {
        fn is_enabled(&self, metadata: &litellm_tracing::Metadata<'_>) -> bool {
            *metadata.level() == litellm_tracing::Level::WARN
        }

        fn emit(&self, record: &litellm_tracing::Record) {
            self.0.lock().unwrap().push(record.message.clone());
        }
    }

    /// The request succeeds either way, so a point the rules keep from being sent as the
    /// deployment asks is only seen in the log.
    #[rstest]
    #[case::raised_to_a_later_points_ask(
        CacheLimits::default(),
        json!({"name": "a", "input_schema": {}}),
        &[]
    )]
    #[case::not_tried_once_the_slots_run_out(
        CacheLimits { most_marks: 1, ..CacheLimits::default() },
        json!({"name": "a", "input_schema": {}}),
        &[]
    )]
    #[case::left_out_of_tools_on_a_row_with_five_minutes_alone(
        CacheLimits { sections: Sections { tools: false, ..Sections::ALL }, lifetimes: Lifetimes::FIVE_MINUTES_ALONE, ..CacheLimits::default() },
        json!({"name": "a", "input_schema": {}}),
        &["The cache breakpoint on Tools is left out, since SectionTakesMarks refuses it."]
    )]
    #[case::shortened_under_a_shorter_caller_tool_mark(
        CacheLimits::default(),
        json!({"name": "a", "input_schema": {}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}),
        &["The cache breakpoint on System is sent for FiveMinutes, since LongerTtlFirst refuses the OneHour the deployment's injection points ask for."]
    )]
    #[case::left_out_of_tools_that_take_no_mark(
        CacheLimits { sections: Sections { tools: false, ..Sections::ALL }, ..CacheLimits::default() },
        json!({"name": "a", "input_schema": {}}),
        &["The cache breakpoint on Tools is left out, since SectionTakesMarks refuses it."]
    )]
    fn a_point_the_rules_change_is_warned_about(
        #[case] limits: CacheLimits,
        #[case] tool: Value,
        #[case] warned: &[&str],
    ) {
        let request = with_model(
            json!({"system": "s", "tools": [tool], "messages": [{"role": "user", "content": "q"}]}),
        );
        let warnings = Warnings::default();

        litellm_tracing::Logger::new(warnings.clone()).scope(|| {
            placed_under(
                &request,
                &serde_json::from_str(TOOLS_THEN_AN_HOUR_ON_SYSTEM).unwrap(),
                limits,
            )
        });

        assert_eq!(*warnings.0.lock().unwrap(), warned);
    }

    /// Anthropic refuses each of these requests (checked 2026-12-02). A part that does not parse
    /// may carry breakpoints the planner cannot count, so such a request is sent as written.
    #[rstest]
    #[case::unparsed_message(json!({"system": "s", "messages": [{"role": "user", "content": "1"}, {"role": "user", "content": [{"type": "text", "text": 5}, {"type": "text", "text": "last"}]}]}))]
    #[case::unparsed_system(json!({"system": [{"type": "text", "text": 5}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": "1"}]}))]
    #[case::unread_mark_on_a_tool(json!({"tools": [{"name": "a", "input_schema": {}, "cache_control": "x"}], "messages": [{"role": "user", "content": "1"}]}))]
    #[case::unread_automatic_caching(json!({"cache_control": "x", "messages": [{"role": "user", "content": "1"}]}))]
    #[case::unread_ttl(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "2h"}}]}, {"role": "user", "content": "2"}]}))]
    fn a_request_with_a_part_that_does_not_parse_is_sent_as_written(#[case] request: Value) {
        let request = with_model(request);

        assert_eq!(
            placed(&request, &serde_json::from_str(SYSTEM_AND_LAST).unwrap()),
            request
        );
    }

    /// Anthropic refuses these marks (checked 2026-12-02), so they hold no slot.
    #[rstest]
    #[case::message_level_mark(
        json!({"system": "s", "messages": [{"role": "user", "content": "hi", "cache_control": {"type": "ephemeral"}}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "cache_control": {"type": "ephemeral"}}]}),
    )]
    #[case::chat_shaped_tool_marks(
        json!({"system": "s", "tools": [{"type": "function", "function": {"name": "a", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "b", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "c", "parameters": {}, "cache_control": {"type": "ephemeral"}}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "tools": [{"type": "function", "function": {"name": "a", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "b", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "c", "parameters": {}, "cache_control": {"type": "ephemeral"}}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::prompt_cache_breakpoint_marks(
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}, {"type": "text", "text": "q"}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}, {"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    fn marks_the_provider_refuses_hold_no_slot(#[case] request: Value, #[case] sent: Value) {
        assert_eq!(
            placed(
                &with_model(request),
                &serde_json::from_str(SYSTEM_AND_LAST).unwrap()
            ),
            with_model(sent)
        );
    }

    fn control() -> impl Strategy<Value = Value> {
        prop_oneof![
            Just(json!({"type": "ephemeral"})),
            Just(json!({"type": "ephemeral", "ttl": "5m"})),
            Just(json!({"type": "ephemeral", "ttl": "1h"})),
        ]
    }

    fn with_mark(fields: Value, mark: Option<Value>) -> Value {
        match (fields, mark) {
            (Value::Object(fields), Some(mark)) => Value::Object(
                fields
                    .into_iter()
                    .chain([("cache_control".to_owned(), mark)])
                    .collect(),
            ),
            (fields, _) => fields,
        }
    }

    fn block() -> impl Strategy<Value = Value> {
        let kind = prop_oneof![
            Just(json!({"type": "text", "text": "t"})),
            Just(json!({"type": "text", "text": ""})),
            Just(json!({"type": "thinking", "thinking": "x", "signature": "s"})),
            Just(json!({"type": "tool_result", "tool_use_id": "t", "content": "r"})),
        ];
        (kind, prop::option::weighted(0.3, control()))
            .prop_map(|(block, mark)| with_mark(block, mark))
    }

    fn content() -> impl Strategy<Value = Value> {
        prop_oneof![
            Just(json!("m")),
            Just(json!("")),
            prop::collection::vec(block(), 0..4).prop_map(Value::from),
        ]
    }

    fn message() -> impl Strategy<Value = Value> {
        (prop_oneof![Just("user"), Just("assistant")], content())
            .prop_map(|(role, content)| json!({"role": role, "content": content}))
    }

    fn tool() -> impl Strategy<Value = Value> {
        let kind = prop_oneof![
            Just(json!({"name": "t", "input_schema": {}})),
            Just(json!({"name": "t", "input_schema": {}, "defer_loading": true})),
            Just(
                json!({"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"})
            ),
        ];
        (kind, prop::option::weighted(0.3, control()))
            .prop_map(|(tool, mark)| with_mark(tool, mark))
    }

    fn request() -> impl Strategy<Value = Value> {
        (
            prop::collection::vec(tool(), 0..3),
            prop::option::of(content()),
            prop::collection::vec(message(), 1..7),
            prop::option::weighted(0.2, control()),
        )
            .prop_map(|(tools, system, messages, automatic)| {
                let fields: Map<String, Value> = [
                    (!tools.is_empty()).then(|| ("tools".to_owned(), Value::from(tools))),
                    system.map(|system| ("system".to_owned(), system)),
                    Some(("messages".to_owned(), Value::from(messages))),
                    automatic.map(|automatic| ("cache_control".to_owned(), automatic)),
                ]
                .into_iter()
                .flatten()
                .collect();
                with_model(Value::Object(fields))
            })
    }

    fn point() -> impl Strategy<Value = Value> {
        let target = prop_oneof![
            Just(json!({"role": "system"})),
            Just(json!({"role": "user"})),
            Just(json!({"role": "assistant"})),
            (-3i64..3).prop_map(|index| json!({"index": index})),
            Just(json!({})),
        ];
        (target, prop::option::of(control())).prop_map(|(target, control)| {
            let Value::Object(fields) = target else {
                unreachable!("a target is an object")
            };
            let location = match fields.is_empty() {
                true => "tool_config",
                false => "message",
            };
            Value::Object(
                fields
                    .into_iter()
                    .chain([("location".to_owned(), json!(location))])
                    .chain(control.map(|control| ("control".to_owned(), control)))
                    .collect(),
            )
        })
    }

    /// The limits a cost map row can state: up to four breakpoints, tools that take one or none,
    /// and the lifetimes of a row that prices an hour write or of one that prices none.
    fn limits() -> impl Strategy<Value = CacheLimits> {
        let lifetimes = prop_oneof![
            Just(CacheLimits::default().lifetimes),
            Just(Lifetimes::FIVE_MINUTES_ALONE),
        ];
        (1usize..=4, any::<bool>(), lifetimes).prop_map(|(most_marks, tools, lifetimes)| {
            CacheLimits {
                most_marks,
                sections: Sections {
                    tools,
                    ..Sections::ALL
                },
                lifetimes,
            }
        })
    }

    /// A turn a caller appends, with no breakpoint of its own.
    fn plain_message() -> impl Strategy<Value = Value> {
        let content = prop_oneof![
            Just(json!("m")),
            Just(json!("")),
            Just(json!([{"type": "thinking", "thinking": "x", "signature": "s"}])),
        ];
        (prop_oneof![Just("user"), Just("assistant")], content)
            .prop_map(|(role, content)| json!({"role": role, "content": content}))
    }

    fn with_turns(request: &Value, turns: Vec<Value>) -> Value {
        let mut longer = request.clone();
        longer["messages"].as_array_mut().unwrap().extend(turns);
        longer
    }

    /// The blocks and tools of `sent` that carry a breakpoint where `given` has none.
    fn newly_marked(sent: &Value, given: &Value) -> Vec<Value> {
        let lists = |request: &Value| -> Vec<Value> {
            request["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| blocks_of(&message["content"]))
                .chain(request.get("system").map(blocks_of))
                .chain(request.get("tools").cloned())
                .collect()
        };
        let (sent, given) = (lists(sent), lists(given));
        sent.iter()
            .zip(&given)
            .flat_map(|(sent, given)| {
                sent.as_array()
                    .unwrap()
                    .iter()
                    .zip(given.as_array().unwrap())
            })
            .filter(|(sent, given)| {
                sent.get("cache_control").is_some() && given.get("cache_control").is_none()
            })
            .map(|(sent, _)| sent.clone())
            .collect()
    }

    /// Anthropic's docs, read 2026-12-04: "Thinking blocks cannot be directly cached", "Empty text
    /// blocks cannot be cached", and a tool with `defer_loading` "can't also carry
    /// `cache_control`". A tool search tool's transform drops the mark.
    fn takes_no_mark(block: &Value) -> bool {
        let kind = block["type"].as_str().unwrap_or_default();
        matches!(kind, "thinking" | "redacted_thinking")
            || kind.starts_with("tool_search_tool")
            || block["text"] == ""
            || block["defer_loading"] == true
    }

    fn holds_every_rule(request: &Value, limits: CacheLimits) -> bool {
        let request: MessagesRequest = serde_json::from_value(request.clone()).unwrap();
        let model = CacheModel {
            format: MarkFormat::CacheControl,
            limits,
        };
        Prompt::try_from(&request).is_ok_and(|prompt| broken(&prompt, model).next().is_none())
    }

    fn blocks_of(content: &Value) -> Value {
        match content {
            Value::String(text) => json!([{"type": "text", "text": text}]),
            other => other.clone(),
        }
    }

    /// `sent`'s blocks without the marks `given`'s blocks lack.
    fn without_added_marks(sent: &Value, given: &Value) -> Value {
        match (sent, given) {
            (Value::Array(sent), Value::Array(given)) => Value::Array(
                sent.iter()
                    .zip(given)
                    .map(|(sent, given)| match (sent, given.get("cache_control")) {
                        (Value::Object(block), None) => Value::Object(
                            block
                                .iter()
                                .filter(|(key, _)| *key != "cache_control")
                                .map(|(key, value)| (key.clone(), value.clone()))
                                .collect(),
                        ),
                        (sent, _) => sent.clone(),
                    })
                    .collect(),
            ),
            (sent, _) => sent.clone(),
        }
    }

    /// The request's blocks as the hook sends them, with every mark it added taken back off.
    fn as_given(sent: &Value, given: &Value) -> (Value, Value) {
        let messages = |request: &Value| -> Vec<Value> {
            request["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| blocks_of(&message["content"]))
                .collect()
        };
        let system = |request: &Value| request.get("system").map(blocks_of);
        let given_messages = messages(given);
        let sent_messages: Vec<Value> = messages(sent)
            .iter()
            .zip(&given_messages)
            .map(|(sent, given)| without_added_marks(sent, given))
            .collect();
        let sent_system = system(sent)
            .zip(system(given))
            .map(|(sent, given)| without_added_marks(&sent, &given));
        let sent_tools = without_added_marks(&sent["tools"], &given["tools"]);
        (
            json!({"messages": sent_messages, "system": sent_system, "tools": sent_tools, "rest": without_prompt(sent)}),
            json!({"messages": given_messages, "system": system(given), "tools": given["tools"], "rest": without_prompt(given)}),
        )
    }

    fn without_prompt(request: &Value) -> Value {
        Value::Object(
            request
                .as_object()
                .unwrap()
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "messages" | "system" | "tools"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        )
    }

    proptest! {
        #[test]
        fn a_request_that_holds_every_rule_still_does_with_the_breakpoints_placed(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
            limits in limits(),
        ) {
            prop_assume!(holds_every_rule(&request, limits));

            prop_assert!(holds_every_rule(
                &placed_under(&request, &Value::from(written), limits),
                limits
            ));
        }

        #[test]
        fn placing_only_adds_breakpoints_where_the_caller_put_none(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
            limits in limits(),
        ) {
            let sent = placed_under(&request, &Value::from(written), limits);
            let (sent, given) = as_given(&sent, &request);

            prop_assert_eq!(sent, given);
        }

        #[test]
        fn a_breakpoint_is_only_placed_on_a_block_that_takes_one(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
            limits in limits(),
        ) {
            let sent = placed_under(&request, &Value::from(written), limits);

            prop_assert_eq!(
                newly_marked(&sent, &request)
                    .into_iter()
                    .filter(takes_no_mark)
                    .collect::<Vec<_>>(),
                Vec::<Value>::new()
            );
        }

        /// A cache entry is read back only while the breakpoints before it keep their lifetime,
        /// so a conversation that grows keeps the marks on its tools and its system prompt.
        #[test]
        fn appending_turns_keeps_the_tools_and_system_breakpoints(
            request in request(),
            turns in prop::collection::vec(plain_message(), 1..3),
            written in prop::collection::vec(point(), 0..4),
            limits in limits(),
        ) {
            prop_assume!(request.get("cache_control").is_none());
            let written = Value::from(written);
            let before = placed_under(&request, &written, limits);
            let after = placed_under(&with_turns(&request, turns), &written, limits);

            prop_assert_eq!(
                (&before["tools"], &before["system"]),
                (&after["tools"], &after["system"])
            );
        }

        #[test]
        fn placing_twice_places_nothing_more(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
            limits in limits(),
        ) {
            let written = Value::from(written);
            let once = placed_under(&request, &written, limits);

            prop_assert_eq!(placed_under(&once, &written, limits), once);
        }

        #[test]
        fn the_count_placed_is_the_marks_the_request_gained(
            request in request(),
            written in prop::collection::vec(point(), 0..4),
        ) {
            let given: MessagesRequest = serde_json::from_value(request.clone()).unwrap();
            let placed = place_messages(given, &policy(Value::from(written)), CacheLimits::default());
            let sent = serde_json::to_value(&placed.request).unwrap();

            prop_assert_eq!(marks(&sent), marks(&request) + placed.added);
        }
    }

    fn marks(value: &Value) -> usize {
        match value {
            Value::Object(fields) => fields
                .iter()
                .map(|(key, value)| match (key.as_str(), value) {
                    ("cache_control", Value::Object(_)) => 1,
                    _ => marks(value),
                })
                .sum(),
            Value::Array(items) => items.iter().map(marks).sum(),
            _ => 0,
        }
    }
}
