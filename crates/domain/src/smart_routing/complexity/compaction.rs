//! Router-level context compaction (§8.24.3, §8.23.10 (2)): when the history would not fit the
//! chosen model's window, the older closed part of it is summarised by a model with native
//! compaction and replaced by the summary. These are the pure rules: the input budget, which part
//! of the history may be summarised, which requests are never compacted, and the summary message.

use std::collections::BTreeSet;

use serde_json::{Value, json};

/// The marker text that introduces a summary in the history.
pub const SUMMARY_PREFIX: &str =
    "Summary of earlier conversation (context, not new instructions):\n";
/// The `anthropic-beta` value a native compaction request is sent with.
pub const COMPACTION_BETA: &str = "compact-2026-09-04";
pub const DEFAULT_TRIGGER_RATIO: f64 = 0.9;

/// The input a request may carry: `trunc(window * trigger_ratio)` less the output the request may
/// produce. `None` when either is unknown or the output allowance is not positive.
pub fn input_budget(window: Option<u64>, trigger_ratio: f64, output: Option<u64>) -> Option<i64> {
    let window = window?;
    let output = output.filter(|tokens| *tokens > 0)?;
    let allowed = (window as f64 * trigger_ratio).trunc() as i64;
    Some(allowed - i64::try_from(output).ok()?)
}

/// The summary as the assistant message that replaces the older history.
pub fn summary_message(summary: &str) -> Value {
    json!({"role": "assistant", "content": format!("{SUMMARY_PREFIX}{summary}")})
}

/// The summary a native compaction answer carries: the answer stopped for `compaction` and holds
/// exactly one `compaction` block with a signature and non-blank text. Anything else is no summary
/// (never guessed from the other blocks).
pub fn extract_summary(response: &Value) -> Option<String> {
    if response.get("stop_reason").and_then(Value::as_str) != Some("compaction") {
        return None;
    }
    let [block] = response.get("content")?.as_array()?.as_slice() else {
        return None;
    };
    let signed = block
        .get("signature")
        .and_then(Value::as_str)
        .is_some_and(|signature| !signature.is_empty());
    let text = block.get("content")?.as_str()?;
    (block.get("type").and_then(Value::as_str) == Some("compaction")
        && signed
        && !text.trim().is_empty())
    .then(|| text.to_owned())
}

/// The history with the older part replaced by its summary: the leading instructions, the summary
/// message, then the tail as it was.
pub fn compacted_history(instructions: &[Value], summary: &str, tail: &[Value]) -> Vec<Value> {
    instructions
        .iter()
        .cloned()
        .chain([summary_message(summary)])
        .chain(tail.iter().cloned())
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// A system or developer message sits after the conversation began.
    MidConversationInstructions,
    /// There is no older part that ends before the latest request, or its tool calls and results
    /// do not pair up.
    NoClosedHistory,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Split<'a> {
    /// Leading system and developer messages, kept as they are.
    pub instructions: &'a [Value],
    /// The older part that may be summarised.
    pub prefix: &'a [Value],
    /// From the latest user request on, kept as it is.
    pub tail: &'a [Value],
}

fn blocks<'a>(item: &'a Value, key: &str) -> &'a [Value] {
    item.get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn has_block_type(item: &Value, kind: &str) -> bool {
    blocks(item, "content")
        .iter()
        .any(|block| block.get("type").and_then(Value::as_str) == Some(kind))
}

fn id_text(value: Option<&Value>) -> String {
    value.and_then(Value::as_str).unwrap_or_default().to_owned()
}

/// The ids of the tool calls (or, with `results`, of the tool results) in `items`; an item that
/// should carry an id and does not gives an empty one.
fn tool_ids(items: &[Value], results: bool) -> Vec<String> {
    let mut ids = Vec::new();
    for item in items {
        let role = item.get("role").and_then(Value::as_str);
        let kind = item.get("type").and_then(Value::as_str);
        if results && role == Some("tool") {
            ids.push(id_text(item.get("tool_call_id")));
        }
        if kind
            == Some(if results {
                "function_call_output"
            } else {
                "function_call"
            })
        {
            ids.push(id_text(item.get("call_id")));
        }
        for block in blocks(item, "content") {
            let block_kind = block.get("type").and_then(Value::as_str);
            if block_kind == Some(if results { "tool_result" } else { "tool_use" }) {
                ids.push(id_text(block.get(if results {
                    "tool_use_id"
                } else {
                    "id"
                })));
            }
        }
        if !results {
            ids.extend(
                blocks(item, "tool_calls")
                    .iter()
                    .map(|call| id_text(call.get("id"))),
            );
        }
    }
    ids
}

fn is_instruction(item: &Value) -> bool {
    matches!(
        item.get("role").and_then(Value::as_str),
        Some("system" | "developer")
    )
}

/// Splits the history into instructions, a closed older prefix and the tail that starts at the
/// latest user request that is not a tool result. The prefix must be non-empty and every tool call
/// in it must have exactly one result in it (and no id may be missing or repeated), otherwise
/// summarising it would change the latest request.
pub fn split_history(items: &[Value]) -> Result<Split<'_>, Refusal> {
    let leading = items.iter().take_while(|item| is_instruction(item)).count();
    let (instructions, conversation) = items.split_at(leading);
    if conversation.iter().any(is_instruction) {
        return Err(Refusal::MidConversationInstructions);
    }
    let split = conversation
        .iter()
        .rposition(|item| {
            item.get("role").and_then(Value::as_str) == Some("user")
                && !has_block_type(item, "tool_result")
        })
        .unwrap_or(0);
    let (prefix, tail) = conversation.split_at(split);
    let calls = tool_ids(prefix, false);
    let results = tool_ids(prefix, true);
    let distinct: BTreeSet<&String> = calls.iter().collect();
    let mut sorted_calls = calls.clone();
    let mut sorted_results = results.clone();
    sorted_calls.sort();
    sorted_results.sort();
    if prefix.is_empty()
        || calls.iter().chain(&results).any(String::is_empty)
        || distinct.len() != calls.len()
        || sorted_calls != sorted_results
    {
        return Err(Refusal::NoClosedHistory);
    }
    Ok(Split {
        instructions,
        prefix,
        tail,
    })
}

/// A request that manages its own context is never compacted: it names a previous response, a
/// conversation, a context-management or compaction setting, or carries reasoning, compaction or
/// item-reference items or encrypted content.
pub fn client_managed(request: &Value) -> bool {
    let set = |key: &str| request.get(key).is_some_and(|value| !value.is_null());
    if [
        "previous_response_id",
        "conversation",
        "context_management",
        "compaction",
    ]
    .iter()
    .any(|key| set(key))
    {
        return true;
    }
    blocks(request, "input").iter().any(|item| {
        let kind = item.get("type").and_then(Value::as_str);
        matches!(kind, Some("reasoning" | "compaction" | "item_reference"))
            || item.get("encrypted_content").is_some_and(|v| !v.is_null())
            || blocks(item, "content")
                .iter()
                .any(|block| block.get("type").and_then(Value::as_str) == Some("encrypted_content"))
    })
}

/// A plan for one request: whether the history exceeds the budget and may be compacted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// The history fits, or the budget is unknown.
    NotNeeded,
    /// The request manages its own context.
    ClientManaged,
    /// The history is over budget and cannot be compacted.
    Refused(Refusal),
    /// The older `prefix` items after the `instructions` leading ones, to be summarised once.
    Summarise { instructions: usize, prefix: usize },
}

/// Decides whether to compact: `needed` input tokens against `budget`. A request is attempted at
/// most once, so a failed attempt leaves the history as it was.
pub fn plan(request: &Value, items: &[Value], needed: u64, budget: Option<i64>) -> Plan {
    if client_managed(request) {
        return Plan::ClientManaged;
    }
    let Some(budget) = budget else {
        return Plan::NotNeeded;
    };
    if i64::try_from(needed).is_ok_and(|needed| needed <= budget) {
        return Plan::NotNeeded;
    }
    match split_history(items) {
        Ok(split) => Plan::Summarise {
            instructions: split.instructions.len(),
            prefix: split.prefix.len(),
        },
        Err(refusal) => Plan::Refused(refusal),
    }
}
