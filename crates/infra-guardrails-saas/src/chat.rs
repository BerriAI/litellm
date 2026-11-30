//! The conversation of a check in the shape the chat-style vendors take it: a list of
//! `{role, content}` messages.

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, GuardrailInput, Role, TextRef};
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
use litellm_infra_guardrails_core::native::flagged;
use litellm_ports::guardrail::GuardrailCx;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn role_name(role: Role, other: &'static str) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Other => other,
    }
}

/// The messages the scan scope left in the call, empty ones dropped. A call without structured
/// messages (the view builds none for embeddings) sends each text as one message of the
/// sender's own role, so no text goes unseen. `other` names a role the vendor has no word for.
pub(crate) fn messages(input: &GuardrailInput, other: &'static str) -> Vec<Value> {
    match input.structured_messages.as_deref() {
        Some(structured) if structured.iter().any(|m| !m.text.is_empty()) => structured
            .iter()
            .filter(|m| !m.text.is_empty())
            .map(|m| json!({ "role": role_name(m.role, other), "content": m.text }))
            .collect(),
        _ => {
            let role = match input.direction {
                Direction::Request => "user",
                Direction::Response => "assistant",
            };
            input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .map(|t| json!({ "role": role, "content": t.text }))
                .collect()
        }
    }
}

pub(crate) fn direction_scope(
    direction: Direction,
    request: &'static str,
    response: &'static str,
) -> &'static str {
    match direction {
        Direction::Request => request,
        Direction::Response => response,
    }
}

/// A correlation id for the vendor, derived from the check's clock reading and its texts: the
/// check context carries no call id of its own.
pub(crate) fn correlation_id(cx: &GuardrailCx<'_>) -> String {
    let mut hash = Sha256::new();
    hash.update(cx.now.as_nanosecond().to_be_bytes());
    for text in &cx.input.texts {
        hash.update(text.text.as_bytes());
    }
    let digest = hash.finalize();
    let hex: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// The replacement of each text from a vendor answer that rewrote the texts positionally. `None`
/// when the answer does not line up with the texts that were sent one to one.
pub(crate) fn positional_rewrite(answer: Option<&Value>, texts: &[TextRef]) -> Option<Vec<String>> {
    let list = answer?.as_array()?;
    if list.len() != texts.len() {
        return None;
    }
    list.iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

/// A modify verdict carrying only the texts that changed, or allow when none did. Only
/// `pre_call` and `post_call` can change what is sent on, so any other mode reports the rewrite
/// as a flag.
pub(crate) fn edits_verdict(
    mode: Mode,
    category: &str,
    texts: &[TextRef],
    replacements: Vec<String>,
) -> Verdict {
    let edits: Vec<TextEdit> = texts
        .iter()
        .zip(replacements)
        .filter(|(text, new)| text.text != *new)
        .map(|(text, new)| TextEdit {
            path: text.path.clone(),
            span: None,
            replacement: new,
        })
        .collect();
    if edits.is_empty() {
        return Verdict::Allow;
    }
    if !matches!(mode, Mode::PreCall | Mode::PostCall) {
        return flagged(category);
    }
    Verdict::Modify(GuardrailEdits {
        texts: edits,
        ..GuardrailEdits::default()
    })
}

/// The texts a call sends to the vendor, with their position among all texts: the ones that are
/// not empty after `trim_blank`.
pub(crate) fn sent_texts(texts: &[TextRef], trim_blank: bool) -> Vec<(usize, &str)> {
    texts
        .iter()
        .enumerate()
        .map(|(index, t)| (index, t.text.as_str()))
        .filter(|(_, text)| {
            if trim_blank {
                !text.trim().is_empty()
            } else {
                !text.is_empty()
            }
        })
        .collect()
}

/// Writes the vendor's replacement for the text at `index`; an index outside the texts is a
/// failure.
pub(crate) fn replace_at(
    replacements: &mut [String],
    index: usize,
    text: String,
) -> Result<(), DriverFailure> {
    *replacements.get_mut(index).ok_or(DriverFailure::Error)? = text;
    Ok(())
}
