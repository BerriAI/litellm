//! What the rewrite drivers share: the question a tool output is judged against and the verdict
//! that replaces texts with shorter ones. A rewrite never makes a text longer: a replacement
//! that is not strictly shorter than the original is dropped, so the bound an admitted request
//! was priced on can only shrink.

use litellm_domain::guardrails::input::{GuardrailInput, Role, TextRef};
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};

/// The last user message of the conversation, the question a tool output is relevant to.
pub(crate) fn query(input: &GuardrailInput) -> Option<&str> {
    input
        .structured_messages
        .as_deref()?
        .iter()
        .rev()
        .find(|m| m.role == Role::User && !m.text.is_empty())
        .map(|m| m.text.as_str())
}

/// The edits that replace `texts[i]` by `replacements[i]` where that is strictly shorter, as a
/// verdict (`Allow` when nothing shrinks).
pub(crate) fn shortened(texts: &[&TextRef], replacements: Vec<Option<String>>) -> Verdict {
    let edits: Vec<TextEdit> = texts
        .iter()
        .zip(replacements)
        .filter_map(|(text, new)| {
            let new = new?;
            (new.chars().count() < text.text.chars().count()).then(|| TextEdit {
                path: text.path.clone(),
                span: None,
                replacement: new,
            })
        })
        .collect();
    if edits.is_empty() {
        return Verdict::Allow;
    }
    Verdict::Modify(GuardrailEdits {
        texts: edits,
        ..GuardrailEdits::default()
    })
}
