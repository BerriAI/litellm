//! Codestral FIM text completion (https://docs.mistral.ai/api/#operation/createFIMCompletion, read
//! through the reference gateway): the endpoint answers a completion with a chat-shaped body, the
//! text in `choices[].message.content` and, streamed, in `choices[].delta.content`. The hook reads
//! that as the `text` of the choice before the answer is parsed as a text completion.

use litellm_ports::provider::{Protocol, ProtocolSet};
use serde_json::Value;

use super::{CompatQuirks, QuirkCx, QuirkError};

const ID: &str = "text-completion-codestral";
const CHAT_SHAPED: [&str; 2] = ["message", "delta"];
const TEXT_COMPLETION: &str = "text_completion";

pub struct CodestralFim;

pub static CODESTRAL_FIM: CodestralFim = CodestralFim;

fn refused(reason: &str) -> QuirkError {
    QuirkError {
        quirk: ID,
        reason: reason.to_owned(),
    }
}

/// The text of a chat-shaped choice: its `content`, empty when it has none (a streamed event that
/// only carries the finish reason). Content that is not text is not a completion.
fn text_of(chat: &Value) -> Result<String, QuirkError> {
    match chat.get("content") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(refused("a choice carries content that is not text")),
    }
}

impl CompatQuirks for CodestralFim {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::TextCompletion)
    }

    fn rewrites_raw(&self, cx: &QuirkCx<'_>) -> bool {
        cx.protocol == Protocol::TextCompletion
    }

    fn rewrite_raw(&self, _cx: &QuirkCx<'_>, body: &mut Value) -> Result<(), QuirkError> {
        let Some(choices) = body.get_mut("choices").and_then(Value::as_array_mut) else {
            return Ok(());
        };
        for choice in choices {
            let Some(choice) = choice.as_object_mut() else {
                continue;
            };
            if choice.contains_key("text") {
                continue;
            }
            let chat = CHAT_SHAPED.iter().find_map(|key| choice.remove(*key));
            if let Some(chat) = chat {
                choice.insert("text".to_owned(), Value::String(text_of(&chat)?));
            }
        }
        if body
            .get("object")
            .and_then(Value::as_str)
            .is_some_and(|object| object.starts_with("chat.completion"))
        {
            body["object"] = Value::String(TEXT_COMPLETION.to_owned());
        }
        Ok(())
    }
}
