//! What a plugin that answers a model's tool call needs from the pipeline: a way to ask the model
//! again with a longer conversation (design §8.23.4 skills, §8.23.10 compression). The rerun is a
//! call of its own under the original `request_id`, so it is admitted, bounded and billed like any
//! model call; the plugin only builds the request and reads the answer.

use futures_util::future::BoxFuture;
use litellm_ports::plugin::CallContextView;
use serde_json::Value;

/// Why a rerun gave no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RerunFailure {
    /// The caller's hard budget cannot hold another model call.
    #[error("the budget cannot hold another model call")]
    BudgetDenied,
    #[error("the request was cancelled")]
    Cancelled,
    #[error("the model call failed")]
    Failed,
}

/// Runs the model again for the call `ctx` describes.
pub trait RerunModel: Send + Sync {
    /// `request` is the whole request body of the next call, `part_index` the operation it is
    /// booked under (the original call is part 0, the first rerun part 1). The answer is the
    /// response body of the endpoint the call arrived on.
    fn rerun<'a>(
        &'a self,
        ctx: &'a CallContextView,
        request: Value,
        part_index: u32,
    ) -> BoxFuture<'a, Result<Value, RerunFailure>>;
}

/// The wire shape of a request, as far as its body shows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Anthropic Messages: a top-level `system`, content blocks, tools with an `input_schema`.
    Messages,
    /// OpenAI Chat Completions: system messages, `{"type":"function"}` tools.
    Chat,
}

fn blocks(message: &Value) -> impl Iterator<Item = &Value> {
    message
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// The shape the body proves, `None` when it proves none (a plain conversation that both
/// protocols write the same way).
pub fn proven_shape(request: &Value) -> Option<Shape> {
    let messages = request.get("messages").and_then(Value::as_array)?;
    let tools = request.get("tools").and_then(Value::as_array);
    let chat = messages.iter().any(|m| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("system" | "developer" | "tool")
        )
    }) || tools.is_some_and(|tools| {
        tools.iter().any(|t| {
            t.get("function").is_some() || t.get("type").and_then(Value::as_str) == Some("function")
        })
    });
    if chat {
        return Some(Shape::Chat);
    }
    let anthropic = request.get("system").is_some()
        || tools.is_some_and(|tools| tools.iter().any(|t| t.get("input_schema").is_some()))
        || messages.iter().any(|m| {
            blocks(m).any(|b| {
                matches!(
                    b.get("type").and_then(Value::as_str),
                    Some("tool_use" | "tool_result")
                )
            })
        });
    anthropic.then_some(Shape::Messages)
}
