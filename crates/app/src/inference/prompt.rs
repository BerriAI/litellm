//! Prompt expansion in step 2 (design §8.23.1): a request that names a `prompt_id` is completed
//! from the stored template before its body is read as the endpoint's request, so the template can
//! supply the model and the messages and everything after sees the expanded request.

use futures_util::future::BoxFuture;
use litellm_domain::ids::PromptVersionId;
use litellm_ports::provider::Protocol;
use serde_json::{Value, json};

use crate::auth::Principal;
use crate::error::AppError;

/// The version a request was expanded from and the hash of what it held then; a later in-place edit
/// of the version changes its hash but not what this request recorded (E-8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedPrompt {
    pub version_id: PromptVersionId,
    pub content_hash: String,
}

impl ExpandedPrompt {
    /// The `controls_used` element of the usage event.
    pub fn control(&self) -> Value {
        json!({
            "control": "prompt",
            "version_id": self.version_id.to_string(),
            "content_hash": self.content_hash,
        })
    }
}

pub trait PromptExpander: Send + Sync {
    /// Replaces `body` with the expanded request when it carries a `prompt_id` and `protocol` is
    /// one that expands (chat, text completion, responses); every `prompt_*` field is removed.
    /// A body without a `prompt_id` is left alone and costs nothing.
    fn expand<'a>(
        &'a self,
        principal: &'a Principal,
        protocol: Protocol,
        body: &'a mut Value,
    ) -> BoxFuture<'a, Result<Option<ExpandedPrompt>, AppError>>;
}

/// The expander of a gateway that has no prompt registry: a request that names a prompt does not
/// find it.
pub struct NoPrompts;

impl PromptExpander for NoPrompts {
    fn expand<'a>(
        &'a self,
        _: &'a Principal,
        protocol: Protocol,
        body: &'a mut Value,
    ) -> BoxFuture<'a, Result<Option<ExpandedPrompt>, AppError>> {
        Box::pin(async move {
            let names_a_prompt = matches!(
                protocol,
                Protocol::Chat | Protocol::TextCompletion | Protocol::Responses
            ) && body.get("prompt_id").is_some();
            if names_a_prompt {
                Err(AppError::NotFound)
            } else {
                Ok(None)
            }
        })
    }
}
