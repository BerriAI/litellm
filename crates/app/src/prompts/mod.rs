//! The prompt registry (design §8.23.1).

pub mod flows;
pub mod service;

pub use flows::PromptFlows;
pub use litellm_ports::platform::{CreatedPrompt, PatchedVersion, Prompt, PromptVersion};
pub use service::{
    AllowedPrompts, CreatePrompt, IdempotencyRequest, PromptError, PromptService, TestPrompt,
    TestRequest,
};
