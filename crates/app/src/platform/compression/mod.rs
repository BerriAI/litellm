//! The `compression_interception` plugin (design §8.23.10 (1)): an over-long `/v1/messages`
//! conversation is shortened by relevance, the dropped messages are kept sealed for a while, and
//! the model gets a tool to read them back.

mod messages;
mod plugin;
mod vault;

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_ports::plugin::CallContextView;
use serde_json::{Value, json};

pub use messages::{content_to_text, control_entry};
pub use plugin::{CompressionDeps, CompressionPlugin, PLUGIN_ID};
pub use vault::{OriginalsUnreadable, OriginalsVault};

/// The reference trigger: only requests with more input tokens are compressed.
pub const DEFAULT_TRIGGER_TOKENS: u64 = 200_000;
/// How long the originals are kept at most.
pub const DEFAULT_ORIGINALS_TTL: Duration = Duration::from_secs(15 * 60);
/// How many times the model may ask for dropped content within one request.
pub const DEFAULT_MAX_RERUNS: u32 = 5;

/// The settings the plugin runs under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionConfig {
    trigger: u64,
    target: u64,
    ttl: Duration,
    max_reruns: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CompressionConfigError {
    #[error("the trigger must be at least one token")]
    Trigger,
    #[error("the target must be at least one token and no more than the trigger")]
    Target,
    #[error("the lifetime of the originals must not be zero")]
    Ttl,
    #[error("the plugin must be allowed at least one rerun")]
    Reruns,
}

impl CompressionConfig {
    /// `target` defaults to seven tenths of the trigger, as in the reference code.
    pub fn new(
        trigger: u64,
        target: Option<u64>,
        ttl: Duration,
        max_reruns: u32,
    ) -> Result<CompressionConfig, CompressionConfigError> {
        if trigger == 0 {
            return Err(CompressionConfigError::Trigger);
        }
        let target = target.unwrap_or_else(|| {
            litellm_domain::platform::compression::select::default_target(trigger)
        });
        if target == 0 || target > trigger {
            return Err(CompressionConfigError::Target);
        }
        if ttl.is_zero() {
            return Err(CompressionConfigError::Ttl);
        }
        if max_reruns == 0 {
            return Err(CompressionConfigError::Reruns);
        }
        Ok(CompressionConfig {
            trigger,
            target,
            ttl,
            max_reruns,
        })
    }

    pub fn trigger(&self) -> u64 {
        self.trigger
    }

    pub fn target(&self) -> u64 {
        self.target
    }

    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    pub fn max_reruns(&self) -> u32 {
        self.max_reruns
    }
}

/// Why messages could not be scored by embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EmbedFailure {
    #[error("the embedding could not be computed")]
    Failed,
}

/// Embeds texts for relevance scoring. The call is an attached operation of the caller's request,
/// so it is admitted and billed to the caller's embedding group; this plugin only asks.
pub trait ScoreEmbedder: Send + Sync {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContextView,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, EmbedFailure>>;
}

/// Receives what a compressed request saved, to be recorded on its usage event.
pub trait SavingsSink: Send + Sync {
    fn record(&self, ctx: &CallContextView, call: &str, saved_tokens: u64);
}

/// The retrieval tool in the Anthropic tool format. `call` is the id the originals are kept
/// under; the tool only ever offers the keys of this request.
pub(crate) fn retrieval_tool(keys: &[String], call: &str) -> Value {
    json!({
        "name": litellm_domain::platform::compression::select::RETRIEVE_TOOL,
        "description": format!(
            "Retrieve the full content of a file or message that was compressed to save tokens. \
             Use this when you need the complete content to answer accurately. \
             Available keys: {} (retrieval id: {call})",
            keys.join(", ")
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "The identifier of the content to retrieve",
                    "enum": keys,
                }
            },
            "required": ["key"],
        },
    })
}

/// The retrieval id a request's retrieval tool carries.
pub(crate) fn retrieval_call(request: &Value) -> Option<String> {
    let tool = request
        .get("tools")?
        .as_array()?
        .iter()
        .find(|tool| is_retrieval_tool(tool))?;
    let description = tool.get("description")?.as_str()?;
    let (_, tail) = description.rsplit_once("(retrieval id: ")?;
    let id = tail.strip_suffix(')')?;
    (!id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric())).then(|| id.to_owned())
}

pub(crate) fn is_retrieval_tool(tool: &Value) -> bool {
    tool.get("name").and_then(Value::as_str)
        == Some(litellm_domain::platform::compression::select::RETRIEVE_TOOL)
}
