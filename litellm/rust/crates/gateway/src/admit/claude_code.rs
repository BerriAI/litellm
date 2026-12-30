//! The route a model id `/v1/models` lists for Claude Code stands for, read back by
//! `litellm_claude::listing` against the routes the gateway serves, as Python's auth does on any
//! client's request (`_normalize_claude_model`).

use litellm_claude::listing::{self, Routes};
use litellm_router_core::registry::{Registry, ResolveScope};

/// A name the gateway cannot say a route owns or not: nothing resolves it while a wildcard route is
/// configured, and Python also matches a wildcard against the name with the provider it infers for
/// that name in front, which the gateway does not infer.
struct Undecided;

/// `ClaudeCodeRoutingNames`: any name the router resolves, which is a deployment id, an alias, a
/// routing group or a group. The key and team aliases and `litellm_settings.model_alias_map` it also
/// reads send a request to Python before its body is read.
struct Served<'a>(&'a Registry);

impl Routes for Served<'_> {
    type Error = Undecided;

    fn owns(&self, name: &str) -> Result<bool, Undecided> {
        match self.0.resolve(name, ResolveScope::default()) {
            Some(_) => Ok(true),
            None if self.0.has_wildcards() => Err(Undecided),
            None => Ok(false),
        }
    }
}

/// The route `model` stands for, or `None` to leave it as sent, which an [`Undecided`] id is.
pub(super) fn convert_claude_code_name_to_litellm(
    registry: &Registry,
    model: &str,
) -> Option<String> {
    listing::convert_claude_code_name_to_litellm(model, &Served(registry))
        .ok()
        .flatten()
}
