use std::str::FromStr;

use serde::Deserialize;
use serde_json::Value;
use ulid::Ulid;

use super::condition::Condition;
use super::pipeline::{Action, Pipeline, PipelineMode, Step};
use crate::ids::PolicyId;

pub const POLICY_NAME_MAX_CHARS: usize = 128;
pub const VERSION_PREFIX: &str = "policy_";

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a stored policy {part} is malformed")]
pub struct WireError {
    pub part: &'static str,
}

/// A policy name: not empty, short, printable ASCII without spaces, so that it can be a response
/// header value.
pub fn valid_policy_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= POLICY_NAME_MAX_CHARS
        && name.chars().all(|c| c.is_ascii_graphic())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCondition {
    model: Option<OneOrMany>,
    cel: Option<String>,
}

/// The condition of a stored policy: `{"model": "x" | ["x", ...], "cel": "..."}`.
pub fn parse_condition(value: &Value) -> Result<Condition, WireError> {
    let raw: RawCondition =
        serde_json::from_value(value.clone()).map_err(|_| WireError { part: "condition" })?;
    Ok(Condition {
        model: raw.model.map(|model| match model {
            OneOrMany::One(pattern) => vec![pattern],
            OneOrMany::Many(patterns) => patterns,
        }),
        cel: raw.cel,
    })
}

fn default_on_pass() -> String {
    Action::Allow.as_str().to_owned()
}

fn default_on_fail() -> String {
    Action::Block.as_str().to_owned()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStep {
    guardrail: String,
    #[serde(default = "default_on_pass")]
    on_pass: String,
    #[serde(default = "default_on_fail")]
    on_fail: String,
    on_error: Option<String>,
    #[serde(default)]
    pass_data: bool,
    modify_response_message: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPipeline {
    mode: String,
    steps: Vec<RawStep>,
}

fn action(name: &str) -> Result<Action, WireError> {
    Action::from_str(name).map_err(|_| WireError { part: "pipeline" })
}

/// The pipeline of a stored policy: `{"mode": "pre_call", "steps": [{"guardrail": ...}]}`.
pub fn parse_pipeline(value: &Value) -> Result<Pipeline, WireError> {
    let raw: RawPipeline =
        serde_json::from_value(value.clone()).map_err(|_| WireError { part: "pipeline" })?;
    let mode = PipelineMode::from_str(&raw.mode).map_err(|_| WireError { part: "pipeline" })?;
    let steps = raw
        .steps
        .into_iter()
        .map(|step| {
            Ok(Step {
                guardrail: step.guardrail,
                on_pass: action(&step.on_pass)?,
                on_fail: action(&step.on_fail)?,
                on_error: step.on_error.as_deref().map(action).transpose()?,
                pass_data: step.pass_data,
                modify_response_message: step.modify_response_message,
            })
        })
        .collect::<Result<Vec<_>, WireError>>()?;
    Ok(Pipeline { mode, steps })
}

/// One entry of the `policies` a request names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestedPolicy {
    /// A policy by name: its production version.
    Named(String),
    /// `policy_<uuid>`: one version of a policy, whatever its status.
    Version(PolicyId),
}

fn uuid_bytes(text: &str) -> Option<[u8; 16]> {
    let bytes = text.as_bytes();
    if bytes.len() != 36
        || ![8, 13, 18, 23]
            .iter()
            .all(|at| bytes.get(*at) == Some(&b'-'))
    {
        return None;
    }
    let hex: String = text.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u128::from_str_radix(&hex, 16)
        .ok()
        .map(|number| number.to_be_bytes())
}

pub fn parse_requested(entry: &str) -> RequestedPolicy {
    entry
        .strip_prefix(VERSION_PREFIX)
        .and_then(uuid_bytes)
        .map_or_else(
            || RequestedPolicy::Named(entry.to_owned()),
            |bytes| RequestedPolicy::Version(PolicyId::new(Ulid::from_bytes(bytes))),
        )
}
