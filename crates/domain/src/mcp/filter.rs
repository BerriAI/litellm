//! The tool filter chain (design §8.10.6). Listing and calling run the same function, so a tool
//! that is not listed cannot be called.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use super::permission::Effective;
use super::pin::{PinnedCatalog, ToolDef, served};
use crate::ids::McpServerId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanVerdict {
    Block,
    Redact(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ServerFilter {
    pub allowed_tools: Vec<String>,
    pub disallowed_tools: Vec<String>,
    pub allowed_params: BTreeMap<String, Vec<String>>,
    pub display_names: BTreeMap<String, String>,
    pub descriptions: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct FilterInput<'a> {
    pub server: McpServerId,
    pub config: &'a ServerFilter,
    pub principal: &'a Effective,
    pub pinned: Option<&'a PinnedCatalog>,
    pub scan: &'a BTreeMap<String, ScanVerdict>,
    pub upstream: &'a [ToolDef],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedTool {
    pub original_name: String,
    pub display_name: String,
    pub description: Option<String>,
    pub input_schema: Value,
    pub read_only: bool,
}

pub fn apply(input: &FilterInput<'_>) -> Vec<ListedTool> {
    if !input.principal.servers.contains(&input.server) {
        return Vec::new();
    }
    let cfg = input.config;
    let principal_allow = input.principal.tool_allow.get(&input.server);
    let surviving: Vec<ToolDef> = input
        .upstream
        .iter()
        .filter(|t| cfg.allowed_tools.is_empty() || cfg.allowed_tools.contains(&t.name))
        .filter(|t| !cfg.disallowed_tools.contains(&t.name))
        .filter(|t| principal_allow.is_none_or(|allow| allow.contains(&t.name)))
        .filter(|t| {
            !input
                .principal
                .tool_block
                .contains(&(input.server, t.name.clone()))
        })
        .cloned()
        .collect();
    let pinned = match input.pinned {
        Some(pin) => served(pin, &surviving),
        None => surviving,
    };
    pinned
        .into_iter()
        .filter_map(|tool| {
            let description = match input.scan.get(&tool.name) {
                Some(ScanVerdict::Block) => return None,
                Some(ScanVerdict::Redact(text)) => Some(text.clone()),
                None => tool.description.clone(),
            };
            Some(display(cfg, tool, description))
        })
        .collect()
}

fn display(cfg: &ServerFilter, tool: ToolDef, description: Option<String>) -> ListedTool {
    let input_schema = match cfg.allowed_params.get(&tool.name) {
        Some(allowed) => prune_schema(&tool.input_schema, allowed),
        None => tool.input_schema,
    };
    ListedTool {
        display_name: cfg
            .display_names
            .get(&tool.name)
            .cloned()
            .unwrap_or_else(|| tool.name.clone()),
        description: cfg.descriptions.get(&tool.name).cloned().or(description),
        read_only: tool.read_only,
        original_name: tool.name,
        input_schema,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CallDenied {
    #[error("unknown tool")]
    UnknownTool,
    #[error(transparent)]
    Params(#[from] ParamViolation),
}

/// Resolves the client-visible `name` through the same chain as listing, then checks arguments.
pub fn resolve_call(
    input: &FilterInput<'_>,
    name: &str,
    args: &Value,
) -> Result<ListedTool, CallDenied> {
    let tool = apply(input)
        .into_iter()
        .find(|t| t.display_name == name)
        .ok_or(CallDenied::UnknownTool)?;
    if let Some(allowed) = input.config.allowed_params.get(&tool.original_name) {
        check_params(allowed, args)?;
    }
    Ok(tool)
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParamViolation {
    #[error("arguments must be an object")]
    NotAnObject,
    #[error("parameters not allowed: {}", .0.join(", "))]
    Extra(Vec<String>),
}

pub fn check_params(allowed: &[String], args: &Value) -> Result<(), ParamViolation> {
    let Some(object) = args.as_object() else {
        return Err(ParamViolation::NotAnObject);
    };
    let allowed: BTreeSet<&str> = allowed.iter().map(String::as_str).collect();
    let extra: Vec<String> = object
        .iter()
        .filter(|(key, _)| !allowed.contains(key.as_str()))
        .map(|(key, _)| key.clone())
        .collect();
    if extra.is_empty() {
        Ok(())
    } else {
        Err(ParamViolation::Extra(extra))
    }
}

/// Drops properties (and their `required` entries) that are not in `allowed`.
pub fn prune_schema(schema: &Value, allowed: &[String]) -> Value {
    let mut pruned = schema.clone();
    let Some(object) = pruned.as_object_mut() else {
        return pruned;
    };
    if let Some(Value::Object(properties)) = object.get_mut("properties") {
        properties.retain(|key, _| allowed.contains(key));
    }
    if let Some(Value::Array(required)) = object.get_mut("required") {
        required.retain(|item| {
            item.as_str()
                .is_some_and(|k| allowed.iter().any(|a| a == k))
        });
    }
    pruned
}
