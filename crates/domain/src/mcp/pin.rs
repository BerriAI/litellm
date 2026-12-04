//! Pinned tool catalogs and drift detection (design §8.10.6).

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDef {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
    /// The upstream's `annotations.readOnlyHint`. A hint never grants anything by itself: it only
    /// lets a server that opted in retry a failed connect once (design §8.10.8). A pinned
    /// definition carries none.
    pub read_only: bool,
}

impl ToolDef {
    /// A tool as an upstream's `tools/list` result states it; `None` without a name.
    pub fn from_wire(value: &Value) -> Option<ToolDef> {
        Some(ToolDef {
            name: value.get("name")?.as_str()?.to_owned(),
            description: value
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned),
            input_schema: value.get("inputSchema").cloned().unwrap_or(Value::Null),
            read_only: value
                .pointer("/annotations/readOnlyHint")
                .and_then(Value::as_bool)
                == Some(true),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PinnedCatalog {
    pub tools: BTreeMap<String, ToolDef>,
}

/// `changed` maps a tool to the digest of its current upstream definition, so a second change of
/// the same tool is a different drift.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Drift {
    pub added: BTreeSet<String>,
    pub removed: BTreeSet<String>,
    pub changed: BTreeMap<String, [u8; 32]>,
}

impl Drift {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.changed.is_empty()
    }
}

fn definition_digest(tool: &ToolDef) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(tool.description.as_deref().unwrap_or_default().as_bytes());
    hasher.update([0]);
    hasher.update(tool.input_schema.to_string().as_bytes());
    hasher.finalize().into()
}

pub fn drift(pinned: &PinnedCatalog, upstream: &[ToolDef]) -> Drift {
    let upstream_names: BTreeSet<&str> = upstream.iter().map(|t| t.name.as_str()).collect();
    let mut out = Drift::default();
    for tool in upstream {
        match pinned.tools.get(&tool.name) {
            None => {
                out.added.insert(tool.name.clone());
            }
            Some(pin) if definition_digest(pin) != definition_digest(tool) => {
                out.changed
                    .insert(tool.name.clone(), definition_digest(tool));
            }
            Some(_) => {}
        }
    }
    out.removed = pinned
        .tools
        .keys()
        .filter(|name| !upstream_names.contains(name.as_str()))
        .cloned()
        .collect();
    out
}

/// With a pin only pinned tools are served: new upstream tools stay hidden, removed ones vanish
/// and changed ones keep the pinned description and schema.
pub fn served(pinned: &PinnedCatalog, upstream: &[ToolDef]) -> Vec<ToolDef> {
    upstream
        .iter()
        .filter_map(|tool| pinned.tools.get(&tool.name).cloned())
        .collect()
}

pub fn drift_signature(drift: &Drift) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for name in &drift.added {
        hasher.update(b"a\0");
        hasher.update(name.as_bytes());
        hasher.update([0]);
    }
    for name in &drift.removed {
        hasher.update(b"r\0");
        hasher.update(name.as_bytes());
        hasher.update([0]);
    }
    for (name, digest) in &drift.changed {
        hasher.update(b"c\0");
        hasher.update(name.as_bytes());
        hasher.update([0]);
        hasher.update(digest);
    }
    hasher.finalize().into()
}
