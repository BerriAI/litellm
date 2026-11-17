//! Tier targets and tier definitions of a smart router (§8.24.1, §8.24.3).

use std::collections::BTreeSet;

use serde::de::Error as _;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::{ConfigIssue, IssueCode, push};

pub const MAX_TIER_DEFINITIONS: usize = 8;
pub const MIN_TIER_DEFINITIONS: usize = 2;
pub const MAX_TIER_NAME_CHARS: usize = 64;
pub const MAX_TIER_DESCRIPTION_CHARS: usize = 500;
const MAX_TEMPERATURE: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingKind {
    Enabled,
    Disabled,
    Adaptive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thinking {
    #[serde(rename = "type")]
    pub kind: ThinkingKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
}

/// The request parameters a tier may override. Connection fields (`api_base`, credentials and
/// the like) belong to the deployment, so any key outside this list is refused when parsing.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
}

impl TierParams {
    pub fn is_empty(&self) -> bool {
        *self == TierParams::default()
    }

    fn validate(&self, path: &str, issues: &mut Vec<ConfigIssue>) {
        if self.max_tokens == Some(0) {
            push(issues, format!("{path}.max_tokens"), IssueCode::OutOfRange);
        }
        if let Some(t) = self.temperature
            && !(t.is_finite() && (0.0..=MAX_TEMPERATURE).contains(&t))
        {
            push(issues, format!("{path}.temperature"), IssueCode::OutOfRange);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TierTarget {
    Model(String),
    Object {
        model_name: String,
        params: TierParams,
    },
    Pool(Vec<TierTarget>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObjectWire {
    model_name: String,
    #[serde(default)]
    litellm_params: TierParams,
}

impl TierTarget {
    fn single(value: Value) -> Result<TierTarget, String> {
        match value {
            Value::String(name) => Ok(TierTarget::Model(name)),
            Value::Object(_) => {
                let wire: ObjectWire = serde_json::from_value(value).map_err(|e| e.to_string())?;
                Ok(TierTarget::Object {
                    model_name: wire.model_name,
                    params: wire.litellm_params,
                })
            }
            _ => Err("a tier target is a model name, an object or a list of them".to_owned()),
        }
    }

    /// The model group names of this target, in order.
    pub fn model_names(&self) -> Vec<&str> {
        match self {
            TierTarget::Model(name)
            | TierTarget::Object {
                model_name: name, ..
            } => {
                vec![name.as_str()]
            }
            TierTarget::Pool(entries) => entries.iter().flat_map(TierTarget::model_names).collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.model_names().is_empty()
    }

    pub(crate) fn validate(&self, path: &str, issues: &mut Vec<ConfigIssue>) {
        let names = self.model_names();
        if names.iter().any(|name| name.trim().is_empty()) {
            push(issues, path, IssueCode::Blank);
        }
        let distinct: BTreeSet<&str> = names.iter().copied().collect();
        if distinct.len() != names.len() {
            push(issues, path, IssueCode::Duplicate);
        }
        match self {
            TierTarget::Model(_) => {}
            TierTarget::Object { params, .. } => params.validate(path, issues),
            TierTarget::Pool(entries) => {
                for (i, entry) in entries.iter().enumerate() {
                    if let TierTarget::Object { params, .. } = entry {
                        params.validate(&format!("{path}[{i}]"), issues);
                    }
                }
            }
        }
    }
}

impl<'de> Deserialize<'de> for TierTarget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<TierTarget, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Array(entries) => entries
                .into_iter()
                .map(|entry| match entry {
                    Value::Array(_) => Err("a tier pool does not nest".to_owned()),
                    entry => TierTarget::single(entry),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(TierTarget::Pool)
                .map_err(D::Error::custom),
            other => TierTarget::single(other).map_err(D::Error::custom),
        }
    }
}

impl Serialize for TierTarget {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            TierTarget::Model(name) => serializer.serialize_str(name),
            TierTarget::Object { model_name, params } => {
                let mut map =
                    serializer.serialize_map(Some(1 + usize::from(!params.is_empty())))?;
                map.serialize_entry("model_name", model_name)?;
                if !params.is_empty() {
                    map.serialize_entry("litellm_params", params)?;
                }
                map.end()
            }
            TierTarget::Pool(entries) => entries.serialize(serializer),
        }
    }
}

/// An operator-defined tier: the name a classifier returns and the rubric line it is given.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The tier names whose description may be omitted: the built-in complexity tiers.
pub(crate) const BUILT_IN_TIER_NAMES: [&str; 5] =
    ["NON_REASONING", "SIMPLE", "MEDIUM", "COMPLEX", "REASONING"];

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TierDefinitions(pub Vec<TierDefinition>);

impl TierDefinitions {
    pub fn names(&self) -> Vec<&str> {
        self.0.iter().map(|d| d.name.as_str()).collect()
    }

    pub fn validate(&self, path: &str) -> Vec<ConfigIssue> {
        let mut issues = Vec::new();
        if !(MIN_TIER_DEFINITIONS..=MAX_TIER_DEFINITIONS).contains(&self.0.len()) {
            let code = if self.0.len() > MAX_TIER_DEFINITIONS {
                IssueCode::TooMany
            } else {
                IssueCode::Missing
            };
            push(&mut issues, path, code);
        }
        let mut seen = BTreeSet::new();
        for (i, def) in self.0.iter().enumerate() {
            let at = format!("{path}[{i}]");
            let name = def.name.trim();
            if name.is_empty() {
                push(&mut issues, format!("{at}.name"), IssueCode::Blank);
            } else if name != def.name || has_newline(name) {
                push(&mut issues, format!("{at}.name"), IssueCode::Invalid);
            } else if name.chars().count() > MAX_TIER_NAME_CHARS {
                push(&mut issues, format!("{at}.name"), IssueCode::TooLong);
            }
            if !seen.insert(def.name.to_lowercase()) {
                push(&mut issues, format!("{at}.name"), IssueCode::Duplicate);
            }
            let description = def.description.as_deref().map(str::trim);
            match description {
                Some("") => push(&mut issues, format!("{at}.description"), IssueCode::Blank),
                Some(text) if text.chars().count() > MAX_TIER_DESCRIPTION_CHARS => {
                    push(&mut issues, format!("{at}.description"), IssueCode::TooLong)
                }
                Some(text) if has_newline(text) => {
                    push(&mut issues, format!("{at}.description"), IssueCode::Invalid)
                }
                Some(_) => {}
                None if !BUILT_IN_TIER_NAMES.contains(&name.to_uppercase().as_str()) => {
                    push(&mut issues, format!("{at}.description"), IssueCode::Missing)
                }
                None => {}
            }
        }
        issues
    }
}

fn has_newline(text: &str) -> bool {
    text.contains(['\n', '\r'])
}
