//! `tool_permission` (§8.20.11): the tool definitions and the tool calls of a request or an
//! answer are checked against an ordered rule list. The first rule that matches decides, and a
//! tool no rule matches gets `default_action` (deny unless configured). A disallowed tool blocks
//! the call, or with `on_disallowed_action = rewrite` is removed from the body and the rest goes
//! on. A rule that needs the tool's type while the tool declares none cannot be matched, so the
//! tool is disallowed: the check fails closed. Parameter patterns match the whole value, and
//! only parameters the call carries are checked.

use std::collections::BTreeSet;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextPath;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, GuardrailEdits, Verdict,
};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use serde_json::Value;

use litellm_infra_guardrails_core::config::{invalid, parse};

const CATEGORY: &str = "tool_permission";
const MAX_RULES: usize = 256;
const MAX_PATTERN_BYTES: usize = 512;
const PATTERN_SIZE_LIMIT: usize = 256 * 1024;
const MAX_NAME_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Decision {
    Allow,
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Disallowed {
    Block,
    Rewrite,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleWire {
    id: String,
    tool_name: Option<String>,
    tool_type: Option<String>,
    decision: Decision,
    #[serde(default)]
    allowed_param_patterns: std::collections::BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    #[serde(default)]
    rules: Vec<RuleWire>,
    default_action: Option<Decision>,
    on_disallowed_action: Option<Disallowed>,
}

struct Rule {
    name: Option<String>,
    kind: Option<String>,
    decision: Decision,
    patterns: Vec<(String, Regex)>,
}

struct Policy {
    rules: Vec<Rule>,
    default: Decision,
    disallowed: Disallowed,
}

fn plain(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= MAX_NAME_BYTES
        && text.trim() == text
        && !text.chars().any(char::is_control)
}

fn compiled(pattern: &str) -> Option<Regex> {
    if pattern.len() > MAX_PATTERN_BYTES {
        return None;
    }
    RegexBuilder::new(&format!("^(?:{pattern})$"))
        .size_limit(PATTERN_SIZE_LIMIT)
        .build()
        .ok()
}

fn policy(cfg: &ResolvedGuardrail) -> Result<Policy, ConfigError> {
    let wire: Wire = parse(cfg)?;
    if wire.rules.len() > MAX_RULES {
        return Err(invalid("rules"));
    }
    let mut ids = BTreeSet::new();
    let mut rules = Vec::with_capacity(wire.rules.len());
    for (index, rule) in wire.rules.into_iter().enumerate() {
        let at = |field: &str| invalid(&format!("rules.{index}.{field}"));
        if !plain(&rule.id) || !ids.insert(rule.id.clone()) {
            return Err(at("id"));
        }
        if rule.tool_name.as_deref().is_some_and(|name| !plain(name)) {
            return Err(at("tool_name"));
        }
        if rule.tool_type.as_deref().is_some_and(|kind| !plain(kind)) {
            return Err(at("tool_type"));
        }
        if rule.decision == Decision::Deny && !rule.allowed_param_patterns.is_empty() {
            return Err(at("allowed_param_patterns"));
        }
        let mut patterns = Vec::with_capacity(rule.allowed_param_patterns.len());
        for (param, pattern) in rule.allowed_param_patterns {
            let regex = compiled(&pattern).ok_or_else(|| at("allowed_param_patterns"))?;
            patterns.push((param, regex));
        }
        rules.push(Rule {
            name: rule.tool_name,
            kind: rule.tool_type,
            decision: rule.decision,
            patterns,
        });
    }
    Ok(Policy {
        rules,
        default: wire.default_action.unwrap_or(Decision::Deny),
        disallowed: wire.on_disallowed_action.unwrap_or(Disallowed::Block),
    })
}

enum Matched {
    Yes,
    No,
    Unknown,
}

fn matches(rule: &Rule, name: &str, kind: Option<&str>) -> Matched {
    if rule.name.as_deref().is_some_and(|wanted| wanted != name) {
        return Matched::No;
    }
    match (&rule.kind, kind) {
        (None, _) => Matched::Yes,
        (Some(_), None) => Matched::Unknown,
        (Some(wanted), Some(declared)) if wanted == declared => Matched::Yes,
        (Some(_), Some(_)) => Matched::No,
    }
}

fn parameters_allowed(rule: &Rule, arguments: Option<&Value>) -> bool {
    let Some(arguments) = arguments else {
        return true;
    };
    rule.patterns
        .iter()
        .all(|(param, regex)| match arguments.get(param) {
            None => true,
            Some(Value::String(text)) => regex.is_match(text),
            Some(other) => regex.is_match(&other.to_string()),
        })
}

impl Policy {
    fn allows(&self, name: &str, kind: Option<&str>, arguments: Option<&Value>) -> bool {
        for rule in &self.rules {
            match matches(rule, name, kind) {
                Matched::No => {}
                Matched::Unknown => return false,
                Matched::Yes => {
                    return rule.decision == Decision::Allow && parameters_allowed(rule, arguments);
                }
            }
        }
        self.default == Decision::Allow
    }
}

#[derive(Debug, Default)]
pub struct ToolPermissionDriver;

impl ToolPermissionDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for ToolPermissionDriver {
    fn name(&self) -> &'static str {
        "tool_permission"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            ..Capabilities::default()
        }
    }

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let policy = policy(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let defs = cx
                .input
                .tools
                .iter()
                .filter(|tool| !policy.allows(&tool.name, tool.kind.as_deref(), None))
                .map(|tool| tool.path.clone());
            let calls = cx
                .input
                .tool_calls
                .iter()
                .filter(|call| {
                    !policy.allows(&call.name, call.kind.as_deref(), Some(&call.arguments))
                })
                .map(|call| call.path.clone());
            let refused: Vec<TextPath> = defs.chain(calls).collect();
            if refused.is_empty() {
                return Ok(Verdict::Allow);
            }
            match policy.disallowed {
                Disallowed::Rewrite => Ok(Verdict::Modify(GuardrailEdits {
                    drop_tool_calls: refused,
                    ..GuardrailEdits::default()
                })),
                Disallowed::Block => Ok(Verdict::Block(Blocked {
                    guardrail: self.name().to_owned(),
                    reason: "a tool in this request is not permitted".to_owned(),
                    categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                    detection: Some(Detection {
                        categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                        score: None,
                        entities: Vec::new(),
                    }),
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::Forbidden,
                    },
                })),
            }
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { policy(cfg).map(|_| ()) })
    }
}
