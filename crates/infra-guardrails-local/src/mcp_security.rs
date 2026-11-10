//! `mcp_security` (§8.20.11): every MCP server a request's tool definitions refer to has to be
//! one the operator registered. The label is compared exactly as the request wrote it against
//! the registered labels, which are themselves refused at configuration when they carry
//! surrounding whitespace or control characters, so case, whitespace, zero-width and prefix
//! variants of a label never count as the registered one. A tool of an MCP type that names no
//! server, and a tool that declares no type at all, cannot be told apart from an unregistered
//! reference, so both count as violations (the check fails closed).

use std::collections::BTreeSet;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount, Verdict,
};
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

use crate::config::{invalid, parse};

const CATEGORY: &str = "mcp_security";
const MAX_SERVERS: usize = 1024;
const MAX_LABEL_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Violation {
    Block,
    Alert,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    #[serde(default)]
    registered_servers: Vec<String>,
    on_violation: Option<Violation>,
}

struct Settings {
    registered: BTreeSet<String>,
    on_violation: Violation,
}

fn canonical(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= MAX_LABEL_BYTES
        && label.trim() == label
        && label.chars().all(|c| c.is_ascii_graphic())
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Wire = parse(cfg)?;
    if wire.registered_servers.len() > MAX_SERVERS {
        return Err(invalid("registered_servers"));
    }
    let mut registered = BTreeSet::new();
    for (index, label) in wire.registered_servers.into_iter().enumerate() {
        if !canonical(&label) || !registered.insert(label) {
            return Err(invalid(&format!("registered_servers.{index}")));
        }
    }
    Ok(Settings {
        registered,
        on_violation: wire.on_violation.unwrap_or(Violation::Block),
    })
}

fn names_mcp(kind: &str) -> bool {
    kind.to_ascii_lowercase().contains("mcp")
}

#[derive(Debug, Default)]
pub struct McpSecurityDriver;

impl McpSecurityDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for McpSecurityDriver {
    fn name(&self) -> &'static str {
        "mcp_security"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let settings = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let violations = cx
                .input
                .tools
                .iter()
                .filter(|tool| match tool.kind.as_deref() {
                    None => true,
                    Some(kind) if names_mcp(kind) => tool
                        .server
                        .as_deref()
                        .is_none_or(|server| !settings.registered.contains(server)),
                    Some(_) => false,
                })
                .count();
            if violations == 0 {
                return Ok(Verdict::Allow);
            }
            let report = Detection {
                categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                score: None,
                entities: DetectionLabel::new("unregistered_server")
                    .ok()
                    .map(|entity_type| EntityCount {
                        entity_type,
                        count: u32::try_from(violations).unwrap_or(u32::MAX),
                    })
                    .into_iter()
                    .collect(),
            };
            match settings.on_violation {
                Violation::Alert => Ok(Verdict::Flag(report)),
                Violation::Block => Ok(Verdict::Block(Blocked {
                    guardrail: self.name().to_owned(),
                    reason: "a tool refers to an MCP server that is not registered".to_owned(),
                    categories: report.categories.clone(),
                    detection: Some(report),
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
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
