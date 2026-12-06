//! `mcp_security` (§8.20.11): every MCP server a request's tool definitions refer to has to be
//! one the operator registered. A registered server is its label together with its location (a
//! normalised URL, a connector id, or both), the identity of `mcp_servers` in design §8.10. The
//! label is compared exactly as the request wrote it, so case, whitespace, zero-width and prefix
//! variants never count as the registered one, and a request that names a registered label while
//! pointing `server_url`, `connector_id` or `mcp_servers[].url` somewhere else is a violation. A
//! tool that names no location refers to its server by label only, which is how an Anthropic
//! `mcp_toolset` points at an `mcp_servers` entry that is checked on its own. A tool of an MCP
//! type that names no server, and a tool that declares no type at all, cannot be told apart from
//! an unregistered reference, so both count as violations (the check fails closed).

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::ToolDef;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount, Verdict,
};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use url::Url;

use litellm_infra_guardrails_core::config::{invalid, parse};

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
    registered_servers: Vec<ServerWire>,
    on_violation: Option<Violation>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ServerWire {
    label: String,
    url: Option<String>,
    connector_id: Option<String>,
}

struct Server {
    url: Option<String>,
    connector_id: Option<String>,
}

struct Settings {
    registered: BTreeMap<String, Server>,
    on_violation: Violation,
}

fn canonical(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= MAX_LABEL_BYTES
        && label.trim() == label
        && label.chars().all(|c| c.is_ascii_graphic())
}

fn identity(location: &str) -> Option<String> {
    match Url::parse(location) {
        Ok(url) => {
            let web = matches!(url.scheme(), "http" | "https") && url.host_str().is_some();
            let bare = url.username().is_empty() && url.password().is_none();
            (web && bare && url.fragment().is_none()).then(|| url.to_string())
        }
        Err(_) => canonical(location).then(|| location.to_owned()),
    }
}

fn registered_server(wire: ServerWire) -> Option<(String, Server)> {
    if !canonical(&wire.label) || (wire.url.is_none() && wire.connector_id.is_none()) {
        return None;
    }
    let url = match wire.url {
        Some(location) => Some(identity(&location)?),
        None => None,
    };
    if wire
        .connector_id
        .as_deref()
        .is_some_and(|id| !canonical(id))
    {
        return None;
    }
    Some((
        wire.label,
        Server {
            url,
            connector_id: wire.connector_id,
        },
    ))
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Wire = parse(cfg)?;
    if wire.registered_servers.len() > MAX_SERVERS {
        return Err(invalid("registered_servers"));
    }
    let mut registered = BTreeMap::new();
    for (index, entry) in wire.registered_servers.into_iter().enumerate() {
        let refused = || invalid(&format!("registered_servers.{index}"));
        let (label, server) = registered_server(entry).ok_or_else(refused)?;
        if registered.insert(label, server).is_some() {
            return Err(refused());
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

fn at_registered_location(tool: &ToolDef, server: &Server) -> bool {
    let url_ok = tool.url.as_deref().is_none_or(|url| {
        identity(url).is_some_and(|found| server.url.as_deref() == Some(found.as_str()))
    });
    let connector_ok = tool
        .connector_id
        .as_deref()
        .is_none_or(|id| server.connector_id.as_deref() == Some(id));
    url_ok && connector_ok
}

fn violates(tool: &ToolDef, settings: &Settings) -> bool {
    match tool.kind.as_deref() {
        None => true,
        Some(kind) if names_mcp(kind) => tool
            .server
            .as_deref()
            .and_then(|label| settings.registered.get(label))
            .is_none_or(|server| !at_registered_location(tool, server)),
        Some(_) => false,
    }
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

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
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
                .filter(|tool| violates(tool, &settings))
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
