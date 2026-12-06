//! `conduct` (§8.20.10): the Conduct Guard gateway, MCP JSON-RPC 2.0 over HTTP. One stateless
//! `tools/call` is sent to `POST {api_base}/mcp` (no `initialize` handshake): `guard_check_prompt`
//! with the last user message of a request, `guard_check` with the tool name and arguments of an
//! MCP call. A response is not checked. The verdict is the text of the first text item of
//! `result.content`, read by its prefix: `ok` allows, `BLOCKED` and `PENDING approval` block,
//! `WARNING` and `advisory` flag. A leading `[ws:...]` tag is dropped and a `[rule:...]` marker
//! names the rule.
//!
//! The wire is taken from the source of the vendor's `conduct-litellm-guard` client (0.2.x, read
//! 2026-11-21, see `tests/test_suite/fixtures/guardrails/conduct/SOURCE.toml`), not run. The
//! contract is stricter than that client: a body that is not JSON, a JSON-RPC `error`,
//! `result.isError`, a missing or empty `result.content`, no text item, an empty text and a
//! verdict word nobody knows are all envelope failures and none of them is an allow (the client
//! read a non-JSON body as an empty text, which parsed as `ok`). An envelope failure is
//! `Unreachable`, so the instance's `on_unreachable` (fail closed by default) decides. A 401 or
//! 403 is `ForcedClosed`: the credential is wrong and no setting turns that into an allow.
//!
//! Unverified: the `[ws:...]` tag syntax, whether the gateway ever answers with an event stream
//! (the request sends the `Accept` header the MCP specification requires, but only a plain JSON
//! answer is read), the status for rate limits, and billing (a block spends no upstream tokens,
//! nothing is reported).

use futures_util::future::BoxFuture;
use http::header::{ACCEPT, AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, McpPayload, RequestFacts, Role,
};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Verdict,
};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{bearer_header, checked_base, secret, send_json};
use litellm_infra_guardrails_core::vendor_http::{MAX_RESPONSE_BYTES, endpoint};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

const CATEGORY: &str = "conduct";
const AGENT_TOKEN: &str = "agent_token";
const SESSION_HEADER: &str = "x-conduct-session-id";
const WORKSPACE_HEADER: &str = "x-workspace-id";
const SESSION_KEYS: [&str; 3] = ["trace_id", "X-Conduct-Session-Id", "conduct_session_id"];
const SESSION_SEED_CHARS: usize = 512;
const WORKSPACE_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    workspace_id: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    workspace: Option<HeaderValue>,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, AGENT_TOKEN).is_none() || cfg.secrets.keys().any(|key| key != AGENT_TOKEN) {
        return Err(invalid("secrets.agent_token"));
    }
    let workspace = match &wire.workspace_id {
        Some(id) if !id.is_empty() && id.len() <= WORKSPACE_MAX => {
            Some(HeaderValue::from_str(id).map_err(|_| invalid("workspace_id"))?)
        }
        Some(_) => return Err(invalid("workspace_id")),
        None => None,
    };
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Conduct.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        workspace,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum Word {
    Allow,
    Block,
    Flag,
}

/// The verdict word of a text and the rule it names. `None` for a text that starts with no
/// word the vendor documents, an empty text included.
fn parse_verdict(text: &str) -> Option<(Word, Option<String>)> {
    let trimmed = text.trim_start();
    let body = match trimmed.strip_prefix("[ws:") {
        Some(rest) => rest.split_once(']').map(|(_, after)| after.trim_start())?,
        None => trimmed,
    };
    let starts = |prefix: &str| {
        body.get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
    };
    let word = if starts("ok") {
        Word::Allow
    } else if starts("BLOCKED") || starts("PENDING approval") {
        Word::Block
    } else if starts("WARNING") || starts("advisory") {
        Word::Flag
    } else {
        return None;
    };
    let rule = text
        .split_once("[rule:")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map(|(id, _)| id.trim().to_owned())
        .filter(|id| !id.is_empty());
    Some((word, rule))
}

/// The text of the first text item of `result.content`, or `None` for any envelope that is not a
/// plain successful JSON-RPC result.
fn envelope_text(answer: &Value) -> Option<&str> {
    if answer.get("error").is_some() {
        return None;
    }
    let result = answer.get("result")?;
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    result
        .get("content")?
        .as_array()?
        .iter()
        .find(|item| item.get("type").and_then(Value::as_str) == Some("text"))?
        .get("text")?
        .as_str()
}

fn hex16(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The session the check belongs to: a key the request names, else a digest of who asked and the
/// first thing that was asked, so the same conversation keeps one session.
fn session_id(facts: &RequestFacts, input: &GuardrailInput) -> String {
    if let Some(named) = SESSION_KEYS.iter().find_map(|key| facts.metadata.get(*key)) {
        return named.clone();
    }
    let who = facts
        .end_user
        .clone()
        .or_else(|| facts.key.map(|key| key.to_string()))
        .unwrap_or_default();
    let first: String = input
        .structured_messages
        .as_deref()
        .and_then(|messages| messages.iter().find(|m| m.role == Role::User))
        .map(|m| m.text.chars().take(SESSION_SEED_CHARS).collect())
        .unwrap_or_default();
    let mut digest = Sha256::new();
    digest.update(who.as_bytes());
    digest.update(first.as_bytes());
    format!("litellm-{}", hex16(&digest.finalize()))
}

/// The tool call of a check: the prompt tool for a request, the action tool for an MCP call.
fn tool_call(input: &GuardrailInput, facts: &RequestFacts) -> Option<Value> {
    if let Some(call) = &input.mcp {
        let arguments = match &call.payload {
            McpPayload::Arguments(value) => value.clone(),
            McpPayload::Result(_) => return None,
        };
        return Some(json!({
            "name": "guard_check",
            "arguments": { "tool_name": call.tool, "tool_input": arguments },
        }));
    }
    let prompt = input
        .structured_messages
        .as_deref()
        .and_then(|messages| {
            messages
                .iter()
                .rev()
                .find(|m| m.role == Role::User && !m.text.is_empty())
                .map(|m| m.text.clone())
        })
        .or_else(|| {
            input
                .texts
                .iter()
                .rev()
                .find(|t| !t.text.is_empty())
                .map(|t| t.text.clone())
        })?;
    let mut arguments = json!({ "prompt": prompt });
    if let (Some(model), Some(map)) = (&facts.model, arguments.as_object_mut()) {
        map.insert("model".to_owned(), json!(model));
    }
    Some(json!({ "name": "guard_check_prompt", "arguments": arguments }))
}

#[derive(Debug, Default)]
pub struct ConductDriver;

impl ConductDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for ConductDriver {
    fn name(&self) -> &'static str {
        "conduct"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PreMcpCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    /// The vendor's charge is the operator's, under its own contract or deployment (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::OperatorBorne)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            if cx.input.direction == Direction::Response {
                return Ok(Verdict::Allow);
            }
            let Some(call) = tool_call(cx.input, cx.request) else {
                return Ok(Verdict::Allow);
            };
            let body = json!({
                "jsonrpc": "2.0",
                "id": format!("{}-{}", cx.cfg.id, cx.now.as_nanosecond()),
                "method": "tools/call",
                "params": call,
            });
            let token = secret(cx.cfg, AGENT_TOKEN).ok_or(DriverFailure::Error)?;
            let mut headers: Vec<(HeaderName, HeaderValue)> = vec![
                (AUTHORIZATION, bearer_header(token)?),
                (
                    ACCEPT,
                    HeaderValue::from_static("application/json, text/event-stream"),
                ),
                (
                    HeaderName::from_static(SESSION_HEADER),
                    HeaderValue::from_str(&session_id(cx.request, cx.input))
                        .map_err(|_| DriverFailure::Error)?,
                ),
            ];
            if let Some(workspace) = &s.workspace {
                headers.push((HeaderName::from_static(WORKSPACE_HEADER), workspace.clone()));
            }
            let url = endpoint(&s.base, "/mcp")?;
            let response = send_json(cx.egress, &url, headers, &body).await?;
            match response.status {
                401 | 403 => return Err(DriverFailure::ForcedClosed),
                200..=299 => {}
                502..=504 => return Err(DriverFailure::Unreachable),
                _ => return Err(DriverFailure::Error),
            }
            if response.body.len() > MAX_RESPONSE_BYTES {
                return Err(DriverFailure::Unreachable);
            }
            let answer: Value =
                serde_json::from_slice(&response.body).map_err(|_| DriverFailure::Unreachable)?;
            let text = envelope_text(&answer).ok_or(DriverFailure::Unreachable)?;
            let (word, rule) = parse_verdict(text).ok_or(DriverFailure::Unreachable)?;
            let report = Detection {
                categories: rule
                    .as_deref()
                    .and_then(|id| DetectionLabel::new(id).ok())
                    .or_else(|| DetectionLabel::new(CATEGORY).ok())
                    .into_iter()
                    .collect(),
                score: None,
                entities: Vec::new(),
            };
            Ok(match word {
                Word::Allow => Verdict::Allow,
                Word::Flag => Verdict::Flag(report),
                Word::Block => Verdict::Block(Blocked {
                    guardrail: self.name().to_owned(),
                    reason: "the request was blocked by the Conduct policy".to_owned(),
                    categories: report.categories.clone(),
                    detection: Some(report),
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }),
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
