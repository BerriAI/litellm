//! `lasso` (§8.20.10): Lasso Security gateway `POST {api_base}/classify`, or `/classifix` when
//! the instance sets `mask`. The key goes in `lasso-api-key`, the instance's `user_id` in
//! `lasso-user-id` when set, and a correlation id in `lasso-conversation-id` and `sessionId`. The
//! conversation goes out as chat messages with `messageType` `PROMPT` for a request and
//! `COMPLETION` for a response. `violations_detected` decides: false allows. When true, a finding
//! whose `action` is `BLOCK` blocks, and a finding with `AUTO_MASKING` or `WARN` only flags (or,
//! with `mask` on a rewritable call, rewrites the texts with the answer's masked `messages`, one
//! per message sent, a failure when they do not line up). A finding with any other action, an
//! answer without a boolean `violations_detected`, and a `findings` value that is not an object
//! are failures: the reference lets those through.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/lasso/lasso.py, read 2026-11-25); the vendor
//! documentation is behind a login. Tool definitions, tool-use and tool-result blocks are not
//! sent or masked: only texts leave the gateway. Unverified: rate limits, the full set of
//! finding actions, and whether the service accepts a call without tool definitions.

use futures_util::future::BoxFuture;
use http::header::{HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, flagged, json_answer, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::{endpoint, secret_header_value};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::chat::{correlation_id, direction_scope, edits_verdict, messages};

const CATEGORY: &str = "lasso";
const API_KEY: &str = "api_key";
const ID_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    user_id: Option<String>,
    #[serde(default)]
    mask: bool,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    user_id: Option<HeaderValue>,
    mask: bool,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let user_id = wire
        .user_id
        .map(|v| {
            if v.is_empty() || v.len() > ID_MAX {
                return Err(invalid("user_id"));
            }
            HeaderValue::from_str(&v).map_err(|_| invalid("user_id"))
        })
        .transpose()?;
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Lasso.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        user_id,
        mask: wire.mask,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum Findings {
    Block,
    NonBlocking,
}

fn findings(answer: &Value) -> Result<Findings, DriverFailure> {
    let map = match answer.get("findings") {
        None | Some(Value::Null) => return Ok(Findings::NonBlocking),
        Some(Value::Object(map)) => map,
        Some(_) => return Err(DriverFailure::Error),
    };
    let mut blocking = false;
    for list in map.values() {
        let list = list.as_array().ok_or(DriverFailure::Error)?;
        for finding in list {
            match finding.get("action").and_then(Value::as_str) {
                Some("BLOCK") => blocking = true,
                Some("AUTO_MASKING" | "WARN") => {}
                _ => return Err(DriverFailure::Error),
            }
        }
    }
    Ok(if blocking {
        Findings::Block
    } else {
        Findings::NonBlocking
    })
}

fn masked(answer: &Value, sent: usize) -> Option<Vec<String>> {
    let list = answer.get("messages")?.as_array()?;
    if list.len() != sent {
        return None;
    }
    list.iter()
        .map(|m| m.get("content")?.as_str().map(str::to_owned))
        .collect()
}

#[derive(Debug, Default)]
pub struct LassoDriver;

impl LassoDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for LassoDriver {
    fn name(&self) -> &'static str {
        "lasso"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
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
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let texts: Vec<_> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .cloned()
                .collect();
            let session = correlation_id(cx);
            let body = json!({
                "messages": chat,
                "messageType": direction_scope(cx.input.direction, "PROMPT", "COMPLETION"),
                "source": { "type": "litellm" },
                "sessionId": session,
            });
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let mut headers = vec![
                (
                    HeaderName::from_static("lasso-api-key"),
                    secret_header_value(key)?,
                ),
                (
                    HeaderName::from_static("lasso-conversation-id"),
                    HeaderValue::from_str(&session).map_err(|_| DriverFailure::Error)?,
                ),
            ];
            if let Some(user) = s.user_id {
                headers.push((HeaderName::from_static("lasso-user-id"), user));
            }
            let path = if s.mask { "/classifix" } else { "/classify" };
            let url = endpoint(&s.base, path)?;
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let answer = json_answer(&response)?;
            match answer.get("violations_detected").and_then(Value::as_bool) {
                Some(false) => Ok(Verdict::Allow),
                Some(true) => match findings(&answer)? {
                    Findings::Block => Ok(blocked(self.name(), CATEGORY)),
                    Findings::NonBlocking
                        if s.mask && answer.get("messages").is_some_and(|m| !m.is_null()) =>
                    {
                        if cx.input.structured_messages.is_some() || chat.len() != texts.len() {
                            return Err(DriverFailure::Error);
                        }
                        let new = masked(&answer, chat.len()).ok_or(DriverFailure::Error)?;
                        Ok(edits_verdict(cx.mode, CATEGORY, &texts, new))
                    }
                    Findings::NonBlocking => Ok(flagged(CATEGORY)),
                },
                None => Err(DriverFailure::Error),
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
