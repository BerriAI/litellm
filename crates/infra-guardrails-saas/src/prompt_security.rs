//! `prompt_security` (§8.20.10): Prompt Security `POST {api_base}/api/protect` with the key in
//! the `APP-ID` header. A request sends its non-empty texts as user `messages` in one call and
//! reads `result.prompt`, a response sends each non-empty text as `response` in its own call and
//! reads `result.response`. The side's `action` decides: `allow` allows, `block` blocks, `modify`
//! rewrites (`modified_messages[].content` one per message sent, or `modified_text`) and is a
//! failure when the rewrite does not line up. An answer without the side's object or with any
//! other action is a failure, where the reference lets it through. `api_base` is the account's
//! own and required.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/prompt_security/prompt_security.py, read
//! 2026-11-25). The two public integrations disagree on the answer shape (`result.prompt.action`
//! against `is_blocked`), and the `action` values other than `block` and `modify` are not
//! documented anywhere read, so only `allow` is accepted as a pass. The reference's key alias
//! header, tool-result scan and file and image sanitization are not implemented. Unverified:
//! rate limits and the full set of actions.

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, json_answer, max_calls, secret, send_json, within_bound,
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

use crate::chat::{edits_verdict, replace_at, sent_texts};

const CATEGORY: &str = "prompt_security";
const API_KEY: &str = "api_key";
const KEY_HEADER: &str = "app-id";
const TEXT_MAX: usize = 4096;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    user: Option<String>,
    system_prompt: Option<String>,
    max_calls_per_request: Option<usize>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    user: Option<String>,
    system_prompt: Option<String>,
    max_calls: usize,
}

fn bounded(name: &str, value: Option<String>) -> Result<Option<String>, ConfigError> {
    match value {
        Some(v) if v.len() > TEXT_MAX => Err(invalid(name)),
        other => Ok(other),
    }
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        user: bounded("user", wire.user)?,
        system_prompt: bounded("system_prompt", wire.system_prompt)?,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

enum Side<'a> {
    Block,
    Allow,
    Modify(&'a Value),
}

fn side<'a>(answer: &'a Value, name: &str) -> Result<Side<'a>, DriverFailure> {
    let side = answer
        .get("result")
        .and_then(|r| r.get(name))
        .filter(|s| s.is_object())
        .ok_or(DriverFailure::Error)?;
    match side.get("action").and_then(Value::as_str) {
        Some("allow") => Ok(Side::Allow),
        Some("block") => Ok(Side::Block),
        Some("modify") => Ok(Side::Modify(side)),
        _ => Err(DriverFailure::Error),
    }
}

#[derive(Debug, Default)]
pub struct PromptSecurityDriver;

impl PromptSecurityDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for PromptSecurityDriver {
    fn name(&self) -> &'static str {
        "prompt_security"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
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
            let sent = sent_texts(&cx.input.texts, false);
            if sent.is_empty() {
                return Ok(Verdict::Allow);
            }
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(&s.base, "/api/protect")?;
            let headers = || -> Result<Vec<_>, DriverFailure> {
                Ok(vec![(
                    HeaderName::from_static(KEY_HEADER),
                    secret_header_value(key)?,
                )])
            };
            let mut replacements: Vec<String> =
                cx.input.texts.iter().map(|t| t.text.clone()).collect();
            match cx.input.direction {
                Direction::Request => {
                    let messages: Vec<Value> = sent
                        .iter()
                        .map(|(_, text)| json!({ "role": "user", "content": text }))
                        .collect();
                    let body = json!({
                        "messages": messages,
                        "user": s.user,
                        "system_prompt": s.system_prompt,
                    });
                    let response = send_json(cx.egress, &url, headers()?, &body).await?;
                    let answer = json_answer(&response)?;
                    match side(&answer, "prompt")? {
                        Side::Allow => return Ok(Verdict::Allow),
                        Side::Block => return Ok(blocked(self.name(), CATEGORY)),
                        Side::Modify(prompt) => {
                            let modified = prompt
                                .get("modified_messages")
                                .and_then(Value::as_array)
                                .filter(|m| m.len() == sent.len())
                                .ok_or(DriverFailure::Error)?;
                            for ((index, _), message) in sent.iter().zip(modified) {
                                let content = message
                                    .get("content")
                                    .and_then(Value::as_str)
                                    .ok_or(DriverFailure::Error)?;
                                replace_at(&mut replacements, *index, content.to_owned())?;
                            }
                        }
                    }
                }
                Direction::Response => {
                    within_bound(sent.len(), s.max_calls)?;
                    for (index, text) in sent {
                        let body = json!({
                            "response": text,
                            "user": s.user,
                            "system_prompt": s.system_prompt,
                        });
                        let response = send_json(cx.egress, &url, headers()?, &body).await?;
                        let answer = json_answer(&response)?;
                        match side(&answer, "response")? {
                            Side::Allow => {}
                            Side::Block => return Ok(blocked(self.name(), CATEGORY)),
                            Side::Modify(verdict) => {
                                let modified = verdict
                                    .get("modified_text")
                                    .and_then(Value::as_str)
                                    .ok_or(DriverFailure::Error)?;
                                replace_at(&mut replacements, index, modified.to_owned())?;
                            }
                        }
                    }
                }
            }
            Ok(edits_verdict(
                cx.mode,
                CATEGORY,
                &cx.input.texts,
                replacements,
            ))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
