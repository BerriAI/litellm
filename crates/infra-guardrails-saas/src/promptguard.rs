//! `promptguard` (§8.20.10): PromptGuard `POST {api_base}/api/v1/guard`. The conversation goes
//! out with `direction` `input` (a request) or `output` (a response) and the vendor decides:
//! `block` blocks, `allow` allows (a finding the vendor flagged but did not enforce is a Flag),
//! `redact` rewrites the texts with `redacted_messages` when the redacted messages line up with
//! the texts that were sent one to one and is a failure otherwise. An `allow` that comes with
//! `unscanned` content or `unavailable` detectors is no proof the content was clean, so it is a
//! failure, never an allow. A missing or unknown `decision` is a failure.
//!
//! The call and the answer are from the public API reference
//! (https://docs.promptguard.co/api-reference/guard, read 2026-11-21). The key goes in
//! `X-API-Key`. Images are not sent (the reference takes them as `media`, which the driver does
//! not build). Unverified: the request rate limit and retry guidance, and billing (the answer
//! reports `requests_counted` and `billed_tokens` but says tokens are not yet charged, so no
//! metering is declared).

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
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

use crate::chat::messages;

const CATEGORY: &str = "promptguard";
const KEY_HEADER: &str = "x-api-key";
const API_KEY: &str = "api_key";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

fn base_of(cfg: &ResolvedGuardrail) -> Result<Url, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Promptguard.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    checked_base(raw, wire.allow_insecure_http)
}

fn non_empty(answer: &Value, key: &str) -> bool {
    answer
        .get(key)
        .and_then(Value::as_array)
        .is_some_and(|list| !list.is_empty())
}

/// The redacted text of every sent message, or `None` when they cannot be matched to the texts.
fn redacted(answer: &Value, sent: usize, texts: &[&TextRef]) -> Option<Vec<String>> {
    let list = answer.get("redacted_messages")?.as_array()?;
    if list.len() != sent || sent != texts.len() {
        return None;
    }
    list.iter()
        .map(|m| m.get("content")?.as_str().map(str::to_owned))
        .collect()
}

#[derive(Debug, Default)]
pub struct PromptGuardDriver;

impl PromptGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for PromptGuardDriver {
    fn name(&self) -> &'static str {
        "promptguard"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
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
            let base = base_of(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let direction = match cx.input.direction {
                Direction::Request => "input",
                Direction::Response => "output",
            };
            let sent = chat.len();
            let body = json!({ "messages": chat, "direction": direction });
            let url = endpoint(&base, "/api/v1/guard")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let answer = json_answer(&response)?;
            let decision = answer
                .get("decision")
                .and_then(Value::as_str)
                .ok_or(DriverFailure::Error)?;
            match decision {
                "block" => Ok(blocked(self.name(), CATEGORY)),
                "allow" if non_empty(&answer, "unscanned") || non_empty(&answer, "unavailable") => {
                    Err(DriverFailure::Error)
                }
                "allow" if answer.get("flagged").and_then(Value::as_bool) == Some(true) => {
                    Ok(flagged(CATEGORY))
                }
                "allow" => Ok(Verdict::Allow),
                "redact" => {
                    let texts: Vec<&TextRef> = cx
                        .input
                        .texts
                        .iter()
                        .filter(|t| !t.text.is_empty())
                        .collect();
                    let out = redacted(&answer, sent, &texts).ok_or(DriverFailure::Error)?;
                    if !matches!(cx.mode, Mode::PreCall | Mode::PostCall) {
                        return Ok(flagged(CATEGORY));
                    }
                    let edits: Vec<TextEdit> = texts
                        .iter()
                        .zip(out)
                        .filter(|(text, new)| text.text != *new)
                        .map(|(text, new)| TextEdit {
                            path: text.path.clone(),
                            span: None,
                            replacement: new,
                        })
                        .collect();
                    if edits.is_empty() {
                        return Ok(Verdict::Allow);
                    }
                    Ok(Verdict::Modify(GuardrailEdits {
                        texts: edits,
                        ..GuardrailEdits::default()
                    }))
                }
                _ => Err(DriverFailure::Error),
            }
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { base_of(cfg).map(|_| ()) })
    }
}
