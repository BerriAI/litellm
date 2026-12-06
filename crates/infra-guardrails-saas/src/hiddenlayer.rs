//! `hiddenlayer` (§8.20.10): HiddenLayer runtime detection v2, `POST
//! {api_base}/detection/v2/request-evaluations` for a request (the conversation as chat messages)
//! and `POST {api_base}/detection/v2/response-evaluations` for a response (one call per non-empty
//! text, as one assistant choice). The verdict is the `hl-runtime-action` response header: `block`
//! blocks, `alert` flags, `allow` allows and `redact` rewrites the texts with the answer's
//! `messages` (request, one per message sent) or `choices[last].message.content` (response). A
//! missing header, any other value, and a redaction that does not line up are failures, where the
//! reference lets everything but `block` through. The constant headers `hl-runtime-edge-provider`
//! and `hl-runtime-edge-provider-version` are sent, `hl-requester-id` and `hl-project-id` come
//! from the instance (`requester_id`, `project_id`), never from the client's own `hl-*` headers.
//! `api_base` is the runtime's own and required.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/hiddenlayer/hiddenlayer.py, read 2026-11-25). Only
//! `block` is documented publicly as a header value, `allow`, `alert` and `redact` are
//! unverified. The SaaS client-credentials token exchange (`auth_url`, Basic auth) is not
//! implemented: the token endpoint is another origin than the one the egress is bound to. An
//! optional `api_key` is sent as a bearer token to a runtime that wants one. The v1 interactions
//! endpoint is not implemented. Unverified: rate limits.

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, flagged, json_answer, max_calls, secret, send_json,
    within_bound,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::egress::EgressResponse;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::chat::{edits_verdict, messages, replace_at, sent_texts};

const CATEGORY: &str = "hiddenlayer";
const API_KEY: &str = "api_key";
const ID_MAX: usize = 128;
const DEFAULT_REQUESTER: &str = "LiteLLM";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    requester_id: Option<String>,
    project_id: Option<String>,
    max_calls_per_request: Option<usize>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    requester: HeaderValue,
    project: Option<HeaderValue>,
    max_calls: usize,
}

fn header_id(name: &str, value: &str) -> Result<HeaderValue, ConfigError> {
    if value.is_empty() || value.len() > ID_MAX {
        return Err(invalid(name));
    }
    HeaderValue::from_str(value).map_err(|_| invalid(name))
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let project = wire
        .project_id
        .as_deref()
        .map(|id| header_id("project_id", id))
        .transpose()?;
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        requester: header_id(
            "requester_id",
            wire.requester_id.as_deref().unwrap_or(DEFAULT_REQUESTER),
        )?,
        project,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Allow,
    Alert,
    Redact,
    Block,
}

fn action_of(response: &EgressResponse) -> Result<Action, DriverFailure> {
    let value = response
        .headers
        .get("hl-runtime-action")
        .and_then(|v| v.to_str().ok())
        .ok_or(DriverFailure::Error)?;
    match value.to_ascii_lowercase().as_str() {
        "allow" => Ok(Action::Allow),
        "alert" => Ok(Action::Alert),
        "redact" => Ok(Action::Redact),
        "block" => Ok(Action::Block),
        _ => Err(DriverFailure::Error),
    }
}

fn redacted_messages(answer: &Value, sent: usize) -> Option<Vec<String>> {
    let list = answer.get("messages")?.as_array()?;
    if list.len() != sent {
        return None;
    }
    list.iter()
        .map(|m| m.get("content")?.as_str().map(str::to_owned))
        .collect()
}

fn redacted_choice(answer: &Value) -> Option<String> {
    let choices = answer.get("choices")?.as_array()?;
    Some(
        choices
            .last()?
            .get("message")?
            .get("content")?
            .as_str()?
            .to_owned(),
    )
}

#[derive(Debug, Default)]
pub struct HiddenLayerDriver;

impl HiddenLayerDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for HiddenLayerDriver {
    fn name(&self) -> &'static str {
        "hiddenlayer"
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
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let sent = sent_texts(&cx.input.texts, false);
            if sent.is_empty() {
                return Ok(Verdict::Allow);
            }
            let mut headers = vec![
                (
                    HeaderName::from_static("hl-runtime-edge-provider"),
                    HeaderValue::from_static("litellm"),
                ),
                (
                    HeaderName::from_static("hl-runtime-edge-provider-version"),
                    HeaderValue::from_static("2"),
                ),
                (
                    HeaderName::from_static("hl-requester-id"),
                    s.requester.clone(),
                ),
            ];
            if let Some(project) = &s.project {
                headers.push((HeaderName::from_static("hl-project-id"), project.clone()));
            }
            if let Some(key) = secret(cx.cfg, API_KEY) {
                headers.push((AUTHORIZATION, bearer_header(key)?));
            }
            let mut replacements: Vec<String> =
                cx.input.texts.iter().map(|t| t.text.clone()).collect();
            match cx.input.direction {
                Direction::Request => {
                    let chat = messages(cx.input, "user");
                    let body = json!({ "messages": chat, "model": null, "tools": [] });
                    let url = endpoint(&s.base, "/detection/v2/request-evaluations")?;
                    let response = send_json(cx.egress, &url, headers, &body).await?;
                    let answer = json_answer(&response)?;
                    let action = action_of(&response)?;
                    match action {
                        Action::Block => return Ok(blocked(self.name(), CATEGORY)),
                        Action::Allow => return Ok(Verdict::Allow),
                        Action::Alert => return Ok(flagged(CATEGORY)),
                        Action::Redact => {
                            if cx.input.structured_messages.is_some() || chat.len() != sent.len() {
                                return Err(DriverFailure::Error);
                            }
                            let new = redacted_messages(&answer, chat.len())
                                .ok_or(DriverFailure::Error)?;
                            for ((index, _), text) in sent.iter().zip(new) {
                                replace_at(&mut replacements, *index, text)?;
                            }
                        }
                    }
                }
                Direction::Response => {
                    within_bound(sent.len(), s.max_calls)?;
                    let url = endpoint(&s.base, "/detection/v2/response-evaluations")?;
                    let mut alerted = false;
                    for (index, text) in sent {
                        let body = json!({ "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": text },
                            "finish_reason": "stop",
                        }] });
                        let response = send_json(cx.egress, &url, headers.clone(), &body).await?;
                        let answer = json_answer(&response)?;
                        let action = action_of(&response)?;
                        match action {
                            Action::Block => return Ok(blocked(self.name(), CATEGORY)),
                            Action::Allow => {}
                            Action::Alert => alerted = true,
                            Action::Redact => {
                                let choice =
                                    redacted_choice(&answer).ok_or(DriverFailure::Error)?;
                                replace_at(&mut replacements, index, choice)?;
                            }
                        }
                    }
                    if alerted {
                        return Ok(
                            match edits_verdict(cx.mode, CATEGORY, &cx.input.texts, replacements) {
                                Verdict::Allow => flagged(CATEGORY),
                                redacted => redacted,
                            },
                        );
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
