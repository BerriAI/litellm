//! `rubrik` (§8.20.10): Rubrik moderation webhooks with the key as a bearer token. A request is
//! `POST {api_base}/v1/before_prompt/openai/v1` with the conversation as chat messages: an empty
//! JSON object lets it through and a chat completion whose `choices` carry a message blocks it.
//! A response is `POST {api_base}/v1/after_completion/openai/v1` with the response text as one
//! assistant choice: the webhook has no verdict field, it rewrites the text in place, so the
//! driver blocks when the answer's `choices[0].message.content` differs from what was sent and
//! allows when it is the same. An answer that is not a JSON object, a request answer that is
//! neither `{}` nor a chat completion with a message, and a response answer without
//! `choices[0].message` are failures (the reference lets all of these through). A trailing `/v1`
//! of `api_base` is dropped, as in the reference.
//!
//! The wire is from the reference implementation
//! (litellm/integrations/rubrik.py, read 2026-11-25); there is no vendor documentation. The
//! block verdict is inferred from the rewrite, so its reliability is unverified. Tool calls and
//! tool definitions are not sent, so the tool-call moderation of the reference is not done, and
//! neither are the batch logging endpoint, the user id and the correlation key. Unverified: rate
//! limits and the webhook's treatment of an empty `model`.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, json_answer, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::chat::messages;

const CATEGORY: &str = "rubrik";
const API_KEY: &str = "api_key";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    #[serde(default)]
    allow_insecure_http: bool,
}

fn base_of(cfg: &ResolvedGuardrail) -> Result<Url, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let trimmed = wire.api_base.trim_end_matches('/');
    let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
    checked_base(root, wire.allow_insecure_http)
}

fn first_message(answer: &Value) -> Option<&Value> {
    answer.get("choices")?.as_array()?.first()?.get("message")
}

#[derive(Debug, Default)]
pub struct RubrikDriver;

impl RubrikDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for RubrikDriver {
    fn name(&self) -> &'static str {
        "rubrik"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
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
            let (path, body, sent) = match cx.input.direction {
                Direction::Request => {
                    let chat = messages(cx.input, "user");
                    if chat.is_empty() {
                        return Ok(Verdict::Allow);
                    }
                    (
                        "/v1/before_prompt/openai/v1",
                        json!({ "model": "", "messages": chat }),
                        None,
                    )
                }
                Direction::Response => {
                    let content = cx
                        .input
                        .texts
                        .iter()
                        .map(|t| t.text.as_str())
                        .filter(|t| !t.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n");
                    if content.is_empty() {
                        return Ok(Verdict::Allow);
                    }
                    (
                        "/v1/after_completion/openai/v1",
                        json!({
                            "id": "chatcmpl-litellm",
                            "object": "chat.completion",
                            "created": cx.now.as_second(),
                            "model": "",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": content },
                                "finish_reason": "stop",
                            }],
                        }),
                        Some(content),
                    )
                }
            };
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(&base, path)?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(AUTHORIZATION, bearer_header(key)?)],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            let object = answer.as_object().ok_or(DriverFailure::Error)?;
            match sent {
                None if object.is_empty() => Ok(Verdict::Allow),
                None => first_message(&answer)
                    .map(|_| blocked(self.name(), CATEGORY))
                    .ok_or(DriverFailure::Error),
                Some(content) => {
                    let message = first_message(&answer).ok_or(DriverFailure::Error)?;
                    let returned = match message.get("content") {
                        None | Some(Value::Null) => "",
                        Some(Value::String(text)) => text.as_str(),
                        Some(_) => return Err(DriverFailure::Error),
                    };
                    if returned == content {
                        Ok(Verdict::Allow)
                    } else {
                        Ok(blocked(self.name(), CATEGORY))
                    }
                }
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
