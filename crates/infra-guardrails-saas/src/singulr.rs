//! `singulr` (§8.20.10): Singulr gateway `POST {api_base}/api/v1/ai-gateway/litellm-v2`. The
//! key goes in `X-Singulr-Gateway-Token`, the instance's `application_id` and `guardrail_id` in
//! `X-Singulr-Enforcement-Entity-Id` and `X-Singulr-Guardrail-Id` when set. A request is sent as
//! chat messages with `guardrail_scope` `request`, a response as one assistant message with
//! `guardrail_scope` `response`. `should_block: true` blocks. An answer without a boolean
//! `should_block` is a failure, never an allow (the reference defaults it to false). `api_base`
//! is required and must be `https` unless the instance allows plain http: the reference's
//! localhost default and localhost exemption are not carried over.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/singulr/singulr.py and
//! litellm/types/proxy/guardrails/guardrail_hooks/singulr.py, read 2026-11-25), which has no
//! public vendor page behind it. The reference's identity metadata, the request messages sent
//! along with a response, and the MCP scopes are not sent. Unverified: rate limits, and whether
//! the service accepts the response payload without the originating messages.

use futures_util::future::BoxFuture;
use http::header::{HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, json_answer, secret, send_json,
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

const CATEGORY: &str = "singulr";
const API_KEY: &str = "api_key";
const ID_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    application_id: Option<String>,
    guardrail_id: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    application_id: Option<HeaderValue>,
    guardrail_id: Option<HeaderValue>,
}

fn header_id(name: &str, value: Option<String>) -> Result<Option<HeaderValue>, ConfigError> {
    value
        .map(|v| {
            if v.is_empty() || v.len() > ID_MAX {
                return Err(invalid(name));
            }
            HeaderValue::from_str(&v).map_err(|_| invalid(name))
        })
        .transpose()
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        application_id: header_id("application_id", wire.application_id)?,
        guardrail_id: header_id("guardrail_id", wire.guardrail_id)?,
    })
}

#[derive(Debug, Default)]
pub struct SingulrDriver;

impl SingulrDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for SingulrDriver {
    fn name(&self) -> &'static str {
        "singulr"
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
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let body = match cx.input.direction {
                Direction::Request => json!({ "guardrail_scope": "request", "messages": chat }),
                Direction::Response => {
                    let content: Vec<&str> = cx
                        .input
                        .texts
                        .iter()
                        .map(|t| t.text.as_str())
                        .filter(|t| !t.is_empty())
                        .collect();
                    json!({
                        "guardrail_scope": "response",
                        "response": { "role": "assistant", "content": content.join("\n") },
                    })
                }
            };
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let mut headers = vec![(
                HeaderName::from_static("x-singulr-gateway-token"),
                secret_header_value(key)?,
            )];
            if let Some(id) = s.application_id {
                headers.push((
                    HeaderName::from_static("x-singulr-enforcement-entity-id"),
                    id,
                ));
            }
            if let Some(id) = s.guardrail_id {
                headers.push((HeaderName::from_static("x-singulr-guardrail-id"), id));
            }
            let url = endpoint(&s.base, "/api/v1/ai-gateway/litellm-v2")?;
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let answer = json_answer(&response)?;
            match answer.get("should_block").and_then(Value::as_bool) {
                Some(false) => Ok(Verdict::Allow),
                Some(true) => Ok(blocked(self.name(), CATEGORY)),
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
