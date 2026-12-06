//! `airia` (§8.20.10): Airia gateway `POST {api_base}/v1/guardrails/litellm` with the key as a
//! bearer token. Every text of the call goes out positionally in `texts` with `input_type` and a
//! correlation id. `action` decides: `NONE` allows, `BLOCKED` blocks, `GUARDRAIL_INTERVENED`
//! rewrites the texts with the answer's `texts` when it has exactly one per text sent, and blocks
//! when it has not, when it rewrites nothing, or when it answers `structured_messages` (this
//! driver sends none). Any other `action` blocks, as in the reference implementation. The gateway
//! is the account's own, so `api_base` is required.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/airia/airia.py, read 2026-11-25). The `images`,
//! `tools`, `tool_calls` and `model` fields of the reference are sent empty or null because only
//! the texts leave the gateway. Unverified: whether the gateway accepts them empty.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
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

use crate::chat::{correlation_id, direction_scope, edits_verdict, positional_rewrite};

const CATEGORY: &str = "airia";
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
    checked_base(&wire.api_base, wire.allow_insecure_http)
}

#[derive(Debug, Default)]
pub struct AiriaDriver;

impl AiriaDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AiriaDriver {
    fn name(&self) -> &'static str {
        "airia"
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
            if cx.input.texts.iter().all(|t| t.text.is_empty()) {
                return Ok(Verdict::Allow);
            }
            let texts: Vec<&str> = cx.input.texts.iter().map(|t| t.text.as_str()).collect();
            let body = json!({
                "input_type": direction_scope(cx.input.direction, "request", "response"),
                "texts": texts,
                "images": [],
                "structured_messages": [],
                "tools": [],
                "tool_calls": [],
                "model": null,
                "litellm_call_id": correlation_id(cx),
            });
            let url = endpoint(&base, "/v1/guardrails/litellm")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(AUTHORIZATION, bearer_header(key)?)],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            match answer.get("action").and_then(Value::as_str) {
                Some("NONE") => Ok(Verdict::Allow),
                Some("GUARDRAIL_INTERVENED") => intervened(cx, &answer, self.name()),
                Some(_) => Ok(blocked(self.name(), CATEGORY)),
                None => Err(DriverFailure::Error),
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

fn intervened(
    cx: &GuardrailCx<'_>,
    answer: &Value,
    guardrail: &str,
) -> Result<Verdict, DriverFailure> {
    let unmatched = !answer.get("structured_messages").is_none_or(Value::is_null);
    let rewrite = positional_rewrite(answer.get("texts"), &cx.input.texts);
    match rewrite {
        Some(new) if !unmatched => Ok(edits_verdict(cx.mode, CATEGORY, &cx.input.texts, new)),
        _ => Ok(blocked(guardrail, CATEGORY)),
    }
}
