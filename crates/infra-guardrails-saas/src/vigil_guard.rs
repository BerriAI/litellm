//! `vigil_guard` (§8.20.10): Vigil Guard `POST {api_base}/v1/guard/analyze` with the key as a
//! bearer token, one call per non-blank text with `source` `user_input` for a request and
//! `model_output` for a response and `mode` `full`. `decision` decides: `ALLOWED` allows,
//! `BLOCKED` blocks the whole call, `SANITIZED` replaces the text with `sanitizedText` (or
//! `outputText`, and a decision without either leaves the text as it was). An answer with any
//! other or no decision is a failure. `api_base` is the account's own and required.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/vigil_guard/vigil_guard.py, read 2026-11-25), which
//! has no vendor page behind it (the PyPI SDK page contradicts its field casing). The reference's
//! metadata allowlist (user, session, tenant ids and similar) is not sent: `metadata` goes out
//! empty. The scan of tool-call arguments in a response is not implemented. Unverified: the
//! answer field names beyond those above, rate limits, and the reference's single retry on 429
//! and 5xx, which is left to the instance's retry policy.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, json_answer, max_calls, secret, send_json, within_bound,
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

use crate::chat::{direction_scope, edits_verdict, replace_at, sent_texts};

const CATEGORY: &str = "vigil_guard";
const API_KEY: &str = "api_key";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    max_calls_per_request: Option<usize>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

#[derive(Debug, Default)]
pub struct VigilGuardDriver;

impl VigilGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for VigilGuardDriver {
    fn name(&self) -> &'static str {
        "vigil_guard"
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
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let sent = sent_texts(&cx.input.texts, true);
            if sent.is_empty() {
                return Ok(Verdict::Allow);
            }
            within_bound(sent.len(), s.max_calls)?;
            let source = direction_scope(cx.input.direction, "user_input", "model_output");
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let auth = bearer_header(key)?;
            let url = endpoint(&s.base, "/v1/guard/analyze")?;
            let mut replacements: Vec<String> =
                cx.input.texts.iter().map(|t| t.text.clone()).collect();
            for (index, text) in sent {
                let body = json!({
                    "text": text,
                    "source": source,
                    "mode": "full",
                    "metadata": {},
                });
                let response =
                    send_json(cx.egress, &url, vec![(AUTHORIZATION, auth.clone())], &body).await?;
                let answer = json_answer(&response)?;
                match answer.get("decision").and_then(Value::as_str) {
                    Some("ALLOWED") => {}
                    Some("BLOCKED") => return Ok(blocked(self.name(), CATEGORY)),
                    Some("SANITIZED") => {
                        if let Some(sanitized) = ["sanitizedText", "outputText"]
                            .iter()
                            .find_map(|k| answer.get(*k).and_then(Value::as_str))
                        {
                            replace_at(&mut replacements, index, sanitized.to_owned())?;
                        }
                    }
                    _ => return Err(DriverFailure::Error),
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
