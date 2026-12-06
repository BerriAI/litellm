//! `typesafe` (§8.20.10): TypeSafe System One `POST {api_base}/v1/systemone`. Every text (a tool
//! output, when the instance's scan scope is `scan_only_tool_results`) is put to the model as a
//! `noul` question about how relevant it is to the last user message. A score below
//! `relevance_threshold` (default 0.2, the reference implementation's choice) empties the text,
//! which only ever shortens it. The answer must hold a `noul` answer with a score between 0 and
//! 1: a refusal, another answer type or a score outside the range is a failure, never a pass.
//!
//! The call and the answer are from the public API reference (https://docs.typesafe.ai/api/
//! system-one.md, read 2026-11-21). The key goes in `Authorization: Bearer`. The wording of the
//! `instructions` is the gateway's own: the reference requires instructions for a `noul`
//! question and does not give one for relevance. Unverified: the error body, the rate limits,
//! the price (input tokens are billed, output tokens are free as of the reference, nothing is
//! reported in a priced unit, so no metering is declared) and whether TypeSafe's own endpoint
//! can answer a `noul` question with a refusal (only a relay's page says it can).

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, checked_base, json_answer, max_calls, secret, send_json, within_bound,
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

use crate::shrink::{query, shortened};

const API_KEY: &str = "api_key";
const DEFAULT_MODEL: &str = "jev-latest";
const DEFAULT_THRESHOLD: f64 = 0.2;
const INSTRUCTIONS: &str = "How relevant is the tool output to the user's request? \
Answer 1 when it is needed to answer the request and 0 when it is not.";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: Option<String>,
    relevance_threshold: Option<f64>,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    model: String,
    threshold: f64,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let model = wire.model.unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    if model.is_empty() || model.len() > 128 {
        return Err(invalid("model"));
    }
    let threshold = wire.relevance_threshold.unwrap_or(DEFAULT_THRESHOLD);
    if !(0.0..=1.0).contains(&threshold) {
        return Err(invalid("relevance_threshold"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Typesafe.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        model,
        threshold,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

/// The relevance score of an answer, or `None` when it is not a `noul` answer in range.
fn relevance(answer: &Value) -> Option<f64> {
    let item = answer.pointer("/answers/relevance")?;
    if item.get("type")?.as_str()? != "noul" {
        return None;
    }
    let score = item.get("noul")?.as_f64()?;
    (0.0..=1.0).contains(&score).then_some(score)
}

#[derive(Debug, Default)]
pub struct TypesafeDriver;

impl TypesafeDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for TypesafeDriver {
    fn name(&self) -> &'static str {
        "typesafe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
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
            let Some(question) = query(cx.input) else {
                return Ok(Verdict::Allow);
            };
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            within_bound(texts.len(), s.max_calls)?;
            let url = endpoint(&s.base, "/v1/systemone")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let mut emptied: Vec<Option<String>> = Vec::with_capacity(texts.len());
            for text in &texts {
                let body = json!({
                    "model": s.model,
                    "state": { "request": question, "tool_output": text.text },
                    "questions": { "relevance": { "type": "noul", "instructions": INSTRUCTIONS } },
                });
                let headers = vec![(AUTHORIZATION, bearer_header(key)?)];
                let response = send_json(cx.egress, &url, headers, &body).await?;
                let score = relevance(&json_answer(&response)?).ok_or(DriverFailure::Error)?;
                emptied.push((score < s.threshold).then(String::new));
            }
            Ok(shortened(&texts, emptied))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
