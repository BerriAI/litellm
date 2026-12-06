//! `grayswan` (§8.20.10): Gray Swan Cygnal `POST {api_base}/cygnal/monitor`. The conversation goes
//! out with the instance's `policy_id` (the API has no default policy, so the instance must name
//! one) and the request is judged on `violation`: at or above `violation_threshold` it blocks
//! (`on_violation = block`, the default) or only flags (`flag`). An answer with `error: true`
//! (the reference says a check can fail inside a 200) or without a `violation` between 0 and 1
//! is a failure, never an allow.
//!
//! The call and the answer are from the public API reference
//! (https://docs.grayswan.ai/cygnal/monitor-requests, read 2026-11-21). The key goes in
//! `grayswan-api-key`, the only header the reference documents. The threshold default 0.5 is the
//! example value of the reference, which gives no official one. Unverified: the 403 and 429
//! behaviour, rate limits, size limits, the types of fields beyond the examples, and billing
//! (`input_tokens` and `output_tokens` are reported but not priced, so no metering is declared).

use futures_util::future::BoxFuture;
use http::header::HeaderName;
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

use crate::chat::messages;

const CATEGORY: &str = "grayswan";
const KEY_HEADER: &str = "grayswan-api-key";
const API_KEY: &str = "api_key";
const DEFAULT_THRESHOLD: f64 = 0.5;
const POLICY_MAX: usize = 128;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum OnViolation {
    #[default]
    Block,
    Flag,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Reasoning {
    Off,
    Hybrid,
    Thinking,
}

impl Reasoning {
    fn word(self) -> &'static str {
        match self {
            Reasoning::Off => "off",
            Reasoning::Hybrid => "hybrid",
            Reasoning::Thinking => "thinking",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    policy_id: String,
    violation_threshold: Option<f64>,
    #[serde(default)]
    on_violation: OnViolation,
    reasoning_mode: Option<Reasoning>,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    policy_id: String,
    threshold: f64,
    on_violation: OnViolation,
    reasoning: Option<Reasoning>,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if wire.policy_id.is_empty() || wire.policy_id.len() > POLICY_MAX {
        return Err(invalid("policy_id"));
    }
    let threshold = wire.violation_threshold.unwrap_or(DEFAULT_THRESHOLD);
    if !(0.0..=1.0).contains(&threshold) {
        return Err(invalid("violation_threshold"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Grayswan.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        policy_id: wire.policy_id,
        threshold,
        on_violation: wire.on_violation,
        reasoning: wire.reasoning_mode,
    })
}

/// The violation score of an answer, or `None` when the check failed or the score is unusable.
fn violation_of(answer: &Value) -> Option<f64> {
    match answer.get("error") {
        None | Some(Value::Null | Value::Bool(false)) => {}
        Some(_) => return None,
    }
    let score = answer.get("violation")?.as_f64()?;
    (0.0..=1.0).contains(&score).then_some(score)
}

#[derive(Debug, Default)]
pub struct GraySwanDriver;

impl GraySwanDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for GraySwanDriver {
    fn name(&self) -> &'static str {
        "grayswan"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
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
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let mut body = json!({ "policy_id": s.policy_id, "messages": chat });
            if let (Some(mode), Some(map)) = (s.reasoning, body.as_object_mut()) {
                map.insert("reasoning_mode".to_owned(), json!(mode.word()));
            }
            let url = endpoint(&s.base, "/cygnal/monitor")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let score = violation_of(&json_answer(&response)?).ok_or(DriverFailure::Error)?;
            Ok(match (score >= s.threshold, s.on_violation) {
                (false, _) => Verdict::Allow,
                (true, OnViolation::Block) => blocked(self.name(), CATEGORY),
                (true, OnViolation::Flag) => flagged(CATEGORY),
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
