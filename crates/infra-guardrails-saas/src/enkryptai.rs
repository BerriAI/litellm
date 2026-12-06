//! `enkryptai` (§8.20.10): Enkrypt AI "Detect with Guardrail"
//! `POST {api_base}/guardrails/guardrail/detect` with the headers `apikey`,
//! `X-Enkrypt-Guardrail` (the instance's guardrail name) and `X-Enkrypt-Mode` (`prompt` for a
//! request, `response` for a response). Every text is its own call. The deprecated
//! `policy/detect` endpoint of the reference implementation is not used.
//!
//! The reference defines no blocking rule. The driver blocks when any detector counter of
//! `summary` is above zero or the `toxicity` list is not empty, which is stricter than the
//! reference implementation (it only matched a counter equal to 1). A `summary` that is missing
//! or holds a value that is neither a number nor a list is a failure, never an allow. The
//! revised text of `result_message` is not applied: whether it is a rewrite or a block message
//! depends on the detector, and the reference does not say which. No streaming checks are
//! declared. Unverified: the blocking rule above, the maximum text length, error codes beyond
//! 422, rate limits and billing (the answer reports no usage).

use futures_util::future::BoxFuture;
use http::header::{HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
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

const CATEGORY: &str = "enkryptai";
const KEY_HEADER: &str = "apikey";
const GUARDRAIL_HEADER: &str = "x-enkrypt-guardrail";
const MODE_HEADER: &str = "x-enkrypt-mode";
const API_KEY: &str = "api_key";
const NAME_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    guardrail_name: String,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    guardrail: HeaderValue,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if wire.guardrail_name.is_empty() || wire.guardrail_name.len() > NAME_MAX {
        return Err(invalid("guardrail_name"));
    }
    let guardrail =
        HeaderValue::from_str(&wire.guardrail_name).map_err(|_| invalid("guardrail_name"))?;
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Enkryptai.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        guardrail,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

/// Whether a detector fired. `None` when `summary` is not made of numbers and lists.
fn fired(answer: &Value) -> Option<bool> {
    let mut hit = false;
    for (_, value) in answer.get("summary")?.as_object()? {
        hit |= match value {
            Value::Number(n) => n.as_f64()? > 0.0,
            Value::Array(list) => !list.is_empty(),
            _ => return None,
        };
    }
    Some(hit)
}

#[derive(Debug, Default)]
pub struct EnkryptAiDriver;

impl EnkryptAiDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for EnkryptAiDriver {
    fn name(&self) -> &'static str {
        "enkryptai"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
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
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            within_bound(texts.len(), s.max_calls)?;
            let mode = match cx.input.direction {
                Direction::Request => "prompt",
                Direction::Response => "response",
            };
            let url = endpoint(&s.base, "/guardrails/guardrail/detect")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            for text in texts {
                let headers = vec![
                    (
                        HeaderName::from_static(KEY_HEADER),
                        secret_header_value(key)?,
                    ),
                    (
                        HeaderName::from_static(GUARDRAIL_HEADER),
                        s.guardrail.clone(),
                    ),
                    (
                        HeaderName::from_static(MODE_HEADER),
                        HeaderValue::from_static(mode),
                    ),
                ];
                let response =
                    send_json(cx.egress, &url, headers, &json!({ "text": text.text })).await?;
                if fired(&json_answer(&response)?).ok_or(DriverFailure::Error)? {
                    return Ok(blocked(self.name(), CATEGORY));
                }
            }
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
