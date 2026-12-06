//! `javelin` (§8.20.10): `POST {api_base}/{api_version}/guardrail/{javelin_guard_name}/apply`
//! with the key in `x-javelin-apikey` (and `x-javelin-application` when the instance names an
//! application). Only the last user message goes out, as `input.text`, with the instance's
//! `metadata` and `config` objects (empty when unset). The answer's `assessments` list decides:
//! any assessment whose data has `request_reject: true` blocks. An answer without a list of
//! assessments, an assessment that is not an object of objects and a non-boolean
//! `request_reject` are failures (the reference reads a missing list as no assessment and every
//! error as an allow; this driver does neither). The vendor's `reject_prompt` is not shown to
//! the caller. Only `pre_call`.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/javelin/javelin.py, read 2026-12-01). The vendor was
//! renamed Highflame and its documentation pages return 404; the reference's default host
//! `api-dev.javelin.live` is a development host, so `api_base` is required and has no default.
//! `guardrail_name` (default `trustsafety`) and `api_version` (default `v1`) become path
//! segments and are limited to letters, digits, `_`, `-` and `.`. Unverified: that the service
//! still answers this path after the rename, a missing `assessments` on a clean answer, and
//! rate limits.

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{GuardrailInput, Role};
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
use serde_json::{Map, Value, json};
use url::Url;

const CATEGORY: &str = "javelin";
const API_KEY: &str = "api_key";
const DEFAULT_GUARD: &str = "trustsafety";
const DEFAULT_VERSION: &str = "v1";
const SEGMENT_MAX: usize = 64;
const KEY_HEADER: &str = "x-javelin-apikey";
const APPLICATION_HEADER: &str = "x-javelin-application";
const APPLICATION_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    guardrail_name: Option<String>,
    javelin_guard_name: Option<String>,
    api_version: Option<String>,
    application: Option<String>,
    metadata: Option<Map<String, Value>>,
    config: Option<Map<String, Value>>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    guard: String,
    version: String,
    application: Option<String>,
    metadata: Map<String, Value>,
    config: Map<String, Value>,
}

fn segment(name: &str, value: Option<String>, default: &str) -> Result<String, ConfigError> {
    let value = value.unwrap_or_else(|| default.to_owned());
    let clean = !value.is_empty()
        && value.len() <= SEGMENT_MAX
        && value != "."
        && !value.contains("..")
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    if clean { Ok(value) } else { Err(invalid(name)) }
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .ok_or_else(|| invalid("api_base"))?;
    if wire
        .application
        .as_deref()
        .is_some_and(|a| a.is_empty() || a.len() > APPLICATION_MAX)
    {
        return Err(invalid("application"));
    }
    let name = segment("guardrail_name", wire.guardrail_name, DEFAULT_GUARD)?;
    let guard = match wire.javelin_guard_name {
        Some(guard) => segment("javelin_guard_name", Some(guard), DEFAULT_GUARD)?,
        None => name,
    };
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        guard,
        version: segment("api_version", wire.api_version, DEFAULT_VERSION)?,
        application: wire.application,
        metadata: wire.metadata.unwrap_or_default(),
        config: wire.config.unwrap_or_default(),
    })
}

/// The text the vendor judges: the last user message of a conversation, the last text of a call
/// that has no messages.
fn judged_text(input: &GuardrailInput) -> Option<&str> {
    let text = match input.structured_messages.as_deref() {
        Some(messages) => messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.text.as_str()),
        None => input.texts.last().map(|t| t.text.as_str()),
    };
    text.filter(|t| !t.is_empty())
}

fn rejects(answer: &Value) -> Result<bool, DriverFailure> {
    let assessments = answer
        .get("assessments")
        .and_then(Value::as_array)
        .ok_or(DriverFailure::Error)?;
    let mut reject = false;
    for assessment in assessments {
        let by_type = assessment.as_object().ok_or(DriverFailure::Error)?;
        for data in by_type.values() {
            let data = data.as_object().ok_or(DriverFailure::Error)?;
            match data.get("request_reject") {
                None | Some(Value::Null) => {}
                Some(Value::Bool(flag)) => reject |= *flag,
                Some(_) => return Err(DriverFailure::Error),
            }
        }
    }
    Ok(reject)
}

#[derive(Debug, Default)]
pub struct JavelinDriver;

impl JavelinDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for JavelinDriver {
    fn name(&self) -> &'static str {
        "javelin"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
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
            let Some(text) = judged_text(cx.input) else {
                return Ok(Verdict::Allow);
            };
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let mut headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            if let Some(application) = &s.application {
                headers.push((
                    HeaderName::from_static(APPLICATION_HEADER),
                    http::HeaderValue::from_str(application).map_err(|_| DriverFailure::Error)?,
                ));
            }
            let body = json!({
                "input": { "text": text },
                "metadata": s.metadata,
                "config": s.config,
            });
            let path = format!("/{}/guardrail/{}/apply", s.version, s.guard);
            let url = endpoint(&s.base, &path)?;
            let response = send_json(cx.egress, &url, headers, &body).await?;
            if rejects(&json_answer(&response)?)? {
                Ok(blocked(self.name(), CATEGORY))
            } else {
                Ok(Verdict::Allow)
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
