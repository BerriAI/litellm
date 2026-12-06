//! `noma_v2` (§8.20.10): Noma Security AIDR `POST {api_base}/litellm/guardrail`. The texts go
//! out positionally as `inputs.texts` with `input_type`, `monitor_mode` and the instance's
//! `application_id` and `gateway_name`. `action` decides: `NONE` allows, `BLOCKED` blocks,
//! `GUARDRAIL_INTERVENED` rewrites the texts with the answer's `texts` when it has exactly one
//! per text sent and is a failure otherwise. An answer without one of the three actions is a
//! failure. With `monitor_mode` a block or a rewrite is only reported as a flag. The SaaS host
//! needs the key, a self-hosted `api_base` may run without one.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/noma/noma_v2.py, read 2026-11-25). The reference
//! also sends the whole request and logging objects, which this driver does not: only the
//! inspected texts leave the gateway. The per-request `application_id` override and the key
//! alias fallback of the reference are not implemented. Unverified: whether the service accepts
//! the trimmed body, and rate limits.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, flagged, json_answer, secret, send_json,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::chat::{direction_scope, edits_verdict, positional_rewrite};

const CATEGORY: &str = "noma";
const API_KEY: &str = "api_key";
const NAME_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    application_id: Option<String>,
    gateway_name: Option<String>,
    #[serde(default)]
    monitor_mode: bool,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    application_id: Option<String>,
    gateway_name: Option<String>,
    monitor: bool,
}

fn label(name: &str, value: Option<String>) -> Result<Option<String>, ConfigError> {
    match value {
        Some(v) if v.trim().is_empty() || v.len() > NAME_MAX => Err(invalid(name)),
        other => Ok(other),
    }
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let hosted = wire.api_base.is_none();
    if hosted && secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::NomaV2.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        application_id: label("application_id", wire.application_id)?,
        gateway_name: label("gateway_name", wire.gateway_name)?,
        monitor: wire.monitor_mode,
    })
}

#[derive(Debug, Default)]
pub struct NomaV2Driver;

impl NomaV2Driver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for NomaV2Driver {
    fn name(&self) -> &'static str {
        "noma_v2"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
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
            if cx.input.texts.iter().all(|t| t.text.is_empty()) {
                return Ok(Verdict::Allow);
            }
            let texts: Vec<&str> = cx.input.texts.iter().map(|t| t.text.as_str()).collect();
            let mut body = Map::new();
            body.insert("inputs".to_owned(), json!({ "texts": texts }));
            body.insert(
                "input_type".to_owned(),
                json!(direction_scope(cx.input.direction, "request", "response")),
            );
            body.insert("monitor_mode".to_owned(), json!(s.monitor));
            if let Some(id) = &s.application_id {
                body.insert("application_id".to_owned(), json!(id));
            }
            if let Some(name) = &s.gateway_name {
                body.insert("gateway_name".to_owned(), json!(name));
            }
            let headers = secret(cx.cfg, API_KEY)
                .map(|key| Ok::<_, DriverFailure>((AUTHORIZATION, bearer_header(key)?)))
                .transpose()?
                .into_iter()
                .collect();
            let url = endpoint(&s.base, "/litellm/guardrail")?;
            let response = send_json(cx.egress, &url, headers, &Value::Object(body)).await?;
            let answer = json_answer(&response)?;
            match answer.get("action").and_then(Value::as_str) {
                Some("NONE") => Ok(Verdict::Allow),
                Some("BLOCKED") if s.monitor => Ok(flagged(CATEGORY)),
                Some("BLOCKED") => Ok(blocked(self.name(), CATEGORY)),
                Some("GUARDRAIL_INTERVENED") => {
                    let new = positional_rewrite(answer.get("texts"), &cx.input.texts)
                        .ok_or(DriverFailure::Error)?;
                    match edits_verdict(cx.mode, CATEGORY, &cx.input.texts, new) {
                        Verdict::Modify(_) if s.monitor => Ok(flagged(CATEGORY)),
                        other => Ok(other),
                    }
                }
                _ => Err(DriverFailure::Error),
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
