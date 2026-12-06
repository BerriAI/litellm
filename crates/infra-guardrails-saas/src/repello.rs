//! `repelloai` (§8.20.10): Repello Argus `POST {api_base}/sdk/v1/analyze/prompt` (a request) and
//! `/analyze/response` (a response). Every text of the call is joined with a line break into one
//! scan and the `verdict` decides: `blocked` blocks, `flagged` flags, `passed` allows. A missing
//! or unknown verdict is a failure, never an allow. The instance's policies are the ones of its
//! asset in the vendor's console: the driver sends none of its own, so every scan is the
//! asset's default and is saved by the vendor (the reference's `save` default).
//!
//! The call and the answer are from the public API reference (https://docs.repello.ai/api-reference,
//! read 2026-11-21). The key goes in `X-API-Key`. The masked text of `policies_violated` is not
//! applied. Unverified: whether a runtime key (`rsk_`) works on `/sdk/v1/analyze/*`, the 5xx, 403,
//! 404 and 422 behaviour, size limits, the shape of `details`, and billing (none is reported).
//! The reference states a rate limit of 500 requests per 60 seconds per key, which the driver
//! does not enforce: a 429 is a failure the instance's `on_error` decides on.

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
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

const CATEGORY: &str = "repelloai";
const KEY_HEADER: &str = "x-api-key";
const API_KEY: &str = "api_key";
const ASSET_MAX: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    asset_id: String,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    asset_id: String,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if wire.asset_id.is_empty() || wire.asset_id.len() > ASSET_MAX {
        return Err(invalid("asset_id"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Repelloai.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        asset_id: wire.asset_id,
    })
}

#[derive(Debug, Default)]
pub struct RepelloDriver;

impl RepelloDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for RepelloDriver {
    fn name(&self) -> &'static str {
        "repelloai"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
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
            let text = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            if text.is_empty() {
                return Ok(Verdict::Allow);
            }
            let (operation, field) = match cx.input.direction {
                Direction::Request => ("prompt", "prompt"),
                Direction::Response => ("response", "response"),
            };
            let body = json!({ "asset_id": s.asset_id, "scan_data": { field: text } });
            let url = endpoint(&s.base, &format!("/sdk/v1/analyze/{operation}"))?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let answer = json_answer(&response)?;
            match answer.get("verdict").and_then(Value::as_str) {
                Some("passed") => Ok(Verdict::Allow),
                Some("flagged") => Ok(flagged(CATEGORY)),
                Some("blocked") => Ok(blocked(self.name(), CATEGORY)),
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
