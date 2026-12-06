//! `zscaler_ai_guard` (§8.20.10): Zscaler AI Guard `POST {api_base}/v1/detection/execute-policy`
//! with the key as a bearer token. The texts of the call are joined with one space into
//! `content`, with `direction` `IN` for a request and `OUT` for a response and the instance's
//! `policyId` (required: the policy-resolving route of the reference is not implemented, and a
//! policy chosen by request metadata is not allowed). The answer must carry `statusCode` 200 and
//! an `action`: `BLOCK` blocks, `DETECT` flags, `ALLOW` allows, anything else is a failure.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/zscaler_ai_guard/zscaler_ai_guard.py, read
//! 2026-11-25), which has no vendor page behind it. The alias, team and user headers and the
//! request `user` of the reference are not sent. Unverified: the default host's regions, rate
//! limits and the answer fields beyond `statusCode` and `action`.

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
use serde_json::{Value, json};
use url::Url;

use crate::chat::direction_scope;

const CATEGORY: &str = "zscaler";
const API_KEY: &str = "api_key";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    policy_id: u64,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    policy_id: u64,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    if wire.policy_id == 0 {
        return Err(invalid("policy_id"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::ZscalerAiGuard.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        policy_id: wire.policy_id,
    })
}

#[derive(Debug, Default)]
pub struct ZscalerAiGuardDriver;

impl ZscalerAiGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for ZscalerAiGuardDriver {
    fn name(&self) -> &'static str {
        "zscaler_ai_guard"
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
            let texts: Vec<&str> = cx
                .input
                .texts
                .iter()
                .map(|t| t.text.as_str())
                .filter(|t| !t.is_empty())
                .collect();
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            let body = json!({
                "direction": direction_scope(cx.input.direction, "IN", "OUT"),
                "content": texts.join(" "),
                "policyId": s.policy_id,
            });
            let url = endpoint(&s.base, "/v1/detection/execute-policy")?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(AUTHORIZATION, bearer_header(key)?)],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            if answer.get("statusCode").and_then(Value::as_u64) != Some(200) {
                return Err(DriverFailure::Error);
            }
            match answer.get("action").and_then(Value::as_str) {
                Some("ALLOW") => Ok(Verdict::Allow),
                Some("DETECT") => Ok(flagged(CATEGORY)),
                Some("BLOCK") => Ok(blocked(self.name(), CATEGORY)),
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
