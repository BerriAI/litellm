//! `xecguard` (§8.20.10): CyCraft XecGuard `POST {api_base}/xecguard/v1/scan` with the key as a
//! bearer token. The conversation goes out as chat messages with `scan_type` `input` for a
//! request and `response` for a response, the instance's `model` and its `policy_names` (the
//! three default policies of the reference when it names none). `decision` `SAFE` allows and
//! `UNSAFE` blocks; an answer with any other or no decision is a failure (the reference lets
//! everything but `UNSAFE` through).
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/xecguard/xecguard.py, read 2026-11-25) and its
//! unit tests, which show the `SAFE` and `UNSAFE` decisions; no vendor page was found. The
//! grounding check is not implemented: its documents come from client-supplied request
//! metadata, which would put client data under the deployment's credential. The `logging_only`
//! scan is not implemented either. Unverified: rate limits and the shape of `xecguard_result`.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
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

use crate::chat::{direction_scope, messages};

const CATEGORY: &str = "xecguard";
const API_KEY: &str = "api_key";
const DEFAULT_MODEL: &str = "xecguard_v2";
const NAME_MAX: usize = 128;
const POLICIES_MAX: usize = 64;
const DEFAULT_POLICIES: [&str; 3] = [
    "Default_Policy_SystemPromptEnforcement",
    "Default_Policy_HarmfulContentProtection",
    "Default_Policy_GeneralPromptAttackProtection",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    xecguard_model: Option<String>,
    policy_names: Option<Vec<String>>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    model: String,
    policies: Vec<String>,
}

fn name_ok(name: &str) -> bool {
    !name.is_empty() && name.len() <= NAME_MAX
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let model = wire
        .xecguard_model
        .unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    if !name_ok(&model) {
        return Err(invalid("xecguard_model"));
    }
    let policies = match wire.policy_names {
        Some(names) if names.is_empty() => return Err(invalid("policy_names")),
        Some(names) => names,
        None => DEFAULT_POLICIES.iter().map(|p| (*p).to_owned()).collect(),
    };
    if policies.len() > POLICIES_MAX || !policies.iter().all(|p| name_ok(p)) {
        return Err(invalid("policy_names"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Xecguard.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        model,
        policies,
    })
}

#[derive(Debug, Default)]
pub struct XecGuardDriver;

impl XecGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for XecGuardDriver {
    fn name(&self) -> &'static str {
        "xecguard"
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
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let body = json!({
                "model": s.model,
                "scan_type": direction_scope(cx.input.direction, "input", "response"),
                "messages": chat,
                "policy_names": s.policies,
            });
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(&s.base, "/xecguard/v1/scan")?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(AUTHORIZATION, bearer_header(key)?)],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            match answer.get("decision").and_then(Value::as_str) {
                Some("SAFE") => Ok(Verdict::Allow),
                Some("UNSAFE") => Ok(blocked(self.name(), CATEGORY)),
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
