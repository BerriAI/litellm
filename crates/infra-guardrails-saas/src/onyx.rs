//! `onyx` (§8.20.10): Onyx AI Guard `POST {api_base}/guard/evaluate/v1/{api_key}/litellm`. The
//! key travels in the URL path, so it is limited to unreserved characters at configuration time
//! and the path is never put into an error, a log line or a span: every failure of this driver is
//! a bare `DriverFailure`. Only the inspected texts go out, as chat messages in `payload`, with
//! `input_type` `request` or `response` and a correlation id. `allowed: false` blocks. An answer
//! without a boolean `allowed` is a failure, never an allow (the reference implementation treats
//! it as allowed).
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/onyx/onyx.py, read 2026-11-25). The reference sends
//! the whole `proxy_server_request` as `payload`, which this driver does not: that would carry the
//! client's headers. The `payload` shape the vendor accepts for the trimmed form is unverified.

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, json_answer, secret, send_json,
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

use crate::chat::{correlation_id, direction_scope, messages};

const CATEGORY: &str = "onyx";
const API_KEY: &str = "api_key";
const KEY_MAX: usize = 256;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

fn path_safe(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= KEY_MAX
        && !key.bytes().all(|b| b == b'.')
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~'))
}

fn base_of(cfg: &ResolvedGuardrail) -> Result<Url, ConfigError> {
    let wire: Config = parse(cfg)?;
    let key = secret(cfg, API_KEY).ok_or_else(|| invalid("secrets.api_key"))?;
    if !path_safe(key.expose()) {
        return Err(invalid("secrets.api_key"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Onyx.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    checked_base(raw, wire.allow_insecure_http)
}

#[derive(Debug, Default)]
pub struct OnyxDriver;

impl OnyxDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for OnyxDriver {
    fn name(&self) -> &'static str {
        "onyx"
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
            let base = base_of(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(
                &base,
                &format!("/guard/evaluate/v1/{}/litellm", key.expose()),
            )?;
            let body = json!({
                "payload": { "messages": chat },
                "input_type": direction_scope(cx.input.direction, "request", "response"),
                "conversation_id": correlation_id(cx),
            });
            let response = send_json(cx.egress, &url, Vec::new(), &body).await?;
            let answer = json_answer(&response)?;
            match answer.get("allowed").and_then(Value::as_bool) {
                Some(true) => Ok(Verdict::Allow),
                Some(false) => Ok(blocked(self.name(), CATEGORY)),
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
