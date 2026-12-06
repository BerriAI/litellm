//! `alice` (§8.20.10): Alice `POST {api_base}/v2/evaluate/litellm` with the key in `af-api-key`.
//! The texts go out positionally in `inputs.texts` with `input_type`. `verdict` decides: `ALLOW`
//! allows, `BLOCK` blocks, `DETECT` flags (Alice records it, the request goes on), `MASK` rewrites
//! the texts named by `replacements` (`index` and `text`). A `MASK` that has no replacement, or
//! one whose index is out of range or whose text is not a string, blocks the whole call instead
//! of masking part of it. An answer without one of the four verdicts is a failure.
//!
//! The wire is from the reference implementation
//! (litellm/proxy/guardrails/guardrail_hooks/alice/alice.py, read 2026-11-25), which has no
//! vendor page behind it. The reference also sends `request_data`, which names the Alice
//! application through the key's metadata; it is not sent here (it carries the client's request,
//! and the credential keys the reference strips are only part of what it holds), so Alice
//! evaluates without application scoping. Images, tools and tool calls are not sent either.
//! Unverified: whether the service evaluates an unscoped call, and rate limits.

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

use crate::chat::{direction_scope, edits_verdict};

const CATEGORY: &str = "alice";
const API_KEY: &str = "api_key";
const KEY_HEADER: &str = "af-api-key";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

fn base_of(cfg: &ResolvedGuardrail) -> Result<Url, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Alice.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    checked_base(raw, wire.allow_insecure_http)
}

fn masked(answer: &Value, cx: &GuardrailCx<'_>) -> Option<Vec<String>> {
    let replacements = answer.get("replacements")?.as_array()?;
    if replacements.is_empty() {
        return None;
    }
    let mut out: Vec<String> = cx.input.texts.iter().map(|t| t.text.clone()).collect();
    for item in replacements {
        let index = usize::try_from(item.get("index")?.as_u64()?).ok()?;
        let text = item.get("text")?.as_str()?;
        *out.get_mut(index)? = text.to_owned();
    }
    Some(out)
}

#[derive(Debug, Default)]
pub struct AliceDriver;

impl AliceDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AliceDriver {
    fn name(&self) -> &'static str {
        "alice"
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
            let base = base_of(cx.cfg).map_err(|_| DriverFailure::Error)?;
            if cx.input.texts.iter().all(|t| t.text.is_empty()) {
                return Ok(Verdict::Allow);
            }
            let texts: Vec<&str> = cx.input.texts.iter().map(|t| t.text.as_str()).collect();
            let body = json!({
                "input_type": direction_scope(cx.input.direction, "request", "response"),
                "inputs": { "texts": texts },
            });
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let url = endpoint(&base, "/v2/evaluate/litellm")?;
            let response = send_json(
                cx.egress,
                &url,
                vec![(
                    HeaderName::from_static(KEY_HEADER),
                    secret_header_value(key)?,
                )],
                &body,
            )
            .await?;
            let answer = json_answer(&response)?;
            match answer.get("verdict").and_then(Value::as_str) {
                Some("ALLOW") => Ok(Verdict::Allow),
                Some("DETECT") => Ok(flagged(CATEGORY)),
                Some("BLOCK") => Ok(blocked(self.name(), CATEGORY)),
                Some("MASK") => match masked(&answer, cx) {
                    Some(new) => Ok(edits_verdict(cx.mode, CATEGORY, &cx.input.texts, new)),
                    None => Ok(blocked(self.name(), CATEGORY)),
                },
                _ => Err(DriverFailure::Error),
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
