//! `guardrails_ai` (§8.20.10): a self hosted Guardrails AI server
//! `POST {api_base}/guards/{guard_name}/validate`. Every text is the `llmOutput` of one call.
//! `validationPassed: false` blocks. When it is true and the guard returned a `validatedOutput`
//! that differs from what was sent, the text is replaced by it in `pre_call` and `post_call`
//! (the guard can fix a text) and flagged in the other modes. An answer without a boolean
//! `validationPassed` is a failure, never an allow: the reference implementation treated a body
//! without the key (an error body included) as a pass.
//!
//! The call is from the vendor's OpenAPI document (guardrails-api-client service spec, read
//! 2026-11-21): the server has no authentication of its own besides an optional `authorization`
//! header or a bearer token, so the instance may carry one `bearer_token` secret. The plan's
//! `inputs[]` shape is not in the vendor document and is not built. Unverified: the casing of
//! `ValidationOutcome` keys other than `validationSummaries` (taken from the vendor SDK class),
//! the status of a failed validation (assumed 200 with `validationPassed: false`), the size
//! limits, and billing (self hosted, none).

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, json_answer, max_calls, pieces, rewritten, secret,
    send_json, within_bound,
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

const CATEGORY: &str = "guardrails_ai";
const BEARER_TOKEN: &str = "bearer_token";
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=1_000_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    guard_name: String,
    #[serde(default)]
    allow_insecure_http: bool,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    guard_name: String,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let name_ok = !wire.guard_name.is_empty()
        && wire.guard_name.len() <= 128
        && wire
            .guard_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !name_ok {
        return Err(invalid("guard_name"));
    }
    if cfg.secrets.keys().any(|key| key != BEARER_TOKEN) {
        return Err(invalid("secrets"));
    }
    if cfg.secrets.contains_key(BEARER_TOKEN) && secret(cfg, BEARER_TOKEN).is_none() {
        return Err(invalid("secrets.bearer_token"));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        guard_name: wire.guard_name,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

#[derive(Debug, Default)]
pub struct GuardrailsAiDriver;

impl GuardrailsAiDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for GuardrailsAiDriver {
    fn name(&self) -> &'static str {
        "guardrails_ai"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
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
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            let pieces = pieces(&texts, s.max_chunk_chars);
            within_bound(pieces.len(), s.max_calls)?;
            let url = endpoint(&s.base, &format!("/guards/{}/validate", s.guard_name))?;
            let mut replaced: Vec<Option<String>> = vec![None; pieces.len()];
            for (slot, piece) in replaced.iter_mut().zip(&pieces) {
                let headers: Vec<(HeaderName, HeaderValue)> = match secret(cx.cfg, BEARER_TOKEN) {
                    Some(token) => vec![(AUTHORIZATION, bearer_header(token)?)],
                    None => Vec::new(),
                };
                let response = send_json(
                    cx.egress,
                    &url,
                    headers,
                    &json!({ "llmOutput": piece.body }),
                )
                .await?;
                let answer = json_answer(&response)?;
                match answer.get("validationPassed").and_then(Value::as_bool) {
                    Some(false) => return Ok(blocked(self.name(), CATEGORY)),
                    Some(true) => {
                        if let Some(fixed) = answer.get("validatedOutput").and_then(Value::as_str)
                            && fixed != piece.body
                        {
                            *slot = Some(fixed.to_owned());
                        }
                    }
                    None => return Err(DriverFailure::Error),
                }
            }
            if replaced.iter().all(Option::is_none) {
                return Ok(Verdict::Allow);
            }
            Ok(rewritten(cx.mode, CATEGORY, &texts, &pieces, &replaced))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
