//! `llm_guard` (§8.20.10): the LLM Guard (ProtectAI) API server. A request goes to
//! `POST {api_base}/analyze/prompt` with `{prompt, scanners_suppress}` and a response to
//! `/analyze/output` with `{prompt, output, scanners_suppress}` (the response check does not know
//! the prompt, so it sends an empty one). The answer must be a 2xx with a boolean `is_valid` and
//! the sanitized text (`sanitized_prompt` or `sanitized_output`): `is_valid: false` blocks, and a
//! valid answer whose sanitized text differs from what was sent replaces the text in `pre_call`
//! and `post_call` and is flagged in the other modes. Anything else is a failure: the reference
//! implementation read the body without looking at the status, so a 408 timeout or a 401 body,
//! which has no `is_valid`, let the prompt through unscanned.
//!
//! The call is from the vendor's server source (`llm_guard_api/app`, read 2026-11-21): the
//! server may require a bearer token (the instance's `bearer_token` secret). HTTP basic
//! authentication is not implemented. The reference implementation sent the response text to the
//! prompt endpoint, which never ran the output scanners, and this driver does not. Unverified:
//! that the vendor accepts an empty `prompt` on the output endpoint, the rate limit status, and
//! billing (self hosted, none).

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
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

const CATEGORY: &str = "llm_guard";
const BEARER_TOKEN: &str = "bearer_token";
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=1_000_000;
const SUPPRESS_MAX: usize = 100;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    #[serde(default)]
    scanners_suppress: Vec<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    suppress: Vec<String>,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if cfg.secrets.keys().any(|key| key != BEARER_TOKEN) {
        return Err(invalid("secrets"));
    }
    if cfg.secrets.contains_key(BEARER_TOKEN) && secret(cfg, BEARER_TOKEN).is_none() {
        return Err(invalid("secrets.bearer_token"));
    }
    if wire.scanners_suppress.len() > SUPPRESS_MAX
        || wire.scanners_suppress.iter().any(String::is_empty)
    {
        return Err(invalid("scanners_suppress"));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        suppress: wire.scanners_suppress,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

#[derive(Debug, Default)]
pub struct LlmGuardDriver;

impl LlmGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for LlmGuardDriver {
    fn name(&self) -> &'static str {
        "llm_guard"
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
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            let pieces = pieces(&texts, s.max_chunk_chars);
            within_bound(pieces.len(), s.max_calls)?;
            let (path, sanitized_key) = match cx.input.direction {
                Direction::Request => ("/analyze/prompt", "sanitized_prompt"),
                Direction::Response => ("/analyze/output", "sanitized_output"),
            };
            let url = endpoint(&s.base, path)?;
            let mut replaced: Vec<Option<String>> = vec![None; pieces.len()];
            for (slot, piece) in replaced.iter_mut().zip(&pieces) {
                let body = match cx.input.direction {
                    Direction::Request => {
                        json!({ "prompt": piece.body, "scanners_suppress": s.suppress })
                    }
                    Direction::Response => json!({
                        "prompt": "", "output": piece.body, "scanners_suppress": s.suppress,
                    }),
                };
                let headers: Vec<(HeaderName, HeaderValue)> = match secret(cx.cfg, BEARER_TOKEN) {
                    Some(token) => vec![(AUTHORIZATION, bearer_header(token)?)],
                    None => Vec::new(),
                };
                let response = send_json(cx.egress, &url, headers, &body).await?;
                let answer = json_answer(&response)?;
                let valid = answer
                    .get("is_valid")
                    .and_then(Value::as_bool)
                    .ok_or(DriverFailure::Error)?;
                let sanitized = answer
                    .get(sanitized_key)
                    .and_then(Value::as_str)
                    .ok_or(DriverFailure::Error)?;
                if !valid {
                    return Ok(blocked(self.name(), CATEGORY));
                }
                if sanitized != piece.body {
                    *slot = Some(sanitized.to_owned());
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
