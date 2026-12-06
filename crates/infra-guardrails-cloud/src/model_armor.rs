//! `model_armor` (§8.20.10): Google Model Armor `sanitizeUserPrompt` and `sanitizeModelResponse`.
//! A request goes to the user prompt operation and a response to the model response operation,
//! every text in stretches of at most `max_chunk_chars` characters.
//!
//! The call and the answer are from the public REST reference (2026-11-21, 2026-11-24). The
//! answer carries no verdict field, so the decision is read from the match states: any filter
//! that matched blocks, except a de-identify result of the sensitive data filter that carries
//! the redacted text, which replaces the text it was computed from. Nothing else is trusted:
//! an invocation that is not `SUCCESS`, a filter that did not execute (it also covers a text
//! over the vendor's token limit, which the vendor skips instead of failing) and an answer
//! that does not say whether anything matched are failures, never an allow. `fail_on_error` of
//! the reference is the framework's `on_error`, not a key of this driver.
//!
//! `api_base` is required: the host depends on the location and the gateway pins its egress to
//! the configured origin. Unverified: the character sets of the ids, the default chunk size and
//! the error body shape. Billing is per token on the vendor side and the answer reports no
//! usage, so the driver meters tokens bounded by the characters sent and a check settles at that
//! bound (ruling 120).

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::google::{authorization, chars_metering, check_account, check_credential, segment};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, json_answer, max_calls, pieces, rewritten, send_json, within_bound,
};

const CATEGORY: &str = "model_armor";
const CATALOG_MODEL: &str = "model_armor";
/// Model Armor bills tokens and its answer reports none; a token is at least one character, so the
/// characters sent bound the tokens and a check settles at that bound.
const CHARS_PER_TOKEN_BOUND: u64 = 1;
const TOKEN_UNIT: &str = "tokens";
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=250_000;
const SUCCESS: &str = "SUCCESS";
const EXECUTED: &str = "EXECUTION_SUCCESS";
const MATCH: &str = "MATCH_FOUND";
const NO_MATCH: &str = "NO_MATCH_FOUND";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    project_id: String,
    template_id: String,
    location: String,
    api_base: String,
    #[serde(default)]
    allow_insecure_http: bool,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    template_path: String,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    check_credential(cfg)?;
    segment("project_id", &wire.project_id, false, 64)?;
    segment("template_id", &wire.template_id, true, 128)?;
    segment("location", &wire.location, false, 64)?;
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        template_path: format!(
            "/v1/projects/{}/locations/{}/templates/{}",
            wire.project_id, wire.location, wire.template_id
        ),
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Clean,
    Blocked,
    Sanitized(String),
}

/// Every result object of the filters: an object that states a `matchState`. The results sit
/// under a one-key wrapper (and, for the sensitive data filter, under one more level), so the
/// walk stops at the first object that has the state.
fn results<'a>(node: &'a Value, out: &mut Vec<&'a Value>) {
    match node {
        Value::Object(map) if map.contains_key("matchState") => out.push(node),
        Value::Object(map) => map.values().for_each(|inner| results(inner, out)),
        _ => {}
    }
}

fn judge(answer: &Value) -> Option<Outcome> {
    let result = answer.get("sanitizationResult")?;
    if result.get("invocationResult")?.as_str()? != SUCCESS {
        return None;
    }
    let overall = result.get("filterMatchState")?.as_str()?;
    if ![MATCH, NO_MATCH].contains(&overall) {
        return None;
    }
    let mut found = Vec::new();
    results(result.get("filterResults")?, &mut found);
    let mut matched = overall == MATCH;
    let mut blocking = false;
    let mut sanitized = None;
    for leaf in found {
        if leaf.get("executionState")?.as_str()? != EXECUTED {
            return None;
        }
        match leaf.get("matchState")?.as_str()? {
            NO_MATCH => {}
            MATCH => {
                matched = true;
                match leaf.pointer("/data/text").and_then(Value::as_str) {
                    Some(text) => sanitized = Some(text.to_owned()),
                    None => blocking = true,
                }
            }
            _ => return None,
        }
    }
    Some(match (matched, blocking, sanitized) {
        (false, _, _) => Outcome::Clean,
        (true, false, Some(text)) => Outcome::Sanitized(text),
        (true, _, _) => Outcome::Blocked,
    })
}

#[derive(Default)]
pub struct ModelArmorDriver {
    identities: CloudIdentities,
}

impl ModelArmorDriver {
    pub fn new() -> Self {
        Self::default()
    }

    async fn sanitize(
        &self,
        cx: &GuardrailCx<'_>,
        s: &Settings,
        text: &str,
    ) -> Result<Value, DriverFailure> {
        let (operation, field) = match cx.input.direction {
            Direction::Request => ("sanitizeUserPrompt", "userPromptData"),
            Direction::Response => ("sanitizeModelResponse", "modelResponseData"),
        };
        let url = endpoint(&s.base, &format!("{}:{operation}", s.template_path))?;
        let body = json!({ field: { "text": text } });
        let credential = authorization(cx.cfg, &self.identities).await?;
        let response = send_json(cx.egress, &url, vec![credential], &body).await?;
        json_answer(&response)
    }
}

impl GuardrailDriver for ModelArmorDriver {
    fn name(&self) -> &'static str {
        "model_armor"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[
            Mode::PreCall,
            Mode::PostCall,
            Mode::DuringCall,
            Mode::PreMcpCall,
            Mode::DuringMcpCall,
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    /// A per-unit priced cloud API (ruling 120): tokens, priced by the catalog entry
    /// `google`/`model_armor` or the instance's `price_override`.
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(chars_metering(
            CATALOG_MODEL,
            TOKEN_UNIT,
            CHARS_PER_TOKEN_BOUND,
        ))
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
            let mut replaced: Vec<Option<String>> = vec![None; pieces.len()];
            for (slot, piece) in replaced.iter_mut().zip(&pieces) {
                let answer = self.sanitize(cx, &s, &piece.body).await?;
                match judge(&answer).ok_or(DriverFailure::Error)? {
                    Outcome::Clean => {}
                    Outcome::Blocked => return Ok(blocked(self.name(), CATEGORY)),
                    Outcome::Sanitized(text) => *slot = Some(text),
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
        Box::pin(async move {
            settings(cfg)?;
            check_account(cfg, &self.identities)
        })
    }
}
