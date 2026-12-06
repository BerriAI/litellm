//! `openai_moderation` (§8.20.10, §8.20.11): the OpenAI moderation endpoint
//! `POST {api_base}/moderations` with the texts as the `input` list. The answer has one result
//! per input: any result with `flagged: true` blocks. A result list that is not as long as the
//! input, or a result without a boolean `flagged`, is a failure, never an allow. The driver and
//! its enterprise preset (`openai_moderations`, the old hook's behaviour: HTTP 403 with
//! "Violated content safety policy", gated by `ent_guardrail.openai_moderation`) share this
//! code and differ only in how a block is presented.
//!
//! The call is from the public API reference (https://developers.openai.com/api/reference/
//! resources/moderations/methods/create, read 2026-11-21): `Authorization: Bearer`, `input`, an
//! optional `model` (a string of the instance, default `omni-moderation-latest`, not a closed
//! list because the vendor adds names). The endpoint is free to use, so no metering is
//! declared. Not implemented: images, per-category thresholds (the reference implementation
//! decides on `flagged` only), referencing a deployment of the gateway instead of the endpoint.
//! Unverified: the error body, the rate limits and the input size limit.

use futures_util::future::BoxFuture;
use http::header::AUTHORIZATION;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Verdict,
};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, checked_base, json_answer, max_calls, pieces, secret, send_json, within_bound,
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

const CATEGORY: &str = "openai_moderation";
const API_KEY: &str = "api_key";
const DEFAULT_MODEL: &str = "omni-moderation-latest";
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=1_000_000;
const INPUTS_PER_CALL: usize = 1_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: Option<String>,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    model: String,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() || cfg.secrets.keys().any(|key| key != API_KEY) {
        return Err(invalid("secrets.api_key"));
    }
    let model = wire.model.unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    if model.is_empty() || model.len() > 128 {
        return Err(invalid("model"));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::from_name(&cfg.driver).and_then(DriverKind::default_api_base))
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        model,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

/// Whether any result of the answer is flagged, or `None` when the answer does not hold one
/// result with a boolean `flagged` for each of the `inputs` sent.
fn flagged_any(answer: &Value, inputs: usize) -> Option<bool> {
    let results = answer.get("results")?.as_array()?;
    if results.len() != inputs {
        return None;
    }
    let mut hit = false;
    for result in results {
        hit |= result.get("flagged")?.as_bool()?;
    }
    Some(hit)
}

fn check_with<'a>(
    name: &'static str,
    status: BlockStatus,
    reason: &'static str,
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
        let batches: Vec<&[_]> = pieces.chunks(INPUTS_PER_CALL).collect();
        within_bound(batches.len(), s.max_calls)?;
        let url = endpoint(&s.base, "/moderations")?;
        let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
        for batch in batches {
            let inputs: Vec<&str> = batch.iter().map(|piece| piece.body.as_str()).collect();
            let body = json!({ "input": inputs, "model": s.model });
            let headers = vec![(AUTHORIZATION, bearer_header(key)?)];
            let response = send_json(cx.egress, &url, headers, &body).await?;
            let hit =
                flagged_any(&json_answer(&response)?, inputs.len()).ok_or(DriverFailure::Error)?;
            if hit {
                let report = Detection {
                    categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                    score: None,
                    entities: Vec::new(),
                };
                return Ok(Verdict::Block(Blocked {
                    guardrail: name.to_owned(),
                    reason: reason.to_owned(),
                    categories: report.categories.clone(),
                    detection: Some(report),
                    presentation: BlockPresentation::Error { status },
                }));
            }
        }
        Ok(Verdict::Allow)
    })
}

#[derive(Debug, Default)]
pub struct OpenAiModerationDriver;

impl OpenAiModerationDriver {
    pub fn new() -> Self {
        Self
    }
}

fn modes() -> ModeSet {
    ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
}

fn blocks() -> Capabilities {
    Capabilities {
        block: true,
        ..Capabilities::default()
    }
}

impl GuardrailDriver for OpenAiModerationDriver {
    fn name(&self) -> &'static str {
        "openai_moderation"
    }

    fn supported_modes(&self) -> ModeSet {
        modes()
    }

    fn capabilities(&self) -> Capabilities {
        blocks()
    }

    /// The vendor endpoint is free to use (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::FreeVendorApi)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        check_with(
            "openai_moderation",
            BlockStatus::BadRequest,
            "Violated OpenAI moderation policy",
            cx,
        )
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}

/// The preset of the old enterprise hook: the same check, a block is HTTP 403 "Violated content
/// safety policy".
#[derive(Debug, Default)]
pub struct OpenAiModerationsEnterpriseDriver;

impl OpenAiModerationsEnterpriseDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for OpenAiModerationsEnterpriseDriver {
    fn name(&self) -> &'static str {
        "openai_moderations"
    }

    fn supported_modes(&self) -> ModeSet {
        modes()
    }

    fn capabilities(&self) -> Capabilities {
        blocks()
    }

    /// The vendor endpoint is free to use (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::FreeVendorApi)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        check_with(
            "openai_moderations",
            BlockStatus::Forbidden,
            "Violated content safety policy",
            cx,
        )
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
