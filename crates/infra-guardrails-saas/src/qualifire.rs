//! `qualifire` (§8.20.10): Qualifire evaluations. With an `evaluation_id` the driver calls
//! `POST {api_base}/v1/evaluation/invoke` (the checks live in the vendor's dashboard), without
//! one it calls `/v1/evaluation/evaluate` with the checks the instance lists. The conversation
//! goes out as `messages`. Any result with `flagged: true` is a violation: it blocks
//! (`on_flagged = block`, the default) or only flags (`monitor`). An answer without a `status`,
//! without an `evaluationResults` list that holds at least one result, or with a result whose
//! `flagged` is not a boolean is a failure, never an allow: a check that ran nothing is no
//! evidence.
//!
//! The call and the answer are from the vendor's OpenAPI document
//! (https://docs.qualifire.ai/api-reference/openapi.yaml, read 2026-11-21). The key goes in
//! `X-Qualifire-API-Key`. The reference implementation's unversioned path and its
//! `tool_selection_quality_check` flag are not in the document and are not used. The tool use
//! quality check is not implemented: it needs the tool calls inside `messages`, which the
//! structured conversation does not carry. Unverified: the status codes beyond 401, 404 and 422,
//! rate limits, billing (the answer reports no usage) and the vendor's treatment of an empty
//! `output`.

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
use serde_json::{Map, Value, json};
use url::Url;

use crate::chat::messages;

const CATEGORY: &str = "qualifire";
const KEY_HEADER: &str = "x-qualifire-api-key";
const API_KEY: &str = "api_key";
const ID_MAX: usize = 128;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum Probe {
    PromptInjections,
    PiiCheck,
    ContentModerationCheck,
    HallucinationsCheck,
    GroundingCheck,
}

impl Probe {
    fn flag(self) -> &'static str {
        match self {
            Probe::PromptInjections => "prompt_injections",
            Probe::PiiCheck => "pii_check",
            Probe::ContentModerationCheck => "content_moderation_check",
            Probe::HallucinationsCheck => "hallucinations_check",
            Probe::GroundingCheck => "grounding_check",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum OnFlagged {
    #[default]
    Block,
    Monitor,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    evaluation_id: Option<String>,
    #[serde(default)]
    checks: Vec<Probe>,
    #[serde(default)]
    on_flagged: OnFlagged,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
}

struct Settings {
    base: Url,
    evaluation_id: Option<String>,
    checks: Vec<Probe>,
    on_flagged: OnFlagged,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if secret(cfg, API_KEY).is_none() {
        return Err(invalid("secrets.api_key"));
    }
    match (&wire.evaluation_id, wire.checks.is_empty()) {
        (Some(id), true) if !id.is_empty() && id.len() <= ID_MAX => {}
        (None, false) => {}
        (Some(_), false) => return Err(invalid("checks")),
        _ => return Err(invalid("evaluation_id")),
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::Qualifire.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        evaluation_id: wire.evaluation_id,
        checks: wire.checks,
        on_flagged: wire.on_flagged,
    })
}

/// Whether any result is flagged. `None` when the answer has no usable results.
fn any_flagged(answer: &Value) -> Option<bool> {
    answer.get("status")?.as_str()?;
    let groups = answer.get("evaluationResults")?.as_array()?;
    let mut seen = false;
    let mut hit = false;
    for group in groups {
        for result in group.get("results")?.as_array()? {
            seen = true;
            hit |= result.get("flagged")?.as_bool()?;
        }
    }
    seen.then_some(hit)
}

#[derive(Debug, Default)]
pub struct QualifireDriver;

impl QualifireDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for QualifireDriver {
    fn name(&self) -> &'static str {
        "qualifire"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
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
            let chat = messages(cx.input, "user");
            if chat.is_empty() {
                return Ok(Verdict::Allow);
            }
            let mut body = Map::new();
            body.insert("messages".to_owned(), Value::Array(chat));
            let operation = match &s.evaluation_id {
                Some(id) => {
                    body.insert("evaluation_id".to_owned(), json!(id));
                    "invoke"
                }
                None => {
                    for check in &s.checks {
                        body.insert(check.flag().to_owned(), Value::Bool(true));
                    }
                    "evaluate"
                }
            };
            let url = endpoint(&s.base, &format!("/v1/evaluation/{operation}"))?;
            let key = secret(cx.cfg, API_KEY).ok_or(DriverFailure::Error)?;
            let headers = vec![(
                HeaderName::from_static(KEY_HEADER),
                secret_header_value(key)?,
            )];
            let response = send_json(cx.egress, &url, headers, &Value::Object(body)).await?;
            match (
                any_flagged(&json_answer(&response)?).ok_or(DriverFailure::Error)?,
                s.on_flagged,
            ) {
                (false, _) => Ok(Verdict::Allow),
                (true, OnFlagged::Block) => Ok(blocked(self.name(), CATEGORY)),
                (true, OnFlagged::Monitor) => Ok(flagged(CATEGORY)),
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
