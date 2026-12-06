//! `ibm_guardrails` (§8.20.10): IBM FMS Guardrails. In `detector` mode the texts go to a detector
//! server in one `POST {api_base}/api/v1/text/contents` with the header `detector-id`; in
//! `orchestrator` mode each text goes to `POST {api_base}/api/v2/text/detection/content` with the
//! instance's `detectors`. A detection at or above `score_threshold` (any detection when the
//! instance sets none) is a violation: it blocks (`on_detection = block`, the default) or only
//! flags (`monitor`). The answer must have the documented shape (a list of lists with one inner
//! list per content in detector mode, an object with `detections` in orchestrator mode) and every
//! detection a numeric `score`: anything else is a failure, never an allow.
//!
//! The calls and the answers are from the vendor's OpenAPI documents (fms-guardrails-orchestrator
//! `openapi_detector_api.yaml` and `orchestrator_openapi_0_1_0.yaml`, read 2026-11-21). The
//! documents define no authentication, so the instance may carry one `bearer_token` secret for a
//! gateway in front of the server. Unverified: the maximum number or size of contents, the
//! authentication of real deployments, whether orchestrator answers carry a `detector_id`, and
//! billing (self hosted, none).

use std::collections::BTreeSet;

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, flagged, json_answer, max_calls, secret, send_json,
    within_bound,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

const CATEGORY: &str = "ibm_guardrails";
const BEARER_TOKEN: &str = "bearer_token";
const DETECTORS_MAX: usize = 50;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Flavor {
    Detector,
    Orchestrator,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum OnDetection {
    #[default]
    Block,
    Monitor,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    mode: Flavor,
    detector_id: Option<String>,
    #[serde(default)]
    detectors: BTreeSet<String>,
    score_threshold: Option<f64>,
    #[serde(default)]
    on_detection: OnDetection,
    #[serde(default)]
    allow_insecure_http: bool,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    flavor: Flavor,
    detector_id: Option<HeaderValue>,
    detectors: BTreeSet<String>,
    threshold: Option<f64>,
    on_detection: OnDetection,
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
    let id_ok = |id: &str| !id.is_empty() && id.len() <= 128;
    let detector_id = match (wire.mode, &wire.detector_id, wire.detectors.is_empty()) {
        (Flavor::Detector, Some(id), true) if id_ok(id) => {
            Some(HeaderValue::from_str(id).map_err(|_| invalid("detector_id"))?)
        }
        (Flavor::Orchestrator, None, false)
            if wire.detectors.len() <= DETECTORS_MAX && wire.detectors.iter().all(|d| id_ok(d)) =>
        {
            None
        }
        (Flavor::Detector, _, _) => return Err(invalid("detector_id")),
        (Flavor::Orchestrator, _, _) => return Err(invalid("detectors")),
    };
    if wire
        .score_threshold
        .is_some_and(|level| !(0.0..=1.0).contains(&level))
    {
        return Err(invalid("score_threshold"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        flavor: wire.mode,
        detector_id,
        detectors: wire.detectors,
        threshold: wire.score_threshold,
        on_detection: wire.on_detection,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

/// Whether any detection of the list counts, or `None` when one has no numeric score.
fn counts(detections: &[Value], threshold: Option<f64>) -> Option<bool> {
    let mut hit = false;
    for detection in detections {
        let score = detection.get("score")?.as_f64()?;
        hit |= threshold.is_none_or(|level| score >= level);
    }
    Some(hit)
}

fn detector_answer(answer: &Value, contents: usize, threshold: Option<f64>) -> Option<bool> {
    let lists = answer.as_array()?;
    if lists.len() != contents {
        return None;
    }
    let mut hit = false;
    for list in lists {
        hit |= counts(list.as_array()?, threshold)?;
    }
    Some(hit)
}

fn orchestrator_answer(answer: &Value, threshold: Option<f64>) -> Option<bool> {
    counts(answer.get("detections")?.as_array()?, threshold)
}

#[derive(Debug, Default)]
pub struct IbmGuardrailsDriver;

impl IbmGuardrailsDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for IbmGuardrailsDriver {
    fn name(&self) -> &'static str {
        "ibm_guardrails"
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
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            let calls = match s.flavor {
                Flavor::Detector => 1,
                Flavor::Orchestrator => texts.len(),
            };
            within_bound(calls, s.max_calls)?;
            let mut hit = false;
            match s.flavor {
                Flavor::Detector => {
                    let mut headers: Vec<(HeaderName, HeaderValue)> = Vec::new();
                    if let Some(id) = &s.detector_id {
                        headers.push((HeaderName::from_static("detector-id"), id.clone()));
                    }
                    if let Some(token) = secret(cx.cfg, BEARER_TOKEN) {
                        headers.push((AUTHORIZATION, bearer_header(token)?));
                    }
                    let contents: Vec<&str> = texts.iter().map(|t| t.text.as_str()).collect();
                    let body = json!({ "contents": contents, "detector_params": {} });
                    let url = endpoint(&s.base, "/api/v1/text/contents")?;
                    let response = send_json(cx.egress, &url, headers, &body).await?;
                    hit = detector_answer(&json_answer(&response)?, texts.len(), s.threshold)
                        .ok_or(DriverFailure::Error)?;
                }
                Flavor::Orchestrator => {
                    let detectors: Map<String, Value> = s
                        .detectors
                        .iter()
                        .map(|id| (id.clone(), json!({})))
                        .collect();
                    let url = endpoint(&s.base, "/api/v2/text/detection/content")?;
                    for text in &texts {
                        let mut headers: Vec<(HeaderName, HeaderValue)> = Vec::new();
                        if let Some(token) = secret(cx.cfg, BEARER_TOKEN) {
                            headers.push((AUTHORIZATION, bearer_header(token)?));
                        }
                        let body = json!({ "content": text.text, "detectors": detectors });
                        let response = send_json(cx.egress, &url, headers, &body).await?;
                        let found = orchestrator_answer(&json_answer(&response)?, s.threshold)
                            .ok_or(DriverFailure::Error)?;
                        if found {
                            hit = true;
                            break;
                        }
                    }
                }
            }
            Ok(match (hit, s.on_detection) {
                (false, _) => Verdict::Allow,
                (true, OnDetection::Block) => blocked(self.name(), CATEGORY),
                (true, OnDetection::Monitor) => flagged(CATEGORY),
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
