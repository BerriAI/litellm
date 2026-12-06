//! `google_text_moderation` (§8.20.11): Cloud Natural Language `documents:moderateText` over
//! the conversation text of a call, during the call. The answer lists a confidence per
//! moderation category and carries no verdict, so a request is blocked as soon as one category
//! is above its threshold (a per category threshold, else the instance's, else 0.8). The 0.8
//! default is the gateway's own choice, not a vendor fact. An answer whose categories or
//! confidences cannot be read is a failure, never an allow.
//!
//! The call is from the public REST reference (2026-11-21). Unverified: the exact `name`
//! strings of the categories on the wire (the reference shows display names), the error body
//! shape, and the per-request character bound (the reference limits a request to one million
//! bytes, so the default chunk is a quarter of that in characters at worst). What a call
//! costs is not on the pages read; it is a per-unit priced cloud API, so it meters text units of
//! 1000 characters (ruling 120, unverified as a vendor fact). Calls that are not
//! conversations never reach it: the scan scope leaves embeddings out unless an instance asks
//! for them.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::usage::GuardrailUnitName;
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

use crate::google::{authorization, chars_metering, check_account, check_credential, units_of};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, json_answer, max_calls, pieces, send_json, within_bound,
};

const CATEGORY: &str = "google_text_moderation";
const CATALOG_MODEL: &str = "text_moderation";
/// Cloud Natural Language bills text in units of up to 1000 characters (unverified).
const CHARS_PER_UNIT: u64 = 1000;
const TEXT_UNIT: &str = "text_units";
const DEFAULT_THRESHOLD: f64 = 0.8;
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=250_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    confidence_threshold: Option<f64>,
    #[serde(default)]
    category_thresholds: BTreeMap<String, f64>,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    default_threshold: f64,
    thresholds: BTreeMap<String, f64>,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn unit_interval(value: f64) -> bool {
    (0.0..=1.0).contains(&value)
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    check_credential(cfg)?;
    let default_threshold = wire.confidence_threshold.unwrap_or(DEFAULT_THRESHOLD);
    if !unit_interval(default_threshold) {
        return Err(invalid("confidence_threshold"));
    }
    if let Some((name, _)) = wire
        .category_thresholds
        .iter()
        .find(|(name, level)| name.is_empty() || !unit_interval(**level))
    {
        return Err(invalid(&format!("category_thresholds.{name}")));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::GoogleTextModeration.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        default_threshold,
        thresholds: wire.category_thresholds,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

/// Whether a category of the answer is above its threshold. `None` when the answer is not a
/// list of named categories with a confidence between 0 and 1.
fn over_threshold(answer: &Value, s: &Settings) -> Option<bool> {
    let mut over = false;
    for entry in answer.get("moderationCategories")?.as_array()? {
        let name = entry.get("name")?.as_str()?;
        let confidence = entry.get("confidence")?.as_f64()?;
        if !unit_interval(confidence) {
            return None;
        }
        let threshold = s
            .thresholds
            .get(name)
            .copied()
            .unwrap_or(s.default_threshold);
        over |= confidence > threshold;
    }
    Some(over)
}

#[derive(Default)]
pub struct GoogleTextModerationDriver {
    identities: CloudIdentities,
}

impl GoogleTextModerationDriver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl GuardrailDriver for GoogleTextModerationDriver {
    fn name(&self) -> &'static str {
        "google_text_moderation"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    /// A per-unit priced cloud API (ruling 120): text units, priced by the catalog entry
    /// `google`/`text_moderation` or the instance's `price_override`.
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(chars_metering(CATALOG_MODEL, TEXT_UNIT, CHARS_PER_UNIT))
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
            let url = endpoint(&s.base, "/v1/documents:moderateText")?;
            for piece in pieces {
                let body = json!({ "document": { "type": "PLAIN_TEXT", "content": piece.body } });
                let credential = authorization(cx.cfg, &self.identities).await?;
                let response = send_json(cx.egress, &url, vec![credential], &body).await?;
                cx.units.report(
                    GuardrailUnitName::new(TEXT_UNIT),
                    units_of(piece.body.chars().count(), CHARS_PER_UNIT),
                );
                match over_threshold(&json_answer(&response)?, &s) {
                    Some(true) => return Ok(blocked(self.name(), CATEGORY)),
                    Some(false) => {}
                    None => return Err(DriverFailure::Error),
                }
            }
            Ok(Verdict::Allow)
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
