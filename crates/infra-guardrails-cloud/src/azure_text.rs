//! `azure/text_moderations` (§8.20.10): Azure AI Content Safety `text:analyze`. Every text is
//! sent in stretches of at most `max_chunk_chars` characters (the reference limits one text to
//! 10 000 code points) and a request is blocked as soon as one category reaches its severity
//! threshold or a blocklist matches. An answer that does not name every category asked for is
//! a failure, never an allow.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::usage::GuardrailUnitName;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::azure::{
    DEFAULT_CHUNK_CHARS, TEXT_RECORD_UNIT, check_credential, post, text_record_metering,
    text_records,
};
use litellm_infra_guardrails_core::native::{
    blocked, checked_base, max_calls, pieces, within_bound,
};

const CATEGORY: &str = "azure_text_moderation";
const CATALOG_MODEL: &str = "text_moderations";
const CATEGORIES: [&str; 4] = ["Hate", "SelfHarm", "Sexual", "Violence"];
const SEVERITY_MAX: u8 = 7;
const DEFAULT_SEVERITY_THRESHOLD: u8 = 4;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=10_000;
const BLOCKLISTS_MAX: usize = 100;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    #[serde(default)]
    allow_insecure_http: bool,
    severity_threshold: Option<u8>,
    #[serde(default)]
    category_thresholds: BTreeMap<String, u8>,
    #[serde(default)]
    blocklist_names: Vec<String>,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    thresholds: BTreeMap<&'static str, u8>,
    blocklists: Vec<String>,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    check_credential(cfg)?;
    let default = wire
        .severity_threshold
        .unwrap_or(DEFAULT_SEVERITY_THRESHOLD);
    if default > SEVERITY_MAX {
        return Err(invalid("severity_threshold"));
    }
    if let Some(unknown) = wire
        .category_thresholds
        .iter()
        .find(|(name, level)| !CATEGORIES.contains(&name.as_str()) || **level > SEVERITY_MAX)
    {
        return Err(invalid(&format!("category_thresholds.{}", unknown.0)));
    }
    if wire.blocklist_names.len() > BLOCKLISTS_MAX
        || wire.blocklist_names.iter().any(String::is_empty)
    {
        return Err(invalid("blocklist_names"));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        thresholds: CATEGORIES
            .iter()
            .map(|name| {
                (
                    *name,
                    wire.category_thresholds
                        .get(*name)
                        .copied()
                        .unwrap_or(default),
                )
            })
            .collect(),
        blocklists: wire.blocklist_names,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

fn request_body(s: &Settings, text: &str) -> Value {
    let mut body = json!({
        "text": text,
        "categories": CATEGORIES,
        "outputType": "EightSeverityLevels",
    });
    if let (false, Some(map)) = (s.blocklists.is_empty(), body.as_object_mut()) {
        map.insert("blocklistNames".to_owned(), json!(s.blocklists));
        map.insert("haltOnBlocklistHit".to_owned(), json!(true));
    }
    body
}

/// Whether the answer calls for blocking. `None` when it does not name a severity for every
/// category that was asked for.
fn reaches_threshold(answer: &Value, s: &Settings) -> Option<bool> {
    let analysed = answer.get("categoriesAnalysis")?.as_array()?;
    let mut hit = false;
    for (category, threshold) in &s.thresholds {
        let severity = analysed
            .iter()
            .find(|entry| entry.get("category").and_then(Value::as_str) == Some(category))?
            .get("severity")?
            .as_u64()?;
        hit |= severity >= u64::from(*threshold);
    }
    let matched = answer
        .get("blocklistsMatch")
        .and_then(Value::as_array)
        .is_some_and(|m| !m.is_empty());
    Some(hit || matched)
}

#[derive(Debug, Default)]
pub struct AzureTextModerationDriver;

impl AzureTextModerationDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AzureTextModerationDriver {
    fn name(&self) -> &'static str {
        "azure/text_moderations"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    /// A per-unit priced cloud API (ruling 120): text records, priced by the catalog entry
    /// `azure`/`text_moderations` or the instance's `price_override`.
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(text_record_metering(CATALOG_MODEL, true, BTreeMap::new()))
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
            for piece in pieces {
                let answer = post(
                    cx.cfg,
                    cx.egress,
                    &s.base,
                    "text:analyze",
                    &request_body(&s, &piece.body),
                )
                .await?;
                cx.units.report(
                    GuardrailUnitName::new(TEXT_RECORD_UNIT),
                    text_records(piece.body.chars().count()),
                );
                match reaches_threshold(&answer, &s) {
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
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
