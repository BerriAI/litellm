//! `azure/prompt_shield` (§8.20.10): Azure AI Content Safety `text:shieldPrompt`. Every text is
//! sent as the `userPrompt` of its own call (stretches of at most `max_chunk_chars`), and the
//! request is blocked when the answer says an attack was detected. An answer without a boolean
//! `attackDetected` is a failure, never an allow.
//!
//! Billing is by text record. The unit size (1000 characters) and the free and paid tiers are
//! from the design, not from the API reference, and are unverified. Both tiers declare and report
//! the record. The free tier states its price, an explicit 0.0 (ruling 14), so it is never priced
//! by a missing catalog row. The paid tier's price comes from the catalog. An instance's price
//! override replaces either.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::money::UnitPrice;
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

const CATEGORY: &str = "azure_prompt_shield";
const CATALOG_MODEL: &str = "prompt_shield";
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=1_000_000;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum CostTier {
    #[default]
    Free,
    Paid,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    #[serde(default)]
    allow_insecure_http: bool,
    #[serde(default)]
    cost_tier: CostTier,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    tier: CostTier,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    check_credential(cfg)?;
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        tier: wire.cost_tier,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

fn attack_detected(answer: &Value) -> Option<bool> {
    answer
        .get("userPromptAnalysis")?
        .get("attackDetected")?
        .as_bool()
}

#[derive(Debug, Default)]
pub struct AzurePromptShieldDriver;

impl AzurePromptShieldDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for AzurePromptShieldDriver {
    fn name(&self) -> &'static str {
        "azure/prompt_shield"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    /// Metered in text records on both tiers; a config that does not parse is priced as the paid tier
    /// (by the catalog), never as free.
    fn metering(&self, cfg: &ResolvedGuardrail) -> DriverMetering {
        let tier = parse::<Config>(cfg).map_or(CostTier::Paid, |wire| wire.cost_tier);
        let unit_prices = match tier {
            CostTier::Free => {
                BTreeMap::from([(GuardrailUnitName::new(TEXT_RECORD_UNIT), UnitPrice::ZERO)])
            }
            CostTier::Paid => BTreeMap::new(),
        };
        DriverMetering::Metered(text_record_metering(CATALOG_MODEL, false, unit_prices))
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
                let body = json!({ "userPrompt": piece.body, "documents": [] });
                let answer = post(cx.cfg, cx.egress, &s.base, "text:shieldPrompt", &body).await?;
                cx.units.report(
                    GuardrailUnitName::new(TEXT_RECORD_UNIT),
                    text_records(piece.body.chars().count()),
                );
                match attack_detected(&answer) {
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
