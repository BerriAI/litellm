//! Backfill pricing of `price_missing` usage (spec §8.4.2.3, plan D37): a price-override version
//! prices a model by catalog price fields, and the meters a call could not be priced for are
//! priced again under it.
//!
//! An override version is a complete snapshot: `{"model_price_overrides": {"<model>": {<catalog price
//! fields>}}}`, each entry lowered by the same rules as a catalog entry.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::cost::apply::{CostBreakdown, CostError, CostLine, PricingContext, apply};
use crate::cost::lower::{LoweredEntry, PriceError, lower_override_entry};
use crate::cost::meter::{CacheReadMode, Meter, TokenKind};
use crate::money::Money;
use crate::usage::detail::UsageDetail;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OverrideError {
    #[error("price override content is not an object whose `model_price_overrides` is an object")]
    Shape,
}

/// The model prices of one override version.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelPrices {
    entries: BTreeMap<String, LoweredEntry>,
}

impl ModelPrices {
    /// The entry of `model` served by `provider`: the model's own name, else
    /// `<provider>/<model>` (the catalog's lookup rule).
    pub fn lookup(&self, provider: &str, model: &str) -> Option<&LoweredEntry> {
        self.entries
            .get(model)
            .or_else(|| self.entries.get(&format!("{provider}/{model}")))
    }

    /// Every model the version prices, with its lowered entry.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &LoweredEntry)> {
        self.entries
            .iter()
            .map(|(model, entry)| (model.as_str(), entry))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// An override version read: its usable prices and the entries rejected, by model, with the
/// reason (a rejected entry prices nothing, like an unpriced catalog model).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedOverrides {
    pub prices: ModelPrices,
    pub rejected: BTreeMap<String, PriceError>,
}

/// Lowers the model prices of an override version. Content without `model_price_overrides` prices no model
/// (the empty revision 0).
pub fn parse_model_prices(content: &Value) -> Result<ParsedOverrides, OverrideError> {
    let Value::Object(root) = content else {
        return Err(OverrideError::Shape);
    };
    let models = match root.get("model_price_overrides") {
        None => return Ok(ParsedOverrides::default()),
        Some(Value::Object(models)) => models,
        Some(_) => return Err(OverrideError::Shape),
    };
    let mut parsed = ParsedOverrides::default();
    for (model, entry) in models {
        let lowered = match entry {
            Value::Object(fields) => lower_override_entry(fields),
            _ => Err(PriceError::InvalidShape {
                field: model.clone(),
            }),
        };
        match lowered {
            Ok(lowered) => {
                parsed.prices.entries.insert(model.clone(), lowered);
            }
            Err(error) => {
                parsed.rejected.insert(model.clone(), error);
            }
        }
    }
    Ok(parsed)
}

/// Whether the call priced its text cache reads as explicit (Gemini `cachedContent`): a cache read
/// the original could not price carries its mode in `missing`, so the context is restored from it.
/// A call whose explicit cache read was priced is not repriced for it, so the mode is moot then.
pub fn explicit_cache(missing: &BTreeSet<Meter>) -> bool {
    missing.iter().any(|meter| {
        matches!(
            meter,
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Explicit
            }
        )
    })
}

/// The amount the override `entry` adds for a call that settled with `missing` unpriced: the
/// call's usage priced under `entry` at `ctx`, restricted to the meters in `missing`. Meters the
/// original already billed stay as billed, and a meter `entry` still does not price stays in the
/// result's `price_missing`. A detail without metered usage adds nothing. The caller subtracts what earlier
/// adjustments added, so the result is net: when a later version lowers one meter and prices
/// another, the new meter's amount is first absorbed by what the lowered meter was over-billed.
pub fn adjustment(
    original: &UsageDetail,
    missing: &BTreeSet<Meter>,
    entry: &LoweredEntry,
    ctx: &PricingContext,
) -> Result<CostBreakdown, CostError> {
    let priced = match original.usage() {
        Some(usage) => apply(&entry.prices, &entry.adjustments, usage, ctx)?,
        None => CostBreakdown {
            total: Money::ZERO,
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: ctx.price_version,
        },
    };
    let lines: Vec<CostLine> = priced
        .lines
        .into_iter()
        .filter(|line| missing.contains(&line.meter))
        .collect();
    let total = lines
        .iter()
        .try_fold(Money::ZERO, |sum, line| sum.checked_add(line.amount))?;
    Ok(CostBreakdown {
        total,
        lines,
        price_missing: priced
            .price_missing
            .intersection(missing)
            .cloned()
            .collect(),
        price_tier_fallback: priced
            .price_tier_fallback
            .intersection(missing)
            .cloned()
            .collect(),
        price_version: ctx.price_version,
    })
}
