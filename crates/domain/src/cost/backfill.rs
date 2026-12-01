//! Backfill pricing of `price_missing` usage (spec §8.4.2.3, plan D37): a price-override version
//! prices a model by catalog price fields, and the meters a call could not be priced for are
//! priced again under it.
//!
//! An override version is a complete snapshot: `{"model_price_overrides": {"<model>": {<catalog price
//! fields>}}}`, each entry lowered by the same rules as a catalog entry. The version also holds the
//! entries of each organization (`org_price_overrides`) and the live cost adjustments
//! (`cost_adjustments`).

use std::collections::{BTreeMap, BTreeSet};

use rust_decimal::Decimal;
use serde_json::Value;

use crate::cost::apply::{CostBreakdown, CostError, CostLine, PricingContext, apply};
use crate::cost::lower::{LoweredEntry, PriceError, lower_override_entry};
use crate::cost::meter::{CacheReadMode, Meter, TokenKind};
use crate::cost::price::Markup;
use crate::ids::{ModelGroupId, OrgId};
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
    match root.get(MODEL_PRICES_KEY) {
        None => Ok(ParsedOverrides::default()),
        Some(Value::Object(models)) => Ok(lower_models(models)),
        Some(_) => Err(OverrideError::Shape),
    }
}

/// The key of the gateway-wide entries in an override version.
const MODEL_PRICES_KEY: &str = "model_price_overrides";
/// The key of the entries of one organization's private deployments: `{"<org id>": {"<model>":
/// {<price fields>}}}`. Such an entry prices the organization's own deployments only; the
/// gateway-wide entries and the catalog price everything else.
pub const ORG_PRICES_KEY: &str = "org_price_overrides";
const ADJUSTMENTS_KEY: &str = "cost_adjustments";

/// Lowers the entries organizations hold, by organization. A malformed organization id or map
/// is rejected as a whole (`OverrideError::Shape`): an entry that cannot be attributed to its
/// organization is never applied to another.
pub fn parse_org_prices(
    content: &Value,
) -> Result<BTreeMap<OrgId, ParsedOverrides>, OverrideError> {
    let Value::Object(root) = content else {
        return Err(OverrideError::Shape);
    };
    let orgs = match root.get(ORG_PRICES_KEY) {
        None => return Ok(BTreeMap::new()),
        Some(Value::Object(orgs)) => orgs,
        Some(_) => return Err(OverrideError::Shape),
    };
    orgs.iter()
        .map(|(org, models)| {
            let org: OrgId = org.parse().map_err(|_| OverrideError::Shape)?;
            let Value::Object(models) = models else {
                return Err(OverrideError::Shape);
            };
            Ok((org, lower_models(models)))
        })
        .collect()
}

fn lower_models(models: &serde_json::Map<String, Value>) -> ParsedOverrides {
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
    parsed
}

/// What a cost adjustment applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdjustmentScope {
    Provider(String),
    ModelGroup(ModelGroupId),
}

/// One live adjustment of an override version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustmentRule {
    pub id: String,
    pub scope: AdjustmentScope,
    pub margin: Decimal,
    pub discount: Decimal,
    pub effective_from: jiff::Timestamp,
    pub effective_to: Option<jiff::Timestamp>,
}

impl AdjustmentRule {
    /// Whether the rule is in force at `at`: from its start up to, not including, its end.
    fn in_force(&self, at: jiff::Timestamp) -> bool {
        self.effective_from <= at && self.effective_to.is_none_or(|to| at < to)
    }

    fn markup(&self) -> Markup {
        Markup {
            id: self.id.clone(),
            margin: self.margin,
            discount: self.discount,
        }
    }
}

/// The cost adjustments of an override version, with the rows rejected and why. A rejected row
/// adjusts nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CostAdjustments {
    rules: Vec<AdjustmentRule>,
    pub rejected: Vec<(String, String)>,
}

impl CostAdjustments {
    /// Reads `cost_adjustments` of an override version; content without it adjusts nothing.
    pub fn parse(content: &Value) -> Result<CostAdjustments, OverrideError> {
        let Value::Object(root) = content else {
            return Err(OverrideError::Shape);
        };
        let rows = match root.get(ADJUSTMENTS_KEY) {
            None => return Ok(CostAdjustments::default()),
            Some(Value::Array(rows)) => rows,
            Some(_) => return Err(OverrideError::Shape),
        };
        let mut parsed = CostAdjustments::default();
        for row in rows {
            match adjustment_rule(row) {
                Ok(rule) => parsed.rules.push(rule),
                Err(reason) => {
                    let id = row
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("?")
                        .to_owned();
                    parsed.rejected.push((id, reason));
                }
            }
        }
        Ok(parsed)
    }

    /// The adjustment applying to a call of a deployment of `group` (when known) served by `provider`
    /// at `at`:
    /// the group's own adjustment when it has one in force, else the provider's; adjustments never
    /// stack. The ledger writer allows no two adjustments of one target in force at once.
    pub fn resolve(
        &self,
        provider: &str,
        group: Option<ModelGroupId>,
        at: jiff::Timestamp,
    ) -> Option<Markup> {
        let in_force = || self.rules.iter().filter(|rule| rule.in_force(at));
        in_force()
            .find(|rule| {
                group.is_some_and(|group| rule.scope == AdjustmentScope::ModelGroup(group))
            })
            .or_else(|| {
                in_force().find(|rule| {
                    matches!(&rule.scope, AdjustmentScope::Provider(name) if name == provider)
                })
            })
            .map(AdjustmentRule::markup)
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}

fn adjustment_rule(row: &Value) -> Result<AdjustmentRule, String> {
    let text = |key: &str| row.get(key).and_then(Value::as_str);
    let required = |key: &str| text(key).ok_or_else(|| format!("`{key}` is missing"));
    let decimal = |key: &str| {
        required(key)?
            .parse::<Decimal>()
            .map_err(|_| format!("`{key}` is not a decimal"))
    };
    let timestamp = |raw: &str, key: &str| {
        raw.parse::<jiff::Timestamp>()
            .map_err(|_| format!("`{key}` is not a timestamp"))
    };
    let scope = match (text("provider"), text("model_group_id")) {
        (Some(provider), None) => AdjustmentScope::Provider(provider.to_owned()),
        (None, Some(group)) => AdjustmentScope::ModelGroup(
            group
                .parse()
                .map_err(|_| "`model_group_id` is not a model group id".to_owned())?,
        ),
        _ => return Err("exactly one of `provider` and `model_group_id` is required".to_owned()),
    };
    let margin = decimal("margin")?;
    let discount = decimal("discount")?;
    if margin.is_sign_negative() || discount.is_sign_negative() || discount >= Decimal::ONE {
        return Err("`margin` must not be negative and `discount` must be in [0, 1)".to_owned());
    }
    Ok(AdjustmentRule {
        id: required("id")?.to_owned(),
        scope,
        margin,
        discount,
        effective_from: timestamp(required("effective_from")?, "effective_from")?,
        effective_to: text("effective_to")
            .map(|raw| timestamp(raw, "effective_to"))
            .transpose()?,
    })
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
