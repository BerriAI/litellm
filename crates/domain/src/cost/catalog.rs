//! Catalog document: every entry lowered in isolation, plus capability fields and integrity
//! rules (spec §8.8).

use std::collections::{BTreeMap, BTreeSet};

use rust_decimal::Decimal;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::cost::backfill::ModelPrices;
use crate::cost::lower::{LoweredEntry, lower_entry};
use crate::cost::price::Markup;

/// Upper bound of a decompressed catalog document.
pub const MAX_CATALOG_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Capabilities {
    pub provider: Option<String>,
    pub mode: Option<String>,
    /// The endpoint paths the catalog lists for the model; empty when it lists none.
    pub supported_endpoints: Vec<String>,
    pub max_input_tokens: Option<u64>,
    pub max_output_tokens: Option<u64>,
    /// The flags the catalog sets to true (`supports_vision: true` is `vision`).
    pub supports: BTreeSet<String>,
    /// The flags the catalog sets to false: the model is stated not to have them, which is not the
    /// same as the catalog saying nothing (a flag in neither set is unknown).
    pub unsupported: BTreeSet<String>,
    /// The day the provider retires the model, when the catalog lists one.
    pub deprecation_date: Option<jiff::civil::Date>,
}

/// What the catalog says of one capability flag, following the `supports_*` fields of the price
/// document: `true`, `false`, or absent (or not a boolean).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    Supported,
    Unsupported,
    Unknown,
}

impl Capabilities {
    /// The catalog's statement on `flag` (`vision`, `reasoning`, ...).
    pub fn support(&self, flag: &str) -> Support {
        if self.supports.contains(flag) {
            Support::Supported
        } else if self.unsupported.contains(flag) {
            Support::Unsupported
        } else {
            Support::Unknown
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogEntry {
    pub lowered: LoweredEntry,
    pub capabilities: Capabilities,
}

impl CatalogEntry {
    /// The entry whose every rate carries the cost adjustment `markup` (§8.8).
    pub fn with_markup(mut self, markup: Markup) -> CatalogEntry {
        self.lowered.adjustments = self.lowered.adjustments.with_markup(markup);
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LoadReport {
    pub entries_total: usize,
    pub failed: BTreeMap<String, String>,
    pub unrecognized_pricing: BTreeMap<String, usize>,
    pub skipped_keys: BTreeSet<String>,
    pub malformed_capabilities: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct CatalogDocument {
    pub content_sha256: String,
    pub report: LoadReport,
    entries: BTreeMap<String, CatalogEntry>,
    /// Lower-cased model name -> every loaded model spelling it; unique means usable for lookup.
    folded: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogError {
    #[error("catalog is not valid JSON: {0}")]
    Json(String),
    #[error("catalog document is not a JSON object")]
    NotAnObject,
}

#[derive(Debug, Clone)]
pub struct IntegrityLimits {
    pub min_entries: usize,
    pub max_shrink_ratio: Decimal,
}

impl Default for IntegrityLimits {
    fn default() -> Self {
        Self {
            min_entries: 50,
            max_shrink_ratio: Decimal::new(5, 1),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IntegrityError {
    #[error("catalog has {loaded} usable entries, below the minimum {min}")]
    TooFewEntries { loaded: usize, min: usize },
    #[error("catalog shrank from {previous} to {loaded} usable entries")]
    ShrankTooMuch { previous: usize, loaded: usize },
}

const SKIPPED_TOP_LEVEL_KEYS: [&str; 1] = ["sample_spec"];
const SUPPORTS_PREFIX: &str = "supports_";
/// The one capability key the catalog writes without the `supports_` prefix.
const THINKING_ALWAYS_ON: &str = "thinking_always_on";

impl CatalogDocument {
    /// Exact name first; then a case-insensitive match, but only when it is unambiguous.
    pub fn entry(&self, model: &str) -> Option<&CatalogEntry> {
        self.entries.get(model).or_else(|| {
            match self.folded.get(&model.to_lowercase())?.as_slice() {
                [only] => self.entries.get(only),
                _ => None,
            }
        })
    }

    /// The document with the prices of `overrides` laid over its entries (§8.8): the override
    /// rates of a model the catalog lists replace that entry's rates and keep its capabilities, and
    /// a model only the overrides price becomes an entry with no capabilities.
    pub fn with_price_overrides(&self, overrides: &ModelPrices) -> CatalogDocument {
        let mut entries = self.entries.clone();
        let mut folded = self.folded.clone();
        for (model, lowered) in overrides.iter() {
            match entries.get_mut(model) {
                Some(entry) => {
                    entry.lowered = LoweredEntry {
                        prices: entry.lowered.prices.overlaid(&lowered.prices),
                        adjustments: entry.lowered.adjustments.clone(),
                        report: entry.lowered.report.clone(),
                    };
                }
                None => {
                    entries.insert(
                        model.to_owned(),
                        CatalogEntry {
                            lowered: lowered.clone(),
                            capabilities: Capabilities::default(),
                        },
                    );
                    folded
                        .entry(model.to_lowercase())
                        .or_default()
                        .push(model.to_owned());
                }
            }
        }
        CatalogDocument {
            content_sha256: self.content_sha256.clone(),
            report: self.report.clone(),
            entries,
            folded,
        }
    }

    pub fn loaded(&self) -> usize {
        self.entries.len()
    }

    pub fn models(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
}

/// Reads the capability fields; token limits that are present but not integers stay `None`
/// and their field names are returned so the load report can surface them.
fn capabilities(entry: &Map<String, Value>) -> (Capabilities, Vec<String>) {
    let mut malformed = Vec::new();
    let mut count = |key: &str| {
        let value = entry.get(key).filter(|value| !value.is_null())?;
        let parsed = value.as_u64();
        if parsed.is_none() {
            malformed.push(key.to_owned());
        }
        parsed
    };
    let max_input_tokens = count("max_input_tokens");
    let max_output_tokens = count("max_output_tokens");
    let text = |key: &str| entry.get(key).and_then(Value::as_str).map(str::to_owned);
    let capabilities = Capabilities {
        provider: text("litellm_provider"),
        mode: text("mode"),
        supported_endpoints: entry
            .get("supported_endpoints")
            .and_then(Value::as_array)
            .map(|paths| {
                paths
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
        max_input_tokens,
        max_output_tokens,
        supports: flags_set_to(entry, true),
        unsupported: flags_set_to(entry, false),
        deprecation_date: text("deprecation_date").and_then(|date| date.parse().ok()),
    };
    (capabilities, malformed)
}

/// The capability flags of `entry` whose boolean is `state`, without the `supports_` prefix.
fn flags_set_to(entry: &Map<String, Value>, state: bool) -> BTreeSet<String> {
    entry
        .iter()
        .filter(|(_, value)| value.as_bool() == Some(state))
        .filter_map(|(key, _)| {
            key.strip_prefix(SUPPORTS_PREFIX)
                .or((key == THINKING_ALWAYS_ON).then_some(THINKING_ALWAYS_ON))
        })
        .map(str::to_owned)
        .collect()
}

fn load_entry(value: &Value) -> Result<(CatalogEntry, Vec<String>), String> {
    let entry = value
        .as_object()
        .ok_or_else(|| "entry is not a JSON object".to_owned())?;
    let lowered = lower_entry(entry).map_err(|error| error.to_string())?;
    let (capabilities, malformed) = capabilities(entry);
    Ok((
        CatalogEntry {
            lowered,
            capabilities,
        },
        malformed,
    ))
}

/// Lower-case hex SHA-256 of the raw catalog bytes: the identity of a catalog version.
pub fn content_sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Parses a whole catalog document; one bad entry is recorded in the report, never fatal.
pub fn parse_document(bytes: &[u8]) -> Result<CatalogDocument, CatalogError> {
    let root: Value =
        serde_json::from_slice(bytes).map_err(|error| CatalogError::Json(error.to_string()))?;
    let Value::Object(map) = root else {
        return Err(CatalogError::NotAnObject);
    };
    let mut report = LoadReport::default();
    let mut entries = BTreeMap::new();
    for (name, value) in &map {
        if SKIPPED_TOP_LEVEL_KEYS.contains(&name.as_str()) {
            report.skipped_keys.insert(name.clone());
            continue;
        }
        report.entries_total += 1;
        match load_entry(value) {
            Ok((entry, malformed)) => {
                if !malformed.is_empty() {
                    report
                        .malformed_capabilities
                        .insert(name.clone(), malformed);
                }
                for key in &entry.lowered.report.unrecognized_pricing {
                    *report.unrecognized_pricing.entry(key.clone()).or_default() += 1;
                }
                entries.insert(name.clone(), entry);
            }
            Err(reason) => {
                report.failed.insert(name.clone(), reason);
            }
        }
    }
    let mut folded: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for name in entries.keys() {
        folded
            .entry(name.to_lowercase())
            .or_default()
            .push(name.clone());
    }
    Ok(CatalogDocument {
        content_sha256: content_sha256(bytes),
        report,
        entries,
        folded,
    })
}

/// Rejects a catalog that is too small or lost more than `max_shrink_ratio` of the previously
/// loaded entries; only entries that lowered successfully count.
pub fn check_integrity(
    doc: &CatalogDocument,
    previous_loaded: Option<usize>,
    limits: &IntegrityLimits,
) -> Result<(), IntegrityError> {
    let loaded = doc.loaded();
    if loaded < limits.min_entries {
        return Err(IntegrityError::TooFewEntries {
            loaded,
            min: limits.min_entries,
        });
    }
    if let Some(previous) = previous_loaded {
        let floor = Decimal::from(previous) * (Decimal::ONE - limits.max_shrink_ratio);
        if Decimal::from(loaded) < floor {
            return Err(IntegrityError::ShrankTooMuch { previous, loaded });
        }
    }
    Ok(())
}
