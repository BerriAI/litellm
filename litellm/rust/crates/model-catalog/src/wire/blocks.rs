use std::collections::BTreeMap;
use std::sync::LazyLock;

use fancy_regex::Regex;
use litellm_cost::money::UnitPrice;
use litellm_cost::price::ServiceTier;
use litellm_cost::schedule::{UtcWindow, Weekday};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use serde_with::de::DeserializeAsWrap;

use crate::error::{Error, Repr, pointer_child, pointer_for_key};
use crate::wire::flat_key::FlatKey;
use crate::wire::lax::Count;

/// A flat price key with its spelling, kept so problems can name it.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatPrice {
    pub key: String,
    pub path: String,
    pub flat: FlatKey,
    pub price: UnitPrice,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TierRow {
    pub path: String,
    pub range: Option<[u64; 2]>,
    pub max_results_range: Option<[u64; 2]>,
    pub prices: Vec<FlatPrice>,
    pub(crate) use_registered_text_output: Option<bool>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OffPeakBlock {
    pub hours_utc: Option<UtcHours>,
    pub windows: Option<Vec<OffPeakWindow>>,
    pub weekday_timezone: Option<String>,
    pub prices: Vec<FlatPrice>,
    pub(crate) registered_reasoning_by_tier: Option<BTreeMap<ServiceTier, UnitPrice>>,
}

/// One UTC window or a list of them.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum UtcHours {
    Single(UtcWindow),
    Multiple(Vec<UtcWindow>),
}

/// One off-peak window entry inside `windows`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OffPeakWindow {
    pub hours_utc: UtcHours,
    pub weekdays: Option<Vec<Weekday>>,
}

/// USD cost per web search query, keyed by search context size.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SearchContextCostPerQuery {
    pub search_context_size_low: Option<UnitPrice>,
    pub search_context_size_medium: Option<UnitPrice>,
    pub search_context_size_high: Option<UnitPrice>,
}

/// One `scheduled_pricing` entry as written, which the Python host applies to the row once its time has passed.
/// A key written as null removes that price from the row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScheduledChange {
    pub effective_at: String,
    pub source: Option<String>,
    pub prices: Vec<FlatPrice>,
    pub tier_rows: Option<Vec<TierRow>>,
    pub search_context: Option<SearchContextCostPerQuery>,
    pub web_search_tool: Option<SearchContextCostPerQuery>,
}

/// A leap day in a year that has none still matches, so the reader also parses the time.
pub(crate) const EFFECTIVE_AT_PATTERN: &str = concat!(
    r"^\d{4}-((0[13578]|1[02])-(0[1-9]|[12]\d|3[01])|(0[469]|11)-(0[1-9]|[12]\d|30)|02-(0[1-9]|[12]\d))",
    r"T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(Z|[+-]\d{2}:\d{2})$",
);

#[derive(Clone, Debug, PartialEq)]
struct EffectiveAt(String);

impl<'de> Deserialize<'de> for EffectiveAt {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        static PATTERN: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(EFFECTIVE_AT_PATTERN).expect("effective_at pattern compiles")
        });
        let written = String::deserialize(deserializer)?;
        let is_a_time = PATTERN.is_match(&written).unwrap_or(false)
            && written.parse::<jiff::Timestamp>().is_ok();
        if !is_a_time {
            return Err(serde::de::Error::custom(format!(
                "effective_at {written:?} is not a timestamp to the second with Z or a UTC offset, \
                 like 2026-12-01T00:00:00Z"
            )));
        }
        Ok(Self(written))
    }
}

#[derive(Deserialize)]
struct Dated {
    effective_at: EffectiveAt,
    source: Option<String>,
}

impl UtcHours {
    pub fn windows(&self) -> &[UtcWindow] {
        match self {
            Self::Single(window) => std::slice::from_ref(window),
            Self::Multiple(windows) => windows,
        }
    }
}

pub(crate) struct Reader<'a> {
    pub(crate) problems: &'a mut Vec<Error>,
}

impl Reader<'_> {
    pub(crate) fn value<T: DeserializeOwned>(&mut self, path: String, value: &Value) -> Option<T> {
        T::deserialize(value)
            .map_err(|error| self.problems.push(Error::new(path, Repr::Invalid(error))))
            .ok()
    }

    pub(crate) fn price(
        &mut self,
        key: String,
        path: String,
        flat: FlatKey,
        value: &Value,
    ) -> Option<FlatPrice> {
        let price = self.value(path.clone(), value)?;
        Some(FlatPrice {
            key,
            path,
            flat,
            price,
        })
    }

    fn object<'v>(&mut self, path: &str, value: &'v Value) -> Option<&'v Map<String, Value>> {
        match value {
            Value::Object(fields) => Some(fields),
            other => self
                .value::<Map<String, Value>>(path.to_owned(), other)
                .and(None),
        }
    }

    fn block_price(
        &mut self,
        name: &str,
        key: String,
        path: String,
        value: &Value,
    ) -> Option<FlatPrice> {
        let Some(flat) = FlatKey::parse(name) else {
            self.problems.push(Error::new(path, Repr::UnknownBlockKey));
            return None;
        };
        self.price(key, path, flat, value)
    }

    pub(crate) fn scheduled(
        &mut self,
        path: String,
        value: &Value,
    ) -> Option<Vec<ScheduledChange>> {
        let entries: Vec<Value> = self.value(path.clone(), value)?;
        Some(
            entries
                .iter()
                .enumerate()
                .filter_map(|(index, entry)| self.scheduled_change(&path, index, entry))
                .collect(),
        )
    }

    /// Every key is checked even when the date is bad, so one read lists all of an entry's problems
    fn scheduled_change(
        &mut self,
        parent: &str,
        index: usize,
        value: &Value,
    ) -> Option<ScheduledChange> {
        let path = format!("{parent}/{index}");
        let fields = self.object(&path, value)?;
        let dated: Option<Dated> = self.value(path.clone(), value);
        let mut change = ScheduledChange::default();
        for (name, value) in fields {
            let child_path = pointer_child(&path, name);
            match name.as_str() {
                "effective_at" | "source" => (),
                "tiered_pricing" if value.is_null() => (),
                "tiered_pricing" => change.tier_rows = self.tier_rows(child_path, value),
                "search_context_cost_per_query" => {
                    change.search_context = self.value::<Option<_>>(child_path, value).flatten();
                }
                "web_search_tool_cost_per_query" => {
                    change.web_search_tool = self.value::<Option<_>>(child_path, value).flatten();
                }
                _ if value.is_null() && FlatKey::parse(name).is_some() => (),
                _ => change.prices.extend(self.block_price(
                    name,
                    format!("scheduled_pricing[{index}].{name}"),
                    child_path,
                    value,
                )),
            }
        }
        let Dated {
            effective_at,
            source,
        } = dated?;
        Some(ScheduledChange {
            effective_at: effective_at.0,
            source,
            ..change
        })
    }

    pub(crate) fn tier_rows(&mut self, path: String, value: &Value) -> Option<Vec<TierRow>> {
        let rows: Vec<Value> = self.value(path.clone(), value)?;
        Some(
            rows.iter()
                .enumerate()
                .filter_map(|(index, row)| self.tier_row(path.clone(), index, row))
                .collect(),
        )
    }

    fn tier_row(&mut self, parent: String, index: usize, value: &Value) -> Option<TierRow> {
        let path = format!("{parent}/{index}");
        let display_path = format!("tiered_pricing[{index}]");
        let fields = self.object(&path, value)?;
        let mut row = TierRow {
            path: path.clone(),
            use_registered_text_output: fields
                .get("_use_registered_text_output")
                .filter(|value| !value.is_null())
                .and_then(|value| {
                    self.value(pointer_child(&path, "_use_registered_text_output"), value)
                }),
            ..TierRow::default()
        };
        for (name, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
            let key = format!("{display_path}.{name}");
            let child_path = pointer_child(&path, name);
            match name.as_str() {
                "range" => row.range = self.bounds(child_path, value),
                "max_results_range" => row.max_results_range = self.bounds(child_path, value),
                "_use_registered_text_output" => (),
                _ => row
                    .prices
                    .extend(self.block_price(name, key, child_path, value)),
            }
        }
        Some(row)
    }

    fn bounds(&mut self, path: String, value: &Value) -> Option<[u64; 2]> {
        DeserializeAsWrap::<[u64; 2], [Count; 2]>::deserialize(value)
            .map(DeserializeAsWrap::into_inner)
            .map_err(|error| self.problems.push(Error::new(path, Repr::Invalid(error))))
            .ok()
    }

    /// A malformed window is reported and the well-formed ones are kept, since Python skips only the window it cannot read
    fn utc_hours(&mut self, path: String, value: &Value) -> Option<UtcHours> {
        self.value(path, value).or_else(|| well_formed_hours(value))
    }

    fn off_peak_windows(&mut self, path: String, value: &Value) -> Option<Vec<OffPeakWindow>> {
        let Value::Array(rules) = value else {
            return self.value(path, value);
        };
        Some(
            rules
                .iter()
                .enumerate()
                .filter_map(|(index, rule)| self.off_peak_window(format!("{path}/{index}"), rule))
                .collect(),
        )
    }

    /// A malformed rule is reported, then read the way Python reads it: without hours it is dropped, a malformed
    /// weekday is left out, and weekdays that are not a list match no day
    fn off_peak_window(&mut self, path: String, value: &Value) -> Option<OffPeakWindow> {
        self.value(path, value).or_else(|| {
            let rule = value.as_object()?;
            Some(OffPeakWindow {
                hours_utc: well_formed_hours(rule.get("hours_utc")?)?,
                weekdays: match rule.get("weekdays") {
                    None | Some(Value::Null) => None,
                    Some(Value::Array(days)) => Some(
                        days.iter()
                            .filter_map(|day| Weekday::deserialize(day).ok())
                            .collect(),
                    ),
                    Some(_) => Some(Vec::new()),
                },
            })
        })
    }

    pub(crate) fn off_peak(&mut self, value: &Value) -> Option<OffPeakBlock> {
        let path = pointer_for_key("off_peak_pricing");
        let fields = self.object(&path, value)?;
        let mut block = OffPeakBlock::default();
        for (name, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
            let key = format!("off_peak_pricing.{name}");
            let child_path = pointer_child(&path, name);
            match name.as_str() {
                "hours_utc" => block.hours_utc = self.utc_hours(child_path, value),
                "windows" => block.windows = self.off_peak_windows(child_path, value),
                "weekday_timezone" => block.weekday_timezone = self.value(child_path, value),
                "_registered_reasoning_by_tier" => {
                    block.registered_reasoning_by_tier = self.value(child_path, value);
                }
                _ => block
                    .prices
                    .extend(self.block_price(name, key, child_path, value)),
            }
        }
        Some(block)
    }
}

fn well_formed_hours(value: &Value) -> Option<UtcHours> {
    match value {
        Value::Array(windows) => Some(UtcHours::Multiple(
            windows
                .iter()
                .filter_map(|window| UtcWindow::deserialize(window).ok())
                .collect(),
        )),
        single => UtcWindow::deserialize(single).ok().map(UtcHours::Single),
    }
}
