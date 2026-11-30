use litellm_cost::money::UnitPrice;
use litellm_cost::schedule::{UtcWindow, Weekday};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use serde_with::de::DeserializeAsWrap;

use crate::error::{Error, Repr, pointer_child, pointer_for_key};
use crate::scheduled::{EFFECTIVE_AT, SCHEDULED_PRICING, SOURCE, effective_at, is_price_key};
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
}

/// One `scheduled_pricing` entry: the moment it takes effect and the price keys it replaces
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledChange {
    pub effective_at: jiff::Timestamp,
    pub prices: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OffPeakBlock {
    pub hours_utc: Option<UtcHours>,
    pub windows: Option<Vec<OffPeakWindow>>,
    pub weekday_timezone: Option<String>,
    pub prices: Vec<FlatPrice>,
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

    pub(crate) fn tier_rows(&mut self, value: &Value) -> Option<Vec<TierRow>> {
        let path = pointer_for_key("tiered_pricing");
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
            ..TierRow::default()
        };
        for (name, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
            let key = format!("{display_path}.{name}");
            let child_path = pointer_child(&path, name);
            match name.as_str() {
                "range" => row.range = self.bounds(child_path, value),
                "max_results_range" => row.max_results_range = self.bounds(child_path, value),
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

    pub(crate) fn scheduled(&mut self, value: &Value) -> Option<Vec<ScheduledChange>> {
        let path = pointer_for_key(SCHEDULED_PRICING);
        let entries: Vec<Value> = self.value(path.clone(), value)?;
        Some(
            entries
                .iter()
                .enumerate()
                .filter_map(|(index, entry)| {
                    self.scheduled_change(format!("{path}/{index}"), entry)
                })
                .collect(),
        )
    }

    /// Every key but `effective_at` and `source` is a price the entry replaces, checked as the row's own key of
    /// that name is. `null` removes the price
    fn scheduled_change(&mut self, path: String, value: &Value) -> Option<ScheduledChange> {
        let fields = self.object(&path, value)?;
        let mut prices = Vec::new();
        for (name, value) in fields {
            let child_path = pointer_child(&path, name);
            match name.as_str() {
                EFFECTIVE_AT => {}
                SOURCE => {
                    self.value::<String>(child_path, value);
                }
                name if !is_price_key(name) => self
                    .problems
                    .push(Error::new(child_path, Repr::UnknownBlockKey)),
                name => {
                    prices.push(name.to_owned());
                    self.scheduled_price(name, child_path, value);
                }
            }
        }
        if prices.is_empty() {
            self.problems
                .push(Error::new(path.clone(), Repr::NoScheduledPrices));
        }
        let at_path = pointer_child(&path, EFFECTIVE_AT);
        let Some(effective_at) = fields
            .get(EFFECTIVE_AT)
            .and_then(Value::as_str)
            .and_then(effective_at)
        else {
            self.problems
                .push(Error::new(at_path, Repr::InvalidEffectiveAt));
            return None;
        };
        Some(ScheduledChange {
            effective_at,
            prices,
        })
    }

    fn scheduled_price(&mut self, name: &str, path: String, value: &Value) {
        let mut found = Vec::new();
        let mut nested = Reader {
            problems: &mut found,
        };
        match name {
            _ if value.is_null() => {}
            "tiered_pricing" => {
                nested.tier_rows(value);
            }
            "search_context_cost_per_query" => {
                nested.value::<SearchContextCostPerQuery>(String::new(), value);
            }
            _ => {
                nested.value::<UnitPrice>(String::new(), value);
            }
        }
        self.problems.extend(found.into_iter().map(|problem| {
            let below = problem
                .path()
                .strip_prefix("/tiered_pricing")
                .unwrap_or(problem.path())
                .to_owned();
            problem.at(format!("{path}{below}"))
        }));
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
