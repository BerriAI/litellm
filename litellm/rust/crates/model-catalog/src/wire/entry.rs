use std::collections::BTreeMap;

use litellm_cost::money::{DiscountMultiplier, Multiplier, UnitPrice};
use litellm_cost::price::Prices;
use serde_json::{Map, Value};

use crate::error::{Error, Repr, pointer_child, pointer_for_key};
use crate::wire::attributes::Attributes;
use crate::wire::blocks::{
    Dated, FlatPrice, OffPeakBlock, Reader, SearchContextCostPerQuery, TierRow,
};
use crate::wire::flat_key::FlatKey;

pub type Fields = Map<String, Value>;

pub(crate) const DATING_KEYS: [&str; 2] = ["effective_at", "source"];

pub(crate) const SCHEDULED_PRICE_BLOCKS: [&str; 12] = [
    "tiered_pricing",
    "off_peak_pricing",
    "search_context_cost_per_query",
    "web_search_tool_cost_per_query",
    "guardrail_cost_per_unit",
    "output_cost_per_video_clip",
    "regional_endpoint_uplift_multiplier",
    "regional_processing_uplift_multiplier_eu",
    "regional_processing_uplift_multiplier_us",
    "fedramp_uplift_multiplier",
    "background_completion_window_discount_multiplier_2h",
    "background_completion_window_discount_multiplier_8h",
];

/// One `scheduled_pricing` entry as written, which the Python host applies to the row once its time has passed.
/// A key written as null removes that price from the row.
#[derive(Debug)]
pub struct ScheduledChange {
    pub effective_at: String,
    pub source: Option<String>,
    pub prices: EntryWire,
}

/// One catalog entry as written. Every non-null key lands in exactly one field, and a known key
/// with a bad value is kept out and listed in `problems`.
#[derive(Debug, Default)]
pub struct EntryWire {
    pub attributes: Attributes,
    pub prices: Vec<FlatPrice>,
    pub capabilities: BTreeMap<String, bool>,
    pub tier_rows: Option<Vec<TierRow>>,
    pub off_peak: Option<OffPeakBlock>,
    pub search_context: Option<SearchContextCostPerQuery>,
    pub guardrail: Option<BTreeMap<String, UnitPrice>>,
    pub output_cost_per_video_clip: Option<BTreeMap<String, BTreeMap<String, UnitPrice>>>,
    pub regional_endpoint_uplift: Option<Multiplier>,
    pub residency_uplift_eu: Option<Multiplier>,
    pub residency_uplift_us: Option<Multiplier>,
    pub fedramp_uplift: Option<Multiplier>,
    pub completion_window_discount_2h: Option<DiscountMultiplier>,
    pub completion_window_discount_8h: Option<DiscountMultiplier>,
    pub scheduled: Option<Vec<ScheduledChange>>,
    pub unknown: Fields,
    pub problems: Vec<Error>,
    /// Kept apart from `problems` so a bad future price never changes how the row reads now
    pub scheduled_problems: Vec<Error>,
}

impl EntryWire {
    pub fn read(fields: &Fields) -> Self {
        let mut problems = Vec::new();
        let mut wire = Self::default();
        let mut reader = Reader {
            problems: &mut problems,
        };
        for (key, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
            wire.read_key(&mut reader, key, value);
        }
        Self { problems, ..wire }
    }

    fn read_key(&mut self, reader: &mut Reader<'_>, key: &str, value: &Value) {
        let path = || pointer_for_key(key);
        match key {
            "tiered_pricing" => self.tier_rows = reader.tier_rows(path(), value),
            "off_peak_pricing" => self.off_peak = reader.off_peak(value),
            "search_context_cost_per_query" => self.search_context = reader.value(path(), value),
            "guardrail_cost_per_unit" => self.guardrail = reader.value(path(), value),
            "output_cost_per_video_clip" => {
                self.output_cost_per_video_clip = reader.value(path(), value)
            }
            "regional_endpoint_uplift_multiplier" => {
                self.regional_endpoint_uplift = reader.value(path(), value)
            }
            "regional_processing_uplift_multiplier_eu" => {
                self.residency_uplift_eu = reader.value(path(), value)
            }
            "regional_processing_uplift_multiplier_us" => {
                self.residency_uplift_us = reader.value(path(), value)
            }
            "fedramp_uplift_multiplier" => self.fedramp_uplift = reader.value(path(), value),
            "background_completion_window_discount_multiplier_2h" => {
                self.completion_window_discount_2h = reader.value(path(), value)
            }
            "background_completion_window_discount_multiplier_8h" => {
                self.completion_window_discount_8h = reader.value(path(), value)
            }
            "scheduled_pricing" => {
                self.scheduled = read_schedule(
                    &mut Reader {
                        problems: &mut self.scheduled_problems,
                    },
                    path(),
                    value,
                )
            }
            _ => self.read_open_key(reader, key, value),
        }
    }

    fn read_scheduled_prices(fields: &Fields) -> (Self, Vec<Error>) {
        let mut problems = Vec::new();
        let mut change = Self::default();
        let mut reader = Reader {
            problems: &mut problems,
        };
        for (key, value) in fields
            .iter()
            .filter(|(key, _)| !DATING_KEYS.contains(&key.as_str()))
        {
            if !is_scheduled_price(key) {
                reader
                    .problems
                    .push(Error::from_key(key, Repr::UnknownBlockKey));
            } else if !value.is_null() {
                change.read_key(&mut reader, key, value);
            }
        }
        let lowered = Prices::try_from(&change).err().unwrap_or_default();
        (change, problems.into_iter().chain(lowered).collect())
    }

    fn read_open_key(&mut self, reader: &mut Reader<'_>, key: &str, value: &Value) {
        if let Some(read) = self.attributes.read(key, value) {
            if let Err(error) = read {
                reader
                    .problems
                    .push(Error::from_key(key, Repr::Invalid(error)));
            }
            return;
        }
        if let Some(flat) = FlatKey::parse(key) {
            self.prices
                .extend(reader.price(key.to_owned(), pointer_for_key(key), flat, value));
            return;
        }
        if key.starts_with("supports_") {
            if let Some(flag) = reader.value(pointer_for_key(key), value) {
                self.capabilities.insert(key.to_owned(), flag);
            }
            return;
        }
        self.unknown.insert(key.to_owned(), value.clone());
    }
}

fn is_scheduled_price(key: &str) -> bool {
    SCHEDULED_PRICE_BLOCKS.contains(&key) || FlatKey::parse(key).is_some()
}

fn read_schedule(
    reader: &mut Reader<'_>,
    path: String,
    value: &Value,
) -> Option<Vec<ScheduledChange>> {
    let entries: Vec<Value> = reader.value(path.clone(), value)?;
    Some(
        entries
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| {
                read_scheduled_change(reader, pointer_child(&path, &index.to_string()), entry)
            })
            .collect(),
    )
}

/// Every key is checked even when the date is bad, so one read lists all of an entry's problems
fn read_scheduled_change(
    reader: &mut Reader<'_>,
    path: String,
    value: &Value,
) -> Option<ScheduledChange> {
    let fields = reader.object(&path, value)?;
    let dated: Option<Dated> = reader.value(path.clone(), value);
    let (prices, problems) = EntryWire::read_scheduled_prices(fields);
    reader
        .problems
        .extend(problems.into_iter().map(|problem| problem.under(&path)));
    if fields.keys().all(|key| DATING_KEYS.contains(&key.as_str())) {
        reader
            .problems
            .push(Error::new(path.clone(), Repr::NoScheduledPrices));
    }
    let Dated {
        effective_at,
        source,
    } = dated?;
    Some(ScheduledChange {
        effective_at: effective_at.0,
        source,
        prices,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn read(entry: Value) -> EntryWire {
        let Value::Object(fields) = entry else {
            panic!("entry must be an object")
        };
        EntryWire::read(&fields)
    }

    fn problem_keys(wire: &EntryWire) -> Vec<String> {
        wire.problems
            .iter()
            .map(|problem| problem.path().to_owned())
            .collect()
    }

    #[rstest]
    #[case::clip_table(json!({"5s": {"720p": 0.15}}), false)]
    #[case::empty(json!({}), false)]
    #[case::invalid_price(json!({"5s": {"720p": "invalid"}}), true)]
    fn video_clip_table_is_a_known_price_block(#[case] prices: Value, #[case] invalid: bool) {
        let wire = read(json!({"output_cost_per_video_clip": prices}));
        assert!(wire.unknown.is_empty());
        assert_eq!(!wire.problems.is_empty(), invalid);
        assert_eq!(wire.output_cost_per_video_clip.is_some(), !invalid);
    }

    #[rstest]
    #[case::a_dated_price(json!([{"effective_at": "2026-12-01T00:00:00Z", "source": "https://example.com", "input_cost_per_token": 2e-6}]), &[])]
    #[case::an_offset(json!([{"effective_at": "2026-12-01T00:00:00-08:00", "input_cost_per_token": "0.000002"}]), &[])]
    #[case::removed_prices_and_blocks(
        json!([{
            "effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": null, "tiered_pricing": null,
            "search_context_cost_per_query": null, "web_search_tool_cost_per_query": null, "off_peak_pricing": null,
            "guardrail_cost_per_unit": null, "fedramp_uplift_multiplier": null
        }]),
        &[]
    )]
    #[case::price_blocks(
        json!([{
            "effective_at": "2026-12-01T00:00:00Z",
            "tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 1e-6}],
            "search_context_cost_per_query": {"search_context_size_low": 0.01},
            "web_search_tool_cost_per_query": {"search_context_size_medium": 0.01}
        }]),
        &[]
    )]
    #[case::other_price_blocks(
        json!([{
            "effective_at": "2026-12-01T00:00:00Z",
            "off_peak_pricing": {"hours_utc": "16:30-00:30", "input_cost_per_token": 1e-6},
            "guardrail_cost_per_unit": {"contentPolicyUnits": 0.01},
            "output_cost_per_video_clip": {"5s": {"720p": 0.15}},
            "regional_processing_uplift_multiplier_eu": 1.1,
            "background_completion_window_discount_multiplier_8h": 0.5
        }]),
        &[]
    )]
    #[case::not_a_list(json!({"effective_at": "2026-12-01T00:00:00Z"}), &["/scheduled_pricing"])]
    #[case::entry_not_an_object(json!([3]), &["/scheduled_pricing/0"])]
    #[case::no_date(json!([{"input_cost_per_token": 2e-6}]), &["/scheduled_pricing/0"])]
    #[case::a_calendar_date(json!([{"effective_at": "2026-12-01", "input_cost_per_token": 2e-6}]), &["/scheduled_pricing/0"])]
    #[case::no_offset(json!([{"effective_at": "2026-12-01T00:00:00", "input_cost_per_token": 2e-6}]), &["/scheduled_pricing/0"])]
    #[case::a_leap_day_the_year_lacks(
        json!([{"effective_at": "2027-02-29T00:00:00Z", "input_cost_per_token": 2e-6}]),
        &["/scheduled_pricing/0"]
    )]
    #[case::a_date_that_is_not_text(json!([{"effective_at": 20261201, "input_cost_per_token": 2e-6}]), &["/scheduled_pricing/0"])]
    #[case::a_source_that_is_not_text(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "source": 1, "input_cost_per_token": 2e-6}]),
        &["/scheduled_pricing/0"]
    )]
    #[case::a_misspelled_price(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_tokne": 2e-6}]),
        &["/scheduled_pricing/0/input_cost_per_tokne"]
    )]
    #[case::a_misspelled_price_removed(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_tokne": null}]),
        &["/scheduled_pricing/0/input_cost_per_tokne"]
    )]
    #[case::a_field_that_is_not_a_price(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "max_tokens": 5}]),
        &["/scheduled_pricing/0/max_tokens"]
    )]
    #[case::a_negative_price(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": -1}]),
        &["/scheduled_pricing/0/input_cost_per_token"]
    )]
    #[case::a_price_that_is_not_a_number(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": "cheap"}]),
        &["/scheduled_pricing/0/input_cost_per_token"]
    )]
    #[case::a_bad_tier(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": [{"range": [0, 1000], "typo_cost": 1}]}]),
        &["/scheduled_pricing/0/tiered_pricing/0/typo_cost"]
    )]
    #[case::an_unknown_search_size(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "search_context_cost_per_query": {"search_context_size_huge": 1}}]),
        &["/scheduled_pricing/0/search_context_cost_per_query"]
    )]
    #[case::an_unknown_web_search_tool_size(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "web_search_tool_cost_per_query": {"search_context_size_huge": 1}}]),
        &["/scheduled_pricing/0/web_search_tool_cost_per_query"]
    )]
    #[case::a_date_alone(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "source": "https://example.com"}]),
        &["/scheduled_pricing/0"]
    )]
    #[case::a_null_source(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "source": null, "input_cost_per_token": 2e-6}]),
        &["/scheduled_pricing/0"]
    )]
    #[case::an_offset_of_a_whole_day(
        json!([{"effective_at": "2026-12-01T00:00:00+24:00", "input_cost_per_token": 2e-6}]),
        &["/scheduled_pricing/0"]
    )]
    #[case::year_zero(json!([{"effective_at": "0000-12-01T00:00:00Z", "input_cost_per_token": 2e-6}]), &["/scheduled_pricing/0"])]
    #[case::a_price_only_the_dashboard_shows(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "input_dbu_cost_per_token": 2e-6}]),
        &["/scheduled_pricing/0/input_dbu_cost_per_token"]
    )]
    #[case::a_tier_without_a_range(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": [{"input_cost_per_token": 1e-6}]}]),
        &["/scheduled_pricing/0/tiered_pricing/0"]
    )]
    #[case::a_reversed_tier(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": [{"range": [1000, 0], "input_cost_per_token": 1e-6}]}]),
        &["/scheduled_pricing/0/tiered_pricing/0", "/scheduled_pricing/0/tiered_pricing/0"]
    )]
    #[case::a_gap_between_tiers(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": [
            {"range": [0, 1000], "input_cost_per_token": 1e-6},
            {"range": [5000, 10000], "input_cost_per_token": 2e-6}
        ]}]),
        &["/scheduled_pricing/0/tiered_pricing/1"]
    )]
    #[case::a_suffixed_price_in_a_tier(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": [{"range": [0, 1000], "input_cost_per_token_priority": 1e-6}]}]),
        &["/scheduled_pricing/0/tiered_pricing/0/input_cost_per_token_priority"]
    )]
    #[case::a_results_tier_that_prices_tokens(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": [{"max_results_range": [0, 10], "input_cost_per_token": 1e-6}]}]),
        &["/scheduled_pricing/0/tiered_pricing/0/input_cost_per_token"]
    )]
    #[case::off_peak_rates_without_hours(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "off_peak_pricing": {"input_cost_per_token": 1e-6}}]),
        &["/scheduled_pricing/0/off_peak_pricing"]
    )]
    #[case::a_discount_uplift(
        json!([{"effective_at": "2026-12-01T00:00:00Z", "regional_endpoint_uplift_multiplier": 0.5}]),
        &["/scheduled_pricing/0/regional_endpoint_uplift_multiplier"]
    )]
    #[case::every_problem_in_every_entry(
        json!([
            {"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": 2e-6},
            {"effective_at": "2026-12-01", "typo_cost": 1, "output_cost_per_token": -1}
        ]),
        &["/scheduled_pricing/1", "/scheduled_pricing/1/typo_cost", "/scheduled_pricing/1/output_cost_per_token"]
    )]
    fn a_schedule_must_be_dated_entries_of_known_prices(
        #[case] scheduled: Value,
        #[case] problems: &[&str],
    ) {
        let wire = read(json!({"scheduled_pricing": scheduled}));

        assert!(wire.unknown.is_empty());
        assert!(wire.problems.is_empty());
        assert_eq!(
            wire.scheduled_problems
                .iter()
                .map(Error::path)
                .collect::<Vec<_>>(),
            problems
        );
    }

    #[rstest]
    fn every_key_lands_in_exactly_one_place() {
        let wire = read(json!({
            "litellm_provider": "openai",
            "max_tokens": "8192",
            "input_cost_per_token": "0.000001",
            "tiered_pricing": [{"range": [0, 10], "output_cost_per_token": 2e-6}],
            "supports_vision": true,
            "id": "deployment-1",
            "mode": null
        }));

        assert_eq!(wire.attributes.litellm_provider.as_deref(), Some("openai"));
        assert_eq!(wire.attributes.max_tokens, Some(8192));
        assert_eq!(wire.attributes.mode, None);
        assert_eq!(
            wire.prices
                .iter()
                .map(|price| price.key.as_str())
                .collect::<Vec<_>>(),
            ["input_cost_per_token"]
        );
        assert_eq!(wire.tier_rows.unwrap()[0].prices.len(), 1);
        assert_eq!(
            wire.capabilities,
            BTreeMap::from([("supports_vision".to_owned(), true)])
        );
        assert_eq!(wire.unknown.keys().collect::<Vec<_>>(), ["id"]);
        assert!(wire.problems.is_empty());
    }

    #[rstest]
    fn every_bad_value_is_reported_by_its_key_at_once() {
        let wire = read(json!({
            "mode": "chatt",
            "max_tokens": -1,
            "input_cost_per_token": "x",
            "output_cost_per_image_0.5K": "x",
            "supports_vision": "yes",
            "regional_endpoint_uplift_multiplier": 0.5,
            "tiered_pricing": [
                {"range": [0, 10], "input_cost_per_token": 1e-6},
                {"range": [10.5, 20], "typo_cost": 1, "output_cost_per_token": -1}
            ],
            "off_peak_pricing": {"hours_utc": "25:00-01:00", "input_cost_per_token": 1e-6}
        }));

        assert_eq!(
            problem_keys(&wire)
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            [
                "/input_cost_per_token",
                "/max_tokens",
                "/mode",
                "/off_peak_pricing/hours_utc",
                "/output_cost_per_image_0.5K",
                "/regional_endpoint_uplift_multiplier",
                "/supports_vision",
                "/tiered_pricing/1/output_cost_per_token",
                "/tiered_pricing/1/range",
                "/tiered_pricing/1/typo_cost",
            ]
            .map(str::to_owned)
            .into_iter()
            .collect()
        );
    }

    #[rstest]
    fn a_malformed_off_peak_window_is_reported_and_the_well_formed_ones_are_kept() {
        use litellm_cost::schedule::Weekday;

        use crate::wire::blocks::{OffPeakWindow, UtcHours};

        let window = |hours: &str| hours.parse().unwrap();
        let wire = read(json!({"off_peak_pricing": {
            "hours_utc": ["bad", "13:00-16:00"],
            "windows": [
                "00:00-00:00",
                {"hours_utc": 1630},
                {"hours_utc": ["25:00-26:00", "01:00-02:00"], "weekdays": [0, 8, "noday", true, 6]},
                {"hours_utc": "03:00-04:00", "weekdays": "sat"},
                {"weekdays": [6]},
                {"hours_utc": "05:00-06:00", "days": [1]},
                {"hours_utc": "07:00-08:00", "weekdays": ["Sun"]}
            ],
            "input_cost_per_token": 1e-6
        }}));
        let block = wire.off_peak.as_ref().unwrap();

        assert_eq!(
            block.hours_utc,
            Some(UtcHours::Multiple(vec![window("13:00-16:00")]))
        );
        assert_eq!(
            block.windows,
            Some(vec![
                OffPeakWindow {
                    hours_utc: UtcHours::Multiple(vec![window("01:00-02:00")]),
                    weekdays: Some(vec![Weekday::Saturday]),
                },
                OffPeakWindow {
                    hours_utc: UtcHours::Single(window("03:00-04:00")),
                    weekdays: Some(Vec::new()),
                },
                OffPeakWindow {
                    hours_utc: UtcHours::Single(window("05:00-06:00")),
                    weekdays: None,
                },
                OffPeakWindow {
                    hours_utc: UtcHours::Single(window("07:00-08:00")),
                    weekdays: Some(vec![Weekday::Sunday]),
                },
            ])
        );
        assert_eq!(
            problem_keys(&wire),
            [
                "/off_peak_pricing/hours_utc",
                "/off_peak_pricing/windows/0",
                "/off_peak_pricing/windows/1",
                "/off_peak_pricing/windows/2",
                "/off_peak_pricing/windows/3",
                "/off_peak_pricing/windows/4",
                "/off_peak_pricing/windows/5",
            ]
        );
    }

    #[rstest]
    #[case::hours_not_a_window(json!({"off_peak_pricing": {"hours_utc": 1630}}))]
    #[case::one_malformed_window(json!({"off_peak_pricing": {"hours_utc": "25:00-26:00"}}))]
    #[case::windows_not_a_list(json!({"off_peak_pricing": {"windows": "00:00-00:00"}}))]
    fn off_peak_hours_main_cannot_read_are_left_out(#[case] entry: Value) {
        let wire = read(entry);
        let block = wire.off_peak.as_ref().unwrap();

        assert_eq!(
            (block.hours_utc.as_ref(), block.windows.as_ref()),
            (None, None)
        );
        assert_eq!(wire.problems.len(), 1);
    }

    #[rstest]
    #[case::tiers_not_a_list(json!({"tiered_pricing": {"range": [0, 1]}}), "/tiered_pricing")]
    #[case::row_not_an_object(json!({"tiered_pricing": [3]}), "/tiered_pricing/0")]
    #[case::off_peak_not_an_object(json!({"off_peak_pricing": true}), "/off_peak_pricing")]
    #[case::unknown_search_size(
        json!({"search_context_cost_per_query": {"search_context_size_huge": 1}}),
        "/search_context_cost_per_query"
    )]
    #[case::negative_guardrail(
        json!({"guardrail_cost_per_unit": {"contentPolicyUnits": -1}}),
        "/guardrail_cost_per_unit"
    )]
    fn a_bad_block_is_reported_at_the_block(#[case] entry: Value, #[case] expected: &str) {
        assert_eq!(problem_keys(&read(entry)), [expected]);
    }
}
