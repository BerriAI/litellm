//! `scheduled_pricing`: the price changes a provider announced for a date, written on the row ahead of time. A row's
//! top-level prices are the ones in effect when the map was written, and every entry at or before a moment replaces
//! the prices it names, oldest first. A promotion is two entries, its start and the return to the regular price

use std::collections::BTreeSet;
use std::sync::Arc;

use jiff::Timestamp;
use jiff::civil::Date;
use jiff::tz::TimeZone;
use litellm_cost::money::UnitPrice;
use serde::Deserialize;
use serde_json::Value;

use crate::view::{CatalogView, LoweredRow};
use crate::wire::{Fields, FlatKey};

pub const SCHEDULED_PRICING: &str = "scheduled_pricing";
pub(crate) const EFFECTIVE_AT: &str = "effective_at";
pub(crate) const SOURCE: &str = "source";

const CALENDAR_DATE: &str = "YYYY-MM-DD";

/// The price blocks an entry may replace whole, beside any flat price key
const PRICE_BLOCKS: [&str; 2] = ["tiered_pricing", "search_context_cost_per_query"];

pub(crate) fn is_price_key(key: &str) -> bool {
    PRICE_BLOCKS.contains(&key) || FlatKey::parse(key).is_some()
}

/// The value a scheduled key writes on the row: a block or `null` as written, and a flat price as the number the
/// row's own key of that name reads, so a numeric string never reaches a calculator. Anything else is no price
fn price(key: &str, value: &Value) -> Option<Value> {
    if PRICE_BLOCKS.contains(&key) || value.is_null() {
        return Some(value.clone());
    }
    Some(UnitPrice::deserialize(value).ok()?.get().into())
}

/// A calendar date with no hour is midnight UTC. Anything else needs its own UTC offset
pub fn effective_at(written: &str) -> Option<Timestamp> {
    if written.len() != CALENDAR_DATE.len() {
        return written.parse().ok();
    }
    let date: Date = written.parse().ok()?;
    Some(date.to_zoned(TimeZone::UTC).ok()?.timestamp())
}

/// The prices `scheduled` replaces at `at`: each price key of every entry in effect, a later entry over an earlier
/// one. `null` removes the price. An entry or key the cost map checks reject is skipped, since billing never fails
pub fn changes_at(scheduled: &Value, at: Timestamp) -> Fields {
    let mut due: Vec<(Timestamp, &Fields)> = scheduled
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter_map(|entry| {
            let from = effective_at(entry.get(EFFECTIVE_AT)?.as_str()?)?;
            (from <= at).then_some((from, entry))
        })
        .collect();
    due.sort_by_key(|(from, _)| *from);
    due.into_iter()
        .flat_map(|(_, entry)| entry)
        .filter(|(key, _)| is_price_key(key))
        .filter_map(|(key, value)| Some((key.clone(), price(key, value)?)))
        .collect()
}

/// The switch at or before `at` and the first one after it, between which `changes_at` answers the same
pub fn window_at(scheduled: &Value, at: Timestamp) -> (Option<Timestamp>, Option<Timestamp>) {
    let switches = switches(scheduled);
    (
        switches
            .iter()
            .copied()
            .filter(|switch| *switch <= at)
            .max(),
        switches.iter().copied().filter(|switch| *switch > at).min(),
    )
}

/// Every moment `scheduled` changes a price, in the order written
pub fn switches(scheduled: &Value) -> Vec<Timestamp> {
    scheduled
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| effective_at(entry.get(EFFECTIVE_AT)?.as_str()?))
        .collect()
}

/// A row as it prices from `since` until `until`, the entries of its schedule on either side of one moment. A host
/// keeps it and reads the schedule again only once a call falls outside the window
#[derive(Clone, Debug)]
pub struct PricedWindow {
    pub fields: Arc<Fields>,
    since: Option<Timestamp>,
    until: Option<Timestamp>,
}

impl PricedWindow {
    pub fn holds(&self, at: Timestamp) -> bool {
        self.since.is_none_or(|since| since <= at) && self.until.is_none_or(|until| at < until)
    }
}

/// The row as it prices at `at`. A price `register_model` wrote is the customer's and stays, unless the customer
/// registered the schedule too
pub fn priced_window(
    fields: Arc<Fields>,
    registered: &BTreeSet<String>,
    at: Timestamp,
) -> PricedWindow {
    let Some(scheduled) = fields.get(SCHEDULED_PRICING) else {
        return PricedWindow {
            fields,
            since: None,
            until: None,
        };
    };
    let (since, until) = window_at(scheduled, at);
    let own_schedule = registered.contains(SCHEDULED_PRICING);
    let changes: Vec<(String, Value)> = changes_at(scheduled, at)
        .into_iter()
        .filter(|(key, _)| own_schedule || !registered.contains(key))
        .collect();
    if changes.is_empty() {
        return PricedWindow {
            fields,
            since,
            until,
        };
    }
    let mut priced = Fields::clone(&fields);
    for (key, value) in changes {
        match value {
            Value::Null => priced.remove(&key),
            value => priced.insert(key, value),
        };
    }
    PricedWindow {
        fields: Arc::new(priced),
        since,
        until,
    }
}

pub fn priced_at(fields: Arc<Fields>, registered: &BTreeSet<String>, at: Timestamp) -> Arc<Fields> {
    priced_window(fields, registered, at).fields
}

/// A host table read at one moment, for a host that keeps no view per call of its own
pub struct PricedAt<'a, V: ?Sized> {
    table: &'a V,
    at: Timestamp,
}

impl<'a, V: CatalogView + ?Sized> PricedAt<'a, V> {
    pub fn new(table: &'a V, at: Timestamp) -> Self {
        Self { table, at }
    }
}

impl<V: CatalogView + ?Sized> CatalogView for PricedAt<'_, V> {
    fn contains(&self, key: &str) -> bool {
        self.table.contains(key)
    }

    fn find_key(&self, name: &str) -> Option<String> {
        self.table.find_key(name)
    }

    fn fields(&self, key: &str) -> Option<Arc<Fields>> {
        Some(priced_at(
            self.table.fields(key)?,
            &self.table.registered_fields(key),
            self.at,
        ))
    }

    fn registered_fields(&self, key: &str) -> BTreeSet<String> {
        self.table.registered_fields(key)
    }

    fn lower_row(&self, key: &str, provider: &str) -> Option<Arc<LoweredRow>> {
        Some(Arc::new(LoweredRow::lower(self.fields(key)?, provider)))
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::json;

    use super::*;

    fn at(written: &str) -> Timestamp {
        written.parse().unwrap()
    }

    fn fields(row: Value) -> Arc<Fields> {
        let Value::Object(fields) = row else {
            panic!("row must be an object")
        };
        Arc::new(fields)
    }

    #[fixture]
    fn promo() -> Arc<Fields> {
        fields(json!({
            "litellm_provider": "gemini",
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 1e-5,
            "cache_read_input_token_cost": 2e-7,
            "scheduled_pricing": [
                {"effective_at": "2027-02-01", "input_cost_per_token": 2e-6, "output_cost_per_token": 1e-5,
                 "cache_read_input_token_cost": 2e-7},
                {"effective_at": "2027-01-01T00:00:00-08:00", "source": "https://example.com/pricing",
                 "input_cost_per_token": 1e-6, "output_cost_per_token": 5e-6, "cache_read_input_token_cost": null},
            ],
        }))
    }

    #[rstest]
    #[case::bare_date_is_midnight_utc("2026-12-01", Some("2026-12-01T00:00:00Z"))]
    #[case::offset_is_kept("2026-12-01T00:00:00-08:00", Some("2026-12-01T08:00:00Z"))]
    #[case::zulu("2026-12-01T09:30:00Z", Some("2026-12-01T09:30:00Z"))]
    #[case::no_offset_is_refused("2026-12-01T00:00:00", None)]
    #[case::not_a_date("next tuesday", None)]
    #[case::impossible_date("2026-02-30", None)]
    fn effective_at_reads_a_date_or_an_instant(#[case] written: &str, #[case] read: Option<&str>) {
        assert_eq!(effective_at(written), read.map(at));
    }

    #[rstest]
    #[case::before_the_promo("2027-01-01T07:59:59Z", 2e-6, 1e-5, Some(2e-7))]
    #[case::the_instant_the_promo_starts("2027-01-01T08:00:00Z", 1e-6, 5e-6, None)]
    #[case::during_the_promo("2027-01-31T23:59:59Z", 1e-6, 5e-6, None)]
    #[case::the_instant_the_promo_ends("2027-02-01T00:00:00Z", 2e-6, 1e-5, Some(2e-7))]
    #[case::long_after("2030-01-01T00:00:00Z", 2e-6, 1e-5, Some(2e-7))]
    fn a_row_prices_as_every_entry_in_effect_says_oldest_first(
        promo: Arc<Fields>,
        #[case] moment: &str,
        #[case] input: f64,
        #[case] output: f64,
        #[case] cache_read: Option<f64>,
    ) {
        let priced = priced_at(promo, &BTreeSet::new(), at(moment));
        assert_eq!(priced["input_cost_per_token"], json!(input));
        assert_eq!(priced["output_cost_per_token"], json!(output));
        assert_eq!(
            priced.get("cache_read_input_token_cost"),
            cache_read.map(|rate| json!(rate)).as_ref()
        );
        assert_eq!(priced["litellm_provider"], json!("gemini"));
    }

    #[rstest]
    fn a_row_with_nothing_in_effect_is_the_same_row(promo: Arc<Fields>) {
        let priced = priced_at(
            Arc::clone(&promo),
            &BTreeSet::new(),
            at("2026-06-01T00:00:00Z"),
        );
        assert!(Arc::ptr_eq(&priced, &promo));
    }

    #[rstest]
    #[case::customer_price_stays(&["input_cost_per_token"], 2e-6, 5e-6)]
    #[case::customer_schedule_applies(&["input_cost_per_token", "scheduled_pricing"], 1e-6, 5e-6)]
    fn a_registered_price_wins_over_a_schedule_the_customer_did_not_write(
        promo: Arc<Fields>,
        #[case] registered: &[&str],
        #[case] input: f64,
        #[case] output: f64,
    ) {
        let registered = registered.iter().map(|key| (*key).to_owned()).collect();
        let priced = priced_at(promo, &registered, at("2027-01-15T00:00:00Z"));
        assert_eq!(priced["input_cost_per_token"], json!(input));
        assert_eq!(priced["output_cost_per_token"], json!(output));
    }

    #[rstest]
    #[case::not_a_list(json!({"effective_at": "2020-01-01", "input_cost_per_token": 9.0}))]
    #[case::entry_without_a_date(json!([{"input_cost_per_token": 9.0}]))]
    #[case::entry_with_an_unreadable_date(json!([{"effective_at": "soon", "input_cost_per_token": 9.0}]))]
    #[case::only_keys_that_are_not_prices(json!([{"effective_at": "2020-01-01", "max_tokens": 9, "mode": "x"}]))]
    fn what_the_checks_reject_changes_nothing(#[case] scheduled: Value) {
        assert_eq!(
            changes_at(&scheduled, at("2030-01-01T00:00:00Z")),
            Fields::new()
        );
    }

    #[rstest]
    #[case::before_every_entry(
        "2026-06-01T00:00:00Z",
        "2020-01-01T00:00:00Z",
        "2027-01-01T07:59:59Z",
        "2027-01-01T08:00:00Z"
    )]
    #[case::between_two_entries(
        "2027-01-15T00:00:00Z",
        "2027-01-01T08:00:00Z",
        "2027-01-31T23:59:59Z",
        "2027-02-01T00:00:00Z"
    )]
    #[case::after_every_entry(
        "2027-03-01T00:00:00Z",
        "2027-02-01T00:00:00Z",
        "2040-01-01T00:00:00Z",
        "2027-01-31T23:59:59Z"
    )]
    fn a_window_holds_from_the_entry_before_a_moment_until_the_entry_after_it(
        promo: Arc<Fields>,
        #[case] resolved: &str,
        #[case] first: &str,
        #[case] last: &str,
        #[case] outside: &str,
    ) {
        let window = priced_window(promo, &BTreeSet::new(), at(resolved));
        assert!(window.holds(at(first)));
        assert!(window.holds(at(last)));
        assert!(!window.holds(at(outside)));
    }

    #[rstest]
    fn a_row_without_a_schedule_holds_forever() {
        let row = fields(json!({"input_cost_per_token": 1e-6}));
        let window = priced_window(
            Arc::clone(&row),
            &BTreeSet::new(),
            at("2027-01-01T00:00:00Z"),
        );
        assert!(Arc::ptr_eq(&window.fields, &row));
        assert!(window.holds(at("1990-01-01T00:00:00Z")));
        assert!(window.holds(at("2090-01-01T00:00:00Z")));
    }

    #[rstest]
    fn a_block_is_replaced_whole() {
        let tiers = json!([{"range": [0, 200000], "input_cost_per_token": 1e-6}]);
        let changes = changes_at(
            &json!([{"effective_at": "2020-01-01", "tiered_pricing": tiers.clone()}]),
            at("2030-01-01T00:00:00Z"),
        );
        assert_eq!(changes["tiered_pricing"], tiers);
    }

    #[rstest]
    #[case::negative(json!(-1e-6))]
    #[case::text(json!("free"))]
    fn a_scheduled_value_that_is_no_price_leaves_the_price_before_it(#[case] written: Value) {
        let scheduled = json!([
            {"effective_at": "2027-01-01", "input_cost_per_token": written, "output_cost_per_token": 5e-6},
        ]);

        let changes = changes_at(&scheduled, at("2027-01-02T00:00:00Z"));

        assert_eq!(
            Value::Object(changes),
            json!({"output_cost_per_token": 5e-6})
        );
    }

    #[rstest]
    fn a_scheduled_price_written_as_a_numeric_string_is_applied_as_a_number() {
        let scheduled = json!([{"effective_at": "2027-01-01", "input_cost_per_token": "0.000002"}]);

        let changes = changes_at(&scheduled, at("2027-01-02T00:00:00Z"));

        assert_eq!(
            Value::Object(changes),
            json!({"input_cost_per_token": 2e-6})
        );
    }
}
