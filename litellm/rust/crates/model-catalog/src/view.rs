//! What resolving and pricing a call reads: a host's cost table through `CatalogView`, and the `PricingContext` the
//! host keeps beside it. Neither knows how a host stores, versions or caches its table, so the Rust host's `Catalog`
//! and Python's live `litellm.model_cost` go through the same `CostLookup`

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_cost::adjust::CostConfig;
use litellm_cost::candidates::{self, CandidateTable, Rates, Registered, Registration, RowRef};
use litellm_cost::price::{Adjustments, Charge};
use litellm_cost::row::RowFacts;
use litellm_llms_types::providers::bedrock::is_bedrock_cross_region_profile_of;
use litellm_python_compat::truthy::json_truthy;
use serde_json::Value;

use crate::fallback::CapabilityRules;
use crate::lower::{BilledPrices, billed_prices};
use crate::pricing::row_facts;
use crate::resolve::{CatalogReads, ModelInfoOf, REGISTRATION_KEYS, Spellings, Through};
use crate::wire::{EntryWire, Fields};

/// A host's cost table: exact keys as `key in litellm.model_cost`, names folded as `get_model_cost_key`, and the
/// fields of the row under a key
pub trait CatalogView {
    fn contains(&self, key: &str) -> bool;
    fn find_key(&self, name: &str) -> Option<String>;
    fn fields(&self, key: &str) -> Option<Arc<Fields>>;
    /// The fields `register_model` wrote onto the row under `key`, empty for a row the document installed
    fn registered_fields(&self, key: &str) -> BTreeSet<String>;

    /// The row under `key` lowered for billing as `provider`. A host that keeps lowerings overrides it
    fn lower_row(&self, key: &str, provider: &str) -> Option<Arc<LoweredRow>> {
        Some(Arc::new(LoweredRow::lower(self.fields(key)?, provider)))
    }
}

pub trait FieldValue: Clone {
    /// Python's `isinstance(value, str)`
    fn text(&self) -> Option<String>;
}

/// A host's value read the way Python reads it where `ModelInfoBase` branches on it
pub trait HostValue: FieldValue {
    /// Python's `bool(value)`
    fn truthy(&self) -> bool;
    fn is_none(&self) -> bool;
    /// The value when it is a `bool`
    fn as_bool(&self) -> Option<bool>;
}

impl FieldValue for Value {
    fn text(&self) -> Option<String> {
        self.as_str().map(str::to_owned)
    }
}

impl HostValue for Value {
    fn truthy(&self) -> bool {
        json_truthy(self)
    }

    fn is_none(&self) -> bool {
        self.is_null()
    }

    fn as_bool(&self) -> Option<bool> {
        self.as_bool()
    }
}

pub use litellm_cost::candidates::KnownNames;

/// What resolving and pricing a call read besides the table: the host's capability rules, the names only it knows,
/// and the discount and margin config
#[derive(Clone, Debug, Default)]
pub struct PricingContext {
    pub rules: CapabilityRules,
    pub names: KnownNames,
    pub config: Arc<CostConfig>,
}

/// One row read and lowered the way Python bills it, with `litellm_provider` replaced by the billed provider
#[derive(Debug)]
pub struct LoweredRow {
    pub fields: Arc<Fields>,
    pub prices: BilledPrices,
    pub adjustments: Adjustments,
    pub facts: RowFacts,
}

/// A row ready for pricing, with the key and provenance it was found by
#[derive(Clone, Debug)]
pub struct CatalogRow {
    pub row_ref: RowRef,
    pub lowered: Arc<LoweredRow>,
}

/// What the prices `fields` list charge for, read as the catalog reads them, so a price it cannot read charges for
/// nothing
fn charges(fields: &Fields) -> BTreeSet<Charge> {
    EntryWire::read(fields)
        .charges()
        .map(|(_, charge)| charge)
        .collect()
}

/// Whether `fields` price a call on their own (`_cost_map_entry_prices_anything`)
fn prices_a_call(fields: &Fields) -> bool {
    charges(fields).contains(&Charge::Call)
}

fn rates(fields: &Fields) -> Rates {
    match prices_a_call(fields) {
        true => Rates::Declared,
        false => Rates::Undeclared,
    }
}

impl LoweredRow {
    pub fn lower(fields: Arc<Fields>, provider: &str) -> Self {
        let billed: Fields = fields
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .chain([("litellm_provider".to_owned(), Value::from(provider))])
            .collect();
        let wire = EntryWire::read(&billed);
        Self {
            prices: billed_prices(&wire),
            adjustments: Adjustments::from(&wire),
            facts: row_facts(&fields),
            fields,
        }
    }
}

/// Resolving and pricing a call over one table and the context its host keeps
pub struct CostLookup<'a, V: ?Sized> {
    pub(crate) table: &'a V,
    pub(crate) context: &'a PricingContext,
}

impl<'a, V: CatalogView + ?Sized> CostLookup<'a, V> {
    pub fn new(table: &'a V, context: &'a PricingContext) -> Self {
        Self { table, context }
    }

    /// The row under `row_ref`, lowered for its provider. `None` when the table no longer has the key
    pub fn row(&self, row_ref: &RowRef) -> Option<CatalogRow> {
        Some(CatalogRow {
            lowered: self.table.lower_row(&row_ref.key, &row_ref.provider)?,
            row_ref: row_ref.clone(),
        })
    }

    fn rates_at(&self, key: &str) -> Rates {
        self.table
            .fields(key)
            .map_or(Rates::Undeclared, |row| rates(&row))
    }

    fn registration(&self, key: &str) -> Registration {
        let registered = self.table.registered_fields(key);
        let Some(row) = self.table.fields(key).filter(|_| !registered.is_empty()) else {
            return Registration::Unpriced;
        };
        let written: Fields = row
            .iter()
            .filter(|(field, value)| registered.contains(*field) && !value.is_null())
            .map(|(field, value)| (field.clone(), value.clone()))
            .collect();
        let charges = charges(&written);
        match (
            charges.contains(&Charge::Call),
            charges.contains(&Charge::Cache),
        ) {
            (true, _) => Registration::Priced,
            (false, true) => Registration::CacheRatesOnly,
            (false, false) => Registration::Unpriced,
        }
    }
}

/// The catalog's answers to litellm-cost's candidate walk. Row facts cross (which key a name finds, whether a row
/// declares a rate, what `register_model` wrote) and how a name is spelled. Which rows to try, and in which order, is litellm-cost's
impl<V: CatalogView + ?Sized> CandidateTable for CostLookup<'_, V> {
    fn row_rates(&self, key: &str) -> Option<Rates> {
        self.table.contains(key).then(|| self.rates_at(key))
    }

    fn lookup(&self, model: &str, provider: Option<&str>) -> candidates::ModelInfoLookup {
        let reads = CatalogReads::new(self.table, &self.context.rules);
        let found = reads.model_info_of(model, provider);
        let declared = reads
            .fields_of(&found)
            .map_or(Rates::Undeclared, |fields| rates(&fields));
        match found {
            ModelInfoOf::Row(row) => candidates::ModelInfoLookup::Row {
                key: row.key,
                rates: declared,
            },
            ModelInfoOf::Rule(rule) => candidates::ModelInfoLookup::Rule {
                key: rule.key,
                rates: declared,
            },
            ModelInfoOf::Unmapped => candidates::ModelInfoLookup::Missing,
        }
    }

    fn bedrock_registrations(&self, model: &str) -> Vec<Registered> {
        Spellings::of(model, Through::Named("bedrock"))
            .in_order(&REGISTRATION_KEYS)
            .into_iter()
            .map(|key| Registered {
                wrote: self.registration(key),
                key: key.to_owned(),
            })
            .collect()
    }

    fn is_bedrock_cross_region_profile_of(&self, requested: &str, served: &str) -> bool {
        is_bedrock_cross_region_profile_of(requested, served)
    }

    fn names(&self) -> &KnownNames {
        &self.context.names
    }
}

#[cfg(test)]
mod tests {
    use litellm_cost::call::InferenceGeo;
    use litellm_cost::candidates::RowProvenance;
    use litellm_cost::money::Multiplier;
    use litellm_cost::price::Uplift;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::{context, json_table as table, names, registered_table};

    #[rstest]
    fn a_row_is_lowered_with_its_geo_uplift() {
        let table = table(&[(
            "claude-opus-5-5",
            json!({"input_cost_per_token": 1e-6, "provider_specific_entry": {"us": 1.1}}),
        )]);
        let context = context(names(&[]));
        let opus = RowRef {
            key: "claude-opus-5-5".to_owned(),
            provider: "anthropic".to_owned(),
            provenance: RowProvenance::Catalog,
        };

        let row = CostLookup::new(&table, &context).row(&opus).unwrap();

        assert_eq!(
            row.lowered
                .adjustments
                .get(&Uplift::InferenceGeo(InferenceGeo::new("us")))
                .map(Multiplier::get),
            Some(1.1)
        );
        assert_eq!(row.row_ref, opus);
    }

    #[rstest]
    fn bedrock_registrations_read_pythons_keys_in_its_order() {
        let table = registered_table(&[(
            "bedrock/us.anthropic.claude-test-9",
            json!({"input_cost_per_token": 1e-6}),
        )]);
        let context = context(names(&["bedrock"]));

        let read = CostLookup::new(&table, &context)
            .bedrock_registrations("invoke/us.anthropic.claude-test-9");

        assert_eq!(
            read.iter()
                .map(|registered| (registered.key.as_str(), registered.wrote))
                .collect::<Vec<_>>(),
            [
                ("invoke/us.anthropic.claude-test-9", Registration::Unpriced),
                (
                    "bedrock/invoke/us.anthropic.claude-test-9",
                    Registration::Unpriced
                ),
                ("bedrock/us.anthropic.claude-test-9", Registration::Priced),
                ("us.anthropic.claude-test-9", Registration::Unpriced),
                ("anthropic.claude-test-9", Registration::Unpriced),
            ]
        );
    }

    fn fields(row: Value) -> Fields {
        let Value::Object(fields) = row else {
            panic!("a row is an object")
        };
        fields
    }

    #[rstest]
    #[case::token_rate(json!({"input_cost_per_token": 1e-6}), true)]
    #[case::unset_rate(json!({"input_cost_per_token": null}), false)]
    #[case::per_second(json!({"output_cost_per_second": 0.1}), true)]
    #[case::per_wall_clock_second(json!({"cost_per_second": 0.1}), true)]
    #[case::per_character(json!({"input_cost_per_character": 1e-7}), true)]
    #[case::per_image(json!({"output_cost_per_image": 0.04}), true)]
    #[case::per_second_at_a_resolution(json!({"output_cost_per_second_720p": 0.1}), true)]
    #[case::per_ocr_page(json!({"ocr_cost_per_page": 1e-3}), true)]
    #[case::per_ocr_credit(json!({"ocr_cost_per_credit": 1e-3}), true)]
    #[case::per_annotation_page(json!({"annotation_cost_per_page": 1e-3}), true)]
    #[case::per_guardrail_unit(json!({"guardrail_cost_per_unit": {"contentPolicyUnits": 1.5e-4}}), true)]
    #[case::per_video_clip(json!({"output_cost_per_video_clip": {"5s": {"720p": 0.15}}}), true)]
    #[case::no_video_clips(json!({"output_cost_per_video_clip": {"5s": {}}}), false)]
    #[case::token_tiers(json!({"tiered_pricing": [{"range": [0, 256000], "input_cost_per_token": 5e-8}]}), true)]
    #[case::no_tiers(json!({"tiered_pricing": []}), false)]
    #[case::cache_read_alone(json!({"cache_read_input_token_cost": 1e-7}), false)]
    #[case::cache_write_alone(json!({"cache_creation_input_token_cost": 1e-7}), false)]
    #[case::code_interpreter_alone(json!({"code_interpreter_cost_per_session": 0.03}), false)]
    #[case::citations_alone(json!({"citation_cost_per_token": 2e-6}), false)]
    #[case::maps_grounding_alone(json!({"google_maps_grounding_cost_per_query": 0.025}), false)]
    #[case::browser_open_alone(json!({"browser_open_cost_per_request": 0.01}), false)]
    #[case::additional_results_alone(json!({"cost_per_additional_result": 1e-3}), false)]
    #[case::search_fee_alone(json!({"search_context_cost_per_query": {"search_context_size_low": 0.005}}), false)]
    #[case::unreadable_rate(json!({"input_cost_per_token": "free"}), false)]
    #[case::unknown_token_key(json!({"input_dbu_cost_per_token": 1e-6}), false)]
    #[case::no_rates(json!({"mode": "chat", "litellm_provider": "anthropic"}), false)]
    fn a_row_prices_a_call_when_a_price_it_lists_charges_for_the_call(
        #[case] row: Value,
        #[case] expected: bool,
    ) {
        assert_eq!(prices_a_call(&fields(row)), expected);
    }

    #[rstest]
    #[case::call_rate(json!({"input_cost_per_token": 1e-6, "cache_read_input_token_cost": 1e-7}), Registration::Priced)]
    #[case::cache_rate(json!({"cache_read_input_token_cost": 1e-7}), Registration::CacheRatesOnly)]
    #[case::explicit_cache_rate(json!({"explicit_cache_read_input_token_cost": 1e-7}), Registration::CacheRatesOnly)]
    #[case::tool_fee(json!({"code_interpreter_cost_per_session": 0.03}), Registration::Unpriced)]
    fn a_registration_is_read_by_what_its_written_prices_charge_for(
        #[case] written: Value,
        #[case] expected: Registration,
    ) {
        let table = registered_table(&[("bedrock/test-model", written)]);
        let context = context(names(&[]));

        assert_eq!(
            CostLookup::new(&table, &context).registration("bedrock/test-model"),
            expected
        );
    }

    /// Pricing reads the catalog lookup: a row by its key, and a name only a capability rule knows as a rule
    #[rstest]
    #[case::a_row(
        "claude-test-9",
        candidates::ModelInfoLookup::Row { key: "claude-test-9".to_owned(), rates: Rates::Undeclared }
    )]
    #[case::a_rule(
        "anthropic.claude-unlisted-9",
        candidates::ModelInfoLookup::Rule { key: "bedrock/anthropic.claude-unlisted-9".to_owned(), rates: Rates::Undeclared }
    )]
    #[case::nothing("unlisted-9", candidates::ModelInfoLookup::Missing)]
    fn pricing_reads_the_catalog_lookup(
        #[case] model: &str,
        #[case] expected: candidates::ModelInfoLookup,
    ) {
        let table = table(&[("claude-test-9", json!({"litellm_provider": "bedrock"}))]);
        let context = context(names(&["bedrock"]));

        assert_eq!(
            CostLookup::new(&table, &context).lookup(model, Some("bedrock")),
            expected
        );
    }
}
