//! What resolving and pricing a call reads: a host's cost table through `CatalogView`, and the `PricingContext` the
//! host keeps beside it. Neither knows how a host stores, versions or caches its table, so the Rust host's `Catalog`
//! and Python's live `litellm.model_cost` go through the same `CostLookup`

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use litellm_cost::adjust::CostConfig;
use litellm_cost::candidates::{self, CandidateTable, NameForms, Registration, RowRef};
use litellm_cost::price::{Adjustments, Charge};
use litellm_cost::row::RowFacts;
use litellm_llms_types::providers::bedrock::is_bedrock_cross_region_profile_of;
use serde_json::Value;

use crate::fallback::CapabilityRules;
use crate::lower::{BilledPrices, billed_prices};
use crate::pricing::row_facts;
use crate::resolve::{Candidates, ModelInfoLookup, lookup};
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

/// Names only the host knows: every provider name, and the model names `get_model_info` renames before a lookup
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnownNames {
    pub providers: HashSet<String>,
    pub renamed_models: HashSet<String>,
}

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
}

/// The catalog's answers to litellm-cost's candidate walk. Row facts cross (which key a name finds, whether a row
/// declares a rate, what `register_model` wrote) and how a name is spelled. Which rows to try, and in which order, is litellm-cost's
impl<V: CatalogView + ?Sized> CandidateTable for CostLookup<'_, V> {
    fn contains(&self, key: &str) -> bool {
        self.table.contains(key)
    }

    fn lookup(&self, model: &str, provider: &str) -> candidates::ModelInfoLookup {
        match lookup(self.table, &self.context.rules, model, provider) {
            ModelInfoLookup::Row(key) => candidates::ModelInfoLookup::Row(key),
            ModelInfoLookup::Rule(rule) => candidates::ModelInfoLookup::Rule {
                prices_anything: prices_a_call(&rule),
            },
            ModelInfoLookup::Missing => candidates::ModelInfoLookup::Missing,
        }
    }

    fn prices_anything(&self, key: &str) -> bool {
        self.table
            .fields(key)
            .is_some_and(|row| prices_a_call(&row))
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

    fn name_forms(&self, model: &str, provider: &str) -> NameForms {
        let candidates = Candidates::potential(model, provider);
        NameForms {
            combined_model_name: candidates.combined_model_name,
            split_model: candidates.split_model,
            stripped_model_name: candidates.stripped_model_name,
        }
    }

    fn is_provider(&self, name: &str) -> bool {
        self.context.names.providers.contains(name)
    }

    fn is_renamed_model(&self, name: &str) -> bool {
        self.context.names.renamed_models.contains(name)
    }

    fn is_cross_region_profile_of(&self, requested: &str, served: &str, provider: &str) -> bool {
        provider == "bedrock" && is_bedrock_cross_region_profile_of(requested, served)
    }
}

#[cfg(test)]
mod tests {
    use litellm_cost::call::InferenceGeo;
    use litellm_cost::candidates::{RowProvenance, deployment_row};
    use litellm_cost::money::Multiplier;
    use litellm_cost::price::Uplift;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::store::Store;
    use crate::test_support::{TestRow, TestRows, context, names};

    fn table(rows: &[(&str, Value)]) -> Store<TestRows> {
        Store::new(TestRows(
            rows.iter()
                .map(|(key, fields)| {
                    let Value::Object(fields) = fields.clone() else {
                        panic!("a row is an object")
                    };
                    ((*key).to_owned(), TestRow::new(fields, BTreeSet::new()))
                })
                .collect(),
        ))
    }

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
    #[case::registered("dep-1", Some(RowProvenance::Registered))]
    #[case::not_registered("dep-2", None)]
    fn a_deployment_row_is_its_registered_id_row(
        #[case] id: &str,
        #[case] expected: Option<RowProvenance>,
    ) {
        let table = table(&[("dep-1", json!({"input_cost_per_token": 1e-6}))]);
        let context = context(names(&[]));

        let found = deployment_row(&CostLookup::new(&table, &context), id, "anthropic");

        assert_eq!(found.as_ref().map(|row| row.provenance), expected);
        assert_eq!(found.map(|row| row.key), expected.map(|_| id.to_owned()));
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
        let written = fields(written);
        let registered = written.keys().cloned().collect();
        let table = Store::new(TestRows(
            [(
                "bedrock/test-model".to_owned(),
                TestRow::new(written, registered),
            )]
            .into_iter()
            .collect(),
        ));
        let context = context(names(&[]));

        assert_eq!(
            CostLookup::new(&table, &context).registration("bedrock/test-model"),
            expected
        );
    }
}
