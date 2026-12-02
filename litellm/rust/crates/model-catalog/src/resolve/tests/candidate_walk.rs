//! completion_cost's candidate walk in litellm-cost over this catalog's lookups, checked against Python's answers in
//! `cost_candidates.json`. The walk lives in litellm-cost, which cannot see a catalog, so these run here
//!
//! `cost_candidates.json` is generated and has no generator in the tree. It was captured once from
//! `litellm.completion_cost(call_type="anthropic_messages")` at commit 532df6ef85 plus #51566, with
//! `LITELLM_LOCAL_MODEL_COST_MAP=True` and `RustPrices` spied for the row billed and, with every pricing attempt
//! forced to fail, each row tried in order. Recapture it only against Python's own walk: from #52484 up,
//! completion_cost goes through this walk, so a capture there would record Rust's answers

use std::collections::BTreeSet;
use std::sync::LazyLock;

use indexmap::IndexMap;
use rstest::rstest;
use serde::Deserialize;
use serde_json::json;

use litellm_cost::candidates::{
    AfterRows, CallIdentity, CandidateRows, PricingTable, RowProvenance, RustRefusal, Tried,
    candidates,
};
use litellm_cost::money::UnitPrice;
use litellm_cost::price::{Channel, InputUnit, Meter, Price, TokenKind, When};
use litellm_cost::row::LoweredRow as _;
use serde_json::Value;

use crate::store::Store;
use crate::test_support::{
    TestRow, TestRows, bundled_rows, context, json_table, names, registered_table,
};
use crate::view::{CatalogView, CostLookup, KnownNames, PricingContext};
use crate::wire::Fields;
use crate::{CapabilityRules, CostMap, FallbackRule};

/// Python's answers for realistic `/v1/messages` calls, captured once, see `captured_from` in the file
#[derive(Deserialize)]
struct Fixture {
    known_names: FixtureNames,
    registered: IndexMap<String, Registered>,
    cases: Vec<Case>,
    bedrock_registration: BedrockRegistration,
}

/// A `register_model` price on a Bedrock row a profile's stripped name reaches
#[derive(Deserialize)]
struct BedrockRegistration {
    key: String,
    registered: Fields,
    request_model: String,
    response_model: String,
    cases: Vec<RegistrationCase>,
}

#[derive(Deserialize)]
struct RegistrationCase {
    custom_pricing: bool,
    tried: Vec<String>,
}

#[derive(Deserialize)]
struct FixtureNames {
    providers: Vec<String>,
    renamed_models: Vec<String>,
}

#[derive(Deserialize)]
struct Registered {
    fields: Fields,
    registered_fields: BTreeSet<String>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    identity: FixtureIdentity,
    billed_key: Option<String>,
    billed_provider: Option<String>,
    tried: Vec<String>,
    after_tried: String,
}

#[derive(Deserialize)]
struct FixtureIdentity {
    provider: String,
    request_model: Option<String>,
    response_model: Option<String>,
    base_model: Option<String>,
    custom_pricing: bool,
    deployment_id: Option<String>,
    region: Option<String>,
}

static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    serde_json::from_str(include_str!("cost_candidates.json")).expect("the fixture parses")
});

static FIXTURE_CONTEXT: LazyLock<PricingContext> = LazyLock::new(|| {
    context(KnownNames {
        providers: FIXTURE.known_names.providers.iter().cloned().collect(),
        renamed_models: FIXTURE.known_names.renamed_models.iter().cloned().collect(),
    })
});

static MAIN_TABLE: LazyLock<Store<TestRows>> = LazyLock::new(|| {
    let registered = FIXTURE.registered.iter().map(|(key, row)| {
        (
            key.clone(),
            TestRow::new(row.fields.clone(), row.registered_fields.clone()),
        )
    });
    Store::new(TestRows(
        bundled_rows().0.into_iter().chain(registered).collect(),
    ))
});

/// Python's table as the fixture captured it: the bundled document plus the rows its router registered
fn main() -> CostLookup<'static, Store<TestRows>> {
    CostLookup::new(&MAIN_TABLE, &FIXTURE_CONTEXT)
}

fn fixture_call(identity: &FixtureIdentity) -> CallIdentity {
    CallIdentity {
        provider: identity.provider.clone(),
        request_model: identity.request_model.clone(),
        response_model: identity.response_model.clone(),
        base_model: identity.base_model.clone(),
        custom_pricing: identity.custom_pricing,
        deployment_id: identity.deployment_id.clone(),
        region: identity.region.clone(),
        ..CallIdentity::default()
    }
}

fn call(provider: &str, request: &str, response: &str) -> CallIdentity {
    CallIdentity {
        provider: provider.to_owned(),
        request_model: Some(request.to_owned()),
        response_model: Some(response.to_owned()),
        ..CallIdentity::default()
    }
}

const REGISTERED: &str = "us.anthropic.claude-opus-5-5";

fn keys(rows: &[Tried]) -> Vec<&str> {
    rows.iter().map(|tried| tried.row.key.as_str()).collect()
}

#[rstest]
#[case::anthropic_dated_response("anthropic_dated_response")]
#[case::anthropic_same_response("anthropic_same_response")]
#[case::anthropic_prefixed_request("anthropic_prefixed_request")]
#[case::anthropic_no_response_model("anthropic_no_response_model")]
#[case::anthropic_unmapped_both("anthropic_unmapped_both")]
#[case::anthropic_unmapped_request("anthropic_unmapped_request")]
#[case::anthropic_unmapped_response("anthropic_unmapped_response")]
#[case::anthropic_unmapped_dated_response("anthropic_unmapped_dated_response")]
#[case::anthropic_case_folded("anthropic_case_folded")]
#[case::anthropic_custom_priced_deployment("anthropic_custom_priced_deployment")]
#[case::anthropic_custom_unpriced_deployment("anthropic_custom_unpriced_deployment")]
#[case::anthropic_custom_missing_deployment("anthropic_custom_missing_deployment")]
#[case::anthropic_uncustom_deployment_id_ignored("anthropic_uncustom_deployment_id_ignored")]
#[case::anthropic_base_model("anthropic_base_model")]
#[case::anthropic_repeated_prefix("anthropic_repeated_prefix")]
#[case::anthropic_thrice_repeated_prefix("anthropic_thrice_repeated_prefix")]
#[case::bedrock_profile_over_served_base_id("bedrock_profile_over_served_base_id")]
#[case::bedrock_us_profile("bedrock_us_profile")]
#[case::bedrock_invoke_us_profile("bedrock_invoke_us_profile")]
#[case::bedrock_global_profile("bedrock_global_profile")]
#[case::bedrock_eu_dated_profile("bedrock_eu_dated_profile")]
#[case::bedrock_base_id("bedrock_base_id")]
#[case::bedrock_claude_platform("bedrock_claude_platform")]
#[case::bedrock_prefixed_no_response("bedrock_prefixed_no_response")]
#[case::bedrock_region_path("bedrock_region_path")]
#[case::bedrock_invoke_apac("bedrock_invoke_apac")]
#[case::bedrock_mantle_route("bedrock_mantle_route")]
#[case::bedrock_context_suffix("bedrock_context_suffix")]
#[case::bedrock_throughput_suffix("bedrock_throughput_suffix")]
#[case::bedrock_unmapped_profile("bedrock_unmapped_profile")]
#[case::bedrock_custom_priced_deployment("bedrock_custom_priced_deployment")]
#[case::mantle_us_east("mantle_us_east")]
#[case::mantle_gov_region_row("mantle_gov_region_row")]
#[case::mantle_region_in_model("mantle_region_in_model")]
#[case::mantle_no_region("mantle_no_region")]
#[case::mantle_prefixed("mantle_prefixed")]
#[case::mantle_unmapped("mantle_unmapped")]
#[case::azure_ai_plain("azure_ai_plain")]
#[case::azure_ai_deployment_name("azure_ai_deployment_name")]
#[case::azure_ai_base_model("azure_ai_base_model")]
#[case::azure_ai_bare_base_model("azure_ai_bare_base_model")]
#[case::azure_ai_fast_variant("azure_ai_fast_variant")]
#[case::vertex_plain("vertex_plain")]
#[case::vertex_versioned("vertex_versioned")]
#[case::vertex_default_version("vertex_default_version")]
#[case::vertex_unknown_version("vertex_unknown_version")]
#[case::vertex_prefixed("vertex_prefixed")]
#[case::vertex_slash_alias("vertex_slash_alias")]
fn candidates_are_the_rows_main_tries_in_its_order(#[case] name: &str) {
    let case = FIXTURE
        .cases
        .iter()
        .find(|case| case.name == name)
        .expect("the case is in the fixture");
    let found = candidates(&main(), &fixture_call(&case.identity));
    let rows_main_tried: Vec<&str> = case
        .tried
        .iter()
        .map(String::as_str)
        .take_while(|key| CatalogView::contains(&*MAIN_TABLE, key))
        .collect();
    let main_went_past_rows =
        rows_main_tried.len() < case.tried.len() || case.after_tried == "returned";
    let main_billed = case
        .billed_key
        .as_deref()
        .zip(case.billed_provider.as_deref())
        .filter(|(key, _)| CatalogView::contains(&*MAIN_TABLE, key));

    assert_eq!(keys(&found.rows), rows_main_tried);
    assert_eq!(
        matches!(found.then, AfterRows::Deferred(_)),
        main_went_past_rows
    );
    assert_eq!(
        found
            .rows
            .first()
            .map(|tried| (tried.row.key.as_str(), tried.row.provider.as_str())),
        main_billed
    );
}

/// The Rust host's `Catalog` and Python's table of the same document resolve every call to the same rows
#[rstest]
fn the_rust_hosts_catalog_resolves_like_pythons_table_of_the_same_document() {
    let cost_map = CostMap::from_bundled();
    let python = Store::new(bundled_rows());
    let resolved = |table: &dyn CatalogView| -> Vec<CandidateRows> {
        let lookup = CostLookup::new(table, &FIXTURE_CONTEXT);
        FIXTURE
            .cases
            .iter()
            .map(|case| candidates(&lookup, &fixture_call(&case.identity)))
            .collect()
    };

    let from_catalog = resolved(cost_map.catalog());

    assert_eq!(from_catalog, resolved(&python));
    assert!(from_catalog.iter().any(|found| !found.rows.is_empty()));
}

#[rstest]
fn a_bedrock_registration_on_a_stripped_name_is_billed_like_main(
    #[values(true, false)] custom_pricing: bool,
) {
    let registration = &FIXTURE.bedrock_registration;
    let case = registration
        .cases
        .iter()
        .find(|case| case.custom_pricing == custom_pricing)
        .expect("the case is in the fixture");
    let rows = bundled_rows();
    let written = TestRow::new(
        rows.0[registration.key.as_str()]
            .fields()
            .into_iter()
            .chain(registration.registered.clone())
            .collect(),
        registration.registered.keys().cloned().collect(),
    );
    let table = Store::new(TestRows(
        rows.0
            .into_iter()
            .chain([(registration.key.clone(), written)])
            .collect(),
    ));
    let context = context(names(&["anthropic", "bedrock"]));

    let found = candidates(
        &CostLookup::new(&table, &context),
        &CallIdentity {
            custom_pricing,
            ..call(
                "bedrock",
                &registration.request_model,
                &registration.response_model,
            )
        },
    );

    assert_eq!(
        found
            .rows
            .iter()
            .map(|tried| (tried.row.key.as_str(), tried.row.provenance))
            .collect::<Vec<_>>(),
        case.tried
            .iter()
            .map(|key| (key.as_str(), RowProvenance::Registered))
            .collect::<Vec<_>>()
    );
}

#[rstest]
fn a_custom_priced_deployment_row_comes_first_as_registered() {
    let found = candidates(
        &main(),
        &CallIdentity {
            custom_pricing: true,
            deployment_id: Some("dep-claude-custom".to_owned()),
            ..call("anthropic", "claude-opus-5-5", "claude-opus-5-5")
        },
    );

    assert_eq!(
        found
            .rows
            .iter()
            .map(|tried| (tried.row.key.as_str(), tried.row.provenance))
            .collect::<Vec<_>>(),
        [
            ("dep-claude-custom", RowProvenance::Registered),
            ("claude-opus-5-5", RowProvenance::Catalog),
            ("claude-opus-5-5", RowProvenance::Catalog),
        ]
    );
}

#[rstest]
#[case::other_provider(call("openai", "gpt-4o", "gpt-4o"), RustRefusal::Provider)]
#[case::bedrock_inference_profile(
    CallIdentity {
        invoked_model_id: Some("arn:aws:bedrock:us-east-1:1:application-inference-profile/x".to_owned()),
        ..call("bedrock", "us.anthropic.claude-opus-5-5", "claude-opus-5-5")
    },
    RustRefusal::BedrockPricing
)]
#[case::azure_model_router(
    call("azure_ai", "model-router", "claude-opus-5-5"),
    RustRefusal::ModelName
)]
#[case::renamed_before_lookup(
    call("azure_ai", "gpt-35-turbo", "claude-opus-5-5"),
    RustRefusal::ModelName
)]
#[case::hidden_response_model(
    CallIdentity {
        provider_response_model: Some("claude-opus-5-5".to_owned()),
        ..call("anthropic", "claude-opus-5-5", "claude-opus-5-5")
    },
    RustRefusal::HiddenParams
)]
#[case::base_model_its_provider_cannot_price(
    CallIdentity {
        base_model: Some("claude-opus-9-9".to_owned()),
        ..call("azure_ai", "prod-opus", "prod-opus")
    },
    RustRefusal::BaseModelProvider
)]
#[case::vertex_character_pricing(
    CallIdentity {
        custom_pricing: true,
        deployment_id: Some("dep-bedrock-custom".to_owned()),
        ..call("vertex_ai", "claude-opus-5-5", "claude-opus-5-5")
    },
    RustRefusal::ModelName
)]
fn calls_main_prices_another_way_are_deferred(
    #[case] call: CallIdentity,
    #[case] deferral: RustRefusal,
) {
    assert_eq!(
        candidates(&main(), &call),
        CandidateRows {
            rows: Vec::new(),
            then: AfterRows::Deferred(deferral),
        }
    );
}

#[rstest]
#[case::priced_registration_bills_every_candidate(
    json!({"input_cost_per_token": 1e-6}),
    &[(REGISTERED, RowProvenance::Registered); 3],
    AfterRows::Exhausted
)]
#[case::cache_only_registration(
    json!({"cache_read_input_token_cost": 1e-7}),
    &[],
    AfterRows::Deferred(RustRefusal::BedrockPricing)
)]
#[case::capability_registration_is_not_a_price(
    json!({"supports_vision": true, "mode": "chat"}),
    &[(REGISTERED, RowProvenance::Catalog); 2],
    AfterRows::Exhausted
)]
fn a_bedrock_register_model_price_is_billed_like_main(
    #[case] registered: Value,
    #[case] expected: &[(&str, RowProvenance)],
    #[case] then: AfterRows,
) {
    let Value::Object(registered) = registered else {
        panic!("a registration is an object")
    };
    let rows = bundled_rows();
    let written = TestRow::new(
        rows.0[REGISTERED]
            .fields()
            .into_iter()
            .chain(registered.clone())
            .collect(),
        registered.keys().cloned().collect(),
    );
    let table = Store::new(TestRows(
        rows.0
            .into_iter()
            .chain([(REGISTERED.to_owned(), written)])
            .collect(),
    ));
    let context = context(names(&["anthropic", "bedrock"]));

    let found = candidates(
        &CostLookup::new(&table, &context),
        &call("bedrock", REGISTERED, "claude-opus-5-5"),
    );

    assert_eq!(
        found
            .rows
            .iter()
            .map(|tried| (tried.row.key.as_str(), tried.row.provenance))
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(found.then, then);
}

fn walk(table: &Store<TestRows>, providers: &[&str], call: &CallIdentity) -> CandidateRows {
    candidates(&CostLookup::new(table, &context(names(providers))), call)
}

fn models(rows: &[Tried]) -> Vec<&str> {
    rows.iter().map(|tried| tried.model.as_str()).collect()
}

fn distinct_rows(rows: &[Tried]) -> Vec<(&str, RowProvenance)> {
    rows.iter()
        .map(|tried| (tried.row.key.as_str(), tried.row.provenance))
        .fold(Vec::new(), |seen, row| match seen.contains(&row) {
            true => seen,
            false => seen.into_iter().chain([row]).collect(),
        })
}

const PROFILE: &str = "us.anthropic.claude-test-9";
const PROFILED: &str = "anthropic.claude-test-9";

/// Python prices a requested cross-region profile over the model it served only on a Bedrock call
#[rstest]
#[case::bedrock("bedrock", "bedrock/us.anthropic.claude-test-9")]
#[case::anthropic("anthropic", "anthropic/anthropic.claude-test-9")]
fn a_requested_cross_region_profile_is_priced_first_only_on_bedrock(
    #[case] provider: &str,
    #[case] selected: &str,
) {
    let priced = json!({"litellm_provider": provider, "input_cost_per_token": 1e-6});
    let table = json_table(&[(PROFILED, priced.clone()), (PROFILE, priced)]);

    let found = walk(&table, &[provider], &call(provider, PROFILE, PROFILED));

    assert_eq!(models(&found.rows).first(), Some(&selected));
}

/// A name that starts with a provider keeps its spelling, which keys the discount Python applies
#[rstest]
fn a_provider_prefixed_name_keeps_its_spelling() {
    let table = json_table(&[(
        "claude-test-9",
        json!({"litellm_provider": "anthropic", "input_cost_per_token": 1e-6}),
    )]);

    let found = walk(
        &table,
        &["anthropic"],
        &call(
            "anthropic",
            "anthropic/claude-test-9",
            "anthropic/claude-test-9",
        ),
    );

    assert_eq!(models(&found.rows), ["anthropic/claude-test-9"; 3]);
}

/// The served model is priced first only when its row declares a rate, else a requested model that does
#[rstest]
fn a_served_row_without_rates_yields_to_a_priced_requested_model() {
    let table = json_table(&[
        (
            "claude-served-9",
            json!({"litellm_provider": "anthropic", "mode": "chat"}),
        ),
        (
            "claude-requested-9",
            json!({"litellm_provider": "anthropic", "input_cost_per_token": 1e-6}),
        ),
    ]);

    let found = walk(
        &table,
        &["anthropic"],
        &call("anthropic", "claude-requested-9", "claude-served-9"),
    );

    assert_eq!(
        models(&found.rows).first(),
        Some(&"anthropic/claude-requested-9")
    );
}

/// A `base_model` whose own row declares no rate is left to Python, which looks it up under other providers
#[rstest]
fn a_base_model_row_without_rates_is_deferred() {
    let table = json_table(&[(
        "claude-base-9",
        json!({"litellm_provider": "anthropic", "mode": "chat"}),
    )]);

    let found = walk(
        &table,
        &["anthropic"],
        &CallIdentity {
            base_model: Some("claude-base-9".to_owned()),
            ..call("anthropic", "prod-claude", "prod-claude")
        },
    );

    assert_eq!(
        found,
        CandidateRows {
            rows: Vec::new(),
            then: AfterRows::Deferred(RustRefusal::BaseModelProvider),
        }
    );
}

const ROUTED_PROFILE: &str = "invoke/us.anthropic.claude-test-9";

/// A `register_model` price bills a Bedrock call on every key `runtime_model_cost_registrations` reads
#[rstest]
#[case::as_given(ROUTED_PROFILE)]
#[case::combined("bedrock/invoke/us.anthropic.claude-test-9")]
#[case::provider_split("bedrock/us.anthropic.claude-test-9")]
#[case::split(PROFILE)]
#[case::stripped(PROFILED)]
fn a_bedrock_registration_bills_on_each_key_python_reads(#[case] key: &str) {
    let table = registered_table(&[(key, json!({"input_cost_per_token": 1e-6}))]);

    let found = walk(
        &table,
        &["bedrock"],
        &call("bedrock", ROUTED_PROFILE, ROUTED_PROFILE),
    );

    assert_eq!(
        distinct_rows(&found.rows),
        [(key, RowProvenance::Registered)]
    );
}

/// The first key read decides, so cache rates alone on an earlier key defer a price on a later one
#[rstest]
#[case::cache_rates_first(
    ROUTED_PROFILE,
    PROFILED,
    AfterRows::Deferred(RustRefusal::BedrockPricing)
)]
#[case::price_first(PROFILED, ROUTED_PROFILE, AfterRows::Exhausted)]
fn the_first_bedrock_registration_read_decides(
    #[case] cache_rates_on: &str,
    #[case] price_on: &str,
    #[case] then: AfterRows,
) {
    let table = registered_table(&[
        (cache_rates_on, json!({"cache_read_input_token_cost": 1e-7})),
        (price_on, json!({"input_cost_per_token": 1e-6})),
    ]);

    let found = walk(
        &table,
        &["bedrock"],
        &call("bedrock", ROUTED_PROFILE, ROUTED_PROFILE),
    );

    assert_eq!(found.then, then);
}

#[rstest]
fn a_custom_priced_deployment_priced_per_character_comes_first() {
    let table = json_table(&[
        (
            "dep-per-character",
            json!({"litellm_provider": "anthropic", "input_cost_per_character": 1e-7}),
        ),
        (
            "claude-test-9",
            json!({"litellm_provider": "anthropic", "input_cost_per_token": 1e-6}),
        ),
    ]);

    let found = walk(
        &table,
        &["anthropic"],
        &CallIdentity {
            custom_pricing: true,
            deployment_id: Some("dep-per-character".to_owned()),
            ..call("anthropic", "claude-test-9", "claude-test-9")
        },
    );

    assert_eq!(
        distinct_rows(&found.rows).first(),
        Some(&("dep-per-character", RowProvenance::Registered))
    );
}

/// A capability rule that fills a rate into an `anthropic` chat row that has none
fn filled_rate_context() -> PricingContext {
    let rule: FallbackRule = serde_json::from_value(json!({
        "name": "fills-a-rate",
        "pattern": "^claude-filled-9$",
        "model_info": {"input_cost_per_token": 1e-6},
        "fill_missing_for_providers": ["anthropic"],
    }))
    .expect("the rule parses");
    PricingContext {
        rules: CapabilityRules::new(&[rule]),
        ..context(names(&["anthropic"]))
    }
}

/// Python reads the served row with what capability rules fill in (`declared_cost_map_pricing`), so a served row
/// priced only by a filled rate is still priced first, and bills at that rate
#[rstest]
fn a_served_row_priced_by_a_filled_rate_is_priced_first_at_that_rate() {
    let table = json_table(&[
        (
            "claude-filled-9",
            json!({"litellm_provider": "anthropic", "mode": "chat"}),
        ),
        (
            "claude-requested-9",
            json!({"litellm_provider": "anthropic", "input_cost_per_token": 1e-6}),
        ),
    ]);
    let context = filled_rate_context();

    let lookup = CostLookup::new(&table, &context);

    let found = candidates(
        &lookup,
        &call("anthropic", "claude-requested-9", "claude-filled-9"),
    );
    let billed = &found
        .rows
        .first()
        .expect("the served row prices the call")
        .row;
    let row = lookup
        .find_lowered_row(&billed.key, &billed.provider)
        .expect("the walk's row is in the table");

    assert_eq!(
        models(&found.rows).first(),
        Some(&"anthropic/claude-filled-9")
    );
    assert_eq!(
        row.prices()
            .flat()
            .get(&Price {
                meter: Meter::Input(InputUnit::Token(TokenKind::Text)),
                channel: Channel::Online,
                when: When::default(),
            })
            .map(UnitPrice::get),
        Some(1e-6)
    );
}

/// Python asks a `base_model` row's own fields for a rate (`_declares_rates`), so a rate a rule fills in does not count
#[rstest]
fn a_base_model_row_priced_only_by_a_filled_rate_is_deferred() {
    let table = json_table(&[(
        "claude-filled-9",
        json!({"litellm_provider": "anthropic", "mode": "chat"}),
    )]);
    let context = filled_rate_context();

    let found = candidates(
        &CostLookup::new(&table, &context),
        &CallIdentity {
            base_model: Some("claude-filled-9".to_owned()),
            ..call("anthropic", "prod-claude", "prod-claude")
        },
    );

    assert_eq!(
        found.then,
        AfterRows::Deferred(RustRefusal::BaseModelProvider)
    );
}
