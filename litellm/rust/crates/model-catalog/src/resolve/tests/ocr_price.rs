//! litellm-cost's OCR pricing over this catalog: which row an OCR call reads and how `ocr_cost`'s rules bill it. The
//! cost crate cannot see a catalog, so these run here, as the candidate walk's do

use std::sync::Arc;

use litellm_cost::adjust::{CostConfig, Discounts, MarginRule, Margins};
use litellm_cost::candidates::{AdjustFacts, Call, CallIdentity, Named, price_call};
use litellm_cost::price::{Channel, InputUnit, Meter};
use litellm_cost::query::CallKind;
use litellm_cost::receipt::{PriceOutcome, Receipt, Unpriced};
use rstest::rstest;
use serde_json::{Value, json};

use crate::test_support::{context, json_table, names};
use crate::view::{CostLookup, PricingContext};
use crate::{CapabilityRules, FallbackRule, LoweredRow};

const LATEST: &str = "mistral/mistral-ocr-latest";

fn catalog() -> Vec<(&'static str, Value)> {
    vec![
        (
            LATEST,
            json!({
                "litellm_provider": "mistral",
                "mode": "ocr",
                "ocr_cost_per_page": 0.004,
                "annotation_cost_per_page": 0.005,
                "ocr_cost_per_page_batches": 0.002,
                "annotation_cost_per_page_batches": 0.0025,
            }),
        ),
        (
            "mistral/mistral-ocr-2512",
            json!({"litellm_provider": "mistral", "mode": "ocr", "ocr_cost_per_page": 0.002, "annotation_cost_per_page": 0.003}),
        ),
        (
            "azure_ai/doc-intelligence/prebuilt-read",
            json!({"litellm_provider": "azure_ai", "mode": "ocr", "ocr_cost_per_page": 0.0015}),
        ),
        (
            "azure_ai/chat-model",
            json!({"litellm_provider": "azure_ai", "mode": "chat", "input_cost_per_token": 1e-6}),
        ),
        (
            "mistral/mistral-ocr-batch-only",
            json!({"litellm_provider": "mistral", "mode": "ocr", "ocr_cost_per_page_batches": 0.001}),
        ),
        (
            "reducto/parse-v3",
            json!({"litellm_provider": "reducto", "mode": "ocr", "ocr_cost_per_credit": 0.015}),
        ),
    ]
}

struct Ocr {
    provider: &'static str,
    request: &'static str,
    response: Option<&'static str>,
    base_model: Option<&'static str>,
    custom_pricing: bool,
    channel: Channel,
}

fn ocr(provider: &'static str, request: &'static str) -> Ocr {
    Ocr {
        provider,
        request,
        response: None,
        base_model: None,
        custom_pricing: false,
        channel: Channel::Online,
    }
}

fn batch(provider: &'static str, request: &'static str) -> Ocr {
    Ocr {
        channel: Channel::Batch,
        ..ocr(provider, request)
    }
}

fn price(
    context: &PricingContext,
    named: Ocr,
    used: (Option<u64>, u64, Option<f64>),
    per_call: Option<Value>,
) -> PriceOutcome {
    let table = json_table(&catalog());
    let lookup = CostLookup::new(&table, context);
    let (pages, annotation_pages, credits) = used;
    let call = Call {
        named: Named::Call(CallIdentity {
            provider: named.provider.to_owned(),
            request_model: Some(named.request.to_owned()),
            response_model: named.response.map(str::to_owned),
            base_model: named.base_model.map(str::to_owned),
            custom_pricing: named.custom_pricing,
            ..CallIdentity::default()
        }),
        kind: CallKind::Ocr {
            pages,
            annotation_pages,
            credits,
            channel: named.channel,
        },
        service_tier: None,
        data_residency: None,
        vertex_location: None,
        at: jiff::Timestamp::UNIX_EPOCH,
        adjust: Some(AdjustFacts {
            provider: Some(named.provider.into()),
            ..AdjustFacts::default()
        }),
    };
    let per_call = per_call.map(|row| {
        let Value::Object(fields) = row else {
            panic!("a row is an object")
        };
        move |provider: &str| LoweredRow::lower(Arc::new(fields), provider)
    });
    price_call(&lookup, call, per_call)
}

fn priced(outcome: PriceOutcome) -> Receipt {
    match outcome {
        PriceOutcome::Priced(receipt) => *receipt,
        PriceOutcome::Unpriced(unpriced) => panic!("unpriced: {unpriced:?}"),
    }
}

fn plain() -> PricingContext {
    context(names(&[]))
}

#[rstest]
#[case::pages(ocr("mistral", LATEST), (Some(3), 0, None), 3.0 * 0.004)]
#[case::annotation_pages_at_their_rate(ocr("mistral", LATEST), (Some(2), 1, None), 2.0 * 0.004 + 0.005)]
#[case::annotation_pages_at_the_page_rate_when_unpriced(
    ocr("azure_ai", "azure_ai/doc-intelligence/prebuilt-read"),
    (Some(2), 1, None),
    2.0 * 0.0015 + 0.0015
)]
#[case::annotation_pages_alone(ocr("mistral", LATEST), (None, 2, None), 2.0 * 0.005)]
#[case::credits_at_the_credit_rate(ocr("reducto", "reducto/parse-v3"), (Some(29), 0, Some(1.5)), 1.5 * 0.015)]
#[case::credits_without_a_credit_rate_leave_pages_billed(ocr("mistral", LATEST), (Some(3), 0, Some(2.0)), 3.0 * 0.004)]
fn an_ocr_call_bills_its_pages_annotations_or_credits(
    #[case] named: Ocr,
    #[case] used: (Option<u64>, u64, Option<f64>),
    #[case] expected: f64,
) {
    assert_eq!(priced(price(&plain(), named, used, None)).total, expected);
}

#[rstest]
#[case::pages_without_a_page_rate(ocr("reducto", "reducto/parse-v3"), (Some(29), 0, None))]
#[case::no_page_count_on_a_credit_row(ocr("reducto", "reducto/parse-v3"), (None, 0, None))]
#[case::no_catalog_row(ocr("mistral", "mistral/unknown-ocr"), (Some(3), 0, None))]
fn an_ocr_call_no_row_prices_bills_nothing(
    #[case] named: Ocr,
    #[case] used: (Option<u64>, u64, Option<f64>),
) {
    let receipt = priced(price(&plain(), named, used, None));

    assert_eq!(receipt.total, 0.0);
    assert_eq!(
        receipt.defaulted_to_zero,
        [Meter::Input(InputUnit::OcrPage)]
    );
}

#[rstest]
fn an_ocr_call_with_a_page_rate_and_no_page_count_is_left_unpriced() {
    assert_eq!(
        price(&plain(), ocr("mistral", LATEST), (None, 0, None), None),
        PriceOutcome::Unpriced(Unpriced::MissingUsage {
            meter: Meter::Input(InputUnit::OcrPage)
        })
    );
}

#[rstest]
#[case::the_served_model(Ocr { response: Some("mistral-ocr-2512"), ..ocr("mistral", LATEST) }, 0.002)]
#[case::the_requested_model_when_the_served_one_is_unmapped(
    Ocr { response: Some("mistral-ocr-unknown"), ..ocr("mistral", LATEST) },
    0.004
)]
#[case::the_base_model(Ocr { base_model: Some("mistral/mistral-ocr-2512"), ..ocr("mistral", LATEST) }, 0.002)]
#[case::the_base_model_under_its_own_provider(
    Ocr { base_model: Some(LATEST), ..ocr("azure_ai", "azure_ai/my-ocr-deployment") },
    0.004
)]
#[case::past_a_row_with_no_ocr_price(
    Ocr { base_model: Some("azure_ai/chat-model"), ..ocr("azure_ai", "azure_ai/doc-intelligence/prebuilt-read") },
    0.0015
)]
fn an_ocr_call_reads_the_first_row_that_lists_an_ocr_price(
    #[case] named: Ocr,
    #[case] page_rate: f64,
) {
    assert_eq!(
        priced(price(&plain(), named, (Some(1), 0, None), None)).total,
        page_rate
    );
}

#[rstest]
fn an_ocr_call_on_a_model_only_a_capability_rule_knows_bills_the_rule_rate() {
    let rule: FallbackRule = serde_json::from_value(json!({
        "name": "priced-ocr-family",
        "pattern": "^mistral-ocr-family-",
        "model_info": {"mode": "ocr", "ocr_cost_per_page": 0.006},
    }))
    .expect("the rule parses");
    let with_rule = PricingContext {
        rules: CapabilityRules::new(&[rule]),
        ..plain()
    };
    assert_eq!(
        priced(price(
            &with_rule,
            ocr("mistral", "mistral/mistral-ocr-family-7"),
            (Some(2), 0, None),
            None
        ))
        .total,
        2.0 * 0.006
    );
}

#[rstest]
fn an_ocr_batch_line_on_a_model_only_a_capability_rule_knows_uses_its_online_rate() {
    let rule: FallbackRule = serde_json::from_value(json!({
        "name": "priced-ocr-family",
        "pattern": "^mistral-ocr-family-",
        "model_info": {"mode": "ocr", "ocr_cost_per_page": 0.006},
    }))
    .expect("the rule parses");
    let with_rule = PricingContext {
        rules: CapabilityRules::new(&[rule]),
        ..plain()
    };

    assert_eq!(
        priced(price(
            &with_rule,
            batch("mistral", "mistral/mistral-ocr-family-7"),
            (Some(2), 0, None),
            None
        ))
        .total,
        2.0 * 0.006
    );
}

#[rstest]
fn an_online_ocr_call_does_not_use_a_deployment_batch_rate_as_the_catalog_online_rate() {
    let named = Ocr {
        custom_pricing: true,
        ..ocr("mistral", LATEST)
    };
    let receipt = priced(price(
        &plain(),
        named,
        (Some(2), 0, None),
        Some(json!({"ocr_cost_per_page_batches": 0.002})),
    ));

    assert_eq!(receipt.total, 0.0);
    assert_eq!(
        receipt.defaulted_to_zero,
        [Meter::Input(InputUnit::OcrPage)]
    );
}

#[rstest]
fn an_ocr_call_records_unpriced_pages_when_its_annotation_pages_are_priced() {
    let named = Ocr {
        request: "mistral/unmapped-ocr",
        custom_pricing: true,
        ..ocr("mistral", "mistral/unmapped-ocr")
    };
    let receipt = priced(price(
        &plain(),
        named,
        (Some(3), 2, None),
        Some(json!({"annotation_cost_per_page": 0.01})),
    ));

    assert_eq!(receipt.total, 2.0 * 0.01);
    assert_eq!(
        receipt.defaulted_to_zero,
        [Meter::Input(InputUnit::OcrPage)]
    );
}

#[rstest]
fn a_tiered_per_call_row_leaves_catalog_ocr_prices_unchanged() {
    let named = Ocr {
        custom_pricing: true,
        ..ocr("mistral", LATEST)
    };
    let receipt = priced(price(
        &plain(),
        named,
        (Some(2), 0, None),
        Some(json!({
            "tiered_pricing": [{"range": [0, 100], "input_cost_per_token": 0.1}]
        })),
    ));

    assert_eq!(receipt.total, 2.0 * 0.004);
}

#[rstest]
#[case::page_rate_set(json!({"ocr_cost_per_page": 0.05}), 2.0 * 0.05 + 0.005)]
#[case::annotation_rate_set(json!({"annotation_cost_per_page": 0.01}), 2.0 * 0.004 + 0.01)]
#[case::both_set(json!({"ocr_cost_per_page": 0.05, "annotation_cost_per_page": 0.01}), 2.0 * 0.05 + 0.01)]
fn a_call_price_overrides_the_catalog_one_rate_at_a_time(
    #[case] per_call: Value,
    #[case] expected: f64,
) {
    let named = Ocr {
        custom_pricing: true,
        ..ocr("mistral", LATEST)
    };
    assert_eq!(
        priced(price(&plain(), named, (Some(2), 1, None), Some(per_call))).total,
        expected
    );
}

#[rstest]
fn a_custom_priced_call_fills_its_missing_rates_from_the_requested_model_alone() {
    let named = Ocr {
        response: Some("mistral-ocr-2512"),
        custom_pricing: true,
        ..ocr("mistral", LATEST)
    };
    let per_call = json!({"annotation_cost_per_page": 0.01});
    assert_eq!(
        priced(price(&plain(), named, (Some(2), 0, None), Some(per_call))).total,
        2.0 * 0.004
    );
}

#[rstest]
fn the_provider_discount_applies_to_an_ocr_call() {
    let discounted = PricingContext {
        config: Arc::new(CostConfig {
            discounts: Discounts::new([("mistral".to_owned(), 0.5)]),
            margins: Margins::new([("global".to_owned(), MarginRule::Percent(0.0))]),
        }),
        ..plain()
    };
    let receipt = priced(price(
        &discounted,
        ocr("mistral", LATEST),
        (Some(10), 0, None),
        None,
    ));

    assert_eq!(receipt.original(), 10.0 * 0.004);
    assert_eq!(receipt.total, 10.0 * 0.004 * 0.5);
}

#[rstest]
#[case::pages_at_the_batch_rate(batch("mistral", LATEST), (Some(3), 0, None), None, 3.0 * 0.002)]
#[case::annotation_pages_at_the_batch_rate(batch("mistral", LATEST), (Some(2), 1, None), None, 2.0 * 0.002 + 0.0025)]
#[case::the_online_rate_when_no_batch_price(
    batch("azure_ai", "azure_ai/doc-intelligence/prebuilt-read"),
    (Some(2), 0, None),
    None,
    2.0 * 0.0015
)]
#[case::the_call_price_owns_pages_on_either_channel(
    batch("mistral", LATEST),
    (Some(2), 1, None),
    Some(json!({"ocr_cost_per_page": 0.05})),
    2.0 * 0.05 + 0.0025
)]
#[case::no_page_count_bills_the_annotations_alone(batch("mistral", LATEST), (None, 1, None), None, 0.0025)]
#[case::a_row_priced_for_batches_alone(
    batch("mistral", "mistral/mistral-ocr-batch-only"),
    (Some(4), 0, None),
    None,
    4.0 * 0.001
)]
fn a_batch_line_reads_the_batch_price_then_the_online_one_of_the_same_row(
    #[case] named: Ocr,
    #[case] used: (Option<u64>, u64, Option<f64>),
    #[case] per_call: Option<Value>,
    #[case] expected: f64,
) {
    let named = Ocr {
        custom_pricing: per_call.is_some(),
        ..named
    };
    assert_eq!(
        priced(price(&plain(), named, used, per_call)).total,
        expected
    );
}

#[rstest]
fn a_call_skips_a_row_priced_for_batches_alone() {
    let named = Ocr {
        base_model: Some("mistral/mistral-ocr-batch-only"),
        ..ocr("mistral", LATEST)
    };
    assert_eq!(
        priced(price(&plain(), named, (Some(1), 0, None), None)).total,
        0.004
    );
}

#[rstest]
#[case::no_page_count(batch("mistral", "mistral/unknown-ocr"), (None, 0, None), &[])]
#[case::pages_no_row_prices(batch("mistral", "mistral/unknown-ocr"), (Some(3), 0, None), &[Meter::Input(InputUnit::OcrPage)])]
fn a_batch_line_with_nothing_to_bill_costs_nothing(
    #[case] named: Ocr,
    #[case] used: (Option<u64>, u64, Option<f64>),
    #[case] defaulted: &[Meter],
) {
    let receipt = priced(price(&plain(), named, used, None));

    assert_eq!(receipt.total, 0.0);
    assert_eq!(receipt.defaulted_to_zero, defaulted);
}
