use std::collections::BTreeMap;

use litellm_domain::cost::apply::apply;
use litellm_domain::cost::bound::{BoundInputs, BoundUnit, price_upper_bound, unit_upper_bound};
use litellm_domain::cost::lower::{LoweredEntry, lower_entry};
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit};
use litellm_domain::money::Quantity;
use litellm_domain::usage::{ServiceUnit, Usage};

use super::cost_apply::{AT_PEAK, cost, ctx, dec};

const CHARACTER_PRICED: &str = "azure/tts-1";
const IMAGE_IN_PRICED: &str = "amazon.titan-embed-image-v1";
const PIXEL_PRICED: &str = "azure/high/1024-x-1024/gpt-image-1";

fn service(units: &[(ServiceUnit, &str)]) -> Usage {
    Usage {
        service: units
            .iter()
            .map(|(unit, quantity)| (unit.clone(), Quantity::new(dec(quantity)).unwrap()))
            .collect::<BTreeMap<_, _>>(),
        ..Usage::default()
    }
}

#[test]
fn service_units_round_trip_through_persisted_names() {
    let usage = service(&[
        (ServiceUnit::TextCharsIn, "1"),
        (ServiceUnit::ImageInCount, "2"),
        (ServiceUnit::ImageOutPixels, "3"),
    ]);
    let json = serde_json::to_string(&usage).unwrap();
    for name in ["text_chars_in", "image_in_count", "image_out_pixels"] {
        assert!(json.contains(name), "{name} in {json}");
    }
    assert_eq!(serde_json::from_str::<Usage>(&json).unwrap(), usage);
}

#[test]
fn text_chars_in_and_tts_characters_map_to_the_same_meter() {
    let text = cost(
        CHARACTER_PRICED,
        &service(&[(ServiceUnit::TextCharsIn, "100")]),
        &ctx(AT_PEAK),
    );
    let tts = cost(
        CHARACTER_PRICED,
        &service(&[(ServiceUnit::TtsCharacters, "100")]),
        &ctx(AT_PEAK),
    );
    assert!(text.is_complete(), "{:?}", text.price_missing);
    assert_eq!(text.lines.len(), 1);
    assert_eq!(text.lines[0].meter, Meter::Input(InputUnit::Character));
    assert_eq!(text.lines[0].meter, tts.lines[0].meter);
    assert_eq!(text.total, tts.total);
}

#[test]
fn both_char_units_nonzero_are_summed_not_rejected() {
    let both = cost(
        CHARACTER_PRICED,
        &service(&[
            (ServiceUnit::TextCharsIn, "40"),
            (ServiceUnit::TtsCharacters, "60"),
        ]),
        &ctx(AT_PEAK),
    );
    let whole = cost(
        CHARACTER_PRICED,
        &service(&[(ServiceUnit::TtsCharacters, "100")]),
        &ctx(AT_PEAK),
    );
    assert!(both.is_complete(), "{:?}", both.price_missing);
    assert_eq!(both.total, whole.total);
}

#[test]
fn new_service_units_price_without_price_missing_when_catalog_prices_them() {
    let cases = [
        (
            CHARACTER_PRICED,
            ServiceUnit::TextCharsIn,
            Meter::Input(InputUnit::Character),
            "250",
        ),
        (
            IMAGE_IN_PRICED,
            ServiceUnit::ImageInCount,
            Meter::Input(InputUnit::Image),
            "3",
        ),
        (
            PIXEL_PRICED,
            ServiceUnit::ImageOutPixels,
            Meter::Output(OutputUnit::Pixel),
            "1048576",
        ),
    ];
    for (name, unit, meter, quantity) in cases {
        let breakdown = cost(name, &service(&[(unit.clone(), quantity)]), &ctx(AT_PEAK));
        assert!(
            breakdown.is_complete(),
            "{name} {unit:?}: {:?}",
            breakdown.price_missing
        );
        let line = breakdown
            .lines
            .iter()
            .find(|line| line.meter == meter)
            .unwrap_or_else(|| panic!("{name}: no line for {meter:?}"));
        assert_eq!(line.quantity.value(), dec(quantity));
        assert_eq!(
            breakdown.total,
            line.unit_price
                .times(Quantity::new(dec(quantity)).unwrap())
                .unwrap()
        );
    }
}

#[test]
fn missing_price_for_a_nonzero_new_unit_is_listed_not_billed_as_zero() {
    let breakdown = cost(
        CHARACTER_PRICED,
        &service(&[(ServiceUnit::ImageInCount, "2")]),
        &ctx(AT_PEAK),
    );
    assert!(!breakdown.is_complete());
    assert!(
        breakdown
            .price_missing
            .contains(&Meter::Input(InputUnit::Image))
    );
    assert!(breakdown.lines.is_empty());
}

#[test]
fn bound_rules_for_new_units_fail_closed_without_input() {
    let empty = BoundInputs::default();
    for unit in [
        BoundUnit::TextCharsIn,
        BoundUnit::ImageInCount,
        BoundUnit::ImageOutPixels,
    ] {
        let refused = unit_upper_bound(unit, &empty).unwrap_err();
        assert_eq!(refused.unit, unit.name());
    }
    let known = BoundInputs {
        text_chars: Some(120),
        image_in_n: Some(4),
        image_n: Some(3),
        image_pixels: Some((1024, 512)),
        ..BoundInputs::default()
    };
    assert_eq!(
        unit_upper_bound(BoundUnit::TextCharsIn, &known),
        Ok(Quantity::from_u64(120))
    );
    assert_eq!(
        unit_upper_bound(BoundUnit::ImageInCount, &known),
        Ok(Quantity::from_u64(4))
    );
    assert_eq!(
        unit_upper_bound(BoundUnit::ImageOutPixels, &known),
        Ok(Quantity::from_u64(3 * 1024 * 512))
    );
}

/// A hand-written catalog row with one per-task price ([用户裁定 2026-12-04：ruling 28], manus).
fn task_priced(price: f64) -> LoweredEntry {
    let row = serde_json::json!({ "input_cost_per_task": price });
    lower_entry(row.as_object().unwrap()).unwrap()
}

fn lower_without_task_price() -> LoweredEntry {
    let row = serde_json::json!({ "input_cost_per_token": 0.000001 });
    lower_entry(row.as_object().unwrap()).unwrap()
}

#[test]
fn an_agent_task_round_trips_as_tasks_and_prices_at_the_per_task_rate() {
    let usage = service(&[(ServiceUnit::Tasks, "1")]);
    let json = serde_json::to_string(&usage).unwrap();
    assert!(json.contains("\"tasks\""), "{json}");
    assert_eq!(serde_json::from_str::<Usage>(&json).unwrap(), usage);
    let entry = task_priced(0.25);
    let breakdown = apply(&entry.prices, &entry.adjustments, &usage, &ctx(AT_PEAK)).unwrap();
    assert!(breakdown.is_complete(), "{:?}", breakdown.price_missing);
    assert_eq!(breakdown.lines.len(), 1);
    assert_eq!(breakdown.lines[0].meter, Meter::Input(InputUnit::Task));
    assert_eq!(breakdown.total.amount(), dec("0.25"));
}

#[test]
fn an_unpriced_agent_task_is_price_missing_and_its_bound_is_unboundable() {
    let usage = service(&[(ServiceUnit::Tasks, "1")]);
    let entry = lower_without_task_price();
    let breakdown = apply(&entry.prices, &entry.adjustments, &usage, &ctx(AT_PEAK)).unwrap();
    assert!(
        breakdown
            .price_missing
            .contains(&Meter::Input(InputUnit::Task))
    );
    assert!(breakdown.lines.is_empty());
    let refused =
        price_upper_bound(&entry.prices, &entry.adjustments, &usage, &ctx(AT_PEAK)).unwrap_err();
    assert_eq!(refused.unit, "input_tasks");
    assert_eq!(refused.reason, "price_missing");
}

#[test]
fn a_call_starts_exactly_one_agent_task_whatever_its_inputs() {
    assert_eq!(BoundUnit::Tasks.name(), "tasks");
    assert_eq!(
        unit_upper_bound(BoundUnit::Tasks, &BoundInputs::default()),
        Ok(Quantity::from_u64(1))
    );
}
