//! Release decisions (plan P11 Task 42b): the delivery ADR records the outcome of every open
//! decision of the plan.

use super::read_text;

const DELIVERY_ADR: &str = "docs/adrs/adr_044_delivery_and_release.md";
/// The open decisions of plan P11 are OD-1 to OD-17.
const OPEN_DECISIONS: u32 = 17;

/// Whether `text` names `OD-<n>` as a whole id, so `OD-1` is not found inside `OD-10`.
fn names_decision(text: &str, n: u32) -> bool {
    let id = format!("OD-{n}");
    text.match_indices(&id)
        .any(|(at, _)| !text[at + id.len()..].starts_with(|c: char| c.is_ascii_digit()))
}

#[test]
fn adr_records_every_open_decision_outcome() {
    let adr = read_text(DELIVERY_ADR);
    let start = adr
        .find("## Decision")
        .unwrap_or_else(|| panic!("{DELIVERY_ADR} has no Decision section"));
    let end = adr
        .find("## Alternatives Considered")
        .unwrap_or_else(|| panic!("{DELIVERY_ADR} has no Alternatives Considered section"));
    assert!(start < end, "the outcomes precede the alternatives");
    // The decided and the undecided sections; the Status and Context lines only list the ids.
    let outcomes = &adr[start..end];
    let missing: Vec<String> = (1..=OPEN_DECISIONS)
        .filter(|n| !names_decision(outcomes, *n))
        .map(|n| format!("OD-{n}"))
        .collect();
    assert!(
        missing.is_empty(),
        "{DELIVERY_ADR} records no outcome for {missing:?}"
    );
}
