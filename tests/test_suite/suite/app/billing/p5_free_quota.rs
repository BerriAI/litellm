use std::collections::BTreeMap;

use litellm_app::billing::free_quota::claim_for;
use litellm_domain::cost::lower::{LoweredEntry, lower_entry};
use litellm_domain::cost::meter::Meter;
use litellm_domain::ids::CredentialId;
use litellm_domain::usage::{SearchTier, ServerToolKind, Usage};
use serde_json::Value;
use ulid::Ulid;

const PER_QUERY_MODEL: &str = "gemini-3-pro-image";
const PER_PROMPT_MODEL: &str = "gemini-2.5-flash";
const NO_QUOTA_MODEL: &str = "azure/tts-1";

fn lowered(model: &str) -> LoweredEntry {
    let catalog: Value =
        litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    lower_entry(catalog[model].as_object().unwrap()).unwrap()
}

fn searched(calls: u64) -> Usage {
    Usage {
        server_tool_calls: BTreeMap::from([(
            ServerToolKind::WebSearch {
                tier: SearchTier::Medium,
            },
            calls,
        )]),
        ..Usage::default()
    }
}

fn credential() -> Option<CredentialId> {
    Some(CredentialId::new(Ulid::new()))
}

fn at() -> jiff::Timestamp {
    "2026-11-09T13:30:00Z".parse().unwrap()
}

#[test]
fn a_per_query_entry_claims_every_search_against_its_shared_group_and_month() {
    let entry = lowered(PER_QUERY_MODEL);
    let free = entry.prices.free_requests().unwrap().clone();
    let credential = credential();
    let claim = claim_for(
        &entry.prices,
        &searched(3),
        credential,
        PER_QUERY_MODEL,
        at(),
    )
    .unwrap();
    assert_eq!(claim.units, 3);
    assert_eq!(claim.allowance, free.count);
    assert_eq!(Some(claim.credential), credential);
    assert_eq!(Some(&claim.group), free.shared_group.as_ref());
    assert_eq!(claim.meter, Meter::WebSearch(SearchTier::Medium));
    assert_eq!(
        claim.period_start,
        "2026-11-01T00:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
}

#[test]
fn a_per_prompt_entry_claims_one_unit_however_many_searches_ran() {
    let entry = lowered(PER_PROMPT_MODEL);
    let claim = claim_for(
        &entry.prices,
        &searched(4),
        credential(),
        PER_PROMPT_MODEL,
        at(),
    )
    .unwrap();
    assert_eq!(claim.units, 1);
    assert_eq!(
        claim.period_start,
        "2026-11-09T00:00:00Z".parse::<jiff::Timestamp>().unwrap()
    );
}

#[test]
fn claim_is_none_for_byok_and_entries_or_calls_without_a_quota() {
    let quota = lowered(PER_QUERY_MODEL);
    assert!(claim_for(&quota.prices, &searched(3), None, PER_QUERY_MODEL, at()).is_none());
    assert!(
        claim_for(
            &quota.prices,
            &Usage::default(),
            credential(),
            PER_QUERY_MODEL,
            at()
        )
        .is_none()
    );
    assert!(
        claim_for(
            &quota.prices,
            &searched(0),
            credential(),
            PER_QUERY_MODEL,
            at()
        )
        .is_none()
    );
    let plain = lowered(NO_QUOTA_MODEL);
    assert!(
        claim_for(
            &plain.prices,
            &searched(3),
            credential(),
            NO_QUOTA_MODEL,
            at()
        )
        .is_none()
    );
}
