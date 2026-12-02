//! Prompt-cache prefix fingerprints and the observation rules (design §8.23): the prefix ends at
//! the one breakpoint, the fingerprint is keyed, and an observation is recorded only when the
//! provider's usage proves it.

use litellm_domain::cache::prefix::{
    CacheObservation, ObservedUsage, live_observation, observation_to_record, prompt_prefix,
};
use serde_json::{Value, json};

const KEY: [u8; 32] = [7; 32];
const OTHER_KEY: [u8; 32] = [9; 32];

fn request(marked_text: &str, ttl: Option<&str>) -> Value {
    let control = match ttl {
        Some(ttl) => json!({"type": "ephemeral", "ttl": ttl}),
        None => json!({"type": "ephemeral"}),
    };
    json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 64,
        "system": "You are terse.",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": marked_text, "cache_control": control},
                {"type": "text", "text": "and the question"},
            ]},
        ],
    })
}

fn usage(total: u64, read: u64, write_5m: u64, write_1h: u64) -> ObservedUsage {
    ObservedUsage {
        input_total: total,
        cache_read: read,
        cache_write_5m: write_5m,
        cache_write_1h: write_1h,
    }
}

#[test]
fn the_fingerprint_follows_the_prefix_and_not_the_text_after_the_breakpoint() {
    let first = prompt_prefix(&request("long shared context", None), &KEY).unwrap();
    let mut changed_tail = request("long shared context", None);
    changed_tail["messages"][0]["content"][1]["text"] = json!("a different question");
    let second = prompt_prefix(&changed_tail, &KEY).unwrap();
    assert_eq!(first.fingerprint, second.fingerprint);
    let other_prefix = prompt_prefix(&request("other shared context", None), &KEY).unwrap();
    assert_ne!(first.fingerprint, other_prefix.fingerprint);
    assert_eq!(first.fingerprint.len(), 64);
}

#[test]
fn the_fingerprint_is_keyed_and_carries_the_lifetime() {
    let body = request("long shared context", None);
    let keyed = prompt_prefix(&body, &KEY).unwrap();
    assert_ne!(
        keyed.fingerprint,
        prompt_prefix(&body, &OTHER_KEY).unwrap().fingerprint
    );
    let hour = prompt_prefix(&request("long shared context", Some("1h")), &KEY).unwrap();
    assert_eq!((keyed.ttl_seconds, hour.ttl_seconds), (300, 3600));
    assert_ne!(keyed.fingerprint, hour.fingerprint);
    assert!(!keyed.fingerprint.contains("shared"));
}

#[test]
fn lookup_starts_at_the_breakpoint_and_walks_back_over_earlier_blocks() {
    let prefix = prompt_prefix(&request("long shared context", None), &KEY).unwrap();
    assert_eq!(prefix.lookup.first(), Some(&prefix.fingerprint));
    // system block, the marked block: two boundaries up to the breakpoint.
    assert_eq!(prefix.lookup.len(), 2);
    let mut unique = prefix.lookup.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), 2);
}

#[test]
fn only_a_request_with_exactly_one_modelled_breakpoint_has_a_prefix() {
    let mut none = request("context", None);
    none["messages"][0]["content"][0]
        .as_object_mut()
        .unwrap()
        .remove("cache_control");
    assert!(prompt_prefix(&none, &KEY).is_none());

    let mut two = request("context", None);
    two["messages"][0]["content"][1]["cache_control"] = json!({"type": "ephemeral"});
    assert!(prompt_prefix(&two, &KEY).is_none());

    let mut thinking = request("context", None);
    thinking["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
    assert!(prompt_prefix(&thinking, &KEY).is_none());

    let mut top_level_breakpoint = request("context", None);
    top_level_breakpoint["cache_control"] = json!({"type": "ephemeral"});
    assert!(prompt_prefix(&top_level_breakpoint, &KEY).is_none());

    let mut system_breakpoint = request("context", None);
    system_breakpoint["system"] = json!([
        {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}
    ]);
    assert!(prompt_prefix(&system_breakpoint, &KEY).is_none());

    let mut image = request("context", None);
    image["messages"][0]["content"][1] =
        json!({"type": "image", "source": {"type": "url", "url": "https://x"}});
    assert!(prompt_prefix(&image, &KEY).is_none());

    let mut bad_ttl = request("context", None);
    bad_ttl["messages"][0]["content"][0]["cache_control"]["ttl"] = json!("2h");
    assert!(prompt_prefix(&bad_ttl, &KEY).is_none());
}

#[test]
fn a_cache_write_is_recorded_with_the_expiry_of_its_breakpoint() {
    let prefix = prompt_prefix(&request("context", None), &KEY).unwrap();
    let recorded =
        observation_to_record(&prefix, usage(1200, 0, 1000, 0), (10_000, 12_000), None).unwrap();
    assert_eq!(recorded.fingerprint, prefix.fingerprint);
    assert_eq!(recorded.cached_tokens, 1000);
    assert_eq!(recorded.observed_at_ms, 12_000);
    assert_eq!(recorded.expires_at_ms, 10_000 + 300_000);

    let hour = prompt_prefix(&request("context", Some("1h")), &KEY).unwrap();
    let recorded =
        observation_to_record(&hour, usage(1200, 0, 0, 1000), (10_000, 12_000), None).unwrap();
    assert_eq!(recorded.expires_at_ms, 10_000 + 3_600_000);
}

#[test]
fn usage_that_proves_nothing_records_nothing() {
    let prefix = prompt_prefix(&request("context", None), &KEY).unwrap();
    let times = (10_000, 12_000);
    // no cached tokens at all
    assert!(observation_to_record(&prefix, usage(1200, 0, 0, 0), times, None).is_none());
    // more cached than input
    assert!(observation_to_record(&prefix, usage(500, 0, 1000, 0), times, None).is_none());
    // a write of the other lifetime than the breakpoint asked for
    assert!(observation_to_record(&prefix, usage(1200, 0, 0, 1000), times, None).is_none());
    // started after now
    assert!(
        observation_to_record(&prefix, usage(1200, 0, 1000, 0), (13_000, 12_000), None).is_none()
    );
}

#[test]
fn a_read_extends_the_entry_only_when_it_confirms_the_stored_observation() {
    let prefix = prompt_prefix(&request("context", None), &KEY).unwrap();
    let stored = CacheObservation {
        fingerprint: prefix.fingerprint.clone(),
        cached_tokens: 1000,
        observed_at_ms: 1_000,
        expires_at_ms: 301_000,
    };
    let read = usage(1200, 1000, 0, 0);
    assert!(observation_to_record(&prefix, read, (10_000, 12_000), None).is_none());
    let confirmed = observation_to_record(&prefix, read, (10_000, 12_000), Some(&stored)).unwrap();
    assert_eq!(confirmed.expires_at_ms, 310_000);
    let other_count = usage(1200, 900, 0, 0);
    assert!(observation_to_record(&prefix, other_count, (10_000, 12_000), Some(&stored)).is_none());
    let foreign = CacheObservation {
        fingerprint: "0".repeat(64),
        ..stored
    };
    assert!(observation_to_record(&prefix, read, (10_000, 12_000), Some(&foreign)).is_none());
}

#[test]
fn only_an_unexpired_observation_predicts_and_the_exact_prefix_comes_first() {
    let observation = |fingerprint: &str, tokens: u64, expires: i64| CacheObservation {
        fingerprint: fingerprint.to_owned(),
        cached_tokens: tokens,
        observed_at_ms: 0,
        expires_at_ms: expires,
    };
    let found = [
        Some(observation("exact", 1000, 5_000)),
        Some(observation("earlier", 400, 9_000)),
        None,
    ];
    assert_eq!(live_observation(&found, 4_999).unwrap().cached_tokens, 1000);
    // the exact entry expired at 5_000: the earlier boundary still predicts
    assert_eq!(live_observation(&found, 5_000).unwrap().cached_tokens, 400);
    assert!(live_observation(&found, 9_000).is_none());
    assert!(live_observation(&[None, None], 0).is_none());
}
