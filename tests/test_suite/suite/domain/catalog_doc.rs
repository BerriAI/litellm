use std::collections::BTreeSet;
use std::sync::OnceLock;

use litellm_domain::cost::catalog::{
    CatalogDocument, CatalogError, IntegrityError, IntegrityLimits, MAX_CATALOG_BYTES, Support,
    check_integrity, content_sha256, parse_document,
};
use litellm_util::compress::{CompressError, gunzip_limited, gzip};
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const HAIKU: &str = "claude-haiku-4-5";

fn real_bytes() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| std::fs::read(litellm_test_suite::catalog_path()).unwrap())
}

fn real_doc() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| parse_document(real_bytes()).unwrap())
}

fn real_map() -> Map<String, Value> {
    serde_json::from_slice::<Value>(real_bytes())
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
}

fn parse_map(map: Map<String, Value>) -> CatalogDocument {
    parse_document(&serde_json::to_vec(&Value::Object(map)).unwrap()).unwrap()
}

/// The first `count` entries that lower successfully in the real catalog, as a document.
fn first_loaded(count: usize) -> CatalogDocument {
    let source = real_map();
    let kept: Map<String, Value> = real_doc()
        .models()
        .take(count)
        .map(|name| (name.to_owned(), source[name].clone()))
        .collect();
    parse_map(kept)
}

#[test]
fn embedded_catalog_loads_with_zero_failures() {
    let doc = real_doc();
    assert!(doc.report.failed.is_empty(), "{:?}", doc.report.failed);
    assert!(doc.loaded() >= 50);
    assert_eq!(doc.loaded(), doc.report.entries_total);
    assert_eq!(
        doc.content_sha256,
        hex::encode(Sha256::digest(real_bytes()))
    );
    assert!(doc.report.skipped_keys.contains("sample_spec"));
    assert_eq!(doc.models().count(), doc.loaded());
}

#[test]
fn failing_entry_is_isolated_not_fatal() {
    let mut map = real_map();
    map.get_mut(HAIKU)
        .and_then(Value::as_object_mut)
        .unwrap()
        .insert("input_cost_per_token".into(), json!("abc"));
    let doc = parse_map(map);
    assert_eq!(
        doc.report
            .failed
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [HAIKU]
    );
    assert!(!doc.report.failed[HAIKU].is_empty());
    assert!(doc.entry(HAIKU).is_none());
    assert!(doc.entry("claude-sonnet-4-5").is_some());
    assert_eq!(doc.loaded() + 1, doc.report.entries_total);
}

#[test]
fn non_object_entry_is_a_failed_entry() {
    let mut map = real_map();
    map.insert("broken-entry".into(), json!(5));
    let doc = parse_map(map);
    assert!(doc.report.failed.contains_key("broken-entry"));
    assert!(doc.entry("broken-entry").is_none());
}

#[test]
fn non_object_document_is_rejected() {
    assert_eq!(
        parse_document(b"[]").unwrap_err(),
        CatalogError::NotAnObject
    );
    assert_eq!(
        parse_document(b"\"x\"").unwrap_err(),
        CatalogError::NotAnObject
    );
}

#[test]
fn invalid_json_is_rejected() {
    let err = parse_document(b"{\"a\": ").unwrap_err();
    assert!(matches!(err, CatalogError::Json(ref message) if !message.is_empty()));
    assert!(!err.to_string().is_empty());
}

#[test]
fn lookup_is_exact_then_unique_case_insensitive() {
    let doc = real_doc();
    let hit = doc.entry("CLAUDE-HAIKU-4-5").unwrap();
    assert_eq!(hit, doc.entry(HAIKU).unwrap());
    assert!(doc.entry("no-such-model").is_none());

    // Minimal edit of the real catalog: a second key that differs only by case.
    let mut map = real_map();
    let twin = map[HAIKU].clone();
    map.insert("Claude-Haiku-4-5".into(), twin);
    let ambiguous = parse_map(map);
    assert!(ambiguous.entry("CLAUDE-HAIKU-4-5").is_none());
    assert!(ambiguous.entry(HAIKU).is_some());
    assert!(ambiguous.entry("Claude-Haiku-4-5").is_some());
}

#[test]
fn capabilities_come_from_entry_fields() {
    let source = real_map();
    let raw = source[HAIKU].as_object().unwrap();
    let caps = &real_doc().entry(HAIKU).unwrap().capabilities;
    assert_eq!(caps.provider.as_deref(), raw["litellm_provider"].as_str());
    assert_eq!(caps.mode.as_deref(), raw["mode"].as_str());
    assert_eq!(caps.max_input_tokens, raw["max_input_tokens"].as_u64());
    assert_eq!(caps.max_output_tokens, raw["max_output_tokens"].as_u64());
    let expected: BTreeSet<String> = raw
        .iter()
        .filter(|(_, value)| value.as_bool() == Some(true))
        .filter_map(|(key, _)| key.strip_prefix("supports_"))
        .map(str::to_owned)
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(caps.supports, expected);
    assert!(
        !caps
            .supports
            .iter()
            .any(|name| name.starts_with("supports_"))
    );
}

#[test]
fn capabilities_default_to_none_and_false_supports_are_excluded() {
    let mut map = Map::new();
    map.insert(
        "bare".into(),
        json!({"supports_vision": false, "supports_tool_choice": true, "max_input_tokens": "x"}),
    );
    let doc = parse_map(map);
    let caps = &doc.entry("bare").unwrap().capabilities;
    assert_eq!(caps.provider, None);
    assert_eq!(caps.mode, None);
    assert_eq!(caps.max_input_tokens, None);
    assert_eq!(caps.max_output_tokens, None);
    assert_eq!(
        caps.supports.iter().map(String::as_str).collect::<Vec<_>>(),
        ["tool_choice"]
    );
}

#[test]
fn unrecognized_pricing_keys_are_counted_per_entry() {
    let mut map = Map::new();
    for name in ["a", "b"] {
        map.insert(name.into(), json!({"made_up_cost_field": 1}));
    }
    let doc = parse_map(map);
    assert_eq!(doc.report.unrecognized_pricing["made_up_cost_field"], 2);
}

#[test]
fn integrity_rejects_small_or_shrunk_catalogs() {
    let limits = IntegrityLimits::default();
    assert_eq!(limits.min_entries, 50);
    assert_eq!(limits.max_shrink_ratio, Decimal::new(5, 1));

    assert_eq!(check_integrity(real_doc(), None, &limits), Ok(()));
    assert_eq!(
        check_integrity(&first_loaded(49), None, &limits),
        Err(IntegrityError::TooFewEntries {
            loaded: 49,
            min: 50
        })
    );
    assert_eq!(check_integrity(&first_loaded(50), None, &limits), Ok(()));

    let n = real_doc().loaded();
    assert_eq!(
        check_integrity(&first_loaded(n / 2 - 1), Some(n), &limits),
        Err(IntegrityError::ShrankTooMuch {
            previous: n,
            loaded: n / 2 - 1
        })
    );
    assert_eq!(
        check_integrity(&first_loaded(n.div_ceil(2)), Some(n), &limits),
        Ok(())
    );
    assert!(
        !IntegrityError::TooFewEntries { loaded: 1, min: 2 }
            .to_string()
            .is_empty()
    );
    assert!(
        !IntegrityError::ShrankTooMuch {
            previous: 2,
            loaded: 1
        }
        .to_string()
        .is_empty()
    );
}

#[test]
fn integrity_counts_only_loaded_entries() {
    // 49 loaded + 1 failing entry: 50 entries in the file, but only 49 are usable.
    let source = real_map();
    let mut kept: Map<String, Value> = real_doc()
        .models()
        .take(49)
        .map(|name| (name.to_owned(), source[name].clone()))
        .collect();
    kept.insert("failing".into(), json!({"input_cost_per_token": "abc"}));
    let doc = parse_map(kept);
    assert_eq!(doc.report.entries_total, 50);
    assert_eq!(
        check_integrity(&doc, None, &IntegrityLimits::default()),
        Err(IntegrityError::TooFewEntries {
            loaded: 49,
            min: 50
        })
    );
}

#[test]
fn gzip_round_trip_and_size_cap() {
    let packed = gzip(real_bytes()).unwrap();
    assert!(packed.len() < real_bytes().len());
    let unpacked = gunzip_limited(&packed, MAX_CATALOG_BYTES).unwrap();
    assert_eq!(unpacked, real_bytes());
    assert_eq!(MAX_CATALOG_BYTES, 64 * 1024 * 1024);

    assert_eq!(
        gunzip_limited(&packed, 1024),
        Err(CompressError::TooLarge { max: 1024 })
    );
    assert_eq!(
        gunzip_limited(&packed[..packed.len() / 2], MAX_CATALOG_BYTES),
        Err(CompressError::Corrupt)
    );
    // Fail closed: bytes after the gzip member and an empty input are corrupt, not accepted.
    let mut trailing = packed.clone();
    trailing.extend_from_slice(b"garbage");
    assert_eq!(
        gunzip_limited(&trailing, MAX_CATALOG_BYTES),
        Err(CompressError::Corrupt)
    );
    assert_eq!(
        gunzip_limited(&[], MAX_CATALOG_BYTES),
        Err(CompressError::Corrupt)
    );
    assert_eq!(
        gunzip_limited(b"not gzip", MAX_CATALOG_BYTES),
        Err(CompressError::Corrupt)
    );
    assert!(!CompressError::Corrupt.to_string().is_empty());
    assert!(!CompressError::Encode.to_string().is_empty());
    assert!(!CompressError::TooLarge { max: 1 }.to_string().is_empty());
}

#[test]
fn malformed_token_limits_are_reported_not_silently_dropped() {
    // Minimal edit of the real claude-haiku-4-5 row: max_input_tokens as a float and
    // max_output_tokens as a string are present but not integers.
    let mut map = real_map();
    let entry = map.get_mut(HAIKU).and_then(Value::as_object_mut).unwrap();
    entry.insert("max_input_tokens".into(), json!(8192.0));
    entry.insert("max_output_tokens".into(), json!("x"));
    let doc = parse_map(map);
    let caps = &doc.entry(HAIKU).unwrap().capabilities;
    assert_eq!(caps.max_input_tokens, None);
    assert_eq!(caps.max_output_tokens, None);
    assert_eq!(
        doc.report.malformed_capabilities[HAIKU],
        ["max_input_tokens", "max_output_tokens"]
    );
    assert_eq!(doc.report.malformed_capabilities.len(), 1);
    assert!(real_doc().report.malformed_capabilities.is_empty());
}

#[test]
fn content_sha256_is_the_digest_parse_document_records() {
    let bytes = real_bytes();
    assert_eq!(content_sha256(bytes), hex::encode(Sha256::digest(bytes)));
    assert_eq!(content_sha256(bytes), real_doc().content_sha256);
    assert_ne!(content_sha256(b"{}"), content_sha256(bytes));
}

#[test]
fn a_flag_set_to_false_is_unsupported_and_an_absent_one_is_unknown() {
    let mut map = Map::new();
    map.insert(
        "m".into(),
        json!({"supports_vision": false, "supports_tool_choice": true,
               "supports_pdf_input": "yes", "thinking_always_on": false}),
    );
    let doc = parse_map(map);
    let caps = &doc.entry("m").unwrap().capabilities;
    assert_eq!(caps.support("vision"), Support::Unsupported);
    assert_eq!(caps.support("tool_choice"), Support::Supported);
    assert_eq!(
        caps.support("pdf_input"),
        Support::Unknown,
        "a value that is not a boolean states nothing"
    );
    assert_eq!(caps.support("reasoning"), Support::Unknown);
    assert_eq!(caps.support("thinking_always_on"), Support::Unsupported);
    assert_eq!(
        caps.unsupported
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["thinking_always_on", "vision"]
    );
}
