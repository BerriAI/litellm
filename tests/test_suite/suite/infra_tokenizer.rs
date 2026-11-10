//! Token counts against Python tiktoken golden fixtures
//! (`fixtures/tokenizer/SOURCE.md`: `REF/rs/token-counter-fast/tests/fixtures`, `a713ed6bab`).

use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::tokenizer::Tokenizer;

mod p5_hf;

fn assert_fixture_counts(encoding: Encoding, fixture: &str) {
    let tokenizer = TiktokenTokenizer::new(encoding).unwrap();
    let text = std::fs::read_to_string(litellm_test_suite::fixture_path(fixture)).unwrap();
    let mut rows = 0usize;
    let mut saw_empty = false;
    let mut saw_special = false;
    for (n, line) in text.lines().enumerate() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = row["text"].as_str().unwrap();
        let expected = row["tokens"].as_u64().unwrap();
        saw_empty |= input.is_empty();
        saw_special |= input.contains("<|endoftext|>");
        assert_eq!(
            tokenizer.count(input).unwrap(),
            expected,
            "{fixture} line {}: {input:?}",
            n + 1
        );
        rows += 1;
    }
    assert!(rows > 4000, "fixture unexpectedly small: {rows}");
    assert!(saw_empty, "fixture lacks the empty-string row");
    assert!(saw_special, "fixture lacks a special-token spelling row");
}

#[test]
fn o200k_counts_match_reference_fixture() {
    assert_fixture_counts(Encoding::O200kBase, "tokenizer/o200k_texts.jsonl");
}

#[test]
fn cl100k_counts_match_reference_fixture() {
    assert_fixture_counts(Encoding::Cl100kBase, "tokenizer/cl100k_texts.jsonl");
}

#[test]
fn names_are_stable() {
    assert_eq!(
        TiktokenTokenizer::new(Encoding::O200kBase).unwrap().name(),
        "o200k_base"
    );
    assert_eq!(
        TiktokenTokenizer::new(Encoding::Cl100kBase).unwrap().name(),
        "cl100k_base"
    );
}
