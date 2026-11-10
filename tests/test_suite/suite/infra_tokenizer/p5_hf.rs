//! Pinned Hugging Face tokenizers (plan P5 Task 6). The `tokenizer.json` files are not in the tree:
//! `LITELLM_TEST_HF_TOKENIZER_DIR` names the directory that holds `gpt2/tokenizer.json`
//! (`fixtures/tokenizer/hf/gpt2/SOURCE.md`).

use std::path::PathBuf;

use litellm_infra_tokenizer::{
    HF_TOKENIZERS, HfTokenizer, TokenizerError, builtin_names, load_builtin,
};
use litellm_ports::tokenizer::Tokenizer;

const DIR_VAR: &str = "LITELLM_TEST_HF_TOKENIZER_DIR";

fn pinned_dir(test: &str) -> Option<PathBuf> {
    litellm_test_suite::live::require(test, &[DIR_VAR])
        .unwrap()
        .map(|vars| PathBuf::from(&vars[DIR_VAR]))
}

fn gpt2(test: &str) -> Option<HfTokenizer> {
    let dir = pinned_dir(test)?;
    Some(HfTokenizer::load(&HF_TOKENIZERS[0], &dir).unwrap())
}

#[test]
fn hf_count_matches_the_golden_file() {
    let Some(tokenizer) = gpt2("hf_count_matches_the_golden_file") else {
        return;
    };
    let text = std::fs::read_to_string(litellm_test_suite::fixture_path(
        "tokenizer/hf/gpt2/texts.jsonl",
    ))
    .unwrap();
    let mut rows = 0;
    for line in text.lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = row["text"].as_str().unwrap();
        let ids = row["ids"].as_array().unwrap();
        assert_eq!(
            tokenizer.count(input).unwrap(),
            ids.len() as u64,
            "{input:?}"
        );
        rows += 1;
    }
    assert!(rows > 0);
    assert_eq!(tokenizer.name(), "gpt2");
}

#[test]
fn hf_counts_hold_byte_level_bpe_properties() {
    let Some(tokenizer) = gpt2("hf_counts_hold_byte_level_bpe_properties") else {
        return;
    };
    assert_eq!(tokenizer.count("").unwrap(), 0);
    for text in [
        "你好，世界",
        "😀🎉",
        "mixed 中文 and emoji 😀",
        "line\nbreak\ttab",
    ] {
        let count = tokenizer.count(text).unwrap();
        assert!(
            (1..=text.len() as u64).contains(&count),
            "{text:?} counted {count}"
        );
    }
    let word = tokenizer.count(" hello").unwrap();
    let long = " hello".repeat(20_000);
    assert_eq!(tokenizer.count(&long).unwrap(), 20_000 * word);
}

#[test]
fn special_token_spelling_counts_as_ordinary_text() {
    let Some(tokenizer) = gpt2("special_token_spelling_counts_as_ordinary_text") else {
        return;
    };
    assert!(tokenizer.count("<|endoftext|>").unwrap() > 1);
}

#[test]
fn hf_load_rejects_a_file_with_the_wrong_sha256() {
    let Some(dir) = pinned_dir("hf_load_rejects_a_file_with_the_wrong_sha256") else {
        return;
    };
    let pin = &HF_TOKENIZERS[0];
    let tampered = litellm_test_suite::dist_dir("hf_wrong_sha256").unwrap();
    let target = tampered.join(pin.file);
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    let mut bytes = std::fs::read(dir.join(pin.file)).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x20;
    std::fs::write(&target, bytes).unwrap();
    let Err(TokenizerError::Encode(message)) = HfTokenizer::load(pin, &tampered) else {
        panic!("a file that is not the pinned one must not load");
    };
    assert!(message.contains("sha256"), "{message}");
}

#[test]
fn hf_load_missing_file_fails_closed_not_to_o200k() {
    let empty = litellm_test_suite::dist_dir("hf_missing_file").unwrap();
    let pin = &HF_TOKENIZERS[0];
    assert!(HfTokenizer::load(pin, &empty).is_err());
    for dir in [Some(empty.as_path()), None] {
        let loaded = load_builtin(dir).unwrap();
        assert_eq!(
            loaded
                .unavailable
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>(),
            [pin.name]
        );
        assert!(!loaded.tokenizers.contains_key(pin.name));
        assert!(loaded.tokenizers.contains_key("o200k_base"));
        assert!(loaded.tokenizers.contains_key("cl100k_base"));
    }
}

#[test]
fn builtin_names_is_the_single_source_for_spec_validation_and_startup() {
    let names = builtin_names();
    assert_eq!(names, ["o200k_base", "cl100k_base", "gpt2"]);
    let Some(dir) = pinned_dir("builtin_names_is_the_single_source") else {
        return;
    };
    let loaded = load_builtin(Some(&dir)).unwrap();
    assert!(loaded.unavailable.is_empty());
    let mut served: Vec<_> = loaded.tokenizers.keys().copied().collect();
    let mut listed = names;
    served.sort_unstable();
    listed.sort_unstable();
    assert_eq!(served, listed);
}
