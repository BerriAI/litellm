use ::xtask::release_check::{
    FORMULA_TARGETS, asset_name, fill_formula, parse_checksums, verify_formula,
};

use super::read_text;
use crate::xtask::release_check::{VERSION, checksums_file};

const FORMULA: &str = "deploy/homebrew/litellm.rb";

fn block<'a>(text: &'a str, opener: &str) -> &'a str {
    let start = text
        .find(opener)
        .unwrap_or_else(|| panic!("formula has no `{opener}`"))
        + opener.len();
    let rest = &text[start..];
    let end = rest.find("\n  end").expect("block is closed");
    &rest[..end]
}

fn statements(block: &str) -> Vec<&str> {
    block
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect()
}

#[test]
fn formula_installs_litellm_and_lite_symlink_only() {
    let formula = read_text(FORMULA);
    let install = statements(block(&formula, "def install"));
    assert_eq!(
        install,
        [
            "bin.install \"litellm\"",
            "bin.install_symlink \"litellm\" => \"lite\""
        ]
    );
    for forbidden in ["post_install", "system ", "curl", "wget", "sh -c", "eval"] {
        assert!(
            !formula.contains(forbidden),
            "formula contains `{forbidden}`"
        );
    }
    let tests = statements(block(&formula, "test do"));
    assert!(!tests.is_empty());
    for line in tests {
        assert!(
            line.contains("#{bin}/litellm --version")
                || line.contains("#{bin}/litellm completion bash"),
            "the test block runs `{line}`"
        );
    }
}

#[test]
fn formula_has_no_python_or_pypi_references() {
    let formula = read_text(FORMULA).to_lowercase();
    let words: Vec<&str> = formula
        .split(|c: char| !c.is_ascii_alphanumeric())
        .collect();
    for prefix in ["python", "pypi", "virtualenv", "pipx"] {
        assert!(
            !words.iter().any(|word| word.starts_with(prefix)),
            "formula mentions `{prefix}`"
        );
    }
    for exact in ["pip", "uv"] {
        assert!(!words.contains(&exact), "formula mentions `{exact}`");
    }
}

#[test]
fn template_carries_placeholders_and_no_real_checksum() {
    let formula = read_text(FORMULA);
    let checksums: Vec<&str> = formula
        .lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix("sha256 "))
        .collect();
    assert_eq!(checksums.len(), 4, "one checksum per platform");
    for value in checksums {
        let inner = value.trim_matches('"');
        assert!(
            inner.len() > 2
                && inner.starts_with('@')
                && inner.ends_with('@')
                && inner[1..inner.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'),
            "`{value}` is not a placeholder"
        );
    }
    assert!(formula.contains("version \"@VERSION@\""));
    for line in formula
        .lines()
        .filter(|line| line.trim().starts_with("url "))
    {
        assert!(line.contains("https://"), "{line}");
        assert!(line.contains("@VERSION@"), "{line}");
    }
}

#[test]
fn formula_sha256_matches_release_checksums_file() {
    let checksums_text = checksums_file(VERSION);
    let checksums = parse_checksums(&checksums_text).unwrap();
    let filled = fill_formula(&read_text(FORMULA), VERSION, &checksums).unwrap();
    let declared: Vec<&str> = filled
        .lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix("sha256 "))
        .map(|value| value.trim_matches('"'))
        .collect();
    assert_eq!(declared.len(), FORMULA_TARGETS.len());
    for target in FORMULA_TARGETS {
        let asset = asset_name(VERSION, target);
        let line = checksums_text
            .lines()
            .find(|line| line.ends_with(&format!("  {asset}")))
            .unwrap_or_else(|| panic!("checksums file has no line for {asset}"));
        let digest = line.split_once("  ").unwrap().0;
        assert!(
            declared.contains(&digest),
            "{asset} digest is not in the formula"
        );
    }
    verify_formula(&filled, VERSION, &checksums).unwrap();
}

#[test]
fn template_placeholders_are_rejected_by_the_release_check() {
    let checksums = parse_checksums(&checksums_file(VERSION)).unwrap();
    assert!(verify_formula(&read_text(FORMULA), VERSION, &checksums).is_err());
    let filled = fill_formula(&read_text(FORMULA), VERSION, &checksums).unwrap();
    for target in FORMULA_TARGETS {
        let digest = checksums[&asset_name(VERSION, target)].clone();
        let reverted = filled.replace(&digest, "@SHA256_REVERTED@");
        assert!(
            verify_formula(&reverted, VERSION, &checksums).is_err(),
            "a placeholder sha256 for {target} passed the release check"
        );
    }
}
