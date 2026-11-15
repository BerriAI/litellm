use super::read_text;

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
        assert!(!formula.contains(forbidden), "formula contains `{forbidden}`");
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
    for line in formula.lines().filter(|line| line.trim().starts_with("url ")) {
        assert!(line.contains("https://"), "{line}");
        assert!(line.contains("@VERSION@"), "{line}");
    }
}
