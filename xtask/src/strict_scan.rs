use std::path::{Path, PathBuf};

use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanRule {
    IgnoreAttribute,
    DirectEnvRead,
    DirectSkipFileWrite,
    LiveTestWithoutGate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub path: PathBuf,
    pub line: usize,
    pub rule: ScanRule,
}

const SCAN_ROOTS: [&str; 2] = ["tests/test_suite", "xtask"];
const SKIPPED_DIRS: [&str; 3] = ["target", "dist", ".git"];
const IGNORE_NEEDLE: &str = concat!("#[", "ignore");
const ENV_NEEDLES: [&str; 2] = [concat!("env::", "var("), concat!("env::", "var_os(")];
const SKIP_FILE_NEEDLE: &str = concat!("skipped", ".tsv");
const LIVE_CALLS: [&str; 2] = ["live::", "live_"];
const LIVE_SUFFIX: &str = "_live";
const SKIP_FILE_ALLOWED: [&str; 4] = [
    "tests/test_suite/src/live.rs",
    "tests/test_suite/suite/harness.rs",
    "xtask/src/parity/cli.rs",
    "xtask/src/release.rs",
];

pub const ENV_ALLOWLIST: [(&str, &str); 23] = [
    (
        "tests/test_suite/src/live.rs",
        "the live gate reads the mode and the required variables",
    ),
    (
        "tests/test_suite/src/env.rs",
        "local service variables of the test harness",
    ),
    (
        "tests/test_suite/src/sdk.rs",
        "SDK harness settings gated through the live module",
    ),
    (
        "tests/test_suite/bin/bench_hot_account.rs",
        "benchmark driver reads the admin database variable",
    ),
    (
        "xtask/src/db.rs",
        "database helper reads the admin database variable",
    ),
    (
        "xtask/src/license_keys.rs",
        "signing key pin handed to the signer process",
    ),
    (
        "xtask/src/main.rs",
        "ttfb-probe names the variable that holds the probe key",
    ),
    (
        "xtask/src/release.rs",
        "PATH inspection for the python-free precondition",
    ),
    ("xtask/src/repo.rs", "cargo-provided manifest directory"),
    (
        "tests/test_suite/suite/infra_cloud_auth/gcp.rs",
        "asserts the ambient credentials variable is absent",
    ),
    (
        "tests/test_suite/suite/infra_http/client.rs",
        "child process role selector",
    ),
    (
        "tests/test_suite/suite/infra_integrations/generic_api.rs",
        "home directory of the test user",
    ),
    (
        "tests/test_suite/suite/infra_integrations/otlp.rs",
        "home directory of the test user",
    ),
    (
        "tests/test_suite/suite/infra_secrets/envelope.rs",
        "child process role, variables set only in the child",
    ),
    (
        "tests/test_suite/suite/infra_secrets/resolver.rs",
        "child process role, variables set only in the child",
    ),
    (
        "tests/test_suite/bin/fake_harness_cli.rs",
        "stand-in CLI child process reads the variables its turn script names",
    ),
    (
        "tests/test_suite/suite/client/vscode.rs",
        "PATH handed to the extension test runner after env_clear",
    ),
    (
        "tests/test_suite/suite/cli/agents.rs",
        "PATH handed to the agent stand-in launcher",
    ),
    (
        "tests/test_suite/suite/cli/chat.rs",
        "PATH handed to the CLI child process after env_clear",
    ),
    (
        "tests/test_suite/suite/cli/mod.rs",
        "PATH handed to the CLI child process after env_clear",
    ),
    (
        "tests/test_suite/suite/cli/updown.rs",
        "PATH handed to the CLI child process after env_clear",
    ),
    (
        "tests/test_suite/suite/deploy/mod.rs",
        "PATH inspection for required tools and the network opt-in gate",
    ),
    (
        "tests/test_suite/src/console.rs",
        "the frontend harness reads the network and browser opt-in switches and hands PATH and HOME to node and playwright",
    ),
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), XtaskError> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        if entry.file_type()?.is_dir() {
            if !SKIPPED_DIRS.iter().any(|skipped| name == *skipped) {
                rust_files(&path, out)?;
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn skips_string_or_comment(bytes: &[u8], at: usize) -> Option<usize> {
    match *bytes.get(at)? {
        b'"' => {
            let mut index = at + 1;
            while let Some(byte) = bytes.get(index) {
                match byte {
                    b'\\' => index += 2,
                    b'"' => return Some(index + 1),
                    _ => index += 1,
                }
            }
            Some(bytes.len())
        }
        b'/' if bytes.get(at + 1) == Some(&b'/') => Some(
            bytes
                .get(at..)?
                .iter()
                .position(|b| *b == b'\n')
                .map_or(bytes.len(), |end| at + end),
        ),
        b'\'' => match (bytes.get(at + 1), bytes.get(at + 2), bytes.get(at + 3)) {
            (Some(b'\\'), _, Some(b'\'')) => Some(at + 4),
            (Some(b'\\'), _, _) => Some(at + 2),
            (Some(_), Some(b'\''), _) => Some(at + 3),
            _ => None,
        },
        _ => None,
    }
}

fn matching_brace(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut index = open;
    while let Some(byte) = bytes.get(index) {
        if let Some(next) = skips_string_or_comment(bytes, index) {
            index = next;
            continue;
        }
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => {}
        }
        index += 1;
    }
    None
}

fn line_of(text: &str, offset: usize) -> usize {
    text.as_bytes()
        .iter()
        .take(offset)
        .filter(|b| **b == b'\n')
        .count()
        + 1
}

fn next_open_brace(text: &str, from: usize) -> Option<usize> {
    text.get(from..)?.find('{').map(|at| from + at)
}

fn is_pure_comment(line: &str) -> bool {
    line.trim_start().starts_with("//")
}

fn line_violations(rel: &str, text: &str, path: &Path) -> Vec<Violation> {
    let env_allowed = ENV_ALLOWLIST.iter().any(|(allowed, _)| *allowed == rel);
    let skip_file_allowed = SKIP_FILE_ALLOWED.contains(&rel);
    let mut out = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let mut flag = |rule| {
            out.push(Violation {
                path: path.to_path_buf(),
                line: index + 1,
                rule,
            });
        };
        if line.contains(IGNORE_NEEDLE) {
            flag(ScanRule::IgnoreAttribute);
        }
        if !env_allowed && ENV_NEEDLES.iter().any(|needle| line.contains(needle)) {
            flag(ScanRule::DirectEnvRead);
        }
        if !skip_file_allowed && !is_pure_comment(line) && line.contains(SKIP_FILE_NEEDLE) {
            flag(ScanRule::DirectSkipFileWrite);
        }
    }
    out
}

struct TestFn<'a> {
    name: &'a str,
    offset: usize,
    body: &'a str,
}

fn is_test_attribute(line: &str) -> bool {
    let line = line.trim();
    line == "#[test]" || line.starts_with("#[tokio::test")
}

fn test_functions(text: &str) -> Vec<TestFn<'_>> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    let mut recent: Vec<&str> = Vec::new();
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let declared = trimmed
            .strip_prefix("async fn ")
            .or_else(|| trimmed.strip_prefix("fn "));
        if let Some(rest) = declared
            && recent.iter().any(|attribute| is_test_attribute(attribute))
        {
            let name_end = rest
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            if let Some(open) = next_open_brace(text, offset)
                && let Some(close) = matching_brace(text, open)
                && let Some(name) = rest.get(..name_end)
                && let Some(body) = text.get(open..=close)
            {
                out.push(TestFn { name, offset, body });
            }
        }
        if trimmed.starts_with("#[") {
            recent.push(line);
        } else if !trimmed.trim().is_empty() {
            recent.clear();
        }
        offset += line.len();
    }
    out
}

fn live_module_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let named_live = trimmed
            .strip_prefix("mod live")
            .or_else(|| trimmed.strip_prefix("pub mod live"))
            .or_else(|| trimmed.strip_prefix("pub(crate) mod live"));
        if named_live.is_some_and(|rest| rest.trim_start().starts_with('{'))
            && let Some(open) = next_open_brace(text, offset)
            && let Some(close) = matching_brace(text, open)
        {
            ranges.push((open, close));
        }
        offset += line.len();
    }
    ranges
}

fn gate_violations(text: &str, path: &Path) -> Vec<Violation> {
    let ranges = live_module_ranges(text);
    test_functions(text)
        .into_iter()
        .filter(|function| {
            let live_named = function.name.ends_with(LIVE_SUFFIX);
            let in_live_module = ranges
                .iter()
                .any(|(open, close)| function.offset > *open && function.offset < *close);
            (live_named || in_live_module)
                && !LIVE_CALLS.iter().any(|call| function.body.contains(call))
        })
        .map(|function| Violation {
            path: path.to_path_buf(),
            line: line_of(text, function.offset),
            rule: ScanRule::LiveTestWithoutGate,
        })
        .collect()
}

pub fn scan(root: &Path) -> Result<Vec<Violation>, XtaskError> {
    let mut files = Vec::new();
    for scan_root in SCAN_ROOTS {
        let dir = root.join(scan_root);
        if dir.is_dir() {
            rust_files(&dir, &mut files)?;
        }
    }
    let mut violations = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file)?;
        let rel = file
            .strip_prefix(root)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        violations.extend(line_violations(&rel, &text, &file));
        violations.extend(gate_violations(&text, &file));
    }
    Ok(violations)
}
