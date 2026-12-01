use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use crate::deploy::{read_json, read_text, repo_path, require_live};

const EXTENSION_DIR: &str = "clients/vscode";
const SCRIPT: &str = "clients/vscode/scripts/package.sh";

fn vsce_is_locked() -> bool {
    let lock = read_json(&format!("{EXTENSION_DIR}/package-lock.json"));
    !lock["packages"]["node_modules/@vscode/vsce"].is_null()
}

// `npm ci` replaces node_modules, so the script must never run twice at once: both cases share one build.
static VSIX: OnceLock<PathBuf> = OnceLock::new();

fn build_vsix(test: &str) -> Option<PathBuf> {
    if !require_live(test, &["node", "npm", "unzip"], true) {
        return None;
    }
    if !vsce_is_locked() {
        litellm_test_suite::live::evaluate(
            litellm_test_suite::live::mode().unwrap(),
            test,
            &["@vscode/vsce in package-lock.json"],
            litellm_test_suite::live::skip_log().unwrap(),
        )
        .unwrap();
        return None;
    }
    Some(VSIX.get_or_init(run_package_script).clone())
}

fn run_package_script() -> PathBuf {
    let out_dir = litellm_test_suite::dist_dir("client_vscode_package").unwrap();
    let out = Command::new("sh")
        .arg(SCRIPT)
        .current_dir(repo_path("."))
        .arg(&out_dir)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "package.sh failed\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest = read_json(&format!("{EXTENSION_DIR}/package.json"));
    let version = manifest["version"].as_str().unwrap();
    let vsix = out_dir.join(format!("litellm-vscode-{version}.vsix"));
    assert!(vsix.is_file(), "{} was not written", vsix.display());
    vsix
}

fn unzip(args: &[&str], vsix: &std::path::Path, entry: Option<&str>) -> String {
    let mut command = Command::new("unzip");
    command.args(args).arg(vsix);
    if let Some(entry) = entry {
        command.arg(entry);
    }
    let out = command.stdin(Stdio::null()).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn package_script_builds_a_vsix_whose_manifest_matches_package_json() {
    let test =
        "client::vscode_package::package_script_builds_a_vsix_whose_manifest_matches_package_json";
    let Some(vsix) = build_vsix(test) else {
        return;
    };
    let packaged: serde_json::Value =
        serde_json::from_str(&unzip(&["-p"], &vsix, Some("extension/package.json"))).unwrap();
    let source = read_json(&format!("{EXTENSION_DIR}/package.json"));
    for field in ["name", "version", "publisher", "license"] {
        assert_eq!(
            packaged[field], source[field],
            "`{field}` differs in the vsix"
        );
    }
    assert_eq!(packaged["engines"]["vscode"], source["engines"]["vscode"]);
    assert_eq!(packaged["main"], source["main"]);
}

fn is_declared_content(entry: &str) -> bool {
    let lower = entry.to_lowercase();
    matches!(
        lower.as_str(),
        "[content_types].xml"
            | "extension.vsixmanifest"
            | "extension/package.json"
            | "extension/readme.md"
            | "extension/changelog.md"
    ) || lower.starts_with("extension/license")
        || (lower.starts_with("extension/dist/src/") && lower.ends_with(".js"))
}

#[test]
fn vsix_contains_no_source_maps_tests_or_node_modules_secrets() {
    let test = "client::vscode_package::vsix_contains_no_source_maps_tests_or_node_modules_secrets";
    let Some(vsix) = build_vsix(test) else {
        return;
    };
    let listing = unzip(&["-Z1"], &vsix, None);
    let entries: Vec<&str> = listing
        .lines()
        .filter(|line| !line.ends_with('/'))
        .collect();
    assert!(entries.contains(&"extension/package.json"));
    assert!(
        entries
            .iter()
            .any(|entry| entry.to_lowercase().starts_with("extension/license")),
        "the vsix has no license file"
    );
    for entry in entries {
        assert!(is_declared_content(entry), "the vsix contains `{entry}`");
    }
}

#[test]
fn script_does_not_publish() {
    let script = read_text(SCRIPT);
    for command in ["vsce publish", "ovsx publish", "npm publish"] {
        assert!(!script.contains(command), "package.sh runs `{command}`");
    }
    assert!(script.contains("npm ci --ignore-scripts"));
    assert!(
        script.contains("package --no-dependencies"),
        "package.sh must pass `--no-dependencies` to `vsce package`"
    );
}

#[test]
fn vsce_is_an_exact_locked_dev_dependency() {
    let manifest = read_json(&format!("{EXTENSION_DIR}/package.json"));
    let version = manifest["devDependencies"]["@vscode/vsce"]
        .as_str()
        .unwrap();
    assert!(
        !version.is_empty() && version.chars().all(|c| c.is_ascii_digit() || c == '.'),
        "@vscode/vsce must be pinned to an exact stable version, found `{version}`"
    );
    let lock = read_json(&format!("{EXTENSION_DIR}/package-lock.json"));
    let entry = &lock["packages"]["node_modules/@vscode/vsce"];
    assert_eq!(entry["version"].as_str(), Some(version));
    assert!(
        entry["integrity"]
            .as_str()
            .is_some_and(|s| s.starts_with("sha512-"))
    );
    assert_eq!(entry["dev"], serde_json::Value::Bool(true));
}
