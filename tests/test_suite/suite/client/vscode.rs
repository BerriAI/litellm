use std::process::{Command, Stdio};

use serde_json::Value;

use crate::deploy::{file_names, read_json, repo_path, require_live};

const EXTENSION_DIR: &str = "clients/vscode";

const NODE_CASES: [&str; 7] = [
    "parses_x_litellm_and_ignores_unknown_fields",
    "drops_entries_without_id_and_counts_them",
    "reasoning_efforts_are_exposed_only_when_supported",
    "decodes_sse_deltas_and_stops_at_done",
    "cancellation_aborts_the_request",
    "rejects_plain_http_to_non_loopback",
    "api_key_is_read_from_secret_storage_not_settings",
];

#[test]
fn node_unit_tests_pass() {
    if !require_live("client::vscode::node_unit_tests_pass", &["node"], false) {
        return;
    }
    let test_files: Vec<String> = file_names(&format!("{EXTENSION_DIR}/test"))
        .into_iter()
        .filter(|name| name.ends_with(".test.ts"))
        .map(|name| format!("test/{name}"))
        .collect();
    assert!(
        !test_files.is_empty(),
        "no *.test.ts under {EXTENSION_DIR}/test"
    );
    let out = Command::new("node")
        .arg("--test")
        .args(&test_files)
        .current_dir(repo_path(EXTENSION_DIR))
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "node --test failed\n{stdout}\n{stderr}"
    );
    let combined = format!("{stdout}\n{stderr}");
    for case in NODE_CASES {
        assert!(combined.contains(case), "node did not report `{case}`");
    }
}

fn is_exact_version(version: &str) -> bool {
    let parts: Vec<&str> = version.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
}

#[test]
fn lockfile_has_integrity_for_every_package_and_exact_versions() {
    let manifest = read_json(&format!("{EXTENSION_DIR}/package.json"));
    let lock = read_json(&format!("{EXTENSION_DIR}/package-lock.json"));
    let packages = lock["packages"].as_object().expect("lock has `packages`");
    assert!(packages.len() > 1, "lock has no dependency entries");
    for (path, entry) in packages {
        if path.is_empty() {
            continue;
        }
        let integrity = entry["integrity"].as_str().unwrap_or("");
        assert!(
            integrity.starts_with("sha512-") || integrity.starts_with("sha256-"),
            "{path} has no integrity"
        );
    }
    let mut declared = 0;
    for group in ["dependencies", "devDependencies"] {
        let Some(deps) = manifest[group].as_object() else {
            continue;
        };
        for (name, version) in deps {
            let version = version.as_str().unwrap_or("");
            assert!(
                is_exact_version(version),
                "{name} is `{version}`, not an exact version"
            );
            let locked = &lock["packages"][format!("node_modules/{name}")]["version"];
            assert_eq!(
                locked,
                &Value::String(version.to_owned()),
                "{name} is locked at a different version"
            );
            declared += 1;
        }
    }
    assert!(declared > 0, "package.json declares no dependency");
}
