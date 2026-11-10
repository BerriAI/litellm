#[test]
fn release_fast_profile_matches_user_rules() {
    let manifest: toml::Value = toml::from_str(
        &std::fs::read_to_string(litellm_test_suite::workspace_root().join("Cargo.toml")).unwrap(),
    )
    .unwrap();
    let p = &manifest["profile"]["release-fast"];
    assert_eq!(p["inherits"].as_str(), Some("release"));
    assert_eq!(p["debug-assertions"].as_bool(), Some(false));
    assert_eq!(p["overflow-checks"].as_bool(), Some(false));
    assert_eq!(
        manifest["workspace"]["package"]["edition"].as_str(),
        Some("2024")
    );
}

#[test]
fn toolchain_is_pinned_to_1_98_0() {
    let t: toml::Value = toml::from_str(
        &std::fs::read_to_string(litellm_test_suite::workspace_root().join("rust-toolchain.toml"))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(t["toolchain"]["channel"].as_str(), Some("1.98.0"));
}

#[test]
fn only_one_test_target_exists() {
    let m: toml::Value = toml::from_str(
        &std::fs::read_to_string(
            litellm_test_suite::workspace_root().join("tests/test_suite/Cargo.toml"),
        )
        .unwrap(),
    )
    .unwrap();
    let tests = m["test"].as_array().unwrap();
    assert_eq!(tests.len(), 1);
    assert_eq!(tests[0]["name"].as_str(), Some("test_suite"));
}

#[rstest::rstest]
#[case::empty("")]
#[case::current(".")]
#[case::parent("..")]
#[case::absolute("/tmp")]
#[case::nested("a/b")]
#[case::escaping("../escape")]
#[case::trailing_separator("case/")]
#[case::leading_current("./case")]
fn dist_dir_rejects_anything_but_one_plain_component(#[case] case: &str) {
    let err = litellm_test_suite::dist_dir(case).unwrap_err();
    assert!(
        matches!(&err, litellm_test_suite::SupportError::InvalidCase(name) if name == case),
        "{err}"
    );
}

#[test]
fn dist_dir_recreates_an_empty_directory_under_dist() {
    let dir = litellm_test_suite::dist_dir("workspace_dist_dir").unwrap();
    std::fs::write(dir.join("stale"), b"x").unwrap();
    let again = litellm_test_suite::dist_dir("workspace_dist_dir").unwrap();
    assert_eq!(again, dir);
    assert!(again.ends_with("dist/test_suite/workspace_dist_dir"));
    assert_eq!(std::fs::read_dir(&again).unwrap().count(), 0);
}

fn lock_packages() -> Vec<toml::Table> {
    let lock: toml::Table = toml::from_str(
        &std::fs::read_to_string(litellm_test_suite::workspace_root().join("Cargo.lock")).unwrap(),
    )
    .unwrap();
    lock["package"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_table().unwrap().clone())
        .collect()
}

fn python_files_under(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(python_files_under(&path));
        } else if path
            .extension()
            .is_some_and(|e| e == "py" || e == "pyc" || e == "pyi")
        {
            found.push(path);
        }
    }
    found
}

#[test]
fn vendor_is_excluded_from_members() {
    let root = litellm_test_suite::workspace_root();
    let output = std::process::Command::new("cargo")
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let members: Vec<&str> = metadata["workspace_members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_str().unwrap())
        .collect();
    assert!(members.len() > 20, "{members:?}");
    for member in &members {
        for vendored in ["bergshamra", "uppsala", "kryptering"] {
            assert!(!member.contains(vendored), "{member} is a workspace member");
        }
    }
    let manifest: toml::Value =
        toml::from_str(&std::fs::read_to_string(root.join("Cargo.toml")).unwrap()).unwrap();
    assert_eq!(
        manifest["workspace"]["exclude"].as_array().unwrap(),
        &[toml::Value::String("vendor".to_owned())]
    );
    assert!(python_files_under(&root.join("vendor")).is_empty());
}

#[test]
fn the_saml_stack_is_pinned_vendored_and_free_of_c_libraries() {
    let packages = lock_packages();
    let find = |name: &str| packages.iter().find(|p| p["name"].as_str() == Some(name));
    for (name, version) in [
        ("bergshamra-dsig", "0.11.1"),
        ("bergshamra-keys", "0.11.1"),
        ("bergshamra-xml", "0.11.1"),
        ("bergshamra-c14n", "0.11.1"),
        ("uppsala", "0.12.0"),
        ("kryptering", "0.7.0"),
    ] {
        let package = find(name).unwrap_or_else(|| panic!("{name} missing from Cargo.lock"));
        assert_eq!(package["version"].as_str(), Some(version), "{name}");
        assert!(
            package.get("source").is_none(),
            "{name} is not taken from vendor/"
        );
    }
    for forbidden in [
        "openssl-sys",
        "openssl",
        "libxml",
        "libxml2",
        "xmlsec",
        "xmlsec1",
    ] {
        assert!(
            find(forbidden).is_none(),
            "{forbidden} is in the dependency graph"
        );
    }
    let manifest: toml::Value = toml::from_str(
        &std::fs::read_to_string(litellm_test_suite::workspace_root().join("Cargo.toml")).unwrap(),
    )
    .unwrap();
    for name in ["bergshamra-dsig", "bergshamra-keys"] {
        let dep = &manifest["workspace"]["dependencies"][name];
        assert_eq!(dep["version"].as_str(), Some("=0.11.1"), "{name}");
        assert_eq!(dep["default-features"].as_bool(), Some(false), "{name}");
        let features: Vec<&str> = dep["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_str().unwrap())
            .collect();
        assert_eq!(features, ["rustcrypto"], "{name}");
    }
    assert_eq!(
        manifest["workspace"]["dependencies"]["uppsala"].as_str(),
        Some("=0.12.0")
    );
}
