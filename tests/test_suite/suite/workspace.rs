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
