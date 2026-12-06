use std::collections::BTreeMap;

use ::xtask::release_check::{
    FORMULA_TARGETS, asset_name, fill_formula, parse_checksums, reject_placeholders, verify_formula,
};
use sha2::{Digest, Sha256};

use crate::deploy::read_text;

const TEMPLATE: &str = "deploy/homebrew/litellm.rb";
pub(crate) const VERSION: &str = "1.2.3";

fn digest_of(asset: &str) -> String {
    hex::encode(Sha256::digest(format!("archive bytes of {asset}")))
}

pub(crate) fn checksums_file(version: &str) -> String {
    FORMULA_TARGETS
        .iter()
        .map(|target| {
            let asset = asset_name(version, target);
            format!("{}  {asset}\n", digest_of(&asset))
        })
        .collect()
}

fn checksums(version: &str) -> BTreeMap<String, String> {
    parse_checksums(&checksums_file(version)).unwrap()
}

fn filled() -> String {
    fill_formula(&read_text(TEMPLATE), VERSION, &checksums(VERSION)).unwrap()
}

#[test]
fn fill_writes_each_platform_digest_after_its_own_url() {
    let formula = filled();
    let lines: Vec<&str> = formula.lines().map(str::trim).collect();
    for target in FORMULA_TARGETS {
        let asset = asset_name(VERSION, target);
        let url_at = lines
            .iter()
            .position(|line| line.starts_with("url ") && line.ends_with(&format!("/{asset}\"")))
            .unwrap_or_else(|| panic!("no url for {asset}"));
        assert_eq!(
            lines.get(url_at + 1).copied(),
            Some(format!("sha256 \"{}\"", digest_of(&asset)).as_str()),
            "{asset}"
        );
    }
    assert!(lines.contains(&format!("version \"{VERSION}\"").as_str()));
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.starts_with("sha256 "))
            .count(),
        FORMULA_TARGETS.len()
    );
    reject_placeholders(&formula).unwrap();
    verify_formula(&formula, VERSION, &checksums(VERSION)).unwrap();
}

#[test]
fn fill_refuses_a_platform_without_a_checksum() {
    let mut table = checksums(VERSION);
    let missing = asset_name(VERSION, "x86_64-unknown-linux-musl");
    table.remove(&missing);
    let err = fill_formula(&read_text(TEMPLATE), VERSION, &table).unwrap_err();
    assert!(err.to_string().contains(&missing), "{err}");
}

#[test]
fn fill_refuses_a_template_with_an_unfilled_extra_placeholder() {
    let template = format!("{}\n# @SHA256_RISCV64@\n", read_text(TEMPLATE));
    let err = fill_formula(&template, VERSION, &checksums(VERSION)).unwrap_err();
    assert!(err.to_string().contains("@SHA256_RISCV64@"), "{err}");
}

#[test]
fn fill_refuses_a_template_missing_a_platform_placeholder() {
    let template = read_text(TEMPLATE).replace("@SHA256_AARCH64_APPLE_DARWIN@", "0");
    assert!(fill_formula(&template, VERSION, &checksums(VERSION)).is_err());
}

#[test]
fn fill_refuses_versions_that_are_not_release_versions() {
    for version in ["1.2", "v1.2.3", "1.2.3; rm -rf /", "1.2.x", "", "1.2.3-"] {
        assert!(
            fill_formula(&read_text(TEMPLATE), version, &checksums(VERSION)).is_err(),
            "`{version}` was accepted"
        );
    }
    let pre = "1.2.3-rc.1";
    let formula = fill_formula(&read_text(TEMPLATE), pre, &checksums(pre)).unwrap();
    verify_formula(&formula, pre, &checksums(pre)).unwrap();
}

#[test]
fn verify_refuses_the_unfilled_template() {
    let err = verify_formula(&read_text(TEMPLATE), VERSION, &checksums(VERSION)).unwrap_err();
    assert!(err.to_string().contains("placeholder"), "{err}");
}

#[test]
fn verify_refuses_digests_swapped_between_platforms() {
    let first = digest_of(&asset_name(VERSION, FORMULA_TARGETS[0]));
    let second = digest_of(&asset_name(VERSION, FORMULA_TARGETS[1]));
    let swapped = filled()
        .replace(&first, "TMP")
        .replace(&second, &first)
        .replace("TMP", &second);
    assert!(verify_formula(&swapped, VERSION, &checksums(VERSION)).is_err());
}

#[test]
fn verify_refuses_a_formula_for_another_version() {
    let other = "1.2.4";
    assert!(verify_formula(&filled(), other, &checksums(other)).is_err());
}

#[test]
fn verify_refuses_a_formula_missing_a_platform_download() {
    let target = FORMULA_TARGETS[3];
    let asset = asset_name(VERSION, target);
    let digest = digest_of(&asset);
    let formula: String = filled()
        .lines()
        .filter(|line| !line.contains(&asset) && !line.contains(&digest))
        .map(|line| format!("{line}\n"))
        .collect();
    let err = verify_formula(&formula, VERSION, &checksums(VERSION)).unwrap_err();
    assert!(err.to_string().contains(&asset), "{err}");
}

#[test]
fn parse_checksums_accepts_text_and_binary_mode_lines() {
    let digest = "a".repeat(64);
    let parsed =
        parse_checksums(&format!("{digest}  one.tar.gz\n\n{digest} *two.tar.gz\n")).unwrap();
    assert_eq!(parsed.get("one.tar.gz"), Some(&digest));
    assert_eq!(parsed.get("two.tar.gz"), Some(&digest));
    parse_checksums(&format!("{digest}  one.tar.gz\n{digest}  one.tar.gz\n")).unwrap();
}

#[test]
fn parse_checksums_refuses_malformed_lines_and_conflicting_digests() {
    let digest = "a".repeat(64);
    let other = "b".repeat(64);
    for bad in [
        format!("{}  x.tar.gz", "a".repeat(63)),
        format!("{}  x.tar.gz", "A".repeat(64)),
        format!("{}  x.tar.gz", "g".repeat(64)),
        format!("{digest} x.tar.gz"),
        format!("{digest}  dir/x.tar.gz"),
        format!("{digest}  "),
        digest.clone(),
        format!("{digest}  one.tar.gz\n{other}  one.tar.gz"),
    ] {
        assert!(parse_checksums(&bad).is_err(), "accepted `{bad}`");
    }
}

mod client {
    use ::xtask::release_check::{check_client_closure, check_client_release, client_closure};
    use litellm_test_suite::workspace_root;
    use serde_json::{Value, json};

    fn metadata(version: &str, client_deps: &[&str]) -> Value {
        let deps = |names: &[&str]| -> Vec<Value> {
            names
                .iter()
                .map(|n| json!({"name": n, "kind": null}))
                .collect()
        };
        json!({"packages": [
            {"name": "litellm-client", "version": version, "dependencies": deps(client_deps)},
            {"name": "litellm-protocol", "version": "0.1.0", "dependencies": deps(&["litellm-util"])},
            {"name": "litellm-util", "version": "0.1.0", "dependencies": deps(&[])},
            {"name": "litellm-domain", "version": "0.1.0", "dependencies": deps(&["litellm-util"])},
        ]})
    }

    fn spec(prefix: &str) -> Value {
        json!({"paths": {format!("{prefix}/keys"): {"get": {"operationId": "keys_list"}}}})
    }

    #[test]
    fn client_major_follows_the_api_path_major() {
        let meta = |v: &str| metadata(v, &["litellm-protocol", "litellm-util"]);
        assert!(check_client_release(&meta("2.1.0"), &spec("/admin/v2")).is_ok());
        assert!(check_client_release(&meta("1.4.0"), &spec("/admin/v2")).is_err());
        let note = check_client_release(&meta("0.3.1"), &spec("/admin/v1")).unwrap();
        assert!(note.contains("pre-release"), "{note}");
        let mixed = json!({"paths": {"/admin/v1/a": {}, "/admin/v2/b": {}}});
        assert!(check_client_release(&meta("1.0.0"), &mixed).is_err());
    }

    #[test]
    fn client_dependency_closure_contains_only_protocol_and_util() {
        let real = ::xtask::deps::cargo_metadata(&workspace_root()).unwrap();
        check_client_closure(&real).unwrap();
        let good = metadata("0.1.0", &["litellm-protocol", "litellm-util"]);
        assert_eq!(
            client_closure(&good).unwrap(),
            ["litellm-protocol", "litellm-util"]
        );
        let bad = metadata("0.1.0", &["litellm-protocol", "litellm-domain"]);
        assert!(
            check_client_closure(&bad)
                .unwrap_err()
                .to_string()
                .contains("litellm-domain")
        );
    }

    #[test]
    fn client_manifest_declares_the_package_metadata_and_stays_unpublished() {
        let real = ::xtask::deps::cargo_metadata(&workspace_root()).unwrap();
        let client = real["packages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"] == "litellm-client")
            .unwrap();
        for field in ["repository", "license", "description", "readme"] {
            assert!(
                client[field].as_str().is_some_and(|v| !v.is_empty()),
                "litellm-client has no `{field}`"
            );
        }
        assert!(
            workspace_root()
                .join("crates/client")
                .join(client["readme"].as_str().unwrap())
                .is_file(),
            "the readme the manifest names exists"
        );
        assert_eq!(
            client["publish"],
            json!([]),
            "publication stays deferred (adr_045)"
        );
    }

    #[test]
    fn package_list_succeeds_for_the_client() {
        let out = std::process::Command::new("cargo")
            .args([
                "package",
                "--list",
                "--offline",
                "--allow-dirty",
                "-p",
                "litellm-client",
            ])
            .current_dir(workspace_root())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{}\n{stdout}",
            String::from_utf8_lossy(&out.stderr)
        );
        // cargo writes `.cargo_vcs_info.json` into every package built from a git checkout
        for file in stdout.lines() {
            let allowed = file.starts_with("src/")
                || [
                    "Cargo.toml",
                    "Cargo.toml.orig",
                    "Cargo.lock",
                    "README.md",
                    "clippy.toml",
                    ".cargo_vcs_info.json",
                ]
                .contains(&file);
            assert!(allowed, "`{file}` should not ship with the client crate");
        }
    }
}

mod versions {
    use ::xtask::release_check::{
        ArtifactVersions, ClientMajor, api_path_major, chart_app_version, check_client_major,
        check_release_tag, check_versions, collect_versions, extension_version, workspace_version,
    };
    use litellm_test_suite::workspace_root;

    fn agreeing() -> ArtifactVersions {
        ArtifactVersions {
            workspace: "1.0.0".to_owned(),
            chart_app_version: "1.0.0".to_owned(),
            vscode_extension: "1.0.0".to_owned(),
            provider: Some("1.0.0".to_owned()),
            client: Some("1.0.0".to_owned()),
        }
    }

    #[test]
    fn versions_across_artifacts_agree() {
        assert!(check_versions(&agreeing()).is_ok());
        let mut absent = agreeing();
        absent.provider = None;
        absent.client = None;
        assert!(check_versions(&absent).is_ok());
        for (name, mutate) in [
            (
                "helm chart appVersion",
                (|v: &mut ArtifactVersions| v.chart_app_version = "1.0.1".to_owned())
                    as fn(&mut ArtifactVersions),
            ),
            ("vscode extension", |v| {
                v.vscode_extension = "0.9.0".to_owned()
            }),
            ("terraform provider", |v| {
                v.provider = Some("2.0.0".to_owned())
            }),
            ("litellm-client", |v| v.client = Some("0.1.0".to_owned())),
        ] {
            let mut versions = agreeing();
            mutate(&mut versions);
            let err = check_versions(&versions).unwrap_err().to_string();
            assert!(err.contains(name), "{name}: {err}");
        }
        let mut malformed = agreeing();
        malformed.workspace = "one".to_owned();
        assert!(check_versions(&malformed).is_err());
    }

    /// The provider version has no file in the tree: goreleaser derives it from the release tag,
    /// so the tag must be `v` followed by the workspace version (ruling 103).
    #[test]
    fn the_release_tag_must_be_v_followed_by_the_workspace_version() {
        check_release_tag("v1.0.0", "1.0.0").unwrap();
        check_release_tag("v1.0.0-rc.1", "1.0.0-rc.1").unwrap();
        for (tag, why) in [
            ("v1.0.1", "disagrees"),
            ("v1.0.0-rc.1", "disagrees"),
            ("1.0.0", "does not start with `v`"),
            ("release-1.0.0", "does not start with `v`"),
            ("vlatest", "not a release version"),
            ("v", "not a release version"),
        ] {
            let err = check_release_tag(tag, "1.0.0").unwrap_err().to_string();
            assert!(err.contains(why), "{tag}: {err}");
        }
    }

    #[test]
    fn the_client_major_must_equal_the_api_path_major_from_ga_on() {
        assert_eq!(check_client_major("1.4.2", 1).unwrap(), ClientMajor::Agrees);
        assert_eq!(
            check_client_major("0.1.0", 1).unwrap(),
            ClientMajor::PreRelease
        );
        assert!(check_client_major("2.0.0", 1).is_err());
        assert!(check_client_major("1.0.0", 2).is_err());
        assert!(check_client_major("latest", 1).is_err());
    }

    #[test]
    fn the_api_path_major_is_the_single_prefix_of_every_path() {
        let doc = |paths: &[&str]| {
            let body: Vec<String> = paths.iter().map(|p| format!("\"{p}\": {{}}")).collect();
            format!("{{\"paths\": {{{}}}}}", body.join(","))
        };
        assert_eq!(
            api_path_major(&doc(&["/admin/v1/keys", "/admin/v1/teams/{id}"])).unwrap(),
            1
        );
        assert!(api_path_major(&doc(&["/admin/v1/keys", "/admin/v2/keys"])).is_err());
        assert!(api_path_major(&doc(&["/v1/chat/completions"])).is_err());
        assert!(api_path_major(&doc(&[])).is_err());
        assert!(api_path_major("{}").is_err());
    }

    #[test]
    fn artifact_readers_take_the_declared_field() {
        assert_eq!(
            workspace_version("[workspace.package]\nversion = \"3.2.1\"\n").unwrap(),
            "3.2.1"
        );
        assert!(workspace_version("[workspace]\n").is_err());
        assert_eq!(
            chart_app_version("name: x\nversion: 0.1.0\nappVersion: \"4.5.6\"\n").unwrap(),
            "4.5.6"
        );
        assert!(chart_app_version("name: x\n").is_err());
        assert_eq!(
            extension_version("{\"name\":\"x\",\"version\":\"7.8.9\"}").unwrap(),
            "7.8.9"
        );
        assert!(extension_version("{}").is_err());
    }

    #[test]
    fn the_checkout_declares_one_version_everywhere() {
        let versions = collect_versions(&workspace_root()).unwrap();
        check_versions(&versions).unwrap();
    }
}

mod changelog {
    use ::xtask::release_check::{
        COMMIT_TYPES, check_changelog, verify_changelog, verify_cliff_config,
    };
    use litellm_test_suite::workspace_root;

    fn cliff_text() -> String {
        std::fs::read_to_string(workspace_root().join("cliff.toml")).unwrap()
    }

    const NOTES: &str = "# Changelog\n\n## [1.2.3] - 2026-12-04\n\n### Features\n\n- **cli**: Launch pi\n\n## [1.2.2] - 2026-11-01\n\n### Bug Fixes\n\n- Fix a thing\n";

    #[test]
    fn cliff_config_of_the_tree_is_accepted() {
        verify_cliff_config(&cliff_text()).unwrap();
    }

    #[test]
    fn cliff_config_without_a_parser_for_a_commit_type_is_rejected() {
        for commit_type in COMMIT_TYPES {
            let without: String = cliff_text()
                .lines()
                .filter(|line| !line.contains(&format!("message = \"^{commit_type}\"")))
                .map(|line| format!("{line}\n"))
                .collect();
            let error = verify_cliff_config(&without).unwrap_err().to_string();
            assert!(error.contains(commit_type), "{commit_type}: {error}");
        }
    }

    #[test]
    fn cliff_config_without_conventional_commits_is_rejected() {
        let text = cliff_text().replace(
            "conventional_commits = true",
            "conventional_commits = false",
        );
        assert!(verify_cliff_config(&text).is_err());
    }

    #[test]
    fn cliff_config_that_does_not_write_version_headings_is_rejected() {
        let text = cliff_text().replace("## [", "## ");
        assert!(verify_cliff_config(&text).is_err());
    }

    #[test]
    fn changelog_needs_a_section_with_entries_for_the_release_version() {
        verify_changelog(NOTES, "1.2.3").unwrap();
        verify_changelog(NOTES, "1.2.2").unwrap();
        assert!(verify_changelog(NOTES, "1.2.4").is_err(), "no such section");
        assert!(
            verify_changelog(NOTES, "1.2").is_err(),
            "a version of another shape is refused"
        );
        let empty = "## [1.2.3] - 2026-12-04\n\n## [1.2.2] - 2026-11-01\n\n- Fix a thing\n";
        let error = verify_changelog(empty, "1.2.3").unwrap_err().to_string();
        assert!(error.contains("no entries"), "{error}");
        let prefix_only = "## [1.2.30] - 2026-12-04\n\n- Fix a thing\n";
        assert!(
            verify_changelog(prefix_only, "1.2.3").is_err(),
            "1.2.30 is not 1.2.3"
        );
    }

    #[test]
    fn release_check_changelog_reads_the_config_of_the_checkout_and_the_notes() {
        check_changelog(&workspace_root(), NOTES, "1.2.3").unwrap();
        assert!(check_changelog(&workspace_root(), NOTES, "9.9.9").is_err());
    }
}
