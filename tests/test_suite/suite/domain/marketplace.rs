//! The Claude Code marketplace manifest rules (design §8.23.16).

use litellm_domain::platform::marketplace::{ManifestIssue, validate_manifest, validate_name};
use serde_json::{Value, json};

const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn plugin_names_are_kebab_case() {
    for good in ["a", "my-plugin", "plugin-2", "a1-b2-c3"] {
        assert_eq!(validate_name(good), Ok(()), "{good}");
    }
    for bad in [
        "",
        "My-Plugin",
        "-a",
        "a-",
        "a--b",
        "a_b",
        "a b",
        "ä",
        "a/b",
        "../x",
    ] {
        assert_eq!(validate_name(bad), Err(ManifestIssue::Name), "{bad}");
    }
    assert_eq!(validate_name(&"a".repeat(129)), Err(ManifestIssue::Name));
}

fn check(manifest: Value) -> Result<(), ManifestIssue> {
    validate_manifest(&manifest)
}

#[test]
fn source_kinds_need_their_fields() {
    assert_eq!(
        check(json!({"source": {"source": "github", "repo": "org/repo"}})),
        Ok(())
    );
    assert_eq!(
        check(json!({"source": {"source": "url", "url": "https://x.example/r.git"}})),
        Ok(())
    );
    assert_eq!(
        check(
            json!({"source": {"source": "git-subdir", "url": "https://x.example/r.git", "path": "p"}})
        ),
        Ok(())
    );
    for broken in [
        json!({"source": {"source": "github"}}),
        json!({"source": {"source": "github", "repo": " "}}),
        json!({"source": {"source": "url"}}),
        json!({"source": {"source": "git-subdir", "url": "https://x.example/r.git"}}),
    ] {
        assert_eq!(check(broken), Err(ManifestIssue::SourceField));
    }
    assert_eq!(
        check(json!({"source": {"source": "ftp"}})),
        Err(ManifestIssue::SourceKind)
    );
    assert_eq!(check(json!({"source": {}})), Err(ManifestIssue::SourceKind));
    assert_eq!(check(json!({})), Err(ManifestIssue::NoSource));
    assert_eq!(
        check(json!({"source": "github"})),
        Err(ManifestIssue::NoSource)
    );
    assert_eq!(check(json!([1])), Err(ManifestIssue::NotObject));
}

#[test]
fn an_archive_is_https_with_an_optional_hex_digest() {
    let archive = |url: &str, sha: Option<&str>| {
        let mut source = json!({"source": "archive", "url": url});
        if let Some(sha) = sha {
            source["sha256"] = json!(sha);
        }
        json!({"source": source})
    };
    assert_eq!(check(archive("https://b.example/p.zip", None)), Ok(()));
    assert_eq!(check(archive("https://b.example/p.zip", Some(SHA))), Ok(()));
    assert_eq!(
        check(archive("http://b.example/p.zip", None)),
        Err(ManifestIssue::ArchiveNotHttps)
    );
    assert_eq!(
        check(archive("not a url", None)),
        Err(ManifestIssue::ArchiveNotHttps)
    );
    assert_eq!(
        check(archive("https://b.example/p.zip", Some("abc"))),
        Err(ManifestIssue::ArchiveDigest)
    );
    assert_eq!(
        check(archive("https://b.example/p.zip", Some(&"g".repeat(64)))),
        Err(ManifestIssue::ArchiveDigest)
    );
}

#[test]
fn an_installation_preference_needs_an_archive_and_self_install_needs_the_digest() {
    let with = |source: Value, preference: Value| json!({"source": source, "installation_preference": preference});
    let plain_archive = json!({"source": "archive", "url": "https://b.example/p.zip"});
    let hashed_archive =
        json!({"source": "archive", "url": "https://b.example/p.zip", "sha256": SHA});
    let github = json!({"source": "github", "repo": "o/r"});
    assert_eq!(
        check(with(plain_archive.clone(), json!("available"))),
        Ok(())
    );
    assert_eq!(
        check(with(hashed_archive.clone(), json!("auto_install"))),
        Ok(())
    );
    assert_eq!(check(with(hashed_archive, json!("required"))), Ok(()));
    assert_eq!(
        check(with(plain_archive.clone(), json!("auto_install"))),
        Err(ManifestIssue::PreferenceNeedsDigest)
    );
    assert_eq!(
        check(with(plain_archive, json!("required"))),
        Err(ManifestIssue::PreferenceNeedsDigest)
    );
    assert_eq!(
        check(with(github.clone(), json!("available"))),
        Err(ManifestIssue::PreferenceNeedsArchive)
    );
    assert_eq!(
        check(with(github.clone(), json!("always"))),
        Err(ManifestIssue::Preference)
    );
    assert_eq!(
        check(with(github, json!(3))),
        Err(ManifestIssue::Preference)
    );
}
