use std::borrow::Cow;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use ::xtask::deps::{CrateGraph, Violation, cargo_metadata, check as check_deps};
use ::xtask::license_keys::{
    LicenseKeysError, SignArgs, Verified, check, check_key_tables, check_server_closure, sign,
    verify,
};
use jiff::Timestamp;
use litellm_domain::license::document::{KeyPurpose, LICENSE_FORMAT};
use litellm_infra_license::{Ed25519Verifier, KeySetError, TrustedKey, TrustedKeys};
use litellm_license_signer::{Ed25519Signer, Pkcs11Signer, SignError, sign_license, sign_srl};
use litellm_ports::license::{LicenseRejection, LicenseVerifier};
use litellm_test_suite::license_keys::{TestKey, TestKeys, TestSigner};
use litellm_test_suite::{dist_dir, live, workspace_root};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

const LICENSE_ID: &str = "01JGZ0000000000000000000AB";

fn keys() -> TestKeys {
    TestKeys::load().unwrap()
}

fn license_payload(issued_at: &str, limits: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "license_id": LICENSE_ID,
        "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
        "issued_at": issued_at,
        "not_before": "2026-01-01T00:00:00Z",
        "expires_at": "2026-12-01T00:00:00Z",
        "features": ["scim"],
        "limits": limits,
    }))
    .unwrap()
}

fn srl_payload(issued_at: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "srl_id": "srl-9",
        "sequence": 9,
        "issued_at": issued_at,
        "revoked": [{"license_id": LICENSE_ID, "revoked_at": "2026-03-01T00:00:00Z", "reason": "test"}],
    }))
    .unwrap()
}

/// Counts signing operations so tests can prove invalid input never reaches the key.
struct Counting<S> {
    inner: S,
    calls: Cell<u32>,
}

impl<S: Ed25519Signer> Counting<S> {
    fn new(inner: S) -> Counting<S> {
        Counting {
            inner,
            calls: Cell::new(0),
        }
    }
}

impl<S: Ed25519Signer> Ed25519Signer for Counting<S> {
    fn key_id(&self) -> &str {
        self.inner.key_id()
    }
    fn purpose(&self) -> KeyPurpose {
        self.inner.purpose()
    }
    fn public_key(&self) -> [u8; 32] {
        self.inner.public_key()
    }
    fn sign(&self, message: &[u8]) -> Result<[u8; 64], SignError> {
        self.calls.set(self.calls.get() + 1);
        self.inner.sign(message)
    }
}

/// A signer whose device returns a corrupted signature.
struct Corrupting(TestSigner);

impl Ed25519Signer for Corrupting {
    fn key_id(&self) -> &str {
        self.0.key_id()
    }
    fn purpose(&self) -> KeyPurpose {
        self.0.purpose()
    }
    fn public_key(&self) -> [u8; 32] {
        self.0.public_key()
    }
    fn sign(&self, message: &[u8]) -> Result<[u8; 64], SignError> {
        let mut signature = self.0.sign(message)?;
        signature[0] ^= 0x01;
        Ok(signature)
    }
}

fn signer(keys: &TestKeys, key_id: &str) -> (TestSigner, TrustedKey) {
    let key: &TestKey = keys.key(key_id).unwrap();
    (key.signer(), key.trusted_key())
}

#[test]
fn signed_license_and_srl_verify_through_the_task_10_verifier() {
    let keys = keys();
    let verifier = Ed25519Verifier::new(keys.trusted().unwrap());

    let (lic, lic_key) = signer(&keys, "lic-test-a");
    let payload = license_payload("2026-01-02T00:00:00Z", json!({"max_users": 10}));
    let envelope = sign_license(&payload, &lic, &lic_key).unwrap();
    let verified = verifier.verify_license(&envelope).unwrap();
    assert_eq!(verified.key_id, "lic-test-a");
    assert_eq!(verified.parsed.license_id.to_string(), LICENSE_ID);
    assert_eq!(verified.parsed.limits.max_users, Some(10));

    let (srl, srl_key) = signer(&keys, "srl-test-a");
    let envelope = sign_srl(&srl_payload("2026-01-02T00:00:00Z"), &srl, &srl_key).unwrap();
    let verified = verifier.verify_srl(&envelope).unwrap();
    assert_eq!(verified.key_id, "srl-test-a");
    assert_eq!(verified.parsed.sequence, 9);
    assert_eq!(
        verifier.verify_license(&envelope),
        Err(LicenseRejection::WrongPurpose)
    );
}

#[test]
fn signer_refuses_a_document_of_the_other_purpose_without_signing() {
    let keys = keys();
    let (srl, srl_key) = signer(&keys, "srl-test-a");
    let srl = Counting::new(srl);
    let payload = license_payload("2026-01-02T00:00:00Z", json!({}));
    assert!(matches!(
        sign_license(&payload, &srl, &srl_key),
        Err(SignError::WrongPurpose {
            signer: KeyPurpose::Srl,
            declared: KeyPurpose::Srl,
            document: KeyPurpose::License
        })
    ));

    let (lic, lic_key) = signer(&keys, "lic-test-a");
    let lic = Counting::new(lic);
    assert!(matches!(
        sign_srl(&srl_payload("2026-01-02T00:00:00Z"), &lic, &lic_key),
        Err(SignError::WrongPurpose {
            signer: KeyPurpose::License,
            declared: KeyPurpose::License,
            document: KeyPurpose::Srl
        })
    ));
    assert_eq!((srl.calls.get(), lic.calls.get()), (0, 0));
}

#[test]
fn declared_key_of_the_other_purpose_is_refused_before_signing() {
    let keys = keys();
    let (srl_key_signer, srl_key) = signer(&keys, "srl-test-a");
    let lying = Counting::new(TestSigner {
        purpose: KeyPurpose::License,
        ..srl_key_signer
    });
    let payload = license_payload("2026-01-02T00:00:00Z", json!({}));
    assert!(matches!(
        sign_license(&payload, &lying, &srl_key),
        Err(SignError::WrongPurpose {
            signer: KeyPurpose::License,
            declared: KeyPurpose::Srl,
            document: KeyPurpose::License
        })
    ));
    assert_eq!(lying.calls.get(), 0);
}

#[test]
fn self_check_rejects_a_wrong_signature() {
    let keys = keys();
    let (lic, lic_key) = signer(&keys, "lic-test-a");
    let payload = license_payload("2026-01-02T00:00:00Z", json!({}));
    assert!(matches!(
        sign_license(&payload, &Corrupting(lic), &lic_key),
        Err(SignError::SelfCheck(_))
    ));
}

#[test]
fn self_check_enforces_the_half_open_signing_window() {
    let keys = keys();
    let (lic, lic_key) = signer(&keys, "lic-test-b");
    let inside = license_payload("2026-12-31T23:59:59Z", json!({}));
    assert!(sign_license(&inside, &lic, &lic_key).is_ok());
    let at_until = license_payload("2027-01-01T00:00:00Z", json!({}));
    assert!(matches!(
        sign_license(&at_until, &lic, &lic_key),
        Err(SignError::SelfCheck(_))
    ));
    let before_from = license_payload("2025-12-31T23:59:59Z", json!({}));
    assert!(matches!(
        sign_license(&before_from, &lic, &lic_key),
        Err(SignError::SelfCheck(_))
    ));
}

#[test]
fn signer_key_must_match_the_declared_key_before_signing() {
    let keys = keys();
    let (lic_a, _) = signer(&keys, "lic-test-a");
    let (_, key_b) = signer(&keys, "lic-test-b");
    let lic_a = Counting::new(lic_a);
    let payload = license_payload("2026-01-02T00:00:00Z", json!({}));
    assert!(matches!(
        sign_license(&payload, &lic_a, &key_b),
        Err(SignError::KeyMismatch)
    ));
    assert_eq!(lic_a.calls.get(), 0);
}

#[test]
fn null_limits_and_invalid_payloads_are_refused_before_signing() {
    let keys = keys();
    let (lic, lic_key) = signer(&keys, "lic-test-a");
    let lic = Counting::new(lic);
    let null_limit = license_payload("2026-01-02T00:00:00Z", json!({"max_teams": null}));
    assert!(matches!(
        sign_license(&null_limit, &lic, &lic_key),
        Err(SignError::NullLimit(name)) if name == "max_teams"
    ));
    assert!(matches!(
        sign_license(b"{\"license_id\": 1}", &lic, &lic_key),
        Err(SignError::Payload(_))
    ));
    let (srl, srl_key) = signer(&keys, "srl-test-a");
    assert!(matches!(
        sign_srl(b"[]", &Counting::new(srl), &srl_key),
        Err(SignError::Payload(_))
    ));
    assert_eq!(lic.calls.get(), 0);
}

#[test]
fn invalid_declared_key_is_refused() {
    let keys = keys();
    let (lic, lic_key) = signer(&keys, "lic-test-a");
    let empty_window = TrustedKey {
        window_until: Some(lic_key.window_from),
        ..lic_key
    };
    assert!(matches!(
        sign_license(
            &license_payload("2026-01-02T00:00:00Z", json!({})),
            &lic,
            &empty_window
        ),
        Err(SignError::InvalidKey(KeySetError::EmptyWindow(_)))
    ));
}

#[test]
fn pkcs11_errors_never_contain_the_pin() {
    let pin = "pin-7d1e-never-printed";
    let dir = dist_dir("license_pkcs11_pin").unwrap();
    let err = Pkcs11Signer::open(
        &dir.join("missing-module.so"),
        "token",
        SecretValue::new(pin),
        "key",
        "lic-hsm".to_owned(),
        KeyPurpose::License,
    )
    .unwrap_err();
    assert!(matches!(err, SignError::Device(_)), "{err:?}");
    assert!(!err.to_string().contains(pin));
    assert!(!format!("{err:?}").contains(pin));
}

fn sign_flags(extra: &[&str]) -> Vec<String> {
    [
        "--payload",
        "p.json",
        "--module",
        "m.so",
        "--token",
        "tok",
        "--key",
        "kl",
        "--key-id",
        "lic-1",
        "--out",
        "o.json",
    ]
    .iter()
    .chain(extra)
    .map(|s| (*s).to_owned())
    .collect()
}

#[test]
fn sign_cli_accepts_no_pin_argument() {
    let args = SignArgs::parse(&sign_flags(&[])).unwrap();
    assert_eq!(args.key_id, "lic-1");
    assert_eq!(args.keys, None);
    let with_keys = SignArgs::parse(&sign_flags(&["--keys", "k.toml"])).unwrap();
    assert_eq!(with_keys.keys, Some(PathBuf::from("k.toml")));

    let secret = "pin-0451-from-argv";
    for flag in ["--pin", "--pin-env", "-p"] {
        let err = SignArgs::parse(&sign_flags(&[flag, secret])).unwrap_err();
        assert!(matches!(err, LicenseKeysError::Usage(_)), "{flag}: {err:?}");
        assert!(!err.to_string().contains(secret), "{flag}: {err}");
    }
    assert!(matches!(
        SignArgs::parse(&sign_flags(&[])[2..]),
        Err(LicenseKeysError::Usage(_))
    ));
}

fn manifest_entry(key_id: &str, purpose: &str, key: &TestKey) -> String {
    format!(
        "[[key]]\nkey_id = \"{key_id}\"\npurpose = \"{purpose}\"\npublic_key = \"{}\"\nwindow_from = \"{}\"\n",
        hex::encode(key.signing_key.verifying_key().to_bytes()),
        key.window_from
    )
}

#[test]
fn verify_cli_checks_an_envelope_against_a_key_manifest() {
    let keys = keys();
    let dir = dist_dir("license_verify_cli").unwrap();
    let manifest = dir.join("keys.toml");
    std::fs::write(
        &manifest,
        manifest_entry("lic-test-a", "license", keys.key("lic-test-a").unwrap()),
    )
    .unwrap();
    let (lic, lic_key) = signer(&keys, "lic-test-a");
    let envelope = sign_license(
        &license_payload("2026-01-02T00:00:00Z", json!({})),
        &lic,
        &lic_key,
    )
    .unwrap();
    let path = dir.join("license.json");
    std::fs::write(&path, &envelope).unwrap();
    assert_eq!(
        verify(&path, &manifest).unwrap(),
        Verified {
            purpose: KeyPurpose::License,
            key_id: "lic-test-a".to_owned()
        }
    );

    let signed = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-a",
            &license_payload("2026-01-03T00:00:00Z", json!({})),
        )
        .unwrap();
    let mut tampered = signed;
    let at = tampered.len() - 5;
    tampered[at] = if tampered[at] == b'A' { b'B' } else { b'A' };
    std::fs::write(&path, &tampered).unwrap();
    assert!(matches!(
        verify(&path, &manifest),
        Err(LicenseKeysError::Rejected(_))
    ));
}

#[test]
fn check_passes_on_clean_tree() {
    check(&workspace_root()).unwrap();
}

/// A minimal tree with the real key manifest and test-key fixture, under `dist/test_suite/<case>`.
fn minimal_tree(case: &str, manifest: &str) -> PathBuf {
    let root = dist_dir(case).unwrap();
    let fixture = Path::new("tests/test_suite/fixtures/license/test_keys.toml");
    std::fs::create_dir_all(root.join(fixture).parent().unwrap()).unwrap();
    std::fs::copy(workspace_root().join(fixture), root.join(fixture)).unwrap();
    std::fs::create_dir_all(root.join("config/license")).unwrap();
    std::fs::write(root.join("config/license/production-keys.toml"), manifest).unwrap();
    std::fs::create_dir_all(root.join("crates/x/src")).unwrap();
    std::fs::write(root.join("crates/x/src/lib.rs"), "pub fn clean() {}\n").unwrap();
    root
}

fn real_manifest() -> String {
    std::fs::read_to_string(workspace_root().join("config/license/production-keys.toml")).unwrap()
}

#[rstest::rstest]
#[case::public_key_in_crates("crates/x/src/keys.rs", "public")]
#[case::seed_in_xtask("xtask/src/leak.rs", "seed")]
#[case::uppercase_public_key("crates/x/data/keys.json", "upper")]
#[case::fixture_path_reference("xtask/src/load.rs", "path")]
fn check_fails_when_test_key_leaks_into_crates(#[case] file: &str, #[case] what: &str) {
    let keys = keys();
    let key = keys.key("srl-test-a").unwrap();
    let public = hex::encode(key.signing_key.verifying_key().to_bytes());
    let needle = match what {
        "public" => public,
        "upper" => public.to_uppercase(),
        "seed" => hex::encode(key.signing_key.to_bytes()),
        _ => "tests/test_suite/fixtures/license/test_keys.toml".to_owned(),
    };
    let root = minimal_tree(&format!("license_leak_{what}"), &real_manifest());
    check(&root).unwrap();

    std::fs::create_dir_all(root.join(file).parent().unwrap()).unwrap();
    std::fs::write(root.join(file), format!("const K: &str = \"{needle}\";\n")).unwrap();
    match check(&root) {
        Err(LicenseKeysError::TestKeyInProductionTree { path }) => {
            assert!(path.ends_with(file), "{}", path.display());
        }
        other => panic!("expected TestKeyInProductionTree, got {other:?}"),
    }
}

/// A key that is not in the test fixture, standing in for a production key.
fn release_key(key_id: &'static str, purpose: KeyPurpose) -> TrustedKey {
    TrustedKey {
        key_id: Cow::Borrowed(key_id),
        purpose,
        public_key: ed25519_dalek::SigningKey::from_bytes(&[0x5a; 32])
            .verifying_key()
            .to_bytes(),
        window_from: Timestamp::from_str("2027-01-01T00:00:00Z").unwrap(),
        window_until: Some(Timestamp::from_str("2028-01-01T00:00:00Z").unwrap()),
    }
}

fn toml_entry(key: &TrustedKey) -> String {
    let purpose = match key.purpose {
        KeyPurpose::License => "license",
        KeyPurpose::Srl => "srl",
    };
    let until = key
        .window_until
        .map(|until| format!("window_until = \"{until}\"\n"))
        .unwrap_or_default();
    format!(
        "[[key]]\nkey_id = \"{}\"\npurpose = \"{purpose}\"\npublic_key = \"{}\"\nwindow_from = \"{}\"\n{until}",
        key.key_id,
        hex::encode(key.public_key),
        key.window_from
    )
}

fn embedded(keys: &[TrustedKey]) -> Result<TrustedKeys, KeySetError> {
    TrustedKeys::try_from_table(keys, &[])
}

#[test]
fn check_fails_when_manifest_entries_differ_from_embedded_keys() {
    let shipped = release_key("lic-prod-1", KeyPurpose::License);
    let root = minimal_tree("license_entries_equal", &toml_entry(&shipped));
    check_key_tables(&root, embedded(std::slice::from_ref(&shipped))).unwrap();
    match check(&root) {
        Err(LicenseKeysError::EntryMismatch {
            embedded_only,
            manifest_only,
        }) => {
            assert!(embedded_only.is_empty());
            assert_eq!(manifest_only, vec!["lic-prod-1".to_owned()]);
        }
        other => panic!("expected EntryMismatch, got {other:?}"),
    }
}

#[rstest::rstest]
#[case::test_key_next_to_its_duplicate("duplicate")]
#[case::empty_window("window")]
fn invalid_embedded_table_fails_the_check_instead_of_degrading_to_empty(#[case] kind: &str) {
    let keys = keys();
    let test_key = keys.key("lic-test-a").unwrap().trusted_key();
    let table = match kind {
        "duplicate" => vec![
            test_key.clone(),
            TrustedKey {
                key_id: Cow::Borrowed("lic-prod-1"),
                ..test_key
            },
        ],
        _ => {
            let shipped = release_key("lic-prod-1", KeyPurpose::License);
            vec![TrustedKey {
                window_until: Some(shipped.window_from),
                ..shipped
            }]
        }
    };
    assert_eq!(TrustedKeys::from_table(&table, &[]).entries().count(), 0);
    let root = minimal_tree(&format!("license_invalid_table_{kind}"), &real_manifest());
    let expected = TrustedKeys::try_from_table(&table, &[]).unwrap_err();
    match check_key_tables(&root, embedded(&table)) {
        Err(LicenseKeysError::EmbeddedTable(found)) => assert_eq!(found, expected),
        other => panic!("expected EmbeddedTable, got {other:?}"),
    }
}

#[rstest::rstest]
#[case::key_id("id")]
#[case::purpose("purpose")]
#[case::window_from("from")]
#[case::window_until("until")]
fn same_public_key_with_a_different_entry_fails_the_check(#[case] field: &str) {
    let shipped = release_key("lic-prod-1", KeyPurpose::License);
    let listed = match field {
        "id" => TrustedKey {
            key_id: Cow::Borrowed("lic-prod-9"),
            ..shipped.clone()
        },
        "purpose" => TrustedKey {
            purpose: KeyPurpose::Srl,
            ..shipped.clone()
        },
        "from" => TrustedKey {
            window_from: Timestamp::from_str("2026-12-31T00:00:00Z").unwrap(),
            ..shipped.clone()
        },
        _ => TrustedKey {
            window_until: None,
            ..shipped.clone()
        },
    };
    let root = minimal_tree(&format!("license_entry_{field}"), &toml_entry(&listed));
    match check_key_tables(&root, embedded(&[shipped])) {
        Err(LicenseKeysError::EntryMismatch {
            embedded_only,
            manifest_only,
        }) => {
            assert_eq!(embedded_only, vec!["lic-prod-1".to_owned()]);
            assert_eq!(manifest_only, vec![listed.key_id.into_owned()]);
        }
        other => panic!("expected EntryMismatch, got {other:?}"),
    }
}

#[test]
fn test_key_written_as_a_byte_array_into_a_key_table_fails_the_check() {
    let keys = keys();
    let test_key = keys.key("lic-test-a").unwrap().trusted_key();
    let root = minimal_tree("license_byte_array", &toml_entry(&test_key));
    std::fs::write(
        root.join("crates/x/src/keys.rs"),
        format!(
            "const EMBEDDED: &[[u8; 32]] = &[{:?}];\n",
            test_key.public_key
        ),
    )
    .unwrap();
    let fingerprint = embedded(std::slice::from_ref(&test_key))
        .unwrap()
        .fingerprints()
        .into_iter()
        .next()
        .unwrap();

    for (table, embedded_keys, manifest) in [
        ("embedded", vec![test_key.clone()], toml_entry(&test_key)),
        ("embedded", vec![test_key.clone()], String::new()),
        ("manifest", vec![], toml_entry(&test_key)),
    ] {
        std::fs::write(root.join("config/license/production-keys.toml"), &manifest).unwrap();
        match check_key_tables(&root, embedded(&embedded_keys)) {
            Err(LicenseKeysError::TestKeyInKeySet {
                table: found,
                fingerprint: hit,
            }) => assert_eq!((found, hit.as_str()), (table, fingerprint.as_str())),
            other => panic!("expected TestKeyInKeySet in {table}, got {other:?}"),
        }
    }
    assert!(matches!(
        check(&root),
        Err(LicenseKeysError::TestKeyInKeySet {
            table: "manifest",
            ..
        })
    ));
}

#[test]
fn sign_refuses_a_key_the_release_does_not_embed_before_opening_the_token() {
    let dir = dist_dir("license_sign_not_embedded").unwrap();
    let manifest = dir.join("keys.toml");
    std::fs::write(
        &manifest,
        toml_entry(&release_key("lic-prod-1", KeyPurpose::License)),
    )
    .unwrap();
    let args = |key_id: &str| SignArgs {
        payload: dir.join("missing-payload.json"),
        module: dir.join("missing-module.so"),
        token: "tok".to_owned(),
        key_label: "kl".to_owned(),
        key_id: key_id.to_owned(),
        out: dir.join("out.json"),
        keys: Some(manifest.clone()),
    };
    let pin = || SecretValue::new("pin-unused");
    assert!(matches!(
        sign(&workspace_root(), &args("lic-prod-1"), KeyPurpose::License, pin()),
        Err(LicenseKeysError::NotEmbedded(id)) if id == "lic-prod-1"
    ));
    assert!(matches!(
        sign(&workspace_root(), &args("lic-prod-2"), KeyPurpose::License, pin()),
        Err(LicenseKeysError::UnknownKey(id)) if id == "lic-prod-2"
    ));
    assert!(!dir.join("out.json").exists());
}

#[rstest::rstest]
#[case::same_key_two_ids("lic-prod-2", "license")]
#[case::same_key_two_purposes("srl-prod-1", "srl")]
fn check_fails_on_a_duplicate_manifest_key(#[case] second_id: &str, #[case] purpose: &str) {
    let keys = keys();
    let key = keys.key("lic-test-b").unwrap();
    let manifest = format!(
        "{}\n{}",
        manifest_entry("lic-prod-1", "license", key),
        manifest_entry(second_id, purpose, key)
    );
    let root = minimal_tree(&format!("license_duplicate_{purpose}"), &manifest);
    assert!(matches!(
        check(&root),
        Err(LicenseKeysError::KeySet(KeySetError::DuplicatePublicKey(id))) if id == second_id
    ));
}

#[test]
fn production_manifest_starts_empty_with_format_comments() {
    let text = real_manifest();
    assert!(
        text.lines()
            .any(|l| l.starts_with("# ") && l.contains("public_key"))
    );
    assert!(
        text.lines()
            .all(|l| l.trim().is_empty() || l.starts_with('#'))
    );
}

#[test]
fn server_closure_excludes_signer() {
    let graph = CrateGraph::from_metadata(&cargo_metadata(&workspace_root()).unwrap()).unwrap();
    let closure = graph.closure("litellm-server");
    assert!(closure.contains("litellm-domain"));
    assert!(!closure.contains("litellm-license-signer"));
    check_server_closure(&graph).unwrap();

    let leaking = CrateGraph::from_edges(
        &[],
        &[
            ("litellm-server", "litellm-app"),
            ("litellm-app", "litellm-infra-license"),
            ("litellm-infra-license", "litellm-license-signer"),
        ],
    );
    assert!(matches!(
        check_server_closure(&leaking),
        Err(LicenseKeysError::SignerInServerClosure)
    ));
}

fn forbidden(from: &str, to: &str) -> Violation {
    Violation::Forbidden {
        from: from.into(),
        to: to.into(),
    }
}

#[rstest::rstest]
#[case("litellm-server")]
#[case("litellm-app")]
#[case("litellm-api-http")]
#[case("litellm-domain")]
#[case("litellm-ports")]
#[case("litellm-infra-license")]
#[case("litellm-infra-postgres")]
fn runtime_crates_must_not_depend_on_the_signer(#[case] runtime: &str) {
    let g = CrateGraph::from_edges(&[], &[(runtime, "litellm-license-signer")]);
    assert_eq!(
        check_deps(&g),
        vec![forbidden(runtime, "litellm-license-signer")]
    );
}

#[test]
fn signer_may_only_reach_util_domain_and_infra_license() {
    let allowed = CrateGraph::from_edges(
        &[],
        &[
            ("xtask", "litellm-license-signer"),
            ("litellm-test-suite", "litellm-license-signer"),
            ("litellm-license-signer", "litellm-util"),
            ("litellm-license-signer", "litellm-domain"),
            ("litellm-license-signer", "litellm-infra-license"),
        ],
    );
    assert_eq!(check_deps(&allowed), vec![]);
    let denied = CrateGraph::from_edges(
        &[],
        &[
            ("litellm-license-signer", "litellm-ports"),
            ("litellm-license-signer", "litellm-infra-http"),
        ],
    );
    assert_eq!(
        check_deps(&denied),
        vec![
            forbidden("litellm-license-signer", "litellm-infra-http"),
            forbidden("litellm-license-signer", "litellm-ports"),
        ]
    );
    let real = CrateGraph::from_metadata(&cargo_metadata(&workspace_root()).unwrap()).unwrap();
    assert_eq!(check_deps(&real), vec![]);
}

const PKCS11_VARS: [&str; 4] = [
    "LITELLM_TEST_PKCS11_MODULE",
    "LITELLM_TEST_PKCS11_TOKEN_LABEL",
    "LITELLM_TEST_PKCS11_PIN",
    "LITELLM_TEST_PKCS11_KEY_LABEL",
];

fn open_token(
    env: &std::collections::BTreeMap<String, String>,
    purpose: KeyPurpose,
) -> Pkcs11Signer {
    Pkcs11Signer::open(
        Path::new(&env["LITELLM_TEST_PKCS11_MODULE"]),
        &env["LITELLM_TEST_PKCS11_TOKEN_LABEL"],
        SecretValue::new(env["LITELLM_TEST_PKCS11_PIN"].clone()),
        &env["LITELLM_TEST_PKCS11_KEY_LABEL"],
        "hsm-live".to_owned(),
        purpose,
    )
    .unwrap()
}

fn token_key(signer: &Pkcs11Signer, purpose: KeyPurpose) -> TrustedKey {
    TrustedKey {
        key_id: Cow::Borrowed("hsm-live"),
        purpose,
        public_key: signer.public_key(),
        window_from: Timestamp::from_str("2020-01-01T00:00:00Z").unwrap(),
        window_until: None,
    }
}

#[test]
fn pkcs11_sign_roundtrip() {
    let Some(env) = live::require("xtask::license::pkcs11_sign_roundtrip", &PKCS11_VARS).unwrap()
    else {
        return;
    };
    let lic = open_token(&env, KeyPurpose::License);
    let lic_key = token_key(&lic, KeyPurpose::License);
    let envelope = sign_license(
        &license_payload("2026-01-02T00:00:00Z", json!({"max_orgs": 3})),
        &lic,
        &lic_key,
    )
    .unwrap();
    let verifier = Ed25519Verifier::new(TrustedKeys::new(vec![lic_key.clone()], vec![]).unwrap());
    assert_eq!(
        verifier.verify_license(&envelope).unwrap().key_id,
        "hsm-live"
    );

    let srl = open_token(&env, KeyPurpose::Srl);
    let srl_key = token_key(&srl, KeyPurpose::Srl);
    let envelope = sign_srl(&srl_payload("2026-01-02T00:00:00Z"), &srl, &srl_key).unwrap();
    let verifier = Ed25519Verifier::new(TrustedKeys::new(vec![srl_key], vec![]).unwrap());
    assert_eq!(verifier.verify_srl(&envelope).unwrap().parsed.sequence, 9);

    assert!(matches!(
        sign_license(
            &license_payload("2026-01-02T00:00:00Z", json!({})),
            &srl,
            &lic_key
        ),
        Err(SignError::WrongPurpose { .. })
    ));
}
