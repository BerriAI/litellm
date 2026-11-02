use std::borrow::Cow;
use std::str::FromStr;

use ed25519_dalek::{Signer, VerifyingKey};
use jiff::Timestamp;
use litellm_domain::ids::LicenseId;
use litellm_domain::license::document::{
    DocError, KeyPurpose, LICENSE_FORMAT, SRL_FORMAT, signing_input,
};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_license::{Ed25519Verifier, KeySetError, TrustedKey, TrustedKeys};
use litellm_ports::license::{LicenseRejection, LicenseVerifier};
use litellm_test_suite::license_keys::{TestKeys, envelope_json};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const LICENSE_ID: &str = "01JGZ0000000000000000000AA";

/// The Ed25519 group order ℓ, little-endian.
const GROUP_ORDER: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10,
];

fn at(s: &str) -> Timestamp {
    Timestamp::from_str(s).unwrap()
}

fn keys() -> TestKeys {
    TestKeys::load().unwrap()
}

fn verifier(keys: &TestKeys) -> Ed25519Verifier {
    Ed25519Verifier::new(keys.trusted().unwrap())
}

fn license_payload(issued_at: &str, extra: Value) -> Vec<u8> {
    let Value::Object(mut base) = json!({
        "license_id": LICENSE_ID,
        "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
        "issued_at": issued_at,
        "not_before": "2026-01-01T00:00:00Z",
        "expires_at": "2026-12-01T00:00:00Z",
        "features": ["scim"],
    }) else {
        panic!("expected a json object")
    };
    let Value::Object(extra) = extra else {
        panic!("expected a json object")
    };
    base.extend(extra);
    serde_json::to_vec(&Value::Object(base)).unwrap()
}

fn srl_payload(issued_at: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "srl_id": "srl-1",
        "sequence": 7,
        "issued_at": issued_at,
        "revoked": [{"license_id": LICENSE_ID, "revoked_at": "2026-03-01T00:00:00Z", "reason": "test"}],
    }))
    .unwrap()
}

fn raw_signed(keys: &TestKeys, key_id: &str, message: &[u8]) -> [u8; 64] {
    keys.signing_key(key_id).unwrap().sign(message).to_bytes()
}

#[test]
fn valid_license_verifies_and_parses() {
    let keys = keys();
    let v = verifier(&keys);
    let payload = license_payload("2026-01-01T00:00:00Z", json!({}));
    let envelope = keys
        .sign_envelope(LICENSE_FORMAT, "lic-test-a", &payload)
        .unwrap();

    let ok = v.verify_license(&envelope).unwrap();
    assert_eq!(ok.key_id, "lic-test-a");
    assert_eq!(
        ok.parsed.license_id,
        LicenseId::from_str(LICENSE_ID).unwrap()
    );
    assert_eq!(ok.parsed.licensee_name, "Example Licensee");
    assert_eq!(ok.parsed.issued_at, at("2026-01-01T00:00:00Z"));
    assert!(ok.parsed.features.contains(FeatureId::Scim));
    assert_eq!(
        ok.envelope_sha256,
        <[u8; 32]>::from(Sha256::digest(&envelope))
    );

    let mut reformatted = b" ".to_vec();
    reformatted.extend_from_slice(&envelope);
    let again = v.verify_license(&reformatted).unwrap();
    assert_eq!(
        again.envelope_sha256,
        <[u8; 32]>::from(Sha256::digest(&reformatted))
    );
    assert_ne!(again.envelope_sha256, ok.envelope_sha256);

    let srl = keys
        .sign_envelope(
            SRL_FORMAT,
            "srl-test-a",
            &srl_payload("2026-03-02T00:00:00Z"),
        )
        .unwrap();
    let srl = v.verify_srl(&srl).unwrap();
    assert_eq!(srl.key_id, "srl-test-a");
    assert_eq!(srl.parsed.sequence, 7);
    assert_eq!(srl.parsed.revoked.len(), 1);
}

#[test]
fn any_tampered_byte_is_rejected() {
    let keys = keys();
    let v = verifier(&keys);
    let payload = license_payload("2026-01-01T00:00:00Z", json!({}));
    let signature = raw_signed(
        &keys,
        "lic-test-a",
        &signing_input(LICENSE_FORMAT, &payload),
    );
    let envelope = |p: &[u8], s: &[u8]| envelope_json(LICENSE_FORMAT, "lic-test-a", p, s);
    assert!(v.verify_license(&envelope(&payload, &signature)).is_ok());

    for i in 0..payload.len() {
        let mut p = payload.clone();
        p[i] ^= 0x01;
        assert_eq!(
            v.verify_license(&envelope(&p, &signature)),
            Err(LicenseRejection::BadSignature),
            "payload byte {i}"
        );
    }
    for i in 0..signature.len() {
        let mut s = signature;
        s[i] ^= 0x01;
        assert_eq!(
            v.verify_license(&envelope(&payload, &s)),
            Err(LicenseRejection::BadSignature),
            "signature byte {i}"
        );
    }

    let format_and_separator_variants: [Vec<u8>; 5] = [
        [b"litellm-rs-licensf/1\0".as_slice(), &payload].concat(),
        [b"Litellm-rs-license/1\0".as_slice(), &payload].concat(),
        [b"litellm-rs-license/1\x01".as_slice(), &payload].concat(),
        [b"litellm-rs-license/1".as_slice(), &payload].concat(),
        [b"litellm-rs-license/1\0\0".as_slice(), &payload].concat(),
    ];
    for (i, message) in format_and_separator_variants.iter().enumerate() {
        let s = raw_signed(&keys, "lic-test-a", message);
        assert_eq!(
            v.verify_license(&envelope(&payload, &s)),
            Err(LicenseRejection::BadSignature),
            "signing-input variant {i}"
        );
    }
}

#[test]
fn malformed_envelopes_are_rejected_before_key_lookup() {
    let keys = keys();
    let v = verifier(&keys);
    let payload = license_payload("2026-01-01T00:00:00Z", json!({}));
    let signature = raw_signed(
        &keys,
        "lic-test-a",
        &signing_input(LICENSE_FORMAT, &payload),
    );
    for len in [63usize, 65] {
        let mut s = signature.to_vec();
        s.resize(len, 0);
        assert_eq!(
            v.verify_license(&envelope_json(LICENSE_FORMAT, "lic-test-a", &payload, &s)),
            Err(LicenseRejection::Envelope(DocError::BadSignatureLength)),
            "{len}"
        );
    }
    assert_eq!(
        v.verify_license(&envelope_json(
            "litellm-rs-license/2",
            "nope",
            &payload,
            &signature
        )),
        Err(LicenseRejection::Envelope(DocError::Format))
    );
}

#[test]
fn unknown_or_revoked_key_rejected() {
    let keys = keys();
    let v = verifier(&keys);
    let payload = license_payload("2026-01-01T00:00:00Z", json!({}));

    let by_a = raw_signed(
        &keys,
        "lic-test-a",
        &signing_input(LICENSE_FORMAT, &payload),
    );
    assert_eq!(
        v.verify_license(&envelope_json(LICENSE_FORMAT, "nope", &payload, &by_a)),
        Err(LicenseRejection::UnknownKey)
    );

    let revoked = keys
        .sign_envelope(LICENSE_FORMAT, "lic-test-revoked", &payload)
        .unwrap();
    assert_eq!(
        v.verify_license(&revoked),
        Err(LicenseRejection::RevokedKey)
    );
    let unrevoked = TrustedKeys::new(
        vec![keys.key("lic-test-revoked").unwrap().trusted_key()],
        vec![],
    )
    .unwrap();
    assert!(
        Ed25519Verifier::new(unrevoked)
            .verify_license(&revoked)
            .is_ok()
    );

    let revoked_only = TrustedKeys::new(vec![], vec!["lic-test-a".to_owned()]).unwrap();
    assert_eq!(
        Ed25519Verifier::new(revoked_only).verify_license(
            &keys
                .sign_envelope(LICENSE_FORMAT, "lic-test-a", &payload)
                .unwrap()
        ),
        Err(LicenseRejection::RevokedKey)
    );
}

#[test]
fn signing_window_enforced_after_signature() {
    let keys = keys();
    let v = verifier(&keys);
    let sign_b = |issued_at: &str, extra: Value| {
        keys.sign_envelope(
            LICENSE_FORMAT,
            "lic-test-b",
            &license_payload(issued_at, extra),
        )
        .unwrap()
    };
    for (issued_at, expected) in [
        (
            "2025-12-31T23:59:59Z",
            Err(LicenseRejection::OutsideSigningWindow),
        ),
        ("2026-01-01T00:00:00Z", Ok(())),
        ("2026-12-31T23:59:59Z", Ok(())),
        (
            "2027-01-01T00:00:00Z",
            Err(LicenseRejection::OutsideSigningWindow),
        ),
    ] {
        assert_eq!(
            v.verify_license(&sign_b(issued_at, json!({}))).map(|_| ()),
            expected,
            "{issued_at}"
        );
    }

    let open_ended = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-a",
            &license_payload("2099-01-01T00:00:00Z", json!({})),
        )
        .unwrap();
    assert!(v.verify_license(&open_ended).is_ok());
    let before_open = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-a",
            &license_payload("2019-12-31T23:59:59Z", json!({})),
        )
        .unwrap();
    assert_eq!(
        v.verify_license(&before_open),
        Err(LicenseRejection::OutsideSigningWindow)
    );

    let outside = license_payload("2025-12-31T23:59:59Z", json!({}));
    let mut bad = raw_signed(
        &keys,
        "lic-test-b",
        &signing_input(LICENSE_FORMAT, &outside),
    );
    bad[0] ^= 0x01;
    assert_eq!(
        v.verify_license(&envelope_json(LICENSE_FORMAT, "lic-test-b", &outside, &bad)),
        Err(LicenseRejection::BadSignature)
    );
    let garbage_sig = raw_signed(
        &keys,
        "lic-test-b",
        &signing_input(LICENSE_FORMAT, b"not json"),
    );
    assert!(matches!(
        v.verify_license(&envelope_json(
            LICENSE_FORMAT,
            "lic-test-b",
            b"not json",
            &garbage_sig
        )),
        Err(LicenseRejection::Payload(DocError::Json(_)))
    ));

    let srl_key = keys.key("srl-test-a").unwrap();
    let late_srl_window = TrustedKeys::new(
        vec![TrustedKey {
            window_from: at("2026-06-01T00:00:00Z"),
            ..srl_key.trusted_key()
        }],
        vec![],
    )
    .unwrap();
    let srl = keys
        .sign_envelope(
            SRL_FORMAT,
            "srl-test-a",
            &srl_payload("2026-05-31T23:59:59Z"),
        )
        .unwrap();
    assert_eq!(
        Ed25519Verifier::new(late_srl_window).verify_srl(&srl),
        Err(LicenseRejection::OutsideSigningWindow)
    );
}

#[test]
fn non_canonical_signature_rejected() {
    let keys = keys();
    let v = verifier(&keys);
    let payload = license_payload("2026-01-01T00:00:00Z", json!({}));
    let signature = raw_signed(
        &keys,
        "lic-test-a",
        &signing_input(LICENSE_FORMAT, &payload),
    );
    assert!(
        v.verify_license(&envelope_json(
            LICENSE_FORMAT,
            "lic-test-a",
            &payload,
            &signature
        ))
        .is_ok()
    );

    let mut shifted = signature;
    let mut carry = 0u16;
    for i in 0..32 {
        let sum = u16::from(signature[32 + i]) + u16::from(GROUP_ORDER[i]) + carry;
        shifted[32 + i] = (sum & 0xff) as u8;
        carry = sum >> 8;
    }
    assert_eq!(carry, 0);
    assert_ne!(shifted, signature);
    assert_eq!(
        v.verify_license(&envelope_json(
            LICENSE_FORMAT,
            "lic-test-a",
            &payload,
            &shifted
        )),
        Err(LicenseRejection::BadSignature)
    );
}

#[test]
fn cross_purpose_signatures_rejected() {
    let keys = keys();
    let v = verifier(&keys);
    let license = license_payload("2026-01-01T00:00:00Z", json!({}));
    let srl = srl_payload("2026-03-02T00:00:00Z");

    let srl_by_license_key = keys.sign_envelope(SRL_FORMAT, "lic-test-a", &srl).unwrap();
    assert_eq!(
        v.verify_srl(&srl_by_license_key),
        Err(LicenseRejection::WrongPurpose)
    );
    let license_by_srl_key = keys
        .sign_envelope(LICENSE_FORMAT, "srl-test-a", &license)
        .unwrap();
    assert_eq!(
        v.verify_license(&license_by_srl_key),
        Err(LicenseRejection::WrongPurpose)
    );

    let valid_license = keys
        .sign_envelope(LICENSE_FORMAT, "lic-test-a", &license)
        .unwrap();
    let valid_srl = keys.sign_envelope(SRL_FORMAT, "srl-test-a", &srl).unwrap();
    assert_eq!(
        v.verify_srl(&valid_license),
        Err(LicenseRejection::WrongPurpose)
    );
    assert_eq!(
        v.verify_license(&valid_srl),
        Err(LicenseRejection::WrongPurpose)
    );

    let srl_signed = raw_signed(&keys, "srl-test-a", &signing_input(SRL_FORMAT, &srl));
    assert!(
        v.verify_srl(&envelope_json(SRL_FORMAT, "srl-test-a", &srl, &srl_signed))
            .is_ok()
    );
    let license_prefixed = raw_signed(&keys, "srl-test-a", &signing_input(LICENSE_FORMAT, &srl));
    assert_eq!(
        v.verify_srl(&envelope_json(
            SRL_FORMAT,
            "srl-test-a",
            &srl,
            &license_prefixed
        )),
        Err(LicenseRejection::BadSignature)
    );
}

#[test]
fn unknown_critical_extension_rejects_whole_license() {
    let keys = keys();
    let v = verifier(&keys);
    let critical = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-a",
            &license_payload("2026-01-01T00:00:00Z", json!({"crit": ["x"], "x": true})),
        )
        .unwrap();
    assert_eq!(
        v.verify_license(&critical),
        Err(LicenseRejection::Payload(DocError::UnknownCritical(
            "x".to_owned()
        )))
    );

    let critical_outside_window = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-b",
            &license_payload("2025-01-01T00:00:00Z", json!({"crit": ["x"]})),
        )
        .unwrap();
    assert_eq!(
        v.verify_license(&critical_outside_window),
        Err(LicenseRejection::OutsideSigningWindow)
    );
}

#[test]
fn embedded_set_is_empty_in_p6() {
    let embedded = TrustedKeys::embedded();
    assert!(embedded.fingerprints().is_empty());
    let keys = keys();
    let envelope = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-a",
            &license_payload("2026-01-01T00:00:00Z", json!({})),
        )
        .unwrap();
    assert_eq!(
        Ed25519Verifier::new(embedded).verify_license(&envelope),
        Err(LicenseRejection::UnknownKey)
    );
}

#[test]
fn key_set_rejects_duplicates_and_empty_windows() {
    let keys = keys();
    let a = keys.key("lic-test-a").unwrap().trusted_key();
    assert_eq!(
        TrustedKeys::new(
            vec![
                a.clone(),
                TrustedKey {
                    purpose: KeyPurpose::Srl,
                    public_key: keys.key("srl-test-a").unwrap().trusted_key().public_key,
                    ..a.clone()
                }
            ],
            vec![]
        ),
        Err(KeySetError::DuplicateKeyId("lic-test-a".to_owned()))
    );
    assert_eq!(
        TrustedKeys::new(
            vec![TrustedKey {
                window_until: Some(a.window_from),
                ..a.clone()
            }],
            vec![]
        ),
        Err(KeySetError::EmptyWindow("lic-test-a".to_owned()))
    );

    let expected: std::collections::BTreeSet<String> =
        ["lic-test-a", "lic-test-b", "srl-test-a", "lic-test-revoked"]
            .into_iter()
            .map(|id| {
                let public = keys.signing_key(id).unwrap().verifying_key().to_bytes();
                hex::encode(Sha256::digest(public))
            })
            .collect();
    assert_eq!(expected.len(), 4);
    assert_eq!(keys.trusted().unwrap().fingerprints(), expected);
}

fn key_with(key_id: &'static str, purpose: KeyPurpose, public_key: [u8; 32]) -> TrustedKey {
    TrustedKey {
        key_id: Cow::Borrowed(key_id),
        purpose,
        public_key,
        window_from: at("2020-01-01T00:00:00Z"),
        window_until: None,
    }
}

fn identity_point() -> [u8; 32] {
    let mut point = [0u8; 32];
    point[0] = 1;
    point
}

fn undecodable_point() -> [u8; 32] {
    (2u8..=u8::MAX)
        .map(|b| {
            let mut bytes = [0u8; 32];
            bytes[0] = b;
            bytes
        })
        .find(|bytes| VerifyingKey::from_bytes(bytes).is_err())
        .unwrap()
}

#[test]
fn key_set_rejects_shared_public_keys() {
    let keys = keys();
    let lic = keys.key("lic-test-a").unwrap().trusted_key().public_key;
    for purpose in [KeyPurpose::License, KeyPurpose::Srl] {
        assert_eq!(
            TrustedKeys::new(
                vec![
                    key_with("first", KeyPurpose::License, lic),
                    key_with("second", purpose, lic),
                ],
                vec![]
            ),
            Err(KeySetError::DuplicatePublicKey("second".to_owned())),
            "{purpose:?}"
        );
    }
}

#[test]
fn key_set_rejects_invalid_and_small_order_public_keys() {
    for (name, public_key) in [("weak", identity_point()), ("garbage", undecodable_point())] {
        assert_eq!(
            TrustedKeys::new(
                vec![key_with(name, KeyPurpose::License, public_key)],
                vec![]
            ),
            Err(KeySetError::InvalidPublicKey(name.to_owned())),
            "{name}"
        );
    }
}

#[test]
fn bad_embedded_table_fails_closed_to_empty_set() {
    let keys = keys();
    let lic = keys.key("lic-test-a").unwrap().trusted_key();
    let srl = keys.key("srl-test-a").unwrap().trusted_key();
    let good = TrustedKeys::from_table(&[lic.clone(), srl.clone()], &[]);
    assert_eq!(good.fingerprints().len(), 2);

    let bad_tables: [Vec<TrustedKey>; 3] = [
        vec![
            lic.clone(),
            key_with("weak", KeyPurpose::Srl, identity_point()),
        ],
        vec![
            lic.clone(),
            key_with("dup", KeyPurpose::Srl, lic.public_key),
        ],
        vec![lic.clone(), srl.clone(), lic.clone()],
    ];
    let envelope = keys
        .sign_envelope(
            LICENSE_FORMAT,
            "lic-test-a",
            &license_payload("2026-01-01T00:00:00Z", json!({})),
        )
        .unwrap();
    for (i, table) in bad_tables.iter().enumerate() {
        let set = TrustedKeys::from_table(table, &[]);
        assert!(set.fingerprints().is_empty(), "table {i}");
        assert_eq!(
            Ed25519Verifier::new(set).verify_license(&envelope),
            Err(LicenseRejection::UnknownKey),
            "table {i}"
        );
    }
}
