use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use litellm_app::router::provenance::{Unwrapped, unwrap, wrap};
use litellm_domain::continuity::{Provenance, encode_plain};
use litellm_domain::ids::{CredentialId, TeamId};
use litellm_domain::router::ContinuityDomain;
use litellm_infra_secrets::provenance::KeyRingSealer;
use litellm_infra_secrets::{KeyRing, SubkeyPurpose};
use litellm_ports::continuity::ProvenanceSealer;
use litellm_ports::secrets::KekId;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use ulid::Ulid;

fn kek_id(s: &str) -> KekId {
    KekId(s.to_owned())
}

fn ring(id: &str) -> KeyRing {
    let mut bytes = [0u8; 32];
    OsRng.fill_bytes(&mut bytes);
    KeyRing::from_material(kek_id(id), SecretValue::new(STANDARD.encode(bytes))).unwrap()
}

fn sealer(ring: &KeyRing, active: &str) -> KeyRingSealer {
    KeyRingSealer::new(ring, kek_id(active)).unwrap()
}

fn team() -> TeamId {
    TeamId::new(Ulid::new())
}

fn provenance(team: TeamId, domain: ContinuityDomain) -> Provenance {
    Provenance {
        domain,
        team,
        issued_at_ms: 1_762_000_000_000,
    }
}

fn family(team: TeamId) -> Provenance {
    provenance(team, ContinuityDomain::ProviderFamily("openai".to_owned()))
}

fn sealed_part(wrapped: &str) -> Vec<u8> {
    let rest = wrapped.strip_prefix("lcp1:").unwrap();
    URL_SAFE_NO_PAD
        .decode(rest.split_once(':').unwrap().0)
        .unwrap()
}

fn with_sealed_part(wrapped: &str, sealed: &[u8]) -> String {
    let opaque = wrapped
        .strip_prefix("lcp1:")
        .unwrap()
        .split_once(':')
        .unwrap()
        .1;
    format!("lcp1:{}:{opaque}", URL_SAFE_NO_PAD.encode(sealed))
}

#[test]
fn wrap_then_unwrap_returns_provenance_and_opaque() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let t = team();
    let p = provenance(
        t,
        ContinuityDomain::Credential(CredentialId::new(Ulid::new())),
    );
    let opaque = "gAAAA:with:colons==";

    let wrapped = wrap(&s, &p, opaque);

    assert_ne!(wrapped, opaque);
    assert_eq!(
        unwrap(&s, t, &wrapped),
        Unwrapped::Valid {
            provenance: p,
            opaque
        }
    );
}

#[test]
fn raw_opaque_value_has_no_provenance() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    for raw in ["", "gAAAAABk", "lcp1", "not-wrapped:at:all"] {
        assert_eq!(
            unwrap(&s, team(), raw),
            Unwrapped::NoProvenance { opaque_or_raw: raw }
        );
    }
}

#[test]
fn every_wrap_uses_a_fresh_nonce() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let p = family(team());
    assert_ne!(wrap(&s, &p, "x"), wrap(&s, &p, "x"));
}

#[test]
fn key_is_source_encoding_subkey() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let t = team();
    let plain = encode_plain(&family(t));
    let sealed = s.seal(t, &plain).unwrap();

    let kek_id_len = usize::from(sealed[1]);
    let body = &sealed[2 + kek_id_len..];
    let (nonce, ciphertext) = body.split_at(12);
    let decrypt_with = |purpose| {
        let subkey = keys.derive_subkey(&kek_id("k1"), purpose).unwrap();
        Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*subkey)).decrypt(
            Nonce::from_slice(nonce),
            Payload {
                msg: ciphertext,
                aad: t.to_string().as_bytes(),
            },
        )
    };

    assert_eq!(decrypt_with(SubkeyPurpose::SourceEncoding).unwrap(), plain);
    assert!(decrypt_with(SubkeyPurpose::McpCursor).is_err());
}

#[test]
fn forged_provenance_is_ignored() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let t = team();
    let wrapped = wrap(&s, &family(t), "opaque");
    let sealed = sealed_part(&wrapped);

    for i in 0..sealed.len() {
        let mut forged = sealed.clone();
        forged[i] ^= 0x01;
        let forged = with_sealed_part(&wrapped, &forged);
        assert_eq!(
            unwrap(&s, t, &forged),
            Unwrapped::NoProvenance {
                opaque_or_raw: &forged
            },
            "flipped byte {i}"
        );
    }
    for malformed in ["lcp1:", "lcp1:no-separator", "lcp1:!!!:x", "lcp1::x"] {
        assert_eq!(
            unwrap(&s, t, malformed),
            Unwrapped::NoProvenance {
                opaque_or_raw: malformed
            }
        );
    }
}

#[test]
fn other_team_cannot_open() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let owner = team();
    let wrapped = wrap(&s, &family(owner), "opaque");

    assert_eq!(
        unwrap(&s, team(), &wrapped),
        Unwrapped::NoProvenance {
            opaque_or_raw: &wrapped
        }
    );
    assert!(matches!(
        unwrap(&s, owner, &wrapped),
        Unwrapped::Valid { .. }
    ));
}

#[test]
fn no_deployment_or_credential_id_in_clear() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let t = team();
    let credential = CredentialId::new(Ulid::new());
    let id_bytes = credential.ulid().to_bytes();
    let p = provenance(t, ContinuityDomain::Credential(credential));

    let contains_id = |bytes: &[u8]| bytes.windows(16).any(|w| w == id_bytes);
    assert!(contains_id(&encode_plain(&p)));
    assert!(!contains_id(&sealed_part(&wrap(&s, &p, "opaque"))));
}

#[test]
fn old_kek_still_opens_during_rotation() {
    let both = ring("old").merge(ring("new")).unwrap();
    let t = team();
    let p = family(t);
    let sealed_by_old = wrap(&sealer(&both, "old"), &p, "opaque");
    let rotated = sealer(&both, "new");

    assert_eq!(
        unwrap(&rotated, t, &sealed_by_old),
        Unwrapped::Valid {
            provenance: p.clone(),
            opaque: "opaque"
        }
    );

    let sealed_by_new = wrap(&rotated, &p, "opaque");
    assert_eq!(kek_label(&sealed_by_old), b"old");
    assert_eq!(kek_label(&sealed_by_new), b"new");
    assert!(matches!(
        unwrap(&rotated, t, &sealed_by_new),
        Unwrapped::Valid { .. }
    ));
}

#[test]
fn value_sealed_by_a_removed_kek_has_no_provenance() {
    let both = ring("old").merge(ring("new")).unwrap();
    let t = team();
    let wrapped = wrap(&sealer(&both, "old"), &family(t), "opaque");
    let only_new = sealer(&ring("new"), "new");

    assert_eq!(
        unwrap(&only_new, t, &wrapped),
        Unwrapped::NoProvenance {
            opaque_or_raw: &wrapped
        }
    );
}

#[test]
fn sealer_requires_active_kek_in_ring() {
    assert!(KeyRingSealer::new(&ring("k1"), kek_id("missing")).is_err());
}

fn kek_label(wrapped: &str) -> Vec<u8> {
    let sealed = sealed_part(wrapped);
    sealed[2..2 + usize::from(sealed[1])].to_vec()
}
