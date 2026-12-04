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
use litellm_ports::continuity::{ProvenanceSealer, SealError};
use litellm_ports::secrets::KekId;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use std::sync::{Arc, Mutex, PoisonError};
use tracing_subscriber::fmt::MakeWriter;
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
    let (header, body) = sealed.split_at(2 + kek_id_len);
    let (nonce, ciphertext) = body.split_at(12);
    let decrypt_with = |purpose| {
        let subkey = keys.derive_subkey(&kek_id("k1"), purpose).unwrap();
        Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*subkey)).decrypt(
            Nonce::from_slice(nonce),
            Payload {
                msg: ciphertext,
                aad: &[t.to_string().as_bytes(), header].concat(),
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

#[test]
fn active_kek_id_must_fit_the_header() {
    let longest = "k".repeat(255);
    assert!(KeyRingSealer::new(&ring(&longest), kek_id(&longest)).is_ok());

    let too_long = "k".repeat(256);
    assert_eq!(
        KeyRingSealer::new(&ring(&too_long), kek_id(&too_long)).unwrap_err(),
        SealError::KekIdTooLong
    );
}

fn independently_sealed(keys: &KeyRing, team: TeamId, header_in_aad: bool) -> String {
    let p = family(team);
    let label = b"k1";
    let header = [&[1u8, 2][..], label].concat();
    let subkey = keys
        .derive_subkey(&kek_id("k1"), SubkeyPurpose::SourceEncoding)
        .unwrap();
    let nonce = [7u8; 12];
    let aad = if header_in_aad {
        [team.to_string().as_bytes(), &header].concat()
    } else {
        team.to_string().into_bytes()
    };
    let ct = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*subkey))
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: &encode_plain(&p),
                aad: &aad,
            },
        )
        .unwrap();
    let sealed = [header.as_slice(), &nonce, &ct].concat();
    format!("lcp1:{}:opaque", URL_SAFE_NO_PAD.encode(sealed))
}

#[test]
fn header_is_bound_into_the_aad() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let t = team();

    let bound = independently_sealed(&keys, t, true);
    assert!(matches!(unwrap(&s, t, &bound), Unwrapped::Valid { .. }));

    let team_only = independently_sealed(&keys, t, false);
    assert_eq!(
        unwrap(&s, t, &team_only),
        Unwrapped::NoProvenance {
            opaque_or_raw: &team_only
        }
    );
}

#[derive(Clone, Default)]
struct LogBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuf {
    type Writer = LogBuf;

    fn make_writer(&'a self) -> LogBuf {
        self.clone()
    }
}

impl LogBuf {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap_or_else(PoisonError::into_inner)).into_owned()
    }
}

fn capture_logs() -> (LogBuf, tracing::subscriber::DefaultGuard) {
    let logs = LogBuf::default();
    let guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .finish(),
    );
    (logs, guard)
}

#[test]
fn warning_carries_a_fixed_code_and_no_client_controlled_text() {
    let label = "CLIENT-CHOSEN-KEK-LABEL";
    let foreign = ring(label);
    let t = team();
    let wrapped = wrap(&sealer(&foreign, label), &family(t), "SECRET-OPAQUE");
    let (logs, _guard) = capture_logs();

    let s = sealer(&ring("k1"), "k1");
    assert!(matches!(
        unwrap(&s, t, &wrapped),
        Unwrapped::NoProvenance { .. }
    ));

    let text = logs.text();
    assert!(text.contains("continuity_provenance_invalid"), "{text}");
    assert!(text.contains("unknown_kek"), "{text}");
    assert!(!text.contains(label), "{text}");
    assert!(!text.contains("SECRET-OPAQUE"), "{text}");
}

#[test]
fn warnings_are_rate_limited_per_reason() {
    let s = sealer(&ring("k1"), "k1");
    let (logs, _guard) = capture_logs();

    for _ in 0..200 {
        unwrap(&s, team(), "lcp1:no-separator");
    }

    let warnings = logs.text().matches("continuity_provenance_invalid").count();
    assert!((1..=40).contains(&warnings), "{warnings}");
}

fn wrapped_plain(s: &KeyRingSealer, team: TeamId, plain: &[u8]) -> String {
    format!(
        "lcp1:{}:opaque",
        URL_SAFE_NO_PAD.encode(s.seal(team, plain).unwrap())
    )
}

#[test]
fn authenticated_but_undecodable_provenance_plaintext_has_no_provenance() {
    let keys = ring("k1");
    let s = sealer(&keys, "k1");
    let t = team();
    let good = encode_plain(&family(t));
    let credential = encode_plain(&provenance(
        t,
        ContinuityDomain::Credential(CredentialId::new(Ulid::new())),
    ));
    let mut unknown_version = good.clone();
    unknown_version[0] = 99;
    let mut unknown_domain = good.clone();
    unknown_domain[25] = 77;
    let mut trailing = credential.clone();
    trailing.push(0);
    let mut bad_family = good.clone();
    bad_family.extend_from_slice(&[0xff, 0xfe]);
    let cases = [
        ("empty", Vec::new()),
        ("truncated header", good[..10].to_vec()),
        ("truncated credential id", credential[..30].to_vec()),
        ("unknown version", unknown_version),
        ("unknown domain tag", unknown_domain),
        ("trailing bytes after a credential id", trailing),
        ("provider family that is not utf-8", bad_family),
    ];
    assert!(
        matches!(
            unwrap(&s, t, &wrapped_plain(&s, t, &good)),
            Unwrapped::Valid { .. }
        ),
        "the unmodified plaintext decodes"
    );
    for (name, plain) in cases {
        let wrapped = wrapped_plain(&s, t, &plain);
        assert_eq!(
            unwrap(&s, t, &wrapped),
            Unwrapped::NoProvenance {
                opaque_or_raw: &wrapped
            },
            "{name}"
        );
    }
}

/// A sealer whose every call fails with one error, to reach what a working key ring never does.
struct FailingSealer(SealError);

impl ProvenanceSealer for FailingSealer {
    fn seal(&self, _team: TeamId, _plain: &[u8]) -> Result<Vec<u8>, SealError> {
        Err(self.0.clone())
    }

    fn open(
        &self,
        _team: TeamId,
        _sealed: &[u8],
    ) -> Result<zeroize::Zeroizing<Vec<u8>>, SealError> {
        Err(self.0.clone())
    }
}

#[test]
fn a_seal_failure_returns_the_bare_opaque_value_and_logs_an_error() {
    let (logs, _guard) = capture_logs();
    let failing = FailingSealer(SealError::KekIdTooLong);

    let wrapped = wrap(&failing, &family(team()), "bare-opaque");

    assert_eq!(
        wrapped, "bare-opaque",
        "the item loses its binding but is not lost"
    );
    let text = logs.text();
    assert!(text.contains("continuity_provenance_seal_failed"), "{text}");
    assert!(!text.contains("bare-opaque"), "{text}");
}

#[test]
fn every_open_failure_of_the_sealer_leaves_the_value_without_provenance() {
    let t = team();
    let wrapped = format!("lcp1:{}:opaque", URL_SAFE_NO_PAD.encode([1u8, 2, 3]));
    for error in [
        SealError::UnknownKek("k9".to_owned()),
        SealError::KekIdTooLong,
        SealError::Invalid,
    ] {
        assert_eq!(
            unwrap(&FailingSealer(error.clone()), t, &wrapped),
            Unwrapped::NoProvenance {
                opaque_or_raw: &wrapped
            },
            "{error}"
        );
    }
}
