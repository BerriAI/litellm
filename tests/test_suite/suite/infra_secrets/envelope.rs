use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_domain::credential::credential_aad;
use litellm_domain::ids::CredentialId;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_secrets::{
    KekConfig, KeyRing, KeyRingSubkeys, Resolver, SecretsConfig, SubkeyPurpose,
};
use litellm_ports::secrets::{
    Envelope, EnvelopeError, KekId, KekState, RewrapPhase, SecretError, SubkeySource,
};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use ulid::Ulid;

const KEK_VAR_A: &str = "LITELLM_TEST_ENVELOPE_KEK_A";
const KEK_VAR_SHORT: &str = "LITELLM_TEST_ENVELOPE_KEK_SHORT";

fn kek_id(s: &str) -> KekId {
    KekId(s.to_owned())
}

/// Base64 of `len` bytes from the OS RNG: key material, not business data.
fn random_material(len: usize) -> SecretValue {
    let mut bytes = vec![0u8; len];
    OsRng.fill_bytes(&mut bytes);
    SecretValue::new(STANDARD.encode(&bytes))
}

fn ring(id: &str) -> KeyRing {
    KeyRing::from_material(kek_id(id), random_material(32)).unwrap()
}

fn ring_of(ids: &[&str]) -> KeyRing {
    ids.iter()
        .map(|id| ring(id))
        .reduce(|a, b| a.merge(b).unwrap())
        .unwrap()
}

fn aad() -> Vec<u8> {
    credential_aad(CredentialId::new(Ulid::new()))
}

#[test]
fn seal_open_round_trip() {
    let keys = ring("k1");
    let aad = aad();
    let rec = keys
        .seal(&kek_id("k1"), &aad, b"sk-upstream-secret")
        .unwrap();
    assert_eq!(rec.kek_id, kek_id("k1"));
    assert!(
        !rec.ciphertext
            .windows(18)
            .any(|w| w == b"sk-upstream-secret")
    );
    let plain = keys.open(&rec, &aad).unwrap();
    assert_eq!(plain.as_slice(), b"sk-upstream-secret");

    // A fresh DEK and nonces per seal: the same plaintext never yields the same record.
    let again = keys
        .seal(&kek_id("k1"), &aad, b"sk-upstream-secret")
        .unwrap();
    assert_ne!(again.ciphertext, rec.ciphertext);
    assert_ne!(again.wrapped_dek, rec.wrapped_dek);
}

#[test]
fn open_with_wrong_aad_fails() {
    let keys = ring("k1");
    let rec = keys.seal(&kek_id("k1"), &aad(), b"secret").unwrap();
    assert_eq!(keys.open(&rec, &aad()).unwrap_err(), EnvelopeError::Decrypt);
}

#[test]
fn ciphertext_swapped_between_records_fails() {
    let keys = ring("k1");
    let (aad_a, aad_b) = (aad(), aad());
    let mut a = keys.seal(&kek_id("k1"), &aad_a, b"secret-a").unwrap();
    let mut b = keys.seal(&kek_id("k1"), &aad_b, b"secret-b").unwrap();
    std::mem::swap(&mut a.ciphertext, &mut b.ciphertext);
    assert_eq!(keys.open(&a, &aad_a).unwrap_err(), EnvelopeError::Decrypt);
    assert_eq!(keys.open(&b, &aad_b).unwrap_err(), EnvelopeError::Decrypt);

    // Same AAD: only the per-record DEK can reject the swapped ciphertext.
    let same = aad();
    let mut c = keys.seal(&kek_id("k1"), &same, b"secret-c").unwrap();
    let mut d = keys.seal(&kek_id("k1"), &same, b"secret-d").unwrap();
    assert_eq!(keys.open(&c, &same).unwrap().as_slice(), b"secret-c");
    std::mem::swap(&mut c.ciphertext, &mut d.ciphertext);
    assert_eq!(keys.open(&c, &same).unwrap_err(), EnvelopeError::Decrypt);
    assert_eq!(keys.open(&d, &same).unwrap_err(), EnvelopeError::Decrypt);
}

#[test]
fn wrapped_dek_bound_to_kek_id() {
    // Both ids carry the same material, so only the KEK-id binding of the wrap can fail.
    let material = random_material(32);
    let keys = KeyRing::from_material(kek_id("k1"), material.clone())
        .unwrap()
        .merge(KeyRing::from_material(kek_id("k2"), material).unwrap())
        .unwrap();
    let aad = aad();
    let mut rec = keys.seal(&kek_id("k1"), &aad, b"secret").unwrap();
    rec.kek_id = kek_id("k2");
    assert_eq!(keys.open(&rec, &aad).unwrap_err(), EnvelopeError::Decrypt);
    assert_eq!(
        keys.rewrap(&kek_id("k2"), &rec.wrapped_dek, &kek_id("k1"))
            .unwrap_err(),
        EnvelopeError::Decrypt
    );
}

#[test]
fn truncated_record_fails_with_decrypt() {
    let keys = ring("k1");
    let aad = aad();
    let rec = keys.seal(&kek_id("k1"), &aad, b"secret").unwrap();
    let mut short_dek = rec.clone();
    short_dek.wrapped_dek.truncate(5);
    assert_eq!(
        keys.open(&short_dek, &aad).unwrap_err(),
        EnvelopeError::Decrypt
    );
    let mut short_ct = rec;
    short_ct.ciphertext.truncate(5);
    assert_eq!(
        keys.open(&short_ct, &aad).unwrap_err(),
        EnvelopeError::Decrypt
    );
}

#[test]
fn unknown_kek_fails_with_kek_missing() {
    let keys = ring("k1");
    assert_eq!(
        keys.seal(&kek_id("k9"), &aad(), b"secret").unwrap_err(),
        EnvelopeError::KekMissing(kek_id("k9"))
    );
    let aad = aad();
    let mut rec = keys.seal(&kek_id("k1"), &aad, b"secret").unwrap();
    rec.kek_id = kek_id("k9");
    assert_eq!(
        keys.open(&rec, &aad).unwrap_err(),
        EnvelopeError::KekMissing(kek_id("k9"))
    );
    assert_eq!(
        keys.derive_subkey(&kek_id("k9"), SubkeyPurpose::McpCursor)
            .unwrap_err(),
        EnvelopeError::KekMissing(kek_id("k9"))
    );
}

#[test]
fn rewrap_preserves_plaintext_and_changes_kek() {
    let k1 = ring("k1");
    let k2_material = random_material(32);
    let both = k1
        .merge(KeyRing::from_material(kek_id("k2"), k2_material.clone()).unwrap())
        .unwrap();
    let aad = aad();
    let rec = both.seal(&kek_id("k1"), &aad, b"rotating-secret").unwrap();
    let wrapped = both
        .rewrap(&kek_id("k1"), &rec.wrapped_dek, &kek_id("k2"))
        .unwrap();
    assert_ne!(wrapped, rec.wrapped_dek);
    assert_eq!(
        both.rewrap(&kek_id("k1"), &rec.wrapped_dek, &kek_id("k9"))
            .unwrap_err(),
        EnvelopeError::KekMissing(kek_id("k9"))
    );

    let rewrapped = litellm_ports::secrets::SealedRecord {
        kek_id: kek_id("k2"),
        wrapped_dek: wrapped,
        ciphertext: rec.ciphertext.clone(),
    };
    let only_k2 = KeyRing::from_material(kek_id("k2"), k2_material).unwrap();
    assert_eq!(
        only_k2.open(&rewrapped, &aad).unwrap().as_slice(),
        b"rotating-secret"
    );
    assert_eq!(
        only_k2.open(&rec, &aad).unwrap_err(),
        EnvelopeError::KekMissing(kek_id("k1"))
    );
}

#[test]
fn kek_material_must_be_32_bytes() {
    for len in [0, 16, 31, 33, 64] {
        assert_eq!(
            KeyRing::from_material(kek_id("k1"), random_material(len)).unwrap_err(),
            EnvelopeError::KekLength,
            "{len} bytes"
        );
    }
    let not_base64 = KeyRing::from_material(kek_id("k1"), SecretValue::new("not base64!"));
    assert!(
        matches!(
            not_base64,
            Err(EnvelopeError::Resolve(SecretError::Malformed(_)))
        ),
        "{not_base64:?}"
    );
}

#[test]
fn duplicate_kek_ids_are_rejected() {
    let err = ring("k1").merge(ring("k1")).unwrap_err();
    assert_eq!(err, EnvelopeError::DuplicateKek(kek_id("k1")));
    assert_eq!(
        ring_of(&["k1", "k2", "k3"]).kek_ids(),
        BTreeSet::from([kek_id("k1"), kek_id("k2"), kek_id("k3")])
    );
}

#[test]
fn subkeys_are_deterministic_and_purpose_separated() {
    let material = random_material(32);
    let keys = KeyRing::from_material(kek_id("k1"), material.clone())
        .unwrap()
        .merge(ring("k2"))
        .unwrap();
    let k1 = kek_id("k1");
    let a = keys
        .derive_subkey(&k1, SubkeyPurpose::SourceEncoding)
        .unwrap();
    let b = keys
        .derive_subkey(&k1, SubkeyPurpose::SourceEncoding)
        .unwrap();
    assert_eq!(*a, *b);

    let purposes = [
        SubkeyPurpose::SourceEncoding,
        SubkeyPurpose::McpCursor,
        SubkeyPurpose::BridgeEnvelope,
        SubkeyPurpose::UiPluginToken,
        SubkeyPurpose::Onboarding,
        SubkeyPurpose::McpContinuation,
        SubkeyPurpose::McpProxyToolId,
        SubkeyPurpose::McpDraft,
    ];
    let derived: BTreeSet<[u8; 32]> = purposes
        .iter()
        .map(|p| *keys.derive_subkey(&k1, *p).unwrap())
        .collect();
    assert_eq!(derived.len(), purposes.len());

    let other_kek = keys
        .derive_subkey(&kek_id("k2"), SubkeyPurpose::SourceEncoding)
        .unwrap();
    assert_ne!(*a, *other_kek);

    // The subkey is HKDF-SHA256(ikm = KEK, no salt, info = "litellm-subkey-v1|<purpose>").
    let ikm = STANDARD.decode(material.expose()).unwrap();
    let hk = hkdf_sha256_expand(&ikm, b"litellm-subkey-v1|source_encoding");
    assert_eq!(*a, hk);
    let onboarding = hkdf_sha256_expand(&ikm, b"litellm-subkey-v1|onboarding");
    assert_eq!(
        *keys.derive_subkey(&k1, SubkeyPurpose::Onboarding).unwrap(),
        onboarding
    );
}

/// RFC 5869 with an all-zero salt and one output block, from `sha2` alone.
fn hkdf_sha256_expand(ikm: &[u8], info: &[u8]) -> [u8; 32] {
    let prk = hmac_sha256(&[0u8; 32], ikm);
    let mut msg = info.to_vec();
    msg.push(1);
    hmac_sha256(&prk, &msg)
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut block = [0u8; 64];
    block[..key.len()].copy_from_slice(key);
    let mut inner = Sha256::new();
    inner.update(block.map(|b| b ^ 0x36));
    inner.update(msg);
    let mut outer = Sha256::new();
    outer.update(block.map(|b| b ^ 0x5c));
    outer.update(inner.finalize());
    outer.finalize().into()
}

#[test]
fn keyring_debug_shows_only_kek_ids() {
    let material = random_material(32);
    let keys = KeyRing::from_material(kek_id("k1"), material.clone()).unwrap();
    let debug = format!("{keys:?}");
    assert!(debug.contains("k1"), "{debug}");
    assert!(!debug.contains(material.expose()), "{debug}");
    let raw = STANDARD.decode(material.expose()).unwrap();
    assert!(!debug.contains(&format!("{:?}", &raw[..4])), "{debug}");
    let err = format!(
        "{:?} {}",
        EnvelopeError::KekMissing(kek_id("k1")),
        EnvelopeError::Decrypt
    );
    assert!(!err.contains(material.expose()));
}

fn env_ref(var: &str) -> SecretRef {
    format!("secret://env/{var}").parse().unwrap()
}

fn kek_config(id: &str, var: &str) -> KekConfig {
    KekConfig {
        id: kek_id(id),
        source: env_ref(var),
    }
}

#[tokio::test]
async fn keyring_load_resolves_kek_references() {
    // Child role: the parent set the KEK variables only in this process.
    if let Some(material) = std::env::var_os(KEK_VAR_A) {
        let resolver = Resolver::new(
            SecretsConfig {
                cache_ttl: Duration::from_secs(300),
                aws: None,
                gcp: None,
                azure: None,
                vault: None,
                cyberark: None,
            },
            HttpClients::new(HttpConfig::default()).unwrap(),
        )
        .unwrap();

        let keys = KeyRing::load(&[kek_config("k1", KEK_VAR_A)], &resolver)
            .await
            .unwrap();
        assert_eq!(keys.kek_ids(), BTreeSet::from([kek_id("k1")]));
        let same = KeyRing::from_material(
            kek_id("k1"),
            SecretValue::new(material.into_string().unwrap()),
        )
        .unwrap();
        let aad = aad();
        let rec = keys.seal(&kek_id("k1"), &aad, b"loaded").unwrap();
        assert_eq!(same.open(&rec, &aad).unwrap().as_slice(), b"loaded");

        let short = KeyRing::load(&[kek_config("k1", KEK_VAR_SHORT)], &resolver).await;
        assert_eq!(short.unwrap_err(), EnvelopeError::KekLength);
        let dup = KeyRing::load(
            &[kek_config("k1", KEK_VAR_A), kek_config("k1", KEK_VAR_A)],
            &resolver,
        )
        .await;
        assert_eq!(dup.unwrap_err(), EnvelopeError::DuplicateKek(kek_id("k1")));
        let missing = KeyRing::load(
            &[kek_config("k1", "LITELLM_TEST_ENVELOPE_UNSET_7C1D")],
            &resolver,
        )
        .await;
        assert_eq!(
            missing.unwrap_err(),
            EnvelopeError::Resolve(SecretError::NotFound)
        );
        return;
    }
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "infra_secrets::envelope::keyring_load_resolves_kek_references",
            "--exact",
            "--nocapture",
        ])
        .env(KEK_VAR_A, random_material(32).expose())
        .env(KEK_VAR_SHORT, random_material(16).expose())
        .kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(60), child.output())
        .await
        .expect("child test process timed out after 60s")
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    assert!(stdout.contains("1 passed"), "{stdout}");
}

fn kek_state(active: &str, target: Option<&str>, phase: RewrapPhase) -> KekState {
    KekState {
        active: kek_id(active),
        target: target.map(kek_id),
        phase,
    }
}

#[test]
fn rotation_subkeys_list_the_active_kek_first_then_a_held_target() {
    let keys = Arc::new(ring_of(&["a", "b"]));
    let derive = |id: &str| {
        *keys
            .derive_subkey(&kek_id(id), SubkeyPurpose::Onboarding)
            .unwrap()
    };
    let list = |source: &KeyRingSubkeys| -> Vec<[u8; 32]> {
        source
            .subkeys(SubkeyPurpose::Onboarding)
            .unwrap()
            .iter()
            .map(|key| **key)
            .collect()
    };
    let source = KeyRingSubkeys::new(Arc::clone(&keys), &kek_state("a", None, RewrapPhase::Idle));
    assert_eq!(list(&source), vec![derive("a")]);

    source.follow(&kek_state("a", Some("b"), RewrapPhase::WaitingForInstances));
    assert_eq!(list(&source), vec![derive("a"), derive("b")]);

    source.follow(&kek_state("b", Some("b"), RewrapPhase::Rewrapping));
    assert_eq!(
        list(&source),
        vec![derive("b")],
        "an active target is listed once"
    );

    source.follow(&kek_state("a", Some("c"), RewrapPhase::WaitingForInstances));
    assert_eq!(
        list(&source),
        vec![derive("a")],
        "a target this instance does not hold is skipped"
    );

    source.follow(&kek_state("c", None, RewrapPhase::Idle));
    assert_eq!(
        source.subkeys(SubkeyPurpose::Onboarding).unwrap_err(),
        EnvelopeError::KekMissing(kek_id("c")),
        "tokens are never sealed under a KEK the instance lacks"
    );
}

#[test]
fn subkey_purpose_names_feed_the_derivation_and_never_change() {
    let names: Vec<&str> = [
        SubkeyPurpose::SourceEncoding,
        SubkeyPurpose::McpCursor,
        SubkeyPurpose::BridgeEnvelope,
        SubkeyPurpose::UiPluginToken,
        SubkeyPurpose::Onboarding,
        SubkeyPurpose::McpContinuation,
        SubkeyPurpose::McpProxyToolId,
    ]
    .iter()
    .map(SubkeyPurpose::name)
    .collect();
    assert_eq!(
        names,
        [
            "source_encoding",
            "mcp_cursor",
            "bridge_envelope",
            "ui_plugin_token",
            "onboarding",
            "mcp_continuation",
            "mcp_proxy_tool_id",
        ]
    );
}
