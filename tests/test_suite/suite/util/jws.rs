use std::sync::OnceLock;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_util::jws::{
    Algorithm, Jws, JwsError, KeyRefusal, KeySet, MAX_TOKEN_BYTES, MIN_RSA_BITS, SignError,
    SigningKey, sign_compact, unverified_payload,
};
use rsa::traits::PublicKeyParts;
use serde_json::{Map, Value, json};

fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn ed_key(seed: u8) -> SigningKey {
    SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(&[seed; 32]))
}

fn p256_key(seed: u8) -> SigningKey {
    SigningKey::P256(p256::ecdsa::SigningKey::from_bytes(&[seed; 32].into()).unwrap())
}

fn rsa_key() -> &'static rsa::RsaPrivateKey {
    static KEY: OnceLock<rsa::RsaPrivateKey> = OnceLock::new();
    KEY.get_or_init(|| rsa::RsaPrivateKey::new(&mut rand::rngs::OsRng, 2048).unwrap())
}

fn jwk(key: &SigningKey, kid: &str) -> Value {
    match key {
        SigningKey::Ed25519(k) => json!({
            "kty": "OKP", "crv": "Ed25519", "kid": kid,
            "x": b64(k.verifying_key().as_bytes()),
        }),
        SigningKey::P256(k) => {
            let point = k.verifying_key().to_encoded_point(false);
            json!({
                "kty": "EC", "crv": "P-256", "kid": kid,
                "x": b64(point.x().unwrap()), "y": b64(point.y().unwrap()),
            })
        }
        SigningKey::Rsa(k) => json!({
            "kty": "RSA", "kid": kid,
            "n": b64(&k.n().to_bytes_be()), "e": b64(&k.e().to_bytes_be()),
        }),
    }
}

fn key_set(keys: &[Value]) -> Option<KeySet> {
    KeySet::parse(&serde_json::to_vec(&json!({ "keys": keys })).unwrap())
}

fn claims() -> Map<String, Value> {
    json!({"sub": "u1", "n": 7}).as_object().unwrap().clone()
}

fn header_of(token: &str) -> Map<String, Value> {
    let part = token.split('.').next().unwrap();
    serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
}

fn forged(header: &Value, claims: &Value, signature: &[u8]) -> String {
    format!(
        "{}.{}.{}",
        b64(header.to_string().as_bytes()),
        b64(claims.to_string().as_bytes()),
        b64(signature)
    )
}

#[test]
fn sign_then_verify_roundtrip_ed25519_es256_rs256() {
    let keys = [
        (ed_key(7), Algorithm::EdDsa, "EdDSA"),
        (p256_key(9), Algorithm::Es256, "ES256"),
        (
            SigningKey::Rsa(rsa_key().clone()),
            Algorithm::Rs256,
            "RS256",
        ),
    ];
    for (key, alg, name) in keys {
        let token = sign_compact(&key, Some("k1"), &claims()).unwrap();
        let jws = Jws::parse(&token).unwrap();
        assert_eq!(jws.alg, alg, "{name}");
        assert_eq!(jws.kid.as_deref(), Some("k1"));
        assert_eq!(jws.claims, claims());
        let set = key_set(&[jwk(&key, "k1")]).unwrap();
        assert_eq!(jws.verify(&set), Ok(()), "{name}");
    }
}

#[test]
fn sign_header_is_decided_by_the_key_family_and_holds_nothing_else() {
    for key in [ed_key(7), p256_key(9), SigningKey::Rsa(rsa_key().clone())] {
        let with_kid = header_of(&sign_compact(&key, Some("k"), &claims()).unwrap());
        assert_eq!(with_kid["alg"], key.algorithm().name());
        assert_eq!(with_kid["typ"], "JWT");
        assert_eq!(with_kid["kid"], "k");
        assert_eq!(with_kid.len(), 3);
        let without = header_of(&sign_compact(&key, None, &claims()).unwrap());
        assert_eq!(without.len(), 2);
    }
}

#[test]
fn verify_rejects_none_hmac_crit_and_unknown_algorithms() {
    let claims = json!({"sub": "u1"});
    for alg in ["none", "HS256", "HS512", "ES512", "RS1", ""] {
        let token = forged(&json!({"alg": alg}), &claims, b"sig");
        assert_eq!(Jws::parse(&token).err(), Some(JwsError::Algorithm), "{alg}");
    }
    let crit = forged(
        &json!({"alg": "EdDSA", "crit": ["exp"], "exp": 1}),
        &claims,
        b"sig",
    );
    assert_eq!(Jws::parse(&crit).err(), Some(JwsError::Algorithm));
    let no_alg = forged(&json!({"typ": "JWT"}), &claims, b"sig");
    assert_eq!(Jws::parse(&no_alg).err(), Some(JwsError::Algorithm));
    let bad_kid = forged(&json!({"alg": "EdDSA", "kid": 5}), &claims, b"sig");
    assert_eq!(Jws::parse(&bad_kid).err(), Some(JwsError::Malformed));
}

#[test]
fn headers_that_name_a_key_never_choose_the_verification_key() {
    let legit = ed_key(1);
    let attacker = ed_key(2);
    let set = key_set(&[jwk(&legit, "k1")]).unwrap();
    let attacker_jwk = jwk(&attacker, "k1");
    let SigningKey::Ed25519(attacker_secret) = &attacker else {
        panic!("the key is of the family its constructor builds");
    };
    let header = json!({
        "alg": "EdDSA", "kid": "k1", "jwk": attacker_jwk,
        "jku": "https://attacker.example/jwks", "x5u": "https://attacker.example/cert",
    });
    let payload = json!({"sub": "admin"});
    let signing_input = format!(
        "{}.{}",
        b64(header.to_string().as_bytes()),
        b64(payload.to_string().as_bytes())
    );
    let signature = ed25519_dalek::Signer::sign(attacker_secret, signing_input.as_bytes());
    let token = format!("{signing_input}.{}", b64(&signature.to_bytes()));
    let jws = Jws::parse(&token).unwrap();
    assert_eq!(jws.verify(&set), Err(JwsError::Signature));
}

#[test]
fn key_family_is_bound_to_algorithm() {
    let p256 = p256_key(9);
    let SigningKey::P256(secret) = &p256 else {
        panic!("the key is of the family its constructor builds");
    };
    let p256_set = key_set(&[jwk(&p256, "k")]).unwrap();
    let payload = json!({"sub": "u1"});
    for alg in ["ES384", "RS256", "EdDSA", "PS256"] {
        let header = json!({"alg": alg, "kid": "k"});
        let input = format!(
            "{}.{}",
            b64(header.to_string().as_bytes()),
            b64(payload.to_string().as_bytes())
        );
        let sig: p256::ecdsa::Signature =
            p256::ecdsa::signature::Signer::sign(secret, input.as_bytes());
        let token = format!("{input}.{}", b64(&sig.to_bytes()));
        assert_eq!(
            Jws::parse(&token).unwrap().verify(&p256_set),
            Err(JwsError::Signature),
            "{alg}"
        );
    }
    assert!(p256_set.has_key_for(Algorithm::Es256, Some("k")));
    for alg in [
        Algorithm::Es384,
        Algorithm::Rs256,
        Algorithm::EdDsa,
        Algorithm::Ps256,
    ] {
        assert!(!p256_set.has_key_for(alg, Some("k")), "{alg:?}");
    }
    let ed = ed_key(3);
    let ed_set = key_set(&[jwk(&ed, "k")]).unwrap();
    assert!(!ed_set.has_key_for(Algorithm::Es256, Some("k")));
    assert!(ed_set.has_key_for(Algorithm::EdDsa, Some("k")));
}

#[test]
fn a_jwk_pinned_to_another_algorithm_or_kid_does_not_verify() {
    let key = ed_key(4);
    let token = sign_compact(&key, Some("k1"), &claims()).unwrap();
    let mut pinned = jwk(&key, "k1");
    pinned["alg"] = json!("RS256");
    assert_eq!(
        Jws::parse(&token)
            .unwrap()
            .verify(&key_set(&[pinned]).unwrap()),
        Err(JwsError::Signature)
    );
    let other_kid = key_set(&[jwk(&key, "k2")]).unwrap();
    assert_eq!(
        Jws::parse(&token).unwrap().verify(&other_kid),
        Err(JwsError::Signature)
    );
    assert!(!other_kid.has_key_for(Algorithm::EdDsa, Some("k1")));
}

#[test]
fn tampered_payload_and_truncated_signature_fail() {
    let key = ed_key(5);
    let set = key_set(&[jwk(&key, "k")]).unwrap();
    let token = sign_compact(&key, Some("k"), &claims()).unwrap();
    let mut parts: Vec<&str> = token.split('.').collect();
    let evil = b64(json!({"sub": "admin"}).to_string().as_bytes());
    parts[1] = &evil;
    let tampered = parts.join(".");
    assert_eq!(
        Jws::parse(&tampered).unwrap().verify(&set),
        Err(JwsError::Signature)
    );
    let short = format!(
        "{}.{}.{}",
        parts[0],
        token.split('.').nth(1).unwrap(),
        b64(&[1u8; 10])
    );
    assert_eq!(
        Jws::parse(&short).unwrap().verify(&set),
        Err(JwsError::Signature)
    );
    assert_eq!(Jws::parse("a.b").err(), Some(JwsError::Malformed));
    assert_eq!(Jws::parse("a.b.c.d").err(), Some(JwsError::Malformed));
}

#[test]
fn rsa_below_2048_bits_neither_signs_nor_verifies() {
    let weak = rsa::RsaPrivateKey::new(&mut rand::rngs::OsRng, 1024).unwrap();
    assert_eq!(
        sign_compact(&SigningKey::Rsa(weak.clone()), None, &claims()),
        Err(SignError::WeakKey)
    );
    let weak_jwk = jwk(&SigningKey::Rsa(weak), "w");
    assert!(key_set(std::slice::from_ref(&weak_jwk)).is_none());
    let strong = jwk(&SigningKey::Rsa(rsa_key().clone()), "s");
    assert!(key_set(&[weak_jwk, strong]).is_some());
}

#[test]
fn oversized_token_is_rejected_everywhere() {
    let big = "a".repeat(MAX_TOKEN_BYTES + 1);
    assert_eq!(Jws::parse(&big).err(), Some(JwsError::Malformed));
    assert!(unverified_payload(&big).is_none());
    let payload = b64(json!({"sub": "u1"}).to_string().as_bytes());
    assert_eq!(
        unverified_payload(&format!("h.{payload}.s")).unwrap()["sub"],
        "u1"
    );
    assert!(unverified_payload("h.!!!.s").is_none());
}

#[test]
fn signing_key_debug_prints_no_key_material() {
    for key in [ed_key(7), p256_key(9), SigningKey::Rsa(rsa_key().clone())] {
        assert_eq!(format!("{key:?}"), "SigningKey(..)");
    }
}

#[test]
fn signing_key_from_pem_reads_every_family_and_encoding() {
    use ed25519_dalek::pkcs8::EncodePrivateKey;
    use rsa::pkcs1::EncodeRsaPrivateKey;

    let lf = rsa::pkcs8::LineEnding::LF;
    let ed = ed25519_dalek::SigningKey::from_bytes(&[7; 32]);
    let p256_secret = p256::SecretKey::from_slice(&[9; 32]).unwrap();
    let rsa_private = rsa_key().clone();
    let originals = [
        (
            "ed25519 pkcs8",
            ed.to_pkcs8_pem(lf).unwrap().to_string(),
            SigningKey::Ed25519(ed),
        ),
        (
            "p256 pkcs8",
            p256_secret.to_pkcs8_pem(lf).unwrap().to_string(),
            SigningKey::P256(p256_secret.clone().into()),
        ),
        (
            "p256 sec1",
            p256_secret.to_sec1_pem(lf).unwrap().to_string(),
            SigningKey::P256(p256_secret.into()),
        ),
        (
            "rsa pkcs8",
            rsa_private.to_pkcs8_pem(lf).unwrap().to_string(),
            SigningKey::Rsa(rsa_private.clone()),
        ),
        (
            "rsa pkcs1",
            rsa_private.to_pkcs1_pem(lf).unwrap().to_string(),
            SigningKey::Rsa(rsa_private),
        ),
    ];
    let failed: Vec<&str> = originals
        .into_iter()
        .filter(|(_, pem, original)| {
            let Some(parsed) = SigningKey::from_pem(pem) else {
                return true;
            };
            let token = sign_compact(&parsed, Some("k"), &claims()).unwrap();
            let keys = key_set(&[jwk(original, "k")]).unwrap();
            parsed.algorithm() != original.algorithm()
                || Jws::parse(&token).unwrap().verify(&keys).is_err()
        })
        .map(|(label, ..)| label)
        .collect();
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
fn signing_key_from_pem_refuses_everything_that_is_not_an_unencrypted_private_key() {
    use p256::pkcs8::EncodePublicKey;

    let secret = p256::SecretKey::from_slice(&[9; 32]).unwrap();
    let public = secret
        .public_key()
        .to_public_key_pem(p256::pkcs8::LineEnding::LF)
        .unwrap();
    let encrypted =
        "-----BEGIN ENCRYPTED PRIVATE KEY-----\nAAAA\n-----END ENCRYPTED PRIVATE KEY-----\n";
    let truncated = "-----BEGIN PRIVATE KEY-----\nMC4CAQAwBQYDK2VwBCIEI";
    for (label, input) in [
        ("public key", public.as_str()),
        ("encrypted", encrypted),
        ("truncated", truncated),
        ("not pem", "just some text"),
        ("empty", ""),
    ] {
        assert!(SigningKey::from_pem(input).is_none(), "{label}");
    }
}

fn jwks_of(keys: &[Value]) -> Vec<u8> {
    serde_json::to_vec(&json!({ "keys": keys })).unwrap()
}

#[test]
fn a_jwk_set_names_why_each_weak_or_off_list_key_was_refused() {
    let weak = jwk(
        &SigningKey::Rsa(rsa::RsaPrivateKey::new(&mut rand::rngs::OsRng, 1024).unwrap()),
        "weak",
    );
    let p521 = json!({
        "kty": "EC", "crv": "P-521", "kid": "p521",
        "x": b64(&[1; 66]), "y": b64(&[2; 66]),
    });
    let strong = jwk(&SigningKey::Rsa(rsa_key().clone()), "strong");

    let refused = |keys: &[Value]| KeySet::parse_reporting(&jwks_of(keys)).err();
    assert_eq!(
        refused(std::slice::from_ref(&weak)),
        Some(vec![KeyRefusal::RsaTooSmall])
    );
    assert_eq!(
        refused(std::slice::from_ref(&p521)),
        Some(vec![KeyRefusal::CurveNotAllowed])
    );
    assert_eq!(
        refused(&[weak.clone(), p521.clone()]),
        Some(vec![KeyRefusal::RsaTooSmall, KeyRefusal::CurveNotAllowed])
    );
    assert_eq!(
        KeySet::parse_reporting(b"not a document").err(),
        Some(Vec::new())
    );

    let (keys, mixed) = KeySet::parse_reporting(&jwks_of(&[weak, p521, strong])).unwrap();
    assert_eq!(
        mixed,
        [KeyRefusal::RsaTooSmall, KeyRefusal::CurveNotAllowed]
    );
    assert!(keys.has_key_for(Algorithm::Rs256, Some("strong")));
    assert!(!keys.has_key_for(Algorithm::Rs256, Some("weak")));
}

#[test]
fn the_rsa_minimum_is_one_value_and_a_2048_bit_jwk_is_accepted() {
    assert_eq!(MIN_RSA_BITS, 2048);
    let strong = jwk(&SigningKey::Rsa(rsa_key().clone()), "s");
    let (_, refused) = KeySet::parse_reporting(&jwks_of(&[strong])).unwrap();
    assert!(refused.is_empty());
}
