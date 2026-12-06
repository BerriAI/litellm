//! JSON Web Keys and compact JWS signing and verification (RFC 7515, RFC 7517, RFC 8037), the one
//! JWS implementation of the workspace.
//!
//! The algorithm comes from the header but is only ever one of [`Algorithm`]: `none` and the HMAC
//! family are not on the list, so a token cannot talk the verifier into using a public key as a
//! shared secret. A key is used for the algorithm family its type allows and for nothing else.
//! Signing takes no algorithm name: the key family decides it.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use rsa::BigUint;
use rsa::RsaPublicKey;
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs1v15;
use rsa::pkcs8::DecodePrivateKey;
use rsa::pss;
use rsa::rand_core::OsRng;
use rsa::signature::{RandomizedSigner, SignatureEncoding, Signer, Verifier};
use rsa::traits::PublicKeyParts;
use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Sha256, Sha384, Sha512};
use zeroize::Zeroizing;

pub const MAX_TOKEN_BYTES: usize = 16 * 1024;
/// The smallest RSA modulus an identity or token key may have: the one value every key check of
/// the workspace uses (JWK Sets, PEM keys, SAML keys, envelopeKeySet::parse_reporting(document).ok().map(|(keys, _)| keys).
pub const MIN_RSA_BITS: usize = 2048;
const MAX_KEYS: usize = 50;

/// The signature algorithms an id token may use (design §8.21.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    Rs256,
    Rs384,
    Rs512,
    Ps256,
    Es256,
    Es384,
    EdDsa,
}

impl Algorithm {
    pub fn parse(name: &str) -> Option<Algorithm> {
        match name {
            "RS256" => Some(Algorithm::Rs256),
            "RS384" => Some(Algorithm::Rs384),
            "RS512" => Some(Algorithm::Rs512),
            "PS256" => Some(Algorithm::Ps256),
            "ES256" => Some(Algorithm::Es256),
            "ES384" => Some(Algorithm::Es384),
            "EdDSA" => Some(Algorithm::EdDsa),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Algorithm::Rs256 => "RS256",
            Algorithm::Rs384 => "RS384",
            Algorithm::Rs512 => "RS512",
            Algorithm::Ps256 => "PS256",
            Algorithm::Es256 => "ES256",
            Algorithm::Es384 => "ES384",
            Algorithm::EdDsa => "EdDSA",
        }
    }
}

macro_rules! pkcs1v15_ok {
    ($digest:ty, $key:expr, $message:expr, $signature:expr) => {
        pkcs1v15::Signature::try_from($signature).is_ok_and(|sig| {
            pkcs1v15::VerifyingKey::<$digest>::new($key.clone())
                .verify($message, &sig)
                .is_ok()
        })
    };
}

enum KeyMaterial {
    Rsa(RsaPublicKey),
    P256(p256::ecdsa::VerifyingKey),
    P384(p384::ecdsa::VerifyingKey),
    Ed25519(ed25519_dalek::VerifyingKey),
}

/// One verification key of a JWK Set.
pub struct Jwk {
    kid: Option<String>,
    alg: Option<String>,
    material: KeyMaterial,
}

#[derive(Deserialize)]
struct RawJwk {
    kty: String,
    kid: Option<String>,
    #[serde(rename = "use")]
    usage: Option<String>,
    alg: Option<String>,
    key_ops: Option<Vec<String>>,
    n: Option<String>,
    e: Option<String>,
    crv: Option<String>,
    x: Option<String>,
    y: Option<String>,
}

fn b64(field: Option<&String>) -> Option<Vec<u8>> {
    URL_SAFE_NO_PAD.decode(field?).ok()
}

/// Why a JWK was not taken into a [`KeySet`]; it names the rule and never carries key material.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyRefusal {
    /// Not a key for signature verification (an encryption key), or not a well-formed key.
    NotUsable,
    /// An RSA modulus below [`MIN_RSA_BITS`].
    RsaTooSmall,
    /// An elliptic curve other than P-256 and P-384.
    CurveNotAllowed,
    /// A key type this verifier does not support.
    Unsupported,
}

impl KeyRefusal {
    pub fn reason(self) -> &'static str {
        match self {
            KeyRefusal::NotUsable => "not_usable",
            KeyRefusal::RsaTooSmall => "rsa_too_small",
            KeyRefusal::CurveNotAllowed => "curve_not_allowed",
            KeyRefusal::Unsupported => "unsupported_key_type",
        }
    }
}

impl Jwk {
    /// The key of one JWK, refused when it is not for signature verification or when this
    /// verifier does not support it (an encryption key, a short RSA key, an unknown curve).
    fn parse(value: Value) -> Result<Jwk, KeyRefusal> {
        let raw: RawJwk = serde_json::from_value(value).map_err(|_| KeyRefusal::NotUsable)?;
        if raw.usage.as_deref().is_some_and(|u| u != "sig")
            || raw
                .key_ops
                .as_ref()
                .is_some_and(|ops| !ops.iter().any(|o| o == "verify"))
        {
            return Err(KeyRefusal::NotUsable);
        }
        let field = |value: Option<&String>| b64(value).ok_or(KeyRefusal::NotUsable);
        let material = match raw.kty.as_str() {
            "RSA" => {
                let n = BigUint::from_bytes_be(&field(raw.n.as_ref())?);
                let e = BigUint::from_bytes_be(&field(raw.e.as_ref())?);
                let key = RsaPublicKey::new(n, e).map_err(|_| KeyRefusal::NotUsable)?;
                if key.n().bits() < MIN_RSA_BITS {
                    return Err(KeyRefusal::RsaTooSmall);
                }
                KeyMaterial::Rsa(key)
            }
            "EC" => {
                let point = [
                    &[0x04_u8][..],
                    &field(raw.x.as_ref())?,
                    &field(raw.y.as_ref())?,
                ]
                .concat();
                match raw.crv.as_deref().ok_or(KeyRefusal::NotUsable)? {
                    "P-256" => KeyMaterial::P256(
                        p256::ecdsa::VerifyingKey::from_sec1_bytes(&point)
                            .map_err(|_| KeyRefusal::NotUsable)?,
                    ),
                    "P-384" => KeyMaterial::P384(
                        p384::ecdsa::VerifyingKey::from_sec1_bytes(&point)
                            .map_err(|_| KeyRefusal::NotUsable)?,
                    ),
                    _ => return Err(KeyRefusal::CurveNotAllowed),
                }
            }
            "OKP" if raw.crv.as_deref() == Some("Ed25519") => {
                let bytes: [u8; 32] = field(raw.x.as_ref())?
                    .try_into()
                    .map_err(|_| KeyRefusal::NotUsable)?;
                KeyMaterial::Ed25519(
                    ed25519_dalek::VerifyingKey::from_bytes(&bytes)
                        .map_err(|_| KeyRefusal::NotUsable)?,
                )
            }
            _ => return Err(KeyRefusal::Unsupported),
        };
        Ok(Jwk {
            kid: raw.kid,
            alg: raw.alg,
            material,
        })
    }

    fn allows(&self, alg: Algorithm) -> bool {
        let family = matches!(
            (&self.material, alg),
            (
                KeyMaterial::Rsa(_),
                Algorithm::Rs256 | Algorithm::Rs384 | Algorithm::Rs512 | Algorithm::Ps256
            ) | (KeyMaterial::P256(_), Algorithm::Es256)
                | (KeyMaterial::P384(_), Algorithm::Es384)
                | (KeyMaterial::Ed25519(_), Algorithm::EdDsa)
        );
        family && self.alg.as_deref().is_none_or(|a| a == alg.name())
    }

    fn verify(&self, alg: Algorithm, message: &[u8], signature: &[u8]) -> bool {
        match (&self.material, alg) {
            (KeyMaterial::Rsa(key), Algorithm::Rs256) => {
                pkcs1v15_ok!(Sha256, key, message, signature)
            }
            (KeyMaterial::Rsa(key), Algorithm::Rs384) => {
                pkcs1v15_ok!(Sha384, key, message, signature)
            }
            (KeyMaterial::Rsa(key), Algorithm::Rs512) => {
                pkcs1v15_ok!(Sha512, key, message, signature)
            }
            (KeyMaterial::Rsa(key), Algorithm::Ps256) => pss::Signature::try_from(signature)
                .is_ok_and(|sig| {
                    pss::VerifyingKey::<Sha256>::new(key.clone())
                        .verify(message, &sig)
                        .is_ok()
                }),
            (KeyMaterial::P256(key), Algorithm::Es256) => {
                p256::ecdsa::Signature::from_slice(signature)
                    .is_ok_and(|sig| key.verify(message, &sig).is_ok())
            }
            (KeyMaterial::P384(key), Algorithm::Es384) => {
                p384::ecdsa::Signature::from_slice(signature)
                    .is_ok_and(|sig| key.verify(message, &sig).is_ok())
            }
            (KeyMaterial::Ed25519(key), Algorithm::EdDsa) => {
                ed25519_dalek::Signature::from_slice(signature)
                    .is_ok_and(|sig| key.verify_strict(message, &sig).is_ok())
            }
            _ => false,
        }
    }
}

/// The verification keys of a JWK Set document.
pub struct KeySet {
    keys: Vec<Jwk>,
}

impl KeySet {
    /// The usable keys of `document`; `None` when it is not a JWK Set or holds no usable key.
    pub fn parse(document: &[u8]) -> Option<KeySet> {
        KeySet::parse_reporting(document).ok().map(|(keys, _)| keys)
    }

    /// [`KeySet::parse`] that also names the rule each refused key broke, in document order, so a
    /// caller can say why a key is not trusted (a short RSA key, a curve off the list). When no key
    /// is usable the refusals are the error; an empty error means the document is not a JWK Set or
    /// holds more than the allowed number of keys.
    pub fn parse_reporting(document: &[u8]) -> Result<(KeySet, Vec<KeyRefusal>), Vec<KeyRefusal>> {
        #[derive(Deserialize)]
        struct Document {
            keys: Vec<Value>,
        }
        let document: Document = serde_json::from_slice(document).map_err(|_| Vec::new())?;
        if document.keys.len() > MAX_KEYS {
            return Err(Vec::new());
        }
        let (mut keys, mut refused) = (Vec::new(), Vec::new());
        for value in document.keys {
            match Jwk::parse(value) {
                Ok(key) => keys.push(key),
                Err(refusal) => refused.push(refusal),
            }
        }
        if keys.is_empty() {
            Err(refused)
        } else {
            Ok((KeySet { keys }, refused))
        }
    }

    fn candidates<'a>(
        &'a self,
        alg: Algorithm,
        kid: Option<&'a str>,
    ) -> impl Iterator<Item = &'a Jwk> {
        self.keys
            .iter()
            .filter(move |k| k.allows(alg) && (kid.is_none() || k.kid.as_deref() == kid))
    }

    /// Whether some key of the set carries `kid` and may verify `alg`.
    pub fn has_key_for(&self, alg: Algorithm, kid: Option<&str>) -> bool {
        self.candidates(alg, kid).next().is_some()
    }

    fn verify(&self, alg: Algorithm, kid: Option<&str>, message: &[u8], signature: &[u8]) -> bool {
        self.candidates(alg, kid)
            .any(|key| key.verify(alg, message, signature))
    }
}

/// Why a compact JWS was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JwsError {
    Malformed,
    Algorithm,
    Signature,
}

impl JwsError {
    pub fn reason(self) -> &'static str {
        match self {
            JwsError::Malformed => "malformed",
            JwsError::Algorithm => "alg",
            JwsError::Signature => "signature",
        }
    }
}

/// A compact JWS whose header and payload parsed but whose signature is not checked yet.
pub struct Jws {
    pub alg: Algorithm,
    pub kid: Option<String>,
    pub claims: Map<String, Value>,
    signing_input: String,
    signature: Vec<u8>,
}

/// The payload of a compact JWS as a JSON object, nothing else checked.
pub fn unverified_payload(token: &str) -> Option<Map<String, Value>> {
    if token.len() > MAX_TOKEN_BYTES {
        return None;
    }
    let mut parts = token.split('.');
    let (Some(_), Some(payload), Some(_), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload).ok()?).ok()
}

impl Jws {
    /// Splits and decodes `token`. A header with `crit`, or without an algorithm on the list,
    /// is refused here.
    pub fn parse(token: &str) -> Result<Jws, JwsError> {
        if token.len() > MAX_TOKEN_BYTES {
            return Err(JwsError::Malformed);
        }
        let mut parts = token.split('.');
        let (Some(header), Some(payload), Some(signature), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(JwsError::Malformed);
        };
        let (signing_input, _) = token.rsplit_once('.').ok_or(JwsError::Malformed)?;
        let decode = |part: &str| {
            URL_SAFE_NO_PAD
                .decode(part)
                .map_err(|_| JwsError::Malformed)
        };
        let header: Map<String, Value> =
            serde_json::from_slice(&decode(header)?).map_err(|_| JwsError::Malformed)?;
        let claims: Map<String, Value> =
            serde_json::from_slice(&decode(payload)?).map_err(|_| JwsError::Malformed)?;
        if header.contains_key("crit") {
            return Err(JwsError::Algorithm);
        }
        let alg = header
            .get("alg")
            .and_then(Value::as_str)
            .and_then(Algorithm::parse)
            .ok_or(JwsError::Algorithm)?;
        let kid = match header.get("kid") {
            None => None,
            Some(Value::String(kid)) => Some(kid.clone()),
            Some(_) => return Err(JwsError::Malformed),
        };
        Ok(Jws {
            alg,
            kid,
            claims,
            signing_input: signing_input.to_owned(),
            signature: decode(signature)?,
        })
    }

    /// Checks the signature against `keys`.
    pub fn verify(&self, keys: &KeySet) -> Result<(), JwsError> {
        if keys.verify(
            self.alg,
            self.kid.as_deref(),
            self.signing_input.as_bytes(),
            &self.signature,
        ) {
            Ok(())
        } else {
            Err(JwsError::Signature)
        }
    }
}

/// A private signing key. The family decides the algorithm: Ed25519 signs `EdDSA`, P-256 signs
/// `ES256`, RSA signs `RS256`.
pub enum SigningKey {
    Ed25519(ed25519_dalek::SigningKey),
    P256(p256::ecdsa::SigningKey),
    Rsa(rsa::RsaPrivateKey),
}

impl std::fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SigningKey(..)")
    }
}

impl SigningKey {
    pub fn algorithm(&self) -> Algorithm {
        match self {
            SigningKey::Ed25519(_) => Algorithm::EdDsa,
            SigningKey::P256(_) => Algorithm::Es256,
            SigningKey::Rsa(_) => Algorithm::Rs256,
        }
    }

    /// The public half of an Ed25519 key as a JWK for a JWK Set (RFC 8037); `None` for the other
    /// families, which the gateway does not sign its own tokens with.
    pub fn ed25519_public_jwk(&self, kid: &str) -> Option<Value> {
        let SigningKey::Ed25519(key) = self else {
            return None;
        };
        Some(serde_json::json!({
            "kty": "OKP",
            "crv": "Ed25519",
            "x": URL_SAFE_NO_PAD.encode(key.verifying_key().to_bytes()),
            "kid": kid,
            "alg": Algorithm::EdDsa.name(),
            "use": "sig",
        }))
    }

    /// The public half of an RSA key as an `RS256` JWK for a JWK Set (RFC 7518 section 6.3);
    /// `None` for the other families and for a key below the minimum size, which
    /// [`sign_compact`] refuses to sign with.
    pub fn rsa_public_jwk(&self, kid: &str) -> Option<Value> {
        let SigningKey::Rsa(key) = self else {
            return None;
        };
        if key.n().bits() < MIN_RSA_BITS {
            return None;
        }
        Some(serde_json::json!({
            "kty": "RSA",
            "n": URL_SAFE_NO_PAD.encode(key.n().to_bytes_be()),
            "e": URL_SAFE_NO_PAD.encode(key.e().to_bytes_be()),
            "kid": kid,
            "alg": Algorithm::Rs256.name(),
            "use": "sig",
        }))
    }

    /// Parses an unencrypted PEM private key: PKCS#8 of any family, SEC1 `EC PRIVATE KEY` (P-256)
    /// or PKCS#1 `RSA PRIVATE KEY`. `None` for anything else, including public keys.
    pub fn from_pem(pem: &str) -> Option<SigningKey> {
        let (label, der) = pem_rfc7468::decode_vec(pem.trim().as_bytes()).ok()?;
        let der = Zeroizing::new(der);
        match label {
            "PRIVATE KEY" => from_pkcs8(&der),
            "EC PRIVATE KEY" => p256::SecretKey::from_sec1_der(&der)
                .ok()
                .map(|secret| SigningKey::P256(secret.into())),
            "RSA PRIVATE KEY" => rsa::RsaPrivateKey::from_pkcs1_der(&der)
                .ok()
                .map(SigningKey::Rsa),
            _ => None,
        }
    }
}

fn from_pkcs8(der: &[u8]) -> Option<SigningKey> {
    ed25519_dalek::SigningKey::from_pkcs8_der(der)
        .ok()
        .map(SigningKey::Ed25519)
        .or_else(|| {
            p256::ecdsa::SigningKey::from_pkcs8_der(der)
                .ok()
                .map(SigningKey::P256)
        })
        .or_else(|| {
            rsa::RsaPrivateKey::from_pkcs8_der(der)
                .ok()
                .map(SigningKey::Rsa)
        })
}

/// Why a token could not be signed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignError {
    WeakKey,
    Encoding,
}

/// A compact JWS over `claims`. The header holds `alg` (from the key family), `typ` and `kid`
/// only. An RSA key below 2048 bits is refused.
pub fn sign_compact(
    key: &SigningKey,
    kid: Option<&str>,
    claims: &Map<String, Value>,
) -> Result<String, SignError> {
    if let SigningKey::Rsa(rsa_key) = key
        && rsa::traits::PublicKeyParts::n(rsa_key).bits() < MIN_RSA_BITS
    {
        return Err(SignError::WeakKey);
    }
    let mut header = Map::new();
    header.insert(
        "alg".to_owned(),
        Value::String(key.algorithm().name().to_owned()),
    );
    header.insert("typ".to_owned(), Value::String("JWT".to_owned()));
    if let Some(kid) = kid {
        header.insert("kid".to_owned(), Value::String(kid.to_owned()));
    }
    let encode = |value: &Map<String, Value>| {
        serde_json::to_vec(value)
            .map(|bytes| URL_SAFE_NO_PAD.encode(bytes))
            .map_err(|_| SignError::Encoding)
    };
    let signing_input = format!("{}.{}", encode(&header)?, encode(claims)?);
    let signature = match key {
        SigningKey::Ed25519(key) => key.sign(signing_input.as_bytes()).to_bytes().to_vec(),
        SigningKey::P256(key) => {
            let signature: p256::ecdsa::Signature = key.sign(signing_input.as_bytes());
            signature.to_bytes().to_vec()
        }
        // The randomized signer blinds the private-key operation (RUSTSEC-2023-0071, deny.toml).
        SigningKey::Rsa(key) => pkcs1v15::SigningKey::<Sha256>::new(key.clone())
            .try_sign_with_rng(&mut OsRng, signing_input.as_bytes())
            .map_err(|_| SignError::Encoding)?
            .to_vec(),
    };
    Ok(format!(
        "{signing_input}.{}",
        URL_SAFE_NO_PAD.encode(signature)
    ))
}
