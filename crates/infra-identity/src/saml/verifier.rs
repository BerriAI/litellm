//! The [`SamlVerifier`] on `bergshamra` (adr_034). The library only answers whether a signature
//! holds and which nodes it covers; which node a login may be read from, and every other rule of
//! the profile, is decided here.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bergshamra_dsig::verify::verify_all_document_with_source;
use bergshamra_dsig::{DsigContext, VerifyResult};
use bergshamra_keys::loader::load_x509_cert_der;
use bergshamra_keys::{Key, KeysManager};
use litellm_domain::identity::provider::SamlConfig;
use litellm_ports::identity::{
    IdpMetadataStatus, SamlExpectations, SamlRejection, SamlVerifier, SpKeys, VerifiedSaml,
};
use litellm_util::jws::MIN_RSA_BITS;
use rsa::pkcs8::DecodePublicKey;
use rsa::traits::PublicKeyParts;
use uppsala::{Document, NodeId};
use url::Url;

use super::assertion::{self, Located};
use super::guard::{self, MAX_RESPONSE_BYTES, NS_DS};
use super::metadata::{certificate_status, parse_idp_metadata, sp_metadata_xml};
use super::request;

/// Base64 grows its input by a third; whitespace in it is ignored, so this bounds the text before
/// any of it is decoded.
const MAX_ENCODED_BYTES: usize = MAX_RESPONSE_BYTES / 3 * 4 + 1024;
/// Past [`require_coverage`] the consumed assertion is covered by a verified signature, so the
/// email it carries is the identity provider's own statement.
const ASSERTION_COVERED: bool = true;
const TRUSTED_KEY_ALGORITHMS: [&str; 4] = ["RSA", "EC-P256", "EC-P384", "EC-P521"];

#[derive(Debug, Clone, Copy, Default)]
pub struct BergshamraSamlVerifier;

impl BergshamraSamlVerifier {
    pub fn new() -> BergshamraSamlVerifier {
        BergshamraSamlVerifier
    }
}

impl SamlVerifier for BergshamraSamlVerifier {
    fn authn_request(
        &self,
        cfg: &SamlConfig,
        sp_keys: Option<&SpKeys>,
        acs: &Url,
    ) -> Result<(String, Url), SamlRejection> {
        request::authn_request(cfg, sp_keys, acs)
    }

    fn verify(
        &self,
        cfg: &SamlConfig,
        _sp_keys: Option<&SpKeys>,
        saml_response_b64: &str,
        exp: &SamlExpectations,
    ) -> Result<VerifiedSaml, SamlRejection> {
        let decoded = decode_response(saml_response_b64)?;
        guard::pre_parse(&decoded)?;
        let signed = guard::parse_signed_document(&decoded)?;
        guard::preflight_signatures(&signed.doc, &cfg.allowed_signature_algorithms)?;
        let located = assertion::locate(&signed.doc)?;
        let pinned =
            parse_idp_metadata(&cfg.idp_metadata_xml, &cfg.idp_entity_id)?.signing_certificates;
        let covered = covered_nodes(&signed.doc, signed.text, &pinned)?;
        require_coverage(&signed.doc, located, &covered, cfg)?;
        let checked = assertion::check(&signed.doc, located, cfg, exp)?;
        Ok(VerifiedSaml {
            assertion_id: checked.assertion_id,
            not_on_or_after: checked.not_on_or_after,
            assertion: assertion::to_verified_assertion(
                exp.provider,
                cfg,
                &checked.extracted,
                ASSERTION_COVERED,
            ),
        })
    }

    fn sp_metadata(
        &self,
        cfg: &SamlConfig,
        sp_keys: Option<&SpKeys>,
        acs: &Url,
    ) -> Result<String, SamlRejection> {
        sp_metadata_xml(cfg, sp_keys, acs)
    }

    fn check_idp_metadata(
        &self,
        cfg: &SamlConfig,
        now: jiff::Timestamp,
    ) -> Result<IdpMetadataStatus, SamlRejection> {
        certificate_status(cfg, now)
    }
}

fn decode_response(saml_response_b64: &str) -> Result<Vec<u8>, SamlRejection> {
    if saml_response_b64.len() > MAX_ENCODED_BYTES {
        return Err(SamlRejection::TooLarge);
    }
    let compact: String = saml_response_b64.split_ascii_whitespace().collect();
    STANDARD
        .decode(compact)
        .map_err(|_| SamlRejection::BadEncoding)
}

/// The keys of the identity provider's metadata that may sign: RSA of at least 2048 bits and EC only,
/// so an HMAC, DSA or weak RSA key can never be offered to the library.
fn pinned_keys(certificates: &[Vec<u8>]) -> Result<KeysManager, SamlRejection> {
    let mut manager = KeysManager::new();
    for certificate in certificates {
        if let Ok(key) = load_x509_cert_der(certificate)
            && TRUSTED_KEY_ALGORITHMS.contains(&key.algorithm_name())
            && strong_enough(&key)
        {
            manager.add_key(key);
        }
    }
    if manager.is_empty() {
        return Err(SamlRejection::UntrustedKey);
    }
    Ok(manager)
}

fn strong_enough(key: &Key) -> bool {
    if key.algorithm_name() != "RSA" {
        return true;
    }
    key.to_spki_der()
        .and_then(|der| rsa::RsaPublicKey::from_public_key_der(&der).ok())
        .is_some_and(|public| public.n().bits() >= MIN_RSA_BITS)
}

/// Verifies every signature of the document with only the pinned keys, on a context that ignores
/// the keys a signature brings along, and returns the nodes the signatures cover. One signature
/// that does not hold fails the whole response.
fn covered_nodes(
    doc: &Document<'_>,
    text: &str,
    pinned: &[Vec<u8>],
) -> Result<Vec<NodeId>, SamlRejection> {
    if doc
        .get_elements_by_tag_name_ns(NS_DS, "Signature")
        .is_empty()
    {
        return Err(SamlRejection::Structure("unsigned_assertion"));
    }
    let context = DsigContext::new(pinned_keys(pinned)?);
    let results = verify_all_document_with_source(&context, doc, Some(text))
        .map_err(|_| rejection_for_failed_signature(doc, pinned))?;
    let mut covered = Vec::new();
    for result in results {
        let VerifyResult::Valid { references, .. } = result else {
            return Err(rejection_for_failed_signature(doc, pinned));
        };
        for reference in references {
            if !reference.digest_verified {
                return Err(SamlRejection::Signature);
            }
            let node = if reference.uri.is_empty() {
                doc.document_element()
            } else {
                reference.resolved_node
            };
            covered.extend(node);
        }
    }
    Ok(covered)
}

/// A signature that fails is untrusted when it names a certificate other than the pinned ones,
/// and plainly invalid otherwise.
fn rejection_for_failed_signature(doc: &Document<'_>, pinned: &[Vec<u8>]) -> SamlRejection {
    let foreign = doc
        .get_elements_by_tag_name_ns(NS_DS, "X509Certificate")
        .into_iter()
        .filter_map(|node| {
            let compact: String = doc
                .text_content_deep(node)
                .split_ascii_whitespace()
                .collect();
            STANDARD.decode(compact).ok()
        })
        .any(|certificate| !pinned.contains(&certificate));
    if foreign {
        SamlRejection::UntrustedKey
    } else {
        SamlRejection::Signature
    }
}

/// The consumed assertion must be what a verified signature covers: itself, or (when the provider
/// does not insist on signed assertions) the response around it.
fn require_coverage(
    doc: &Document<'_>,
    located: Located,
    covered: &[NodeId],
    cfg: &SamlConfig,
) -> Result<(), SamlRejection> {
    let assertion_signed = covered.contains(&located.assertion);
    let response_signed = covered.contains(&located.root);
    if assertion_signed || (response_signed && !cfg.want_assertions_signed) {
        return Ok(());
    }
    let elsewhere = covered.iter().any(|node| {
        doc.element(*node)
            .is_some_and(|e| e.name.local_name == "Response" || e.name.local_name == "Assertion")
    });
    Err(SamlRejection::Structure(if elsewhere && !response_signed {
        "assertion_outside_signed_response"
    } else {
        "unsigned_assertion"
    }))
}
