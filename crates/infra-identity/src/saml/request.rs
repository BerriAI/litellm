//! The `AuthnRequest` of the HTTP-Redirect binding (SAML bindings 3.4): deflated, base64 encoded,
//! and, when the provider asks for signed requests, signed over the query string with the SP key.

use std::io::Write;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use flate2::Compression;
use flate2::write::DeflateEncoder;
use litellm_domain::identity::provider::SamlConfig;
use litellm_ports::identity::{SamlRejection, SpKeys};
use rsa::pkcs8::DecodePrivateKey;
use rsa::rand_core::OsRng;
use rsa::signature::{RandomizedSigner, SignatureEncoding};
use sha2::Sha256;
use url::{Url, form_urlencoded};

use super::metadata::{NS_SAML, NS_SAMLP, parse_idp_metadata};

const POST_BINDING: &str = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST";
const RSA_SHA256: &str = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256";
const REQUEST_ID_BYTES: usize = 16;

/// A fresh request: its id (also sent as `RelayState`, which a signature then covers) and the URL
/// of the identity provider's single sign-on service with the request in its query.
pub(crate) fn authn_request(
    cfg: &SamlConfig,
    sp_keys: Option<&SpKeys>,
    acs: &Url,
) -> Result<(String, Url), SamlRejection> {
    let endpoint = parse_idp_metadata(&cfg.idp_metadata_xml, &cfg.idp_entity_id)?
        .sso_redirect
        .ok_or(SamlRejection::Configuration)?;
    let id = format!("_{}", hex::encode(rand::random::<[u8; REQUEST_ID_BYTES]>()));
    let xml = request_xml(cfg, &id, &endpoint, acs);
    let query = redirect_query(cfg, sp_keys, &xml, &id)?;
    let mut url = endpoint;
    let joined = match url.query() {
        Some(existing) if !existing.is_empty() => format!("{existing}&{query}"),
        _ => query,
    };
    url.set_query(Some(&joined));
    Ok((id, url))
}

fn request_xml(cfg: &SamlConfig, id: &str, endpoint: &Url, acs: &Url) -> String {
    let issue_instant = jiff::Timestamp::now().strftime("%Y-%m-%dT%H:%M:%SZ");
    let policy = cfg
        .nameid_format
        .as_deref()
        .map_or_else(String::new, |format| {
            format!(
                "<samlp:NameIDPolicy Format=\"{}\" AllowCreate=\"true\"/>",
                escape(format)
            )
        });
    format!(
        "<samlp:AuthnRequest xmlns:samlp=\"{NS_SAMLP}\" xmlns:saml=\"{NS_SAML}\" ID=\"{id}\" Version=\"2.0\" IssueInstant=\"{issue_instant}\" Destination=\"{destination}\" ProtocolBinding=\"{POST_BINDING}\" AssertionConsumerServiceURL=\"{acs}\"><saml:Issuer>{issuer}</saml:Issuer>{policy}</samlp:AuthnRequest>",
        destination = escape(endpoint.as_str()),
        acs = escape(acs.as_str()),
        issuer = escape(&cfg.sp_entity_id),
    )
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn redirect_query(
    cfg: &SamlConfig,
    sp_keys: Option<&SpKeys>,
    xml: &str,
    relay_state: &str,
) -> Result<String, SamlRejection> {
    let mut deflater = DeflateEncoder::new(Vec::new(), Compression::default());
    deflater
        .write_all(xml.as_bytes())
        .map_err(|_| SamlRejection::Configuration)?;
    let deflated = deflater
        .finish()
        .map_err(|_| SamlRejection::Configuration)?;
    let encode =
        |value: &str| form_urlencoded::byte_serialize(value.as_bytes()).collect::<String>();
    let base = format!(
        "SAMLRequest={}&RelayState={}",
        encode(&STANDARD.encode(deflated)),
        encode(relay_state)
    );
    if !cfg.authn_requests_signed {
        return Ok(base);
    }
    let key = &sp_keys
        .ok_or(SamlRejection::Configuration)?
        .current
        .key_pem();
    let signing_key = SigningKey::parse(key.expose())?;
    let signed_part = format!("{base}&SigAlg={}", encode(signing_key.algorithm()));
    let signature = signing_key.sign_bytes(signed_part.as_bytes());
    Ok(format!(
        "{signed_part}&Signature={}",
        encode(&STANDARD.encode(signature))
    ))
}

/// The SP private key for a signed request. Only RSA is accepted: the EC curves of this workspace sit
/// on `crypto-bigint` 0.5.5, which RUSTSEC-2026-0387 says leaks timing, and `saml_start` signs on an
/// unauthenticated route. An EC keypair can still be published in metadata.
struct SigningKey(rsa::pkcs1v15::SigningKey<Sha256>);

impl SigningKey {
    fn parse(pem: &str) -> Result<SigningKey, SamlRejection> {
        rsa::RsaPrivateKey::from_pkcs8_pem(pem)
            .map(|key| SigningKey(rsa::pkcs1v15::SigningKey::new(key)))
            .map_err(|_| SamlRejection::Configuration)
    }

    fn algorithm(&self) -> &'static str {
        RSA_SHA256
    }

    fn sign_bytes(&self, data: &[u8]) -> Vec<u8> {
        self.0.sign_with_rng(&mut OsRng, data).to_vec()
    }
}
