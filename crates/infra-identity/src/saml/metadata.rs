//! SAML metadata: reading the signing certificates and the redirect endpoint out of an identity
//! provider's metadata, and writing the metadata of this service provider.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_domain::identity::provider::SamlConfig;
use litellm_ports::identity::{IdpMetadataStatus, SamlRejection, SpKeypair, SpKeys};
use uppsala::{Document, NodeId, Parser};
use url::Url;

use super::guard::NS_DS;

pub(crate) const NS_MD: &str = "urn:oasis:names:tc:SAML:2.0:metadata";
pub(crate) const NS_SAML: &str = "urn:oasis:names:tc:SAML:2.0:assertion";
const REDIRECT_BINDING: &str = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect";
const POST_BINDING: &str = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST";
pub(crate) const NS_SAMLP: &str = "urn:oasis:names:tc:SAML:2.0:protocol";
const PROTOCOL: &str = NS_SAMLP;
const MAX_METADATA_BYTES: usize = 1024 * 1024;
const MAX_CERTIFICATES: usize = 8;
const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
const END: &str = "-----END CERTIFICATE-----";

/// What a login needs from the identity provider's metadata.
pub(crate) struct IdpMetadata {
    pub signing_certificates: Vec<Vec<u8>>,
    pub sso_redirect: Option<Url>,
}

/// Reads the `IDPSSODescriptor` of the entity `entity_id`. The metadata is configuration an
/// administrator pasted, not a message from the network, but it is parsed with the same strict
/// parser.
pub(crate) fn parse_idp_metadata(xml: &str, entity_id: &str) -> Result<IdpMetadata, SamlRejection> {
    if xml.len() > MAX_METADATA_BYTES {
        return Err(SamlRejection::Configuration);
    }
    let doc = Parser::new()
        .with_forbid_dtd(true)
        .parse(xml)
        .map_err(|_| SamlRejection::Configuration)?;
    let entity = doc
        .get_elements_by_tag_name_ns(NS_MD, "EntityDescriptor")
        .into_iter()
        .find(|e| doc.get_attribute(*e, "entityID") == Some(entity_id))
        .ok_or(SamlRejection::Configuration)?;
    let idp = doc
        .first_child_element_by_name_ns(entity, NS_MD, "IDPSSODescriptor")
        .ok_or(SamlRejection::Configuration)?;
    let signing_certificates = signing_certificates(&doc, idp)?;
    if signing_certificates.is_empty() {
        return Err(SamlRejection::Configuration);
    }
    Ok(IdpMetadata {
        signing_certificates,
        sso_redirect: redirect_endpoint(&doc, idp),
    })
}

fn signing_certificates(doc: &Document<'_>, idp: NodeId) -> Result<Vec<Vec<u8>>, SamlRejection> {
    let mut certificates = Vec::new();
    for descriptor in doc.child_elements_by_name_ns(idp, NS_MD, "KeyDescriptor") {
        if !matches!(doc.get_attribute(descriptor, "use"), None | Some("signing")) {
            continue;
        }
        for certificate in doc.get_elements_by_tag_name_ns(NS_DS, "X509Certificate") {
            if !doc.ancestors(certificate).contains(&descriptor) {
                continue;
            }
            if certificates.len() == MAX_CERTIFICATES {
                return Err(SamlRejection::Configuration);
            }
            certificates.push(decode_certificate(&doc.text_content_deep(certificate))?);
        }
    }
    Ok(certificates)
}

pub(crate) fn decode_certificate(base64_text: &str) -> Result<Vec<u8>, SamlRejection> {
    let compact: String = base64_text.split_ascii_whitespace().collect();
    STANDARD
        .decode(compact)
        .map_err(|_| SamlRejection::Configuration)
}

fn redirect_endpoint(doc: &Document<'_>, idp: NodeId) -> Option<Url> {
    doc.child_elements_by_name_ns(idp, NS_MD, "SingleSignOnService")
        .into_iter()
        .filter(|s| doc.get_attribute(*s, "Binding") == Some(REDIRECT_BINDING))
        .filter_map(|s| doc.get_attribute(s, "Location"))
        .filter_map(|location| Url::parse(location).ok())
        .find(|url| matches!(url.scheme(), "https" | "http") && url.host_str().is_some())
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// The leaf certificate of a PEM chain as base64 of its DER.
fn leaf_base64(pair: &SpKeypair) -> Result<String, SamlRejection> {
    let chain = pair.cert_chain_pem();
    let start = chain.find(BEGIN).ok_or(SamlRejection::Configuration)?;
    let block = chain.get(start..).ok_or(SamlRejection::Configuration)?;
    let end = block.find(END).ok_or(SamlRejection::Configuration)? + END.len();
    let pem = block
        .as_bytes()
        .get(..end)
        .ok_or(SamlRejection::Configuration)?;
    let (_, der) = pem_rfc7468::decode_vec(pem).map_err(|_| SamlRejection::Configuration)?;
    Ok(STANDARD.encode(der))
}

fn key_descriptor(pair: &SpKeypair) -> Result<String, SamlRejection> {
    Ok(format!(
        "<md:KeyDescriptor use=\"signing\"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>{}</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>",
        leaf_base64(pair)?
    ))
}

/// The service provider's metadata: its entity id, the POST ACS, whether it signs requests, and the
/// certificate of every keypair (the next one is published ahead of a rotation).
pub(crate) fn sp_metadata_xml(
    cfg: &SamlConfig,
    sp_keys: Option<&SpKeys>,
    acs: &Url,
) -> Result<String, SamlRejection> {
    let keys = match sp_keys {
        Some(keys) => std::iter::once(&keys.current)
            .chain(keys.next.as_ref())
            .map(key_descriptor)
            .collect::<Result<String, _>>()?,
        None => String::new(),
    };
    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><md:EntityDescriptor xmlns:md=\"{NS_MD}\" xmlns:ds=\"{NS_DS}\" entityID=\"{entity}\"><md:SPSSODescriptor AuthnRequestsSigned=\"{signed}\" WantAssertionsSigned=\"true\" protocolSupportEnumeration=\"{PROTOCOL}\">{keys}<md:NameIDFormat>{format}</md:NameIDFormat><md:AssertionConsumerService Binding=\"{POST_BINDING}\" Location=\"{location}\" index=\"0\" isDefault=\"true\"/></md:SPSSODescriptor></md:EntityDescriptor>",
        entity = escape(&cfg.sp_entity_id),
        signed = cfg.authn_requests_signed,
        format = escape(cfg.nameid_format.as_deref().unwrap_or(UNSPECIFIED)),
        location = escape(acs.as_str()),
    ))
}

const UNSPECIFIED: &str = "urn:oasis:names:tc:SAML:1.1:nameid-format:unspecified";

const SOON_SECONDS: i64 = 30 * 24 * 3600;

/// Whether any pinned signing certificate of the metadata has ended at `now`, and whether one
/// ends within 30 days. A certificate that cannot be read is a configuration error.
pub(crate) fn certificate_status(
    cfg: &SamlConfig,
    now: jiff::Timestamp,
) -> Result<IdpMetadataStatus, SamlRejection> {
    use der::Decode;
    let metadata = parse_idp_metadata(&cfg.idp_metadata_xml, &cfg.idp_entity_id)?;
    let now_s = now.as_second();
    let mut status = IdpMetadataStatus {
        expired: false,
        expires_within_30_days: false,
    };
    for der in &metadata.signing_certificates {
        let certificate =
            x509_cert::Certificate::from_der(der).map_err(|_| SamlRejection::Configuration)?;
        let end = i64::try_from(
            certificate
                .tbs_certificate
                .validity
                .not_after
                .to_unix_duration()
                .as_secs(),
        )
        .map_err(|_| SamlRejection::Configuration)?;
        status.expired |= end <= now_s;
        status.expires_within_30_days |= end > now_s && end - now_s <= SOON_SECONDS;
    }
    Ok(status)
}
