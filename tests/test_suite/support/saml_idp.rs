//! A SAML identity provider that exists only as a response constructor: it signs responses and
//! assertions with real keys (enveloped signature, exc-c14n, through `bergshamra-dsig`) and
//! rewrites them into the attack shapes of the SAML literature. It is a test scaffold. The
//! gateway never links it, and the live Keycloak cases replace it with a real provider.

use std::process::Command;
use std::sync::OnceLock;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bergshamra_dsig::DsigContext;
use bergshamra_dsig::sign::sign_document_node;
use bergshamra_keys::loader::load_pem_auto;
use bergshamra_keys::{Key, KeysManager};
use jiff::{SignedDuration, Timestamp};

pub const SP_ENTITY: &str = "https://gw.example.test/auth/v1/saml/metadata";
pub const ACS: &str = "https://gw.example.test/auth/v1/saml/acs";
pub const IDP_ENTITY: &str = "https://idp.example.test/realms/acme";
pub const SSO_URL: &str = "https://idp.example.test/realms/acme/protocol/saml";

pub const RSA_SHA256: &str = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256";
pub const RSA_SHA1: &str = "http://www.w3.org/2000/09/xmldsig#rsa-sha1";
pub const ECDSA_SHA256: &str = "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha256";
pub const SHA256: &str = "http://www.w3.org/2001/04/xmlenc#sha256";
pub const SHA384: &str = "http://www.w3.org/2001/04/xmldsig-more#sha384";
pub const SHA512: &str = "http://www.w3.org/2001/04/xmlenc#sha512";
pub const SHA1: &str = "http://www.w3.org/2000/09/xmldsig#sha1";
pub const EXC_C14N: &str = "http://www.w3.org/2001/10/xml-exc-c14n#";
pub const ENVELOPED: &str = "http://www.w3.org/2000/09/xmldsig#enveloped-signature";
const NS_DS: &str = "http://www.w3.org/2000/09/xmldsig#";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    Rsa2048,
    Rsa1024,
    EcP256,
    ExpiredRsa2048,
    SoonExpiring,
    Dsa1024,
}

/// A signing key with its self-signed certificate, made with the `openssl` command line.
#[derive(Debug, Clone)]
pub struct IdpKey {
    pub key_pem: String,
    pub cert_pem: String,
    pub cert_der: Vec<u8>,
}

impl IdpKey {
    fn generate(kind: KeyKind, name: &str) -> IdpKey {
        let dir = litellm_test_suite::dist_dir(name).unwrap();
        let key = dir.join("key.pem");
        let cert = dir.join("cert.pem");
        let (newkey, extra): (String, &[&str]) = match kind {
            KeyKind::Rsa2048 => ("rsa:2048".to_owned(), &["-days", "3650"]),
            KeyKind::Rsa1024 => ("rsa:1024".to_owned(), &["-days", "3650"]),
            KeyKind::EcP256 => (
                "ec".to_owned(),
                &["-pkeyopt", "ec_paramgen_curve:P-256", "-days", "3650"],
            ),
            KeyKind::Dsa1024 => (dsa_param(&dir), &["-days", "3650"]),
            KeyKind::SoonExpiring => ("rsa:2048".to_owned(), &["-days", "10"]),
            KeyKind::ExpiredRsa2048 => (
                "rsa:2048".to_owned(),
                &[
                    "-not_before",
                    "20200101000000Z",
                    "-not_after",
                    "20200102000000Z",
                ],
            ),
        };
        let output = Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                newkey.as_str(),
                "-nodes",
                "-subj",
            ])
            .arg(format!("/CN={name}"))
            .args(extra)
            .arg("-keyout")
            .arg(&key)
            .arg("-out")
            .arg(&cert)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let cert_pem = std::fs::read_to_string(&cert).unwrap();
        IdpKey {
            key_pem: std::fs::read_to_string(&key).unwrap(),
            cert_der: pem_body(&cert_pem),
            cert_pem,
        }
    }

    pub fn cert_b64(&self) -> String {
        STANDARD.encode(&self.cert_der)
    }

    fn signing_key(&self) -> Key {
        load_pem_auto(self.key_pem.as_bytes(), None).unwrap()
    }
}

fn dsa_param(dir: &std::path::Path) -> String {
    let params = dir.join("dsa_params.pem");
    let output = Command::new("openssl")
        .args(["dsaparam", "-out"])
        .arg(&params)
        .arg("1024")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    format!("dsa:{}", params.display())
}

fn pem_body(pem: &str) -> Vec<u8> {
    let body: String = pem.lines().filter(|l| !l.starts_with("-----")).collect();
    STANDARD.decode(body).unwrap()
}

fn cached(cell: &'static OnceLock<IdpKey>, kind: KeyKind, name: &str) -> &'static IdpKey {
    cell.get_or_init(|| IdpKey::generate(kind, name))
}

pub fn rsa_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::Rsa2048, "saml_idp_rsa2048")
}

pub fn second_rsa_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::Rsa2048, "saml_idp_rsa2048_other")
}

pub fn weak_rsa_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::Rsa1024, "saml_idp_rsa1024")
}

pub fn ec_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::EcP256, "saml_idp_p256")
}

pub fn dsa_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::Dsa1024, "saml_idp_dsa")
}

pub fn soon_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::SoonExpiring, "saml_idp_soon")
}

pub fn expired_key() -> &'static IdpKey {
    static CELL: OnceLock<IdpKey> = OnceLock::new();
    cached(&CELL, KeyKind::ExpiredRsa2048, "saml_idp_expired")
}

/// IdP metadata that pins `keys` as signing certificates.
pub fn metadata_xml(keys: &[&IdpKey]) -> String {
    let descriptors: String = keys
        .iter()
        .map(|k| {
            format!(
                "<md:KeyDescriptor use=\"signing\"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>{}</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>",
                k.cert_b64()
            )
        })
        .collect();
    format!(
        "<md:EntityDescriptor xmlns:md=\"urn:oasis:names:tc:SAML:2.0:metadata\" xmlns:ds=\"{NS_DS}\" entityID=\"{IDP_ENTITY}\"><md:IDPSSODescriptor protocolSupportEnumeration=\"urn:oasis:names:tc:SAML:2.0:protocol\">{descriptors}<md:SingleSignOnService Binding=\"urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect\" Location=\"{SSO_URL}\"/></md:IDPSSODescriptor></md:EntityDescriptor>"
    )
}

pub fn stamp(ts: Timestamp) -> String {
    ts.strftime("%Y-%m-%dT%H:%M:%SZ").to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sign {
    Nothing,
    Response,
    Assertion,
    Both,
}

#[derive(Debug, Clone)]
pub enum KeyInfo {
    Empty,
    Certificate(String),
}

/// Everything a response says. `Spec::at(now)` is a login that verifies for a provider that
/// pinned `rsa_key()`; tests change the field they attack.
#[derive(Debug, Clone)]
pub struct Spec {
    pub response_id: String,
    pub assertion_id: String,
    pub issuer: String,
    pub audience: Option<String>,
    pub destination: Option<String>,
    pub recipient: Option<String>,
    pub in_response_to: Option<String>,
    pub name_id: String,
    pub name_id_format: String,
    pub attributes: Vec<(String, Vec<String>)>,
    pub issue_instant: Timestamp,
    pub conditions_not_before: Option<Timestamp>,
    pub conditions_not_on_or_after: Option<Timestamp>,
    pub confirmation_not_before: Option<Timestamp>,
    pub confirmation_not_on_or_after: Option<Timestamp>,
    pub status: String,
    pub sign: Sign,
    pub signature_alg: String,
    pub digest_alg: String,
    pub key_info: KeyInfo,
    pub extra_in_response: String,
    pub omit_assertion: bool,
    pub response_reference_empty: bool,
}

impl Spec {
    pub fn at(now: Timestamp) -> Spec {
        let secs = |s: i64| now.checked_add(SignedDuration::from_secs(s)).unwrap();
        Spec {
            response_id: "_resp-0001".to_owned(),
            assertion_id: "_assert-0001".to_owned(),
            issuer: IDP_ENTITY.to_owned(),
            audience: Some(SP_ENTITY.to_owned()),
            destination: Some(ACS.to_owned()),
            recipient: Some(ACS.to_owned()),
            in_response_to: Some("_request-0001".to_owned()),
            name_id: "alice@acme.example".to_owned(),
            name_id_format: "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress".to_owned(),
            attributes: vec![
                ("displayName".to_owned(), vec!["Alice Example".to_owned()]),
                (
                    "groups".to_owned(),
                    vec!["eng".to_owned(), "ops".to_owned()],
                ),
            ],
            issue_instant: now,
            conditions_not_before: Some(secs(-5)),
            conditions_not_on_or_after: Some(secs(300)),
            confirmation_not_before: None,
            confirmation_not_on_or_after: Some(secs(300)),
            status: "urn:oasis:names:tc:SAML:2.0:status:Success".to_owned(),
            sign: Sign::Both,
            signature_alg: RSA_SHA256.to_owned(),
            digest_alg: SHA256.to_owned(),
            key_info: KeyInfo::Empty,
            extra_in_response: String::new(),
            omit_assertion: false,
            response_reference_empty: false,
        }
    }

    pub fn unsolicited(mut self) -> Spec {
        self.in_response_to = None;
        self
    }

    fn signature_template(&self, uri: &str) -> String {
        let key_info = match &self.key_info {
            KeyInfo::Empty => "<ds:KeyInfo><ds:X509Data/></ds:KeyInfo>".to_owned(),
            KeyInfo::Certificate(b64) => format!(
                "<ds:KeyInfo><ds:X509Data><ds:X509Certificate>{b64}</ds:X509Certificate></ds:X509Data></ds:KeyInfo>"
            ),
        };
        format!(
            "<ds:Signature xmlns:ds=\"{NS_DS}\"><ds:SignedInfo><ds:CanonicalizationMethod Algorithm=\"{EXC_C14N}\"/><ds:SignatureMethod Algorithm=\"{sig}\"/><ds:Reference URI=\"{uri}\"><ds:Transforms><ds:Transform Algorithm=\"{ENVELOPED}\"/><ds:Transform Algorithm=\"{EXC_C14N}\"/></ds:Transforms><ds:DigestMethod Algorithm=\"{dig}\"/><ds:DigestValue></ds:DigestValue></ds:Reference></ds:SignedInfo><ds:SignatureValue></ds:SignatureValue>{key_info}</ds:Signature>",
            sig = self.signature_alg,
            dig = self.digest_alg,
        )
    }

    fn template(&self) -> String {
        let attr = |name: &str, value: &Option<String>| {
            value
                .as_ref()
                .map(|v| format!(" {name}=\"{v}\""))
                .unwrap_or_default()
        };
        let time = |name: &str, value: Option<Timestamp>| {
            value
                .map(|v| format!(" {name}=\"{}\"", stamp(v)))
                .unwrap_or_default()
        };
        let response_sig = matches!(self.sign, Sign::Response | Sign::Both)
            .then(|| {
                self.signature_template(&if self.response_reference_empty {
                    String::new()
                } else {
                    format!("#{}", self.response_id)
                })
            })
            .unwrap_or_default();
        let assertion_sig = matches!(self.sign, Sign::Assertion | Sign::Both)
            .then(|| self.signature_template(&format!("#{}", self.assertion_id)))
            .unwrap_or_default();
        let audience = self
            .audience
            .as_ref()
            .map(|a| format!("<saml:AudienceRestriction><saml:Audience>{a}</saml:Audience></saml:AudienceRestriction>"))
            .unwrap_or_default();
        let attributes: String = self
            .attributes
            .iter()
            .map(|(name, values)| {
                let values: String = values
                    .iter()
                    .map(|v| format!("<saml:AttributeValue>{v}</saml:AttributeValue>"))
                    .collect();
                format!("<saml:Attribute Name=\"{name}\">{values}</saml:Attribute>")
            })
            .collect();
        let ii = stamp(self.issue_instant);
        let assertion = if self.omit_assertion {
            String::new()
        } else {
            format!(
                "<saml:Assertion ID=\"{aid}\" Version=\"2.0\" IssueInstant=\"{ii}\"><saml:Issuer>{issuer}</saml:Issuer>{assertion_sig}<saml:Subject><saml:NameID Format=\"{fmt}\">{name_id}</saml:NameID><saml:SubjectConfirmation Method=\"urn:oasis:names:tc:SAML:2.0:cm:bearer\"><saml:SubjectConfirmationData{cnb}{cna}{recipient}{irt}/></saml:SubjectConfirmation></saml:Subject><saml:Conditions{nb}{na}>{audience}</saml:Conditions><saml:AuthnStatement AuthnInstant=\"{ii}\"><saml:AuthnContext><saml:AuthnContextClassRef>urn:oasis:names:tc:SAML:2.0:ac:classes:Password</saml:AuthnContextClassRef></saml:AuthnContext></saml:AuthnStatement><saml:AttributeStatement>{attributes}</saml:AttributeStatement></saml:Assertion>",
                aid = self.assertion_id,
                issuer = self.issuer,
                fmt = self.name_id_format,
                name_id = self.name_id,
                cnb = time("NotBefore", self.confirmation_not_before),
                cna = time("NotOnOrAfter", self.confirmation_not_on_or_after),
                recipient = attr("Recipient", &self.recipient),
                irt = attr("InResponseTo", &self.in_response_to),
                nb = time("NotBefore", self.conditions_not_before),
                na = time("NotOnOrAfter", self.conditions_not_on_or_after),
            )
        };
        format!(
            "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" xmlns:saml=\"urn:oasis:names:tc:SAML:2.0:assertion\" ID=\"{rid}\" Version=\"2.0\" IssueInstant=\"{ii}\"{dest}{irt}><saml:Issuer>{issuer}</saml:Issuer>{response_sig}<samlp:Status><samlp:StatusCode Value=\"{status}\"/></samlp:Status>{extra}{assertion}</samlp:Response>",
            rid = self.response_id,
            dest = attr("Destination", &self.destination),
            irt = attr("InResponseTo", &self.in_response_to),
            issuer = self.issuer,
            status = self.status,
            extra = self.extra_in_response,
        )
    }

    /// The signed response as XML text.
    pub fn xml(&self, key: &IdpKey) -> String {
        self.xml_with(&manager_for(key))
    }

    pub fn xml_with(&self, manager: &KeysManager) -> String {
        let template = self.template();
        let mut doc = uppsala::parse(&template).unwrap();
        let ctx = DsigContext::new_permissive(manager.clone());
        let mut signatures = doc.get_elements_by_tag_name_ns(NS_DS, "Signature");
        signatures.reverse();
        for signature in signatures {
            sign_document_node(&ctx, &mut doc, signature).unwrap();
        }
        let xml = doc.to_xml();
        match xml.strip_prefix("<?xml") {
            Some(rest) => rest
                .split_once("?>")
                .map_or(xml.clone(), |(_, body)| body.to_owned()),
            None => xml,
        }
    }

    pub fn b64(&self, key: &IdpKey) -> String {
        STANDARD.encode(self.xml(key))
    }
}

pub fn manager_for(key: &IdpKey) -> KeysManager {
    let mut manager = KeysManager::new();
    manager.add_key(key.signing_key());
    manager
}

pub fn encode(xml: &str) -> String {
    STANDARD.encode(xml)
}

/// The text of the first `<tag ...>...</tag>` element of `xml`: its byte range, tag included.
pub fn element_range(xml: &str, prefixed: &str, from: usize) -> (usize, usize) {
    let start = xml[from..].find(&format!("<{prefixed}")).unwrap() + from;
    let close = format!("</{prefixed}>");
    let end = xml[start..].find(&close).unwrap() + start + close.len();
    (start, end)
}

pub fn assertion_range(xml: &str) -> (usize, usize) {
    element_range(xml, "saml:Assertion", 0)
}

pub fn without_signature(fragment: &str) -> String {
    if !fragment.contains("<ds:Signature") {
        return fragment.to_owned();
    }
    let (start, end) = element_range(fragment, "ds:Signature", 0);
    format!("{}{}", &fragment[..start], &fragment[end..])
}

/// A copy of the signed assertion that tells the gateway to log `name_id` in, with the signature
/// removed and a new id.
pub fn forged_assertion(signed_xml: &str, name_id: &str) -> String {
    let (start, end) = assertion_range(signed_xml);
    let original = &signed_xml[start..end];
    without_signature(original)
        .replace("alice@acme.example", name_id)
        .replace("_assert-0001", "_forged-0001")
}

pub fn signed_assertion(signed_xml: &str) -> &str {
    let (start, end) = assertion_range(signed_xml);
    &signed_xml[start..end]
}
