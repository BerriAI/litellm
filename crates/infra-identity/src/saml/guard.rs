//! The checks that run before a signature is looked at (adr_009 items 1 and 3, adr_034 section
//! one): size, document type declarations, nesting and attribute counts on the raw text, then the
//! algorithm, transform and reference-URI tables over every `ds:Signature`, then the one parse
//! the verifier is allowed to do.

use litellm_domain::identity::provider::SAML_ALLOWED_SIGNATURE_ALGORITHMS;
use litellm_ports::identity::SamlRejection;
use uppsala::{Document, NodeId, Parser};

pub(crate) const NS_DS: &str = "http://www.w3.org/2000/09/xmldsig#";

/// Largest decoded response accepted.
pub const MAX_RESPONSE_BYTES: usize = 256 * 1024;
const MAX_DEPTH: usize = 64;
const MAX_ATTRIBUTES_PER_ELEMENT: usize = 32;
/// A response carries at most a signature on the response and one on its assertion.
const MAX_SIGNATURES: usize = 2;

pub const DENIED_ALGORITHMS: &[&str] = &[
    "http://www.w3.org/2000/09/xmldsig#rsa-sha1",
    "http://www.w3.org/2000/09/xmldsig#dsa-sha1",
    "http://www.w3.org/2009/xmldsig11#dsa-sha256",
    "http://www.w3.org/2000/09/xmldsig#sha1",
    "http://www.w3.org/2000/09/xmldsig#hmac-sha1",
    "http://www.w3.org/2001/04/xmldsig-more#hmac-sha256",
    "http://www.w3.org/2001/04/xmldsig-more#hmac-sha384",
    "http://www.w3.org/2001/04/xmldsig-more#hmac-sha512",
    "http://www.w3.org/2001/04/xmldsig-more#hmac-md5",
    "http://www.w3.org/2001/04/xmldsig-more#rsa-md5",
    "http://www.w3.org/2001/04/xmldsig-more#md5",
    "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha1",
    "http://www.w3.org/2001/04/xmldsig-more#rsa-ripemd160",
    "http://www.w3.org/2001/04/xmldsig-more#ripemd160",
    "http://www.w3.org/2001/04/xmlenc#rsa-1_5",
];

pub const ALLOWED_SIGNATURE_ALGORITHMS: [&str; 6] = SAML_ALLOWED_SIGNATURE_ALGORITHMS;

pub const ALLOWED_DIGESTS: &[&str] = &[
    "http://www.w3.org/2001/04/xmlenc#sha256",
    "http://www.w3.org/2001/04/xmldsig-more#sha384",
    "http://www.w3.org/2001/04/xmlenc#sha512",
];

const ENVELOPED_SIGNATURE: &str = "http://www.w3.org/2000/09/xmldsig#enveloped-signature";
const EXC_C14N: &str = "http://www.w3.org/2001/10/xml-exc-c14n#";

pub const ALLOWED_TRANSFORMS: &[&str] = &[ENVELOPED_SIGNATURE, EXC_C14N];

/// Rejects, on the decoded bytes and before any XML parser sees them, a response that is too big,
/// declares a document type or entity, nests too deep, puts too many attributes on one element, or
/// carries an `EncryptedAssertion`.
pub fn pre_parse(decoded: &[u8]) -> Result<(), SamlRejection> {
    if decoded.len() > MAX_RESPONSE_BYTES {
        return Err(SamlRejection::TooLarge);
    }
    let text = utf8_view(decoded)?;
    reject_declarations(&text)?;
    scan_structure(&text)
}

fn utf8_view(decoded: &[u8]) -> Result<std::borrow::Cow<'_, str>, SamlRejection> {
    match decoded {
        [0xFE, 0xFF, rest @ ..] => utf16_text(rest, u16::from_be_bytes),
        [0xFF, 0xFE, rest @ ..] => utf16_text(rest, u16::from_le_bytes),
        _ => std::str::from_utf8(decoded)
            .map(std::borrow::Cow::Borrowed)
            .map_err(|_| SamlRejection::BadEncoding),
    }
}

/// A UTF-16 document is read only to see whether it hides a declaration; the verifier itself
/// accepts UTF-8 alone, so one that has none is a bad encoding.
fn utf16_text(
    bytes: &[u8],
    unit: fn([u8; 2]) -> u16,
) -> Result<std::borrow::Cow<'static, str>, SamlRejection> {
    let units = bytes.as_chunks::<2>().0.iter().map(|pair| unit(*pair));
    let text: String = char::decode_utf16(units)
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect();
    reject_declarations(&text)?;
    Err(SamlRejection::BadEncoding)
}

fn reject_declarations(text: &str) -> Result<(), SamlRejection> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("<!doctype") || lower.contains("<!entity") {
        return Err(SamlRejection::Doctype);
    }
    Ok(())
}

/// One pass over the tags: comments, CDATA and processing instructions are skipped whole, quoted
/// attribute values may hold `>`.
fn scan_structure(text: &str) -> Result<(), SamlRejection> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut at = 0usize;
    while let Some(offset) = find(bytes, at, b'<') {
        at = offset;
        let rest = bytes.get(at..).unwrap_or_default();
        if rest.starts_with(b"<!--") {
            at = skip_past(bytes, at + 4, b"-->")?;
        } else if rest.starts_with(b"<![CDATA[") {
            at = skip_past(bytes, at + 9, b"]]>")?;
        } else if rest.starts_with(b"<?") {
            at = skip_past(bytes, at + 2, b"?>")?;
        } else if rest.starts_with(b"</") {
            depth = depth.checked_sub(1).ok_or(SamlRejection::BadEncoding)?;
            at = skip_past(bytes, at + 2, b">")?;
        } else {
            let tag = read_open_tag(bytes, at + 1)?;
            if tag.local_name(bytes) == b"EncryptedAssertion" {
                return Err(SamlRejection::EncryptedAssertionUnsupported);
            }
            if tag.attributes > MAX_ATTRIBUTES_PER_ELEMENT {
                return Err(SamlRejection::TooManyAttributes);
            }
            if !tag.self_closing {
                depth += 1;
                if depth > MAX_DEPTH {
                    return Err(SamlRejection::TooDeep);
                }
            }
            at = tag.end;
        }
    }
    Ok(())
}

fn find(bytes: &[u8], from: usize, needle: u8) -> Option<usize> {
    bytes
        .get(from..)?
        .iter()
        .position(|b| *b == needle)
        .map(|i| from + i)
}

fn skip_past(bytes: &[u8], from: usize, terminator: &[u8]) -> Result<usize, SamlRejection> {
    bytes
        .get(from..)
        .and_then(|rest| rest.windows(terminator.len()).position(|w| w == terminator))
        .map(|i| from + i + terminator.len())
        .ok_or(SamlRejection::BadEncoding)
}

struct OpenTag {
    name: std::ops::Range<usize>,
    attributes: usize,
    self_closing: bool,
    end: usize,
}

impl OpenTag {
    fn local_name<'a>(&self, bytes: &'a [u8]) -> &'a [u8] {
        let name = bytes.get(self.name.clone()).unwrap_or_default();
        name.iter()
            .rposition(|b| *b == b':')
            .map_or(name, |colon| name.get(colon + 1..).unwrap_or_default())
    }
}

fn read_open_tag(bytes: &[u8], from: usize) -> Result<OpenTag, SamlRejection> {
    let name_len = bytes
        .get(from..)
        .unwrap_or_default()
        .iter()
        .position(|b| b.is_ascii_whitespace() || matches!(b, b'>' | b'/'))
        .ok_or(SamlRejection::BadEncoding)?;
    let mut at = from + name_len;
    let mut attributes = 0usize;
    let mut quote: Option<u8> = None;
    while let Some(&byte) = bytes.get(at) {
        match (quote, byte) {
            (Some(open), b) if b == open => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(byte),
            (None, b'=') => attributes += 1,
            (None, b'>') => {
                return Ok(OpenTag {
                    name: from..from + name_len,
                    attributes,
                    self_closing: at.checked_sub(1).and_then(|i| bytes.get(i)) == Some(&b'/'),
                    end: at + 1,
                });
            }
            (None, _) => {}
        }
        at += 1;
    }
    Err(SamlRejection::BadEncoding)
}

/// The one parse of a response the verifier performs, after [`pre_parse`] and
/// [`preflight_signatures`]: a parser that refuses any document type declaration.
pub struct SignedDocument<'a> {
    pub text: &'a str,
    pub doc: Document<'a>,
}

pub fn parse_signed_document(decoded: &[u8]) -> Result<SignedDocument<'_>, SamlRejection> {
    let text = std::str::from_utf8(decoded).map_err(|_| SamlRejection::BadEncoding)?;
    let doc = Parser::new()
        .with_forbid_dtd(true)
        .parse(text)
        .map_err(|error| {
            if error.to_string().contains("forbid_dtd") {
                SamlRejection::Doctype
            } else {
                SamlRejection::BadEncoding
            }
        })?;
    Ok(SignedDocument { text, doc })
}

/// Checks every `ds:Signature` of the document against the algorithm, transform and reference
/// tables. `allowed_signature` is the provider's narrowing of [`ALLOWED_SIGNATURE_ALGORITHMS`].
pub fn preflight_signatures(
    doc: &Document<'_>,
    allowed_signature: &[String],
) -> Result<(), SamlRejection> {
    let signatures = doc.get_elements_by_tag_name_ns(NS_DS, "Signature");
    if signatures.len() > MAX_SIGNATURES {
        return Err(SamlRejection::Structure("too_many_signatures"));
    }
    signatures
        .into_iter()
        .try_for_each(|signature| preflight_signature(doc, signature, allowed_signature))
}

fn preflight_signature(
    doc: &Document<'_>,
    signature: NodeId,
    allowed_signature: &[String],
) -> Result<(), SamlRejection> {
    let signed_info = doc
        .first_child_element_by_name_ns(signature, NS_DS, "SignedInfo")
        .ok_or(SamlRejection::Signature)?;
    algorithm_of(doc, signed_info, "CanonicalizationMethod", |uri| {
        uri == EXC_C14N
    })?;
    algorithm_of(doc, signed_info, "SignatureMethod", |uri| {
        allowed_signature.iter().any(|a| a == uri) && ALLOWED_SIGNATURE_ALGORITHMS.contains(&uri)
    })?;
    let references = doc.child_elements_by_name_ns(signed_info, NS_DS, "Reference");
    if references.is_empty() {
        return Err(SamlRejection::Signature);
    }
    references
        .into_iter()
        .try_for_each(|reference| preflight_reference(doc, reference))
}

/// A same-document reference names an element by its ID, an `NCName` without a colon. Anything
/// else after the `#`, such as `xpointer(...)`, is an expression the library would evaluate.
fn is_id_reference(fragment: &str) -> bool {
    !fragment.is_empty()
        && fragment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn preflight_reference(doc: &Document<'_>, reference: NodeId) -> Result<(), SamlRejection> {
    let uri = doc.get_attribute(reference, "URI").unwrap_or("");
    if !(uri.is_empty() || uri.strip_prefix('#').is_some_and(is_id_reference)) {
        return Err(SamlRejection::Structure("unexpected_reference_uri"));
    }
    algorithm_of(doc, reference, "DigestMethod", |digest| {
        ALLOWED_DIGESTS.contains(&digest)
    })?;
    let Some(transforms) = doc.first_child_element_by_name_ns(reference, NS_DS, "Transforms")
    else {
        return Ok(());
    };
    for transform in doc.child_elements_by_name_ns(transforms, NS_DS, "Transform") {
        let algorithm = doc.get_attribute(transform, "Algorithm").unwrap_or("");
        if !ALLOWED_TRANSFORMS.contains(&algorithm) {
            return Err(SamlRejection::Structure("unexpected_transform"));
        }
    }
    Ok(())
}

/// The `Algorithm` of the one `name` child of `parent`; a denied algorithm and one the table does
/// not list are the same rejection, so the table can only be loosened by editing it here.
fn algorithm_of(
    doc: &Document<'_>,
    parent: NodeId,
    name: &str,
    listed: impl Fn(&str) -> bool,
) -> Result<(), SamlRejection> {
    let element = doc
        .first_child_element_by_name_ns(parent, NS_DS, name)
        .ok_or(SamlRejection::Signature)?;
    let uri = doc.get_attribute(element, "Algorithm").unwrap_or("");
    if DENIED_ALGORITHMS.contains(&uri) || !listed(uri) {
        return Err(SamlRejection::Algorithm(uri.to_owned()));
    }
    Ok(())
}
