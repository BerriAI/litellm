//! What a SAML response must say once its signature holds: where the one assertion sits, and the
//! status, issuer, audience, recipient, destination, request id and time window it carries (adr_009
//! items 5, 6, 8 and 9). Every field is read at a fixed path from the one assertion that is a
//! direct child of the response, and identity fields are read as whole text.

use std::collections::{BTreeMap, HashSet};

use jiff::Timestamp;
use litellm_domain::identity::login::VerifiedAssertion;
use litellm_domain::identity::provider::SamlConfig;
use litellm_ports::identity::{SAML_CLOCK_SKEW_S, SamlExpectations, SamlRejection};
use litellm_ports::sessions::MAX_REPLAY_MS;
use uppsala::{Document, NodeId, NodeKind};

use super::metadata::{NS_SAML, NS_SAMLP};

const STATUS_SUCCESS: &str = "urn:oasis:names:tc:SAML:2.0:status:Success";
const BEARER: &str = "urn:oasis:names:tc:SAML:2.0:cm:bearer";
const NAMEID_EMAIL: &str = "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress";
const SKEW_MS: i64 = SAML_CLOCK_SKEW_S * 1000;
const MAX_NAME_ID_BYTES: usize = 512;
const MAX_ASSERTION_ATTRIBUTES: usize = 128;
const MAX_VALUES_PER_ATTRIBUTE: usize = 128;
const MAX_VALUE_BYTES: usize = 4096;
const MAX_ID_BYTES: usize = 256;
const ID_ATTRIBUTES: [&str; 4] = ["ID", "Id", "id", "AssertionID"];

/// The two nodes everything else hangs from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Located {
    pub root: NodeId,
    pub assertion: NodeId,
}

/// The identity a response carries, before it is mapped to a login.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedAssertion {
    pub name_id: String,
    pub name_id_format: Option<String>,
    pub attributes: BTreeMap<String, Vec<String>>,
}

pub(crate) struct Checked {
    pub assertion_id: String,
    pub not_on_or_after: Timestamp,
    pub extracted: ExtractedAssertion,
}

/// Finds the response and its single assertion and reads the response status.
pub(crate) fn locate(doc: &Document<'_>) -> Result<Located, SamlRejection> {
    reject_duplicate_ids(doc)?;
    let root = doc
        .document_element()
        .filter(|root| {
            doc.element(*root)
                .is_some_and(|e| e.matches_name_ns(NS_SAMLP, "Response"))
        })
        .ok_or(SamlRejection::Structure("unexpected_element"))?;
    check_status(doc, root)?;
    let assertions = doc.get_elements_by_tag_name_ns(NS_SAML, "Assertion");
    let assertion = match assertions.as_slice() {
        [] => return Err(SamlRejection::Structure("missing_assertion")),
        [only] => *only,
        many => {
            let nested = many.iter().any(|a| has_assertion_ancestor(doc, *a));
            return Err(SamlRejection::Structure(if nested {
                "nested_assertion"
            } else {
                "multiple_assertions"
            }));
        }
    };
    if doc.parent(assertion) != Some(root) {
        return Err(SamlRejection::Structure(
            "assertion_not_direct_child_of_response",
        ));
    }
    Ok(Located { root, assertion })
}

/// Walks the parent chain, which the depth guard keeps short, instead of collecting ancestors.
fn has_assertion_ancestor(doc: &Document<'_>, node: NodeId) -> bool {
    std::iter::successors(doc.parent(node), |parent| doc.parent(*parent)).any(|ancestor| {
        doc.element(ancestor)
            .is_some_and(|e| e.matches_name_ns(NS_SAML, "Assertion"))
    })
}

fn reject_duplicate_ids(doc: &Document<'_>) -> Result<(), SamlRejection> {
    let mut seen = HashSet::new();
    for node in doc.descendants(doc.root()) {
        let Some(element) = doc.element(node) else {
            continue;
        };
        for attribute in &element.attributes {
            let is_id = ID_ATTRIBUTES.contains(&&*attribute.name.local_name)
                && attribute.name.namespace_uri.is_none();
            if is_id && !seen.insert(attribute.value.to_string()) {
                return Err(SamlRejection::Structure("duplicate_id"));
            }
        }
    }
    Ok(())
}

fn check_status(doc: &Document<'_>, root: NodeId) -> Result<(), SamlRejection> {
    let code = doc
        .first_child_element_by_name_ns(root, NS_SAMLP, "Status")
        .and_then(|status| doc.first_child_element_by_name_ns(status, NS_SAMLP, "StatusCode"))
        .and_then(|code| doc.get_attribute(code, "Value"));
    match code {
        Some(STATUS_SUCCESS) => Ok(()),
        Some(other) => Err(SamlRejection::Status(other.to_owned())),
        None => Err(SamlRejection::Status("missing".to_owned())),
    }
}

/// Every check that does not involve the signature, in the order a rejection is most useful.
pub(crate) fn check(
    doc: &Document<'_>,
    located: Located,
    cfg: &SamlConfig,
    exp: &SamlExpectations,
) -> Result<Checked, SamlRejection> {
    let Located { root, assertion } = located;
    check_issuers(doc, root, assertion, cfg)?;
    check_destination(doc, root, exp)?;
    check_response_request_id(doc, root, exp)?;
    let issued = timestamp(doc, assertion, "IssueInstant")?
        .ok_or(SamlRejection::Clock("missing_issue_instant"))?;
    check_issue_instant(issued, cfg, exp.now)?;
    let conditions_end = check_conditions(doc, assertion, exp)?;
    let subject = doc
        .first_child_element_by_name_ns(assertion, NS_SAML, "Subject")
        .ok_or(SamlRejection::NameId)?;
    let confirmation_end = check_confirmations(doc, subject, exp)?;
    let not_on_or_after = conditions_end.min(confirmation_end);
    check_replay_window(not_on_or_after, exp.now)?;
    let (name_id, name_id_format) = name_id(doc, subject, cfg)?;
    Ok(Checked {
        assertion_id: assertion_id(doc, assertion)?,
        not_on_or_after,
        extracted: ExtractedAssertion {
            name_id,
            name_id_format,
            attributes: attributes(doc, assertion)?,
        },
    })
}

fn assertion_id(doc: &Document<'_>, assertion: NodeId) -> Result<String, SamlRejection> {
    doc.get_attribute(assertion, "ID")
        .filter(|id| !id.is_empty() && id.len() <= MAX_ID_BYTES)
        .map(str::to_owned)
        .ok_or(SamlRejection::Structure("missing_assertion_id"))
}

fn check_issuers(
    doc: &Document<'_>,
    root: NodeId,
    assertion: NodeId,
    cfg: &SamlConfig,
) -> Result<(), SamlRejection> {
    let issuer = doc
        .first_child_element_by_name_ns(assertion, NS_SAML, "Issuer")
        .ok_or(SamlRejection::Structure("issuer_mismatch"))?;
    let matches = |node: NodeId| {
        plain_text(doc, node, SamlRejection::Structure("issuer_mismatch"))
            .is_ok_and(|text| text.trim() == cfg.idp_entity_id)
    };
    let response_issuer = doc.first_child_element_by_name_ns(root, NS_SAML, "Issuer");
    if matches(issuer) && response_issuer.is_none_or(matches) {
        Ok(())
    } else {
        Err(SamlRejection::Structure("issuer_mismatch"))
    }
}

fn check_destination(
    doc: &Document<'_>,
    root: NodeId,
    exp: &SamlExpectations,
) -> Result<(), SamlRejection> {
    match doc.get_attribute(root, "Destination") {
        Some(destination) if destination == exp.acs_url.as_str() => Ok(()),
        _ => Err(SamlRejection::Destination),
    }
}

fn check_response_request_id(
    doc: &Document<'_>,
    root: NodeId,
    exp: &SamlExpectations,
) -> Result<(), SamlRejection> {
    match (doc.get_attribute(root, "InResponseTo"), &exp.in_response_to) {
        (None, _) => Ok(()),
        (Some(got), Some(want)) if got == want => Ok(()),
        _ => Err(SamlRejection::InResponseTo),
    }
}

fn timestamp(
    doc: &Document<'_>,
    node: NodeId,
    attribute: &str,
) -> Result<Option<Timestamp>, SamlRejection> {
    doc.get_attribute(node, attribute)
        .map(|text| {
            text.trim()
                .parse::<Timestamp>()
                .map_err(|_| SamlRejection::Clock("bad_timestamp"))
        })
        .transpose()
}

fn check_issue_instant(
    issued: Timestamp,
    cfg: &SamlConfig,
    now: Timestamp,
) -> Result<(), SamlRejection> {
    let age_ms = now.as_millisecond().saturating_sub(issued.as_millisecond());
    if age_ms < -SKEW_MS {
        return Err(SamlRejection::Clock("issued_in_future"));
    }
    if age_ms > i64::from(cfg.max_issue_delay_s) * 1000 + SKEW_MS {
        return Err(SamlRejection::Clock("issued_too_long_ago"));
    }
    Ok(())
}

/// Both ends of a validity window, each loosened by the clock skew: valid from `not_before - 60 s`
/// up to but excluding `not_on_or_after + 60 s`. Returns the end.
fn check_window(
    not_before: Option<Timestamp>,
    not_on_or_after: Option<Timestamp>,
    now: Timestamp,
) -> Result<Timestamp, SamlRejection> {
    let end = not_on_or_after.ok_or(SamlRejection::Clock("missing_not_on_or_after"))?;
    if not_before.is_some_and(|nb| now.as_millisecond() < nb.as_millisecond() - SKEW_MS) {
        return Err(SamlRejection::Clock("not_yet_valid"));
    }
    if now.as_millisecond() >= end.as_millisecond().saturating_add(SKEW_MS) {
        return Err(SamlRejection::Clock("expired"));
    }
    Ok(end)
}

/// A replay cache remembers an assertion for at most [`MAX_REPLAY_MS`], so an assertion that stays
/// acceptable for longer could be replayed once the cache forgot it.
fn check_replay_window(end: Timestamp, now: Timestamp) -> Result<(), SamlRejection> {
    let acceptable_for = end
        .as_millisecond()
        .saturating_add(SKEW_MS)
        .saturating_sub(now.as_millisecond());
    let limit = i64::try_from(MAX_REPLAY_MS).unwrap_or(i64::MAX);
    if acceptable_for > limit {
        return Err(SamlRejection::Clock(
            "assertion_lifetime_exceeds_replay_window",
        ));
    }
    Ok(())
}

fn check_conditions(
    doc: &Document<'_>,
    assertion: NodeId,
    exp: &SamlExpectations,
) -> Result<Timestamp, SamlRejection> {
    let conditions = doc
        .first_child_element_by_name_ns(assertion, NS_SAML, "Conditions")
        .ok_or(SamlRejection::Audience)?;
    let restrictions = doc.child_elements_by_name_ns(conditions, NS_SAML, "AudienceRestriction");
    let audience_ok = !restrictions.is_empty()
        && restrictions.into_iter().all(|restriction| {
            doc.child_elements_by_name_ns(restriction, NS_SAML, "Audience")
                .into_iter()
                .any(|a| {
                    plain_text(doc, a, SamlRejection::Audience)
                        .is_ok_and(|text| text.trim() == exp.sp_entity_id)
                })
        });
    if !audience_ok {
        return Err(SamlRejection::Audience);
    }
    check_window(
        timestamp(doc, conditions, "NotBefore")?,
        timestamp(doc, conditions, "NotOnOrAfter")?,
        exp.now,
    )
}

fn check_confirmations(
    doc: &Document<'_>,
    subject: NodeId,
    exp: &SamlExpectations,
) -> Result<Timestamp, SamlRejection> {
    let mut first_error = None;
    for confirmation in doc.child_elements_by_name_ns(subject, NS_SAML, "SubjectConfirmation") {
        if doc.get_attribute(confirmation, "Method") != Some(BEARER) {
            continue;
        }
        match check_confirmation(doc, confirmation, exp) {
            Ok(end) => return Ok(end),
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
    }
    Err(first_error.unwrap_or(SamlRejection::Recipient))
}

fn check_confirmation(
    doc: &Document<'_>,
    confirmation: NodeId,
    exp: &SamlExpectations,
) -> Result<Timestamp, SamlRejection> {
    let data = doc
        .first_child_element_by_name_ns(confirmation, NS_SAML, "SubjectConfirmationData")
        .ok_or(SamlRejection::Recipient)?;
    if doc.get_attribute(data, "Recipient") != Some(exp.acs_url.as_str()) {
        return Err(SamlRejection::Recipient);
    }
    match (doc.get_attribute(data, "InResponseTo"), &exp.in_response_to) {
        (Some(got), Some(want)) if got == want => {}
        (None, None) if exp.allow_idp_initiated => {}
        (None, None) => return Err(SamlRejection::UnsolicitedNotAllowed),
        _ => return Err(SamlRejection::InResponseTo),
    }
    check_window(
        timestamp(doc, data, "NotBefore")?,
        timestamp(doc, data, "NotOnOrAfter")?,
        exp.now,
    )
}

/// The text of `node` read as one string: text and CDATA pieces are joined, and anything else
/// inside (a comment, a processing instruction, an element) makes the value untrustworthy,
/// because a comment is dropped by canonicalization and could split a value that was signed whole.
fn plain_text(
    doc: &Document<'_>,
    node: NodeId,
    on_foreign: SamlRejection,
) -> Result<String, SamlRejection> {
    let mut out = String::new();
    for child in doc.children_iter(node) {
        match doc.node_kind(child) {
            Some(NodeKind::Text(text) | NodeKind::CData(text)) => out.push_str(text),
            _ => return Err(on_foreign),
        }
    }
    Ok(out)
}

fn name_id(
    doc: &Document<'_>,
    subject: NodeId,
    cfg: &SamlConfig,
) -> Result<(String, Option<String>), SamlRejection> {
    let node = doc
        .first_child_element_by_name_ns(subject, NS_SAML, "NameID")
        .ok_or(SamlRejection::NameId)?;
    let value = plain_text(doc, node, SamlRejection::NameId)?;
    let value = value.trim();
    let format = doc.get_attribute(node, "Format").map(str::to_owned);
    if value.is_empty() || value.len() > MAX_NAME_ID_BYTES {
        return Err(SamlRejection::NameId);
    }
    if cfg
        .nameid_format
        .as_deref()
        .is_some_and(|want| format.as_deref() != Some(want))
    {
        return Err(SamlRejection::NameId);
    }
    Ok((value.to_owned(), format))
}

fn attributes(
    doc: &Document<'_>,
    assertion: NodeId,
) -> Result<BTreeMap<String, Vec<String>>, SamlRejection> {
    let mut found: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut count = 0usize;
    for statement in doc.child_elements_by_name_ns(assertion, NS_SAML, "AttributeStatement") {
        for attribute in doc.child_elements_by_name_ns(statement, NS_SAML, "Attribute") {
            count += 1;
            if count > MAX_ASSERTION_ATTRIBUTES {
                return Err(SamlRejection::TooManyAttributes);
            }
            let values = attribute_values(doc, attribute)?;
            for key in ["Name", "FriendlyName"]
                .into_iter()
                .filter_map(|name| doc.get_attribute(attribute, name))
            {
                found
                    .entry(key.to_owned())
                    .or_default()
                    .extend(values.iter().cloned());
            }
        }
    }
    Ok(found)
}

fn attribute_values(doc: &Document<'_>, attribute: NodeId) -> Result<Vec<String>, SamlRejection> {
    let nodes = doc.child_elements_by_name_ns(attribute, NS_SAML, "AttributeValue");
    if nodes.len() > MAX_VALUES_PER_ATTRIBUTE {
        return Err(SamlRejection::TooManyAttributes);
    }
    nodes
        .into_iter()
        .map(|node| {
            let value = plain_text(doc, node, SamlRejection::Structure("non_text_in_value"))?;
            if value.len() > MAX_VALUE_BYTES {
                return Err(SamlRejection::Structure("value_too_long"));
            }
            Ok(value.trim().to_owned())
        })
        .collect()
}

/// Maps what an assertion said to a login identity. The subject is always the NameID. The email is
/// the configured email attribute, or the NameID when that is an email address; because an
/// administrator pinned the identity provider's certificate, an email the signature covers counts
/// as an address the provider vouches for, and one the signature does not cover is untrusted.
pub fn to_verified_assertion(
    provider: litellm_domain::ids::IdentityProviderId,
    cfg: &SamlConfig,
    extracted: &ExtractedAssertion,
    email_covered_by_signature: bool,
) -> VerifiedAssertion {
    let map = &cfg.attribute_map;
    let first = |name: &str| {
        extracted
            .attributes
            .get(name)
            .and_then(|values| values.first())
            .filter(|value| !value.is_empty())
            .cloned()
    };
    let email = first(&map.email).or_else(|| {
        (extracted.name_id_format.as_deref() == Some(NAMEID_EMAIL))
            .then(|| extracted.name_id.clone())
    });
    VerifiedAssertion {
        provider,
        subject: extracted.name_id.clone(),
        email_verified: email
            .as_ref()
            .map(|_| email_covered_by_signature)
            .filter(|covered| *covered),
        email,
        tenant: None,
        display_name: first(&map.display_name),
        groups: map
            .groups
            .as_deref()
            .and_then(|name| extracted.attributes.get(name))
            .cloned()
            .unwrap_or_default(),
        claims: extracted.attributes.clone(),
    }
}
