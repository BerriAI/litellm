//! The SAML verifier (plan Task 21, adr_009 items 1 to 10, adr_034): every response is made by the
//! test identity provider in `support::saml_idp`, which signs with real keys, so each case tests one
//! rule against a response that is valid in every other respect. The attack shapes are
//! reconstructions of the structures in Somorovsky et al. 2012 and the public SAML test corpora,
//! not their original payloads. Cases that need a real Keycloak are at the end and skip without it.

use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::identity::provider::{
    ProviderConfig, ProviderKind, ProviderScope, SamlConfig, validate_config,
};
use litellm_domain::ids::IdentityProviderId;
use litellm_infra_identity::saml::guard::{
    self, ALLOWED_DIGESTS, ALLOWED_SIGNATURE_ALGORITHMS, ALLOWED_TRANSFORMS, DENIED_ALGORITHMS,
    MAX_RESPONSE_BYTES,
};
use litellm_infra_identity::saml::{
    BergshamraSamlVerifier, ExtractedAssertion, to_verified_assertion,
};
use litellm_ports::identity::{
    SamlExpectations, SamlRejection, SamlVerifier, SpKeypair, SpKeys, VerifiedSaml,
};
use litellm_ports::sessions::MAX_REPLAY_MS;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::support::saml_idp::{
    ACS, ECDSA_SHA256, EXC_C14N, IDP_ENTITY, IdpKey, KeyInfo, RSA_SHA1, RSA_SHA256, SHA1, SHA256,
    SHA384, SHA512, SP_ENTITY, Sign, Spec, assertion_range, dsa_key, ec_key, element_range, encode,
    expired_key, forged_assertion, manager_for, metadata_xml, rsa_key, second_rsa_key,
    signed_assertion, soon_key, weak_rsa_key,
};

const EVIL: &str = "attacker@evil.example";
const RSA_SHA384: &str = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha384";
const RSA_SHA512: &str = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha512";
const REQUEST_ID: &str = "_request-0001";

fn t0() -> Timestamp {
    "2026-11-05T12:00:00Z".parse().unwrap()
}

fn plus(base: Timestamp, seconds: i64) -> Timestamp {
    base.checked_add(SignedDuration::from_secs(seconds))
        .unwrap()
}

fn provider() -> IdentityProviderId {
    IdentityProviderId::new(Ulid::from(1u128))
}

fn config_with(keys: &[&IdpKey], extra: Value) -> SamlConfig {
    let mut json = json!({
        "idp_metadata_xml": metadata_xml(keys),
        "idp_entity_id": IDP_ENTITY,
        "sp_entity_id": SP_ENTITY,
        "max_issue_delay_s": 300,
        "attribute_map": {"email": "email", "display_name": "displayName", "groups": "groups"},
    });
    if let (Some(base), Some(over)) = (json.as_object_mut(), extra.as_object()) {
        base.extend(over.clone());
    }
    let Ok(ProviderConfig::Saml(config)) =
        validate_config(ProviderKind::Saml, ProviderScope::Platform, &json)
    else {
        panic!("saml test config must validate");
    };
    config
}

fn config() -> SamlConfig {
    config_with(&[rsa_key()], json!({}))
}

fn expectations(now: Timestamp) -> SamlExpectations {
    SamlExpectations {
        provider: provider(),
        sp_entity_id: SP_ENTITY.to_owned(),
        acs_url: ACS.parse().unwrap(),
        in_response_to: Some(REQUEST_ID.to_owned()),
        allow_idp_initiated: false,
        now,
    }
}

fn verify_b64(
    cfg: &SamlConfig,
    b64: &str,
    exp: &SamlExpectations,
) -> Result<VerifiedSaml, SamlRejection> {
    BergshamraSamlVerifier::new().verify(cfg, None, b64, exp)
}

fn verify_xml(xml: &str) -> Result<VerifiedSaml, SamlRejection> {
    verify_b64(&config(), &encode(xml), &expectations(t0()))
}

fn spec() -> Spec {
    Spec::at(t0())
}

fn structure(error: &SamlRejection) -> &'static str {
    match error {
        SamlRejection::Structure(name) => name,
        other => panic!("expected a structure rejection, got {other:?}"),
    }
}

#[test]
fn genuine_response_verifies() {
    for (name, sign) in [
        ("response and assertion", Sign::Both),
        ("assertion only", Sign::Assertion),
    ] {
        let verified = verify_xml(&Spec { sign, ..spec() }.xml(rsa_key())).unwrap_or_else(|e| {
            panic!("{name}: {e:?}");
        });
        assert_eq!(verified.assertion_id, "_assert-0001", "{name}");
        assert_eq!(verified.not_on_or_after, plus(t0(), 300), "{name}");
        let a = verified.assertion;
        assert_eq!(a.subject, "alice@acme.example", "{name}");
        assert_eq!(a.email.as_deref(), Some("alice@acme.example"), "{name}");
        assert_eq!(a.email_verified, Some(true), "{name}");
        assert_eq!(a.display_name.as_deref(), Some("Alice Example"), "{name}");
        assert_eq!(a.groups, ["eng", "ops"], "{name}");
        assert_eq!(a.provider, provider(), "{name}");
    }
}

#[test]
fn genuine_response_verifies_with_ecdsa_and_each_allowed_hash() {
    let cases: [(&IdpKey, &str, &str); 4] = [
        (ec_key(), ECDSA_SHA256, SHA256),
        (rsa_key(), RSA_SHA384, SHA384),
        (rsa_key(), RSA_SHA512, SHA512),
        (rsa_key(), RSA_SHA256, SHA512),
    ];
    for (key, signature_alg, digest_alg) in cases {
        let cfg = config_with(&[key], json!({}));
        let xml = Spec {
            signature_alg: signature_alg.to_owned(),
            digest_alg: digest_alg.to_owned(),
            ..spec()
        }
        .xml(key);
        let result = verify_b64(&cfg, &encode(&xml), &expectations(t0()));
        assert!(
            result.is_ok(),
            "{signature_alg} with {digest_alg}: {result:?}"
        );
    }
}

#[test]
fn a_response_signed_only_as_a_whole_needs_the_provider_to_allow_it() {
    let xml = Spec {
        sign: Sign::Response,
        ..spec()
    }
    .xml(rsa_key());
    let strict = verify_xml(&xml).unwrap_err();
    assert_eq!(structure(&strict), "unsigned_assertion");
    let relaxed = config_with(&[rsa_key()], json!({"want_assertions_signed": false}));
    let verified = verify_b64(&relaxed, &encode(&xml), &expectations(t0())).unwrap();
    assert_eq!(verified.assertion.subject, "alice@acme.example");
}

#[test]
fn a_reference_with_an_empty_uri_covers_the_root_response() {
    let xml = Spec {
        sign: Sign::Response,
        response_reference_empty: true,
        ..spec()
    }
    .xml(rsa_key());
    let strict = verify_xml(&xml).unwrap_err();
    assert_eq!(structure(&strict), "unsigned_assertion");
    let relaxed = config_with(&[rsa_key()], json!({"want_assertions_signed": false}));
    assert!(verify_b64(&relaxed, &encode(&xml), &expectations(t0())).is_ok());
}

#[test]
fn unsigned_assertion_in_signed_response_rejected_by_default() {
    let xml = Spec {
        sign: Sign::Response,
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        structure(&verify_xml(&xml).unwrap_err()),
        "unsigned_assertion"
    );
    let nothing = Spec {
        sign: Sign::Nothing,
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        structure(&verify_xml(&nothing).unwrap_err()),
        "unsigned_assertion"
    );
}

fn evil_root(inner: &str) -> String {
    format!(
        "<samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\" xmlns:saml=\"urn:oasis:names:tc:SAML:2.0:assertion\" ID=\"_evil-root\" Version=\"2.0\" IssueInstant=\"2026-11-05T12:00:00Z\" Destination=\"{ACS}\" InResponseTo=\"{REQUEST_ID}\"><saml:Issuer>{IDP_ENTITY}</saml:Issuer><samlp:Status><samlp:StatusCode Value=\"urn:oasis:names:tc:SAML:2.0:status:Success\"/></samlp:Status>{inner}</samlp:Response>"
    )
}

/// The wrapping shapes, named as in section 3.1 of the adr_034 evaluation report (which rebuilt
/// Somorovsky et al. 2012 by structure, not byte for byte): the signed element survives untouched,
/// the consumed element does not. The last two are extra shapes of mine.
fn xsw_variants() -> Vec<(&'static str, String)> {
    let signed_response = Spec {
        sign: Sign::Response,
        ..spec()
    }
    .xml(rsa_key());
    let doc = Spec {
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let original = signed_assertion(&doc).to_owned();
    let evil = forged_assertion(&doc, EVIL);
    let evil_response_assertion = forged_assertion(&signed_response, EVIL);
    let evil_with_original_child =
        evil.replace("</saml:Assertion>", &format!("{original}</saml:Assertion>"));
    let evil_with_advice = evil.replace(
        "</saml:Assertion>",
        &format!("<saml:Advice>{original}</saml:Advice></saml:Assertion>"),
    );
    let evil_with_original_id_and_signature = original.replace("alice@acme.example", EVIL);
    let signature = &original[element_range(&original, "ds:Signature", 0).0
        ..element_range(&original, "ds:Signature", 0).1];
    let evil_with_signed_object = evil.replace(
        "</saml:Assertion>",
        &format!(
            "{}</saml:Assertion>",
            signature.replace(
                "</ds:Signature>",
                &format!("<ds:Object>{original}</ds:Object></ds:Signature>")
            )
        ),
    );
    vec![
        (
            "adr_xsw1_evil_root_original_response_last",
            evil_root(&format!(
                "{evil_response_assertion}<samlp:Extensions>{signed_response}</samlp:Extensions>"
            )),
        ),
        (
            "adr_xsw2_evil_root_original_response_first",
            evil_root(&format!(
                "<samlp:Extensions>{signed_response}</samlp:Extensions>{evil_response_assertion}"
            )),
        ),
        (
            "adr_xsw3_evil_assertion_before_original",
            doc.replace(&original, &format!("{evil}{original}")),
        ),
        (
            "adr_xsw4_original_inside_evil_assertion",
            doc.replace(&original, &evil_with_original_child),
        ),
        (
            "adr_xsw5_evil_assertion_reuses_original_id_and_signature",
            doc.replace(
                &original,
                &format!("{evil_with_original_id_and_signature}{original}"),
            ),
        ),
        (
            "adr_xsw6_original_in_advice_of_evil",
            doc.replace(&original, &evil_with_advice),
        ),
        (
            "adr_xsw7_original_moved_to_response_extensions",
            doc.replace(
                &original,
                &format!("{evil}<samlp:Extensions>{original}</samlp:Extensions>"),
            ),
        ),
        (
            "adr_xsw8_original_inside_signed_ds_object",
            doc.replace(&original, &evil_with_signed_object),
        ),
        (
            "extra_evil_assertion_after_original",
            doc.replace(&original, &format!("{original}{evil}")),
        ),
        (
            "extra_original_in_status_detail",
            doc.replace(&original, &evil).replace(
                "</samlp:Status>",
                &format!("<samlp:StatusDetail>{original}</samlp:StatusDetail></samlp:Status>"),
            ),
        ),
        (
            "extra_evil_assertion_with_duplicate_id",
            doc.replace(
                &original,
                &format!("{}{original}", evil.replace("_forged-0001", "_assert-0001")),
            ),
        ),
    ]
}

#[test]
fn xsw_variants_1_to_8_are_rejected() {
    for (name, xml) in xsw_variants() {
        assert!(
            xml.contains(EVIL),
            "{name} must carry the attacker's NameID"
        );
        let error = match verify_xml(&xml) {
            Ok(verified) => panic!(
                "{name}: accepted, logging in {}",
                verified.assertion.subject
            ),
            Err(error) => error,
        };
        assert!(
            matches!(
                error,
                SamlRejection::Structure(_) | SamlRejection::Signature
            ),
            "{name}: {error:?}"
        );
        if name.starts_with("adr_xsw5") || name.ends_with("duplicate_id") {
            assert_eq!(structure(&error), "duplicate_id", "{name}");
        }
    }
}

#[test]
fn a_single_assertion_whose_signature_covers_the_wrong_thing_is_rejected() {
    let doc = Spec {
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let tampered = doc.replace("alice@acme.example", EVIL);
    assert_eq!(
        verify_xml(&tampered).unwrap_err(),
        SamlRejection::Signature,
        "the one assertion was changed after it was signed"
    );
    let response_only = Spec {
        sign: Sign::Response,
        ..spec()
    }
    .xml(rsa_key());
    let relaxed = config_with(&[rsa_key()], json!({"want_assertions_signed": false}));
    let tampered = response_only.replace("alice@acme.example", EVIL);
    assert_eq!(
        verify_b64(&relaxed, &encode(&tampered), &expectations(t0())).unwrap_err(),
        SamlRejection::Signature,
        "the response signature no longer covers its changed assertion"
    );
}

#[test]
fn thousands_of_sibling_assertions_are_refused_quickly() {
    let siblings = "<saml:Assertion/>".repeat(12_000);
    let xml = evil_root(&siblings);
    assert!(xml.len() < MAX_RESPONSE_BYTES);
    let started = Instant::now();
    let error = verify_xml(&xml).unwrap_err();
    assert_eq!(structure(&error), "multiple_assertions");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn more_signatures_than_a_response_can_carry_are_refused() {
    let doc = Spec::at(t0()).xml(rsa_key());
    let (start, end) = element_range(&doc, "ds:Signature", 0);
    let signature = doc[start..end].to_owned();
    let three = doc.replacen(&signature, &signature.repeat(3), 1);
    assert_eq!(
        structure(&verify_xml(&three).unwrap_err()),
        "too_many_signatures"
    );
    assert!(
        verify_xml(&doc).is_ok(),
        "the two of a genuine response are fine"
    );
}

#[test]
fn attacker_text_in_a_rejection_is_cut_and_escaped_for_the_log() {
    let hostile = format!("line one\nline two\u{1b}[31m{}", "x".repeat(500));
    for rejection in [
        SamlRejection::Algorithm(hostile.clone()),
        SamlRejection::Status(hostile.clone()),
    ] {
        let shown = rejection.to_string();
        assert!(
            !shown.contains('\n') && !shown.contains('\u{1b}'),
            "{shown:?}"
        );
        assert!(shown.len() < 200, "{} bytes", shown.len());
        assert!(shown.contains("\\n"));
    }
    let multibyte = "é".repeat(200);
    let shown = SamlRejection::Algorithm(multibyte).to_string();
    assert!(shown.len() < 200);
}

#[test]
fn structural_attacks_are_rejected() {
    let doc = Spec {
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let (start, end) = assertion_range(&doc);
    let original = &doc[start..end];
    let evil = forged_assertion(&doc, EVIL);

    let duplicate_id = doc.replace("ID=\"_assert-0001\"", "ID=\"_resp-0001\"");
    assert_eq!(
        structure(&verify_xml(&duplicate_id).unwrap_err()),
        "duplicate_id"
    );

    let two = doc.replace(original, &format!("{original}{evil}"));
    assert_eq!(
        structure(&verify_xml(&two).unwrap_err()),
        "multiple_assertions"
    );

    let nested = doc.replace(
        original,
        &evil.replace("</saml:Assertion>", &format!("{original}</saml:Assertion>")),
    );
    assert_eq!(
        structure(&verify_xml(&nested).unwrap_err()),
        "nested_assertion"
    );

    let ancestor = evil_root(&format!("<saml:Issuer>{original}</saml:Issuer>"));
    assert_eq!(
        structure(&verify_xml(&ancestor).unwrap_err()),
        "assertion_not_direct_child_of_response"
    );

    let outside = {
        let signed_without_assertion = Spec {
            sign: Sign::Response,
            omit_assertion: true,
            ..spec()
        }
        .xml(rsa_key());
        evil_root(&format!(
            "{evil}<samlp:Extensions>{signed_without_assertion}</samlp:Extensions>"
        ))
    };
    assert_eq!(
        structure(&verify_xml(&outside).unwrap_err()),
        "assertion_outside_signed_response"
    );

    let foreign_root = doc
        .replace("<samlp:Response", "<samlp:LogoutResponse")
        .replace("</samlp:Response>", "</samlp:LogoutResponse>");
    assert_eq!(
        structure(&verify_xml(&foreign_root).unwrap_err()),
        "unexpected_element"
    );
}

#[test]
fn object_attack_reads_the_fixed_path_not_a_descendant() {
    let doc = Spec {
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let (start, end) = assertion_range(&doc);
    let (sig_start, sig_end) = element_range(&doc[start..end], "ds:Signature", 0);
    let signature = &doc[start..end][sig_start..sig_end];
    let injected = signature.replace(
        "</ds:Signature>",
        &format!("<ds:Object><saml:Subject><saml:NameID>{EVIL}</saml:NameID></saml:Subject></ds:Object></ds:Signature>"),
    );
    let attacked = doc.replace(signature, &injected);
    assert!(attacked.contains(EVIL));
    let verified = verify_xml(&attacked).unwrap();
    assert_eq!(verified.assertion.subject, "alice@acme.example");
}

fn encrypted_assertion() -> String {
    "<saml:EncryptedAssertion><xenc:EncryptedData xmlns:xenc=\"http://www.w3.org/2001/04/xmlenc#\" Type=\"http://www.w3.org/2001/04/xmlenc#Element\"><xenc:CipherData><xenc:CipherValue>AAAA</xenc:CipherValue></xenc:CipherData></xenc:EncryptedData></saml:EncryptedAssertion>".to_owned()
}

#[test]
fn encrypted_assertion_is_rejected_without_decrypting() {
    let xml = Spec {
        extra_in_response: encrypted_assertion(),
        omit_assertion: true,
        sign: Sign::Response,
        ..spec()
    }
    .xml(rsa_key());
    let valid_pair = SpKeypair::validated(
        SecretValue::new(rsa_key().key_pem.clone()),
        rsa_key().cert_pem.clone(),
    )
    .unwrap();
    let cfg = config();
    let exp = expectations(t0());
    for sp_keys in [
        None,
        Some(SpKeys {
            current: valid_pair.clone(),
            next: None,
        }),
        Some(SpKeys {
            current: valid_pair.clone(),
            next: Some(valid_pair.clone()),
        }),
    ] {
        let error = BergshamraSamlVerifier::new()
            .verify(&cfg, sp_keys.as_ref(), &encode(&xml), &exp)
            .unwrap_err();
        assert_eq!(error, SamlRejection::EncryptedAssertionUnsupported);
        assert!(
            error
                .to_string()
                .contains("encrypted assertions are not supported")
        );
    }
}

#[test]
fn comment_injection_never_truncates_nameid() {
    let doc = Spec {
        name_id: "admin@acme.example.evil.example".to_owned(),
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let injected = doc.replace(
        "admin@acme.example.evil.example",
        "admin@acme.example<!---->.evil.example",
    );
    assert_ne!(injected, doc);
    match verify_xml(&injected) {
        Ok(verified) => assert_eq!(
            verified.assertion.subject,
            "admin@acme.example.evil.example"
        ),
        Err(error) => assert_eq!(error, SamlRejection::NameId),
    }

    let split = doc.replace(
        "admin@acme.example.evil.example",
        "admin@acme.example<![CDATA[.evil.example]]>",
    );
    let verified = verify_xml(&split).unwrap();
    assert_eq!(
        verified.assertion.subject,
        "admin@acme.example.evil.example"
    );
}

#[test]
fn comment_inside_an_attribute_value_is_refused() {
    let doc = Spec {
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let injected = doc.replace("Alice Example", "Alice <!---->Example");
    assert_eq!(
        structure(&verify_xml(&injected).unwrap_err()),
        "non_text_in_value"
    );
}

fn billion_laughs() -> String {
    let mut dtd = String::from("<!ENTITY l0 \"lol\">");
    for i in 1..10 {
        let prev = format!("&l{};", i - 1);
        dtd.push_str(&format!("<!ENTITY l{i} \"{}\">", prev.repeat(10)));
    }
    format!(
        "<?xml version=\"1.0\"?><!DOCTYPE lolz [{dtd}]><samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\">&l9;</samlp:Response>"
    )
}

fn dtd_payloads() -> Vec<(&'static str, Vec<u8>)> {
    let quadratic = format!(
        "<!DOCTYPE q [<!ENTITY a \"{}\">]><samlp:Response xmlns:samlp=\"urn:oasis:names:tc:SAML:2.0:protocol\">{}</samlp:Response>",
        "x".repeat(10_000),
        "&a;".repeat(5_000)
    );
    let utf16: Vec<u8> = std::iter::once(0xFEFFu16)
        .chain("<!DOCTYPE r [<!ENTITY e \"x\">]><r/>".encode_utf16())
        .flat_map(u16::to_be_bytes)
        .collect();
    vec![
        ("billion laughs", billion_laughs().into_bytes()),
        ("quadratic blowup", quadratic.into_bytes()),
        (
            "external entity",
            b"<!DOCTYPE r [<!ENTITY x SYSTEM \"file:///etc/passwd\">]><r>&x;</r>".to_vec(),
        ),
        (
            "external dtd and parameter entity",
            b"<!DOCTYPE r SYSTEM \"http://127.0.0.1:1/x.dtd\" [<!ENTITY % p SYSTEM \"http://127.0.0.1:1/p\"> %p;]><r/>".to_vec(),
        ),
        ("lowercase doctype", b"<!doctype r [<!entity e \"x\">]><r/>".to_vec()),
        ("utf-16 with byte order mark", utf16),
    ]
}

#[test]
fn xxe_and_entity_expansion_rejected_before_parse() {
    for (name, payload) in dtd_payloads() {
        assert_eq!(
            guard::pre_parse(&payload),
            Err(SamlRejection::Doctype),
            "{name}"
        );
        let error = verify_b64(&config(), &STANDARD.encode(&payload), &expectations(t0()));
        assert_eq!(error.unwrap_err(), SamlRejection::Doctype, "{name}");
    }
}

#[test]
fn the_parser_itself_refuses_a_document_type_when_the_guard_is_bypassed() {
    for (name, payload) in dtd_payloads()
        .into_iter()
        .filter(|(n, _)| !n.contains("utf-16") && !n.contains("lowercase"))
    {
        let outcome = guard::parse_signed_document(&payload);
        assert_eq!(outcome.err(), Some(SamlRejection::Doctype), "{name}");
    }
}

#[test]
fn the_verifier_source_never_reaches_the_library_defaults_that_are_unsafe() {
    let dir = litellm_test_suite::workspace_root().join("crates/infra-identity/src/saml");
    let forbidden = [
        "new_permissive",
        "element_text(",
        "verify_document(",
        "verify_all(",
        "dsig::verify::verify(",
        "bergshamra_dsig::verify(",
        "strict_verification",
        "trusted_keys_only",
        "skip_time_checks",
        "with_insecure",
        "legacy",
    ];
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let source = std::fs::read_to_string(&path).unwrap();
        for needle in forbidden {
            assert!(!source.contains(needle), "{} uses {needle}", path.display());
        }
    }
    let guard_source = std::fs::read_to_string(
        litellm_test_suite::workspace_root().join("crates/infra-identity/src/saml/guard.rs"),
    )
    .unwrap();
    assert!(guard_source.contains("with_forbid_dtd(true)"));
    let verifier_source = std::fs::read_to_string(
        litellm_test_suite::workspace_root().join("crates/infra-identity/src/saml/verifier.rs"),
    )
    .unwrap();
    assert!(verifier_source.contains("DsigContext::new("));
    assert!(verifier_source.contains("verify_all_document_with_source"));
}

fn filler(open: &str, body: &str, close: &str, target: usize) -> Vec<u8> {
    let used = open.len() + close.len() + body.len();
    let padding = " ".repeat(target.saturating_sub(used));
    format!("{open}{body}{padding}{close}").into_bytes()
}

#[test]
fn attribute_flood_and_oversize_rejected() {
    let flood: String = (0..20_000).map(|i| format!(" a{i}=\"\"")).collect();
    let document = format!("<r{flood}/>");
    assert!(document.len() < MAX_RESPONSE_BYTES);
    let started = Instant::now();
    assert_eq!(
        guard::pre_parse(document.as_bytes()),
        Err(SamlRejection::TooManyAttributes)
    );
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "guard took {:?}",
        started.elapsed()
    );

    let huge: String = (0..100_000).map(|i| format!(" a{i}=\"\"")).collect();
    assert_eq!(
        guard::pre_parse(format!("<r{huge}/>").as_bytes()),
        Err(SamlRejection::TooLarge)
    );

    let thirty_two: String = (0..32).map(|i| format!(" a{i}=\"v\"")).collect();
    assert_eq!(
        guard::pre_parse(format!("<r{thirty_two}/>").as_bytes()),
        Ok(())
    );
    let thirty_three: String = (0..33).map(|i| format!(" a{i}=\"v\"")).collect();
    assert_eq!(
        guard::pre_parse(format!("<r{thirty_three}/>").as_bytes()),
        Err(SamlRejection::TooManyAttributes)
    );

    let at_limit = filler("<r>", "", "</r>", MAX_RESPONSE_BYTES);
    assert_eq!(guard::pre_parse(&at_limit), Ok(()));
    let over = filler("<r>", "", "</r>", MAX_RESPONSE_BYTES + 1);
    assert_eq!(guard::pre_parse(&over), Err(SamlRejection::TooLarge));
    let encoded = STANDARD.encode(&over);
    assert_eq!(
        verify_b64(&config(), &encoded, &expectations(t0())).unwrap_err(),
        SamlRejection::TooLarge
    );
    let absurd = "A".repeat(MAX_RESPONSE_BYTES * 2);
    assert_eq!(
        verify_b64(&config(), &absurd, &expectations(t0())).unwrap_err(),
        SamlRejection::TooLarge
    );
}

#[test]
fn nesting_depth_and_markup_that_hides_tags_are_bounded() {
    let nested = |depth: usize| format!("{}{}", "<a>".repeat(depth), "</a>".repeat(depth));
    assert_eq!(guard::pre_parse(nested(64).as_bytes()), Ok(()));
    assert_eq!(
        guard::pre_parse(nested(65).as_bytes()),
        Err(SamlRejection::TooDeep)
    );

    let hidden = "<r><!-- <EncryptedAssertion/> --><![CDATA[<x a=\"1\" b=\"2\">]]><?pi <y/> ?></r>";
    assert_eq!(guard::pre_parse(hidden.as_bytes()), Ok(()));
    let quoted = "<r a=\"x>y\"><EncryptedAssertion/></r>";
    assert_eq!(
        guard::pre_parse(quoted.as_bytes()),
        Err(SamlRejection::EncryptedAssertionUnsupported)
    );
    assert_eq!(guard::pre_parse(b"<r><a></r>"), Ok(()));
    assert_eq!(guard::pre_parse(b"</a>"), Err(SamlRejection::BadEncoding));
    assert_eq!(
        guard::pre_parse(&[0xFF, 0x00, 0x3C]),
        Err(SamlRejection::BadEncoding)
    );
    assert_eq!(
        guard::pre_parse(b"<r><!-- never closed"),
        Err(SamlRejection::BadEncoding)
    );
}

#[test]
fn sha1_signed_response_rejected_unconditionally() {
    let sha1_signature = Spec {
        signature_alg: RSA_SHA1.to_owned(),
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        verify_xml(&sha1_signature).unwrap_err(),
        SamlRejection::Algorithm(RSA_SHA1.to_owned())
    );
    let sha1_digest = Spec {
        digest_alg: SHA1.to_owned(),
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        verify_xml(&sha1_digest).unwrap_err(),
        SamlRejection::Algorithm(SHA1.to_owned())
    );
    let cfg = config_with(&[ec_key()], json!({}));
    let ecdsa_with_sha1_digest = Spec {
        signature_alg: ECDSA_SHA256.to_owned(),
        digest_alg: SHA1.to_owned(),
        ..spec()
    }
    .xml(ec_key());
    assert_eq!(
        verify_b64(&cfg, &encode(&ecdsa_with_sha1_digest), &expectations(t0())).unwrap_err(),
        SamlRejection::Algorithm(SHA1.to_owned())
    );
}

#[test]
fn a_config_cannot_add_sha1_to_the_allowed_signature_algorithms() {
    let json = json!({
        "idp_metadata_xml": metadata_xml(&[rsa_key()]),
        "idp_entity_id": IDP_ENTITY,
        "sp_entity_id": SP_ENTITY,
        "allowed_signature_algorithms": [RSA_SHA1],
    });
    assert!(validate_config(ProviderKind::Saml, ProviderScope::Platform, &json).is_err());
}

#[test]
fn the_provider_can_narrow_the_signature_algorithms_but_never_widen_them() {
    let narrow = config_with(
        &[rsa_key()],
        json!({"allowed_signature_algorithms": [RSA_SHA384]}),
    );
    let xml = spec().xml(rsa_key());
    assert_eq!(
        verify_b64(&narrow, &encode(&xml), &expectations(t0())).unwrap_err(),
        SamlRejection::Algorithm(RSA_SHA256.to_owned())
    );
    for denied in DENIED_ALGORITHMS {
        assert!(!ALLOWED_SIGNATURE_ALGORITHMS.contains(denied), "{denied}");
        assert!(!ALLOWED_DIGESTS.contains(denied), "{denied}");
        assert!(!ALLOWED_TRANSFORMS.contains(denied), "{denied}");
    }
    assert_eq!(ALLOWED_TRANSFORMS.len(), 2);
}

#[test]
fn weak_keys_and_md5_rejected() {
    let weak_cfg = config_with(&[weak_rsa_key()], json!({}));
    let xml = spec().xml(rsa_key());
    assert_eq!(
        verify_b64(&weak_cfg, &encode(&xml), &expectations(t0())).unwrap_err(),
        SamlRejection::UntrustedKey
    );

    let md5_digest = xml.replace(SHA256, "http://www.w3.org/2001/04/xmldsig-more#md5");
    assert_eq!(
        verify_xml(&md5_digest).unwrap_err(),
        SamlRejection::Algorithm("http://www.w3.org/2001/04/xmldsig-more#md5".to_owned())
    );
    let md5_signature = xml.replace(RSA_SHA256, "http://www.w3.org/2001/04/xmldsig-more#rsa-md5");
    assert_eq!(
        verify_xml(&md5_signature).unwrap_err(),
        SamlRejection::Algorithm("http://www.w3.org/2001/04/xmldsig-more#rsa-md5".to_owned())
    );
}

#[test]
fn hmac_signed_with_the_public_key_of_the_provider_is_rejected() {
    let spki = bergshamra_keys::loader::load_x509_cert_der(&rsa_key().cert_der)
        .unwrap()
        .to_spki_der()
        .unwrap();
    let mut manager = bergshamra_keys::KeysManager::new();
    manager.add_key(bergshamra_keys::loader::load_hmac_key(&spki).unwrap());
    let xml = Spec {
        signature_alg: "http://www.w3.org/2001/04/xmldsig-more#hmac-sha256".to_owned(),
        ..spec()
    }
    .xml_with(&manager);
    assert_eq!(
        verify_xml(&xml).unwrap_err(),
        SamlRejection::Algorithm("http://www.w3.org/2001/04/xmldsig-more#hmac-sha256".to_owned())
    );
}

#[test]
fn a_dsa_certificate_in_the_metadata_is_never_a_trusted_key() {
    let cfg = config_with(&[dsa_key()], json!({}));
    let xml = spec().xml(rsa_key());
    assert_eq!(
        verify_b64(&cfg, &encode(&xml), &expectations(t0())).unwrap_err(),
        SamlRejection::UntrustedKey
    );
}

#[test]
fn the_pinned_certificate_dates_are_reported_but_never_decide_a_verification() {
    let verifier = BergshamraSamlVerifier::new();
    let expired = config_with(&[expired_key()], json!({}));
    let status = verifier.check_idp_metadata(&expired, t0()).unwrap();
    assert!(
        status.expired,
        "an ended certificate is reported for the provider write to refuse"
    );
    let soon = config_with(&[soon_key()], json!({}));
    let status = verifier
        .check_idp_metadata(&soon, Timestamp::now())
        .unwrap();
    assert_eq!(
        (status.expired, status.expires_within_30_days),
        (false, true)
    );
    let healthy = config_with(&[rsa_key()], json!({}));
    let status = verifier
        .check_idp_metadata(&healthy, Timestamp::now())
        .unwrap();
    assert_eq!(
        (status.expired, status.expires_within_30_days),
        (false, false)
    );
    let both = config_with(&[rsa_key(), soon_key()], json!({}));
    assert!(
        verifier
            .check_idp_metadata(&both, Timestamp::now())
            .unwrap()
            .expires_within_30_days
    );

    let xml = spec().xml(expired_key());
    let verified = verify_b64(&expired, &encode(&xml), &expectations(t0()));
    assert!(
        verified.is_ok(),
        "verification does not consult certificate dates: {verified:?}"
    );
}

#[test]
fn reference_uri_and_transforms_restricted() {
    let xml = spec().xml(rsa_key());
    let uri = "#_assert-0001";
    for (name, replacement) in [
        ("relative path", "sentinel_saml.fifo"),
        ("file scheme", "file:///dev/null"),
        ("http scheme", "http://127.0.0.1:1/x"),
        ("bare fragment", "#"),
    ] {
        let attacked = xml.replace(&format!("URI=\"{uri}\""), &format!("URI=\"{replacement}\""));
        assert_eq!(
            structure(&run_guarded(&attacked).unwrap_err()),
            "unexpected_reference_uri",
            "{name}"
        );
    }
    for (name, transform) in [
        ("xslt", "http://www.w3.org/TR/1999/REC-xslt-19991116"),
        ("xpath", "http://www.w3.org/TR/1999/REC-xpath-19991116"),
        (
            "c14n with comments",
            "http://www.w3.org/2001/10/xml-exc-c14n#WithComments",
        ),
    ] {
        let attacked = xml.replacen(
            &format!("<ds:Transform Algorithm=\"{EXC_C14N}\"/>"),
            &format!("<ds:Transform Algorithm=\"{transform}\"/>"),
            1,
        );
        assert_eq!(
            structure(&run_guarded(&attacked).unwrap_err()),
            "unexpected_transform",
            "{name}"
        );
    }
    assert!(verify_xml(&xml).is_ok());
}

/// Runs a verification that would block forever if it opened the named pipe the rejected
/// reference points at, so a file read before the signature is checked shows up as a hang.
fn run_guarded(xml: &str) -> Result<VerifiedSaml, SamlRejection> {
    let fifo = std::env::current_dir().unwrap().join("sentinel_saml.fifo");
    std::fs::remove_file(&fifo).ok();
    let made = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap();
    assert!(made.success());
    let xml = xml.to_owned();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        sender.send(verify_xml(&xml)).ok();
    });
    let outcome = receiver.recv_timeout(Duration::from_secs(10));
    std::fs::remove_file(&fifo).ok();
    outcome.expect("verification blocked on a reference that must be rejected first")
}

#[test]
fn keyinfo_certificate_is_ignored() {
    let attacker = second_rsa_key();
    let forged = Spec {
        key_info: KeyInfo::Certificate(attacker.cert_b64()),
        ..spec()
    }
    .xml(attacker);
    assert_eq!(
        verify_xml(&forged).unwrap_err(),
        SamlRejection::UntrustedKey
    );

    let with_pinned_cert_but_attacker_signature = Spec {
        key_info: KeyInfo::Certificate(rsa_key().cert_b64()),
        ..spec()
    }
    .xml(attacker);
    assert_eq!(
        verify_xml(&with_pinned_cert_but_attacker_signature).unwrap_err(),
        SamlRejection::Signature
    );

    let genuine_with_foreign_keyinfo = Spec {
        key_info: KeyInfo::Certificate(attacker.cert_b64()),
        ..spec()
    }
    .xml(rsa_key());
    assert!(verify_xml(&genuine_with_foreign_keyinfo).is_ok());
}

#[test]
fn the_library_alone_would_accept_the_keyinfo_forgery_in_permissive_mode() {
    let attacker = second_rsa_key();
    let forged = Spec {
        key_info: KeyInfo::Certificate(attacker.cert_b64()),
        ..spec()
    }
    .xml(attacker);
    let pinned = manager_for(rsa_key());
    let permissive = bergshamra_dsig::DsigContext::new_permissive(pinned.clone());
    let results = bergshamra_dsig::verify::verify_all(&permissive, &forged).unwrap();
    assert!(results.iter().any(bergshamra_dsig::VerifyResult::is_valid));
    assert_eq!(
        verify_xml(&forged).unwrap_err(),
        SamlRejection::UntrustedKey
    );
}

#[test]
fn a_certificate_chain_of_pinned_keys_verifies_either_key_of_a_rotation() {
    let cfg = config_with(&[rsa_key(), second_rsa_key()], json!({}));
    for key in [rsa_key(), second_rsa_key()] {
        let xml = spec().xml(key);
        assert!(verify_b64(&cfg, &encode(&xml), &expectations(t0())).is_ok());
    }
}

fn window_spec(now: Timestamp, start: Timestamp, end: Timestamp, in_conditions: bool) -> Spec {
    let wide_start = plus(now, -10);
    let wide_end = plus(now, 300);
    let base = Spec::at(now);
    if in_conditions {
        Spec {
            conditions_not_before: Some(start),
            conditions_not_on_or_after: Some(end),
            confirmation_not_before: Some(wide_start),
            confirmation_not_on_or_after: Some(wide_end),
            ..base
        }
    } else {
        Spec {
            conditions_not_before: Some(wide_start),
            conditions_not_on_or_after: Some(wide_end),
            confirmation_not_before: Some(start),
            confirmation_not_on_or_after: Some(end),
            ..base
        }
    }
}

#[test]
fn clock_bounds_both_ends() {
    let start = t0();
    let end = plus(t0(), 300);
    let cases: [(i64, Result<(), &str>); 6] = [
        (-61, Err("not_yet_valid")),
        (-60, Ok(())),
        (0, Ok(())),
        (300 + 59, Ok(())),
        (300 + 60, Err("expired")),
        (300 + 61, Err("expired")),
    ];
    for in_conditions in [true, false] {
        for (offset, expected) in &cases {
            let now = plus(t0(), *offset);
            let xml = window_spec(now, start, end, in_conditions).xml(rsa_key());
            let outcome = verify_b64(&config(), &encode(&xml), &expectations(now));
            let place = if in_conditions {
                "conditions"
            } else {
                "confirmation"
            };
            match expected {
                Ok(()) => assert!(outcome.is_ok(), "{place} at {offset}: {outcome:?}"),
                Err(reason) => assert_eq!(
                    outcome.unwrap_err(),
                    SamlRejection::Clock(reason),
                    "{place} at {offset}"
                ),
            }
        }
    }
}

#[test]
fn a_window_without_an_end_is_refused() {
    let xml = Spec {
        conditions_not_on_or_after: None,
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        verify_xml(&xml).unwrap_err(),
        SamlRejection::Clock("missing_not_on_or_after")
    );
    let xml = Spec {
        confirmation_not_on_or_after: None,
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        verify_xml(&xml).unwrap_err(),
        SamlRejection::Clock("missing_not_on_or_after")
    );
}

#[test]
fn the_issue_instant_must_be_recent_and_not_in_the_future() {
    let now = t0();
    let cfg = config_with(&[rsa_key()], json!({"max_issue_delay_s": 90}));
    for (age, outcome) in [
        (150, Ok(())),
        (151, Err("issued_too_long_ago")),
        (-60, Ok(())),
        (-61, Err("issued_in_future")),
    ] {
        let xml = Spec {
            issue_instant: plus(now, -age),
            ..Spec::at(now)
        }
        .xml(rsa_key());
        let result = verify_b64(&cfg, &encode(&xml), &expectations(now));
        match outcome {
            Ok(()) => assert!(result.is_ok(), "age {age}: {result:?}"),
            Err(reason) => assert_eq!(
                result.unwrap_err(),
                SamlRejection::Clock(reason),
                "age {age}"
            ),
        }
    }
}

#[test]
fn assertion_lifetime_over_replay_window_rejected() {
    let now = t0();
    let limit = i64::try_from(MAX_REPLAY_MS / 1000).unwrap();
    let probe = |end: Timestamp| {
        let xml = Spec {
            conditions_not_on_or_after: Some(end),
            confirmation_not_on_or_after: Some(end),
            ..Spec::at(now)
        }
        .xml(rsa_key());
        verify_b64(&config(), &encode(&xml), &expectations(now))
    };
    assert!(probe(plus(now, limit - 60)).is_ok());
    assert_eq!(
        probe(plus(now, limit - 60 + 1)).unwrap_err(),
        SamlRejection::Clock("assertion_lifetime_exceeds_replay_window")
    );
    let one_over_in_confirmation_only = Spec {
        confirmation_not_on_or_after: Some(plus(now, limit - 60 + 1)),
        ..Spec::at(now)
    }
    .xml(rsa_key());
    let accepted = verify_b64(
        &config(),
        &encode(&one_over_in_confirmation_only),
        &expectations(now),
    )
    .unwrap();
    assert_eq!(accepted.not_on_or_after, plus(now, 300));
}

#[test]
fn audience_recipient_destination_inresponseto() {
    let cases: Vec<(&str, Spec, SamlRejection)> = vec![
        (
            "audience wrong",
            Spec {
                audience: Some("https://other.example/sp".to_owned()),
                ..spec()
            },
            SamlRejection::Audience,
        ),
        (
            "audience missing",
            Spec {
                audience: None,
                ..spec()
            },
            SamlRejection::Audience,
        ),
        (
            "recipient wrong",
            Spec {
                recipient: Some("https://evil.example/acs".to_owned()),
                ..spec()
            },
            SamlRejection::Recipient,
        ),
        (
            "recipient missing",
            Spec {
                recipient: None,
                ..spec()
            },
            SamlRejection::Recipient,
        ),
        (
            "destination wrong",
            Spec {
                destination: Some("https://evil.example/acs".to_owned()),
                ..spec()
            },
            SamlRejection::Destination,
        ),
        (
            "destination missing",
            Spec {
                destination: None,
                ..spec()
            },
            SamlRejection::Destination,
        ),
        (
            "in response to wrong",
            Spec {
                in_response_to: Some("_someone-elses-request".to_owned()),
                ..spec()
            },
            SamlRejection::InResponseTo,
        ),
        (
            "in response to missing",
            Spec {
                in_response_to: None,
                ..spec()
            },
            SamlRejection::InResponseTo,
        ),
        (
            "issuer wrong",
            Spec {
                issuer: "https://other-idp.example".to_owned(),
                ..spec()
            },
            SamlRejection::Structure("issuer_mismatch"),
        ),
        (
            "status not success",
            Spec {
                status: "urn:oasis:names:tc:SAML:2.0:status:Responder".to_owned(),
                ..spec()
            },
            SamlRejection::Status("urn:oasis:names:tc:SAML:2.0:status:Responder".to_owned()),
        ),
    ];
    for (name, spec, expected) in cases {
        let xml = spec.xml(rsa_key());
        assert_eq!(verify_xml(&xml).unwrap_err(), expected, "{name}");
    }
}

#[test]
fn a_request_started_elsewhere_is_not_this_responses_request() {
    let xml = spec().xml(rsa_key());
    let mut exp = expectations(t0());
    exp.in_response_to = Some("_request-of-another-provider".to_owned());
    assert_eq!(
        verify_b64(&config(), &encode(&xml), &exp).unwrap_err(),
        SamlRejection::InResponseTo
    );
}

#[test]
fn unsolicited_responses_need_the_provider_to_allow_them() {
    let xml = Spec::at(t0()).unsolicited().xml(rsa_key());
    let mut exp = expectations(t0());
    exp.in_response_to = None;
    assert_eq!(
        verify_b64(&config(), &encode(&xml), &exp).unwrap_err(),
        SamlRejection::UnsolicitedNotAllowed
    );
    exp.allow_idp_initiated = true;
    assert!(verify_b64(&config(), &encode(&xml), &exp).is_ok());
    let answered_but_unknown = spec().xml(rsa_key());
    assert_eq!(
        verify_b64(&config(), &encode(&answered_but_unknown), &exp).unwrap_err(),
        SamlRejection::InResponseTo
    );
}

#[test]
fn name_id_must_exist_and_match_the_configured_format() {
    let without = Spec {
        name_id: String::new(),
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(verify_xml(&without).unwrap_err(), SamlRejection::NameId);
    let cfg = config_with(
        &[rsa_key()],
        json!({"nameid_format": "urn:oasis:names:tc:SAML:2.0:nameid-format:persistent"}),
    );
    let xml = spec().xml(rsa_key());
    assert_eq!(
        verify_b64(&cfg, &encode(&xml), &expectations(t0())).unwrap_err(),
        SamlRejection::NameId
    );
}

#[test]
fn the_email_is_trusted_only_when_a_signature_covers_the_assertion_it_came_from() {
    let extracted = ExtractedAssertion {
        name_id: "alice@acme.example".to_owned(),
        name_id_format: Some("urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress".to_owned()),
        attributes: Default::default(),
    };
    let cfg = config();
    let covered = to_verified_assertion(provider(), &cfg, &extracted, true);
    assert_eq!(covered.email.as_deref(), Some("alice@acme.example"));
    assert_eq!(covered.email_verified, Some(true));
    let uncovered = to_verified_assertion(provider(), &cfg, &extracted, false);
    assert_eq!(uncovered.email.as_deref(), Some("alice@acme.example"));
    assert_eq!(uncovered.email_verified, None);

    let persistent = ExtractedAssertion {
        name_id_format: Some("urn:oasis:names:tc:SAML:2.0:nameid-format:persistent".to_owned()),
        ..extracted
    };
    let none = to_verified_assertion(provider(), &cfg, &persistent, true);
    assert_eq!((none.email, none.email_verified), (None, None));
}

#[test]
fn sp_keys_from_secret_ref_are_validated() {
    let valid = SpKeypair::validated(
        SecretValue::new(rsa_key().key_pem.clone()),
        rsa_key().cert_pem.clone(),
    );
    assert!(valid.is_ok());
    let ec = SpKeypair::validated(
        SecretValue::new(ec_key().key_pem.clone()),
        ec_key().cert_pem.clone(),
    );
    assert!(
        matches!(
            ec,
            Err(
                litellm_domain::credential::CredentialError::InvalidKeypair {
                    reason: "rsa_required"
                }
            )
        ),
        "an EC key is refused when it is loaded: {ec:?}"
    );
    let weak = SpKeypair::validated(
        SecretValue::new(weak_rsa_key().key_pem.clone()),
        weak_rsa_key().cert_pem.clone(),
    );
    assert!(weak.is_err());
    let not_pem = SpKeypair::validated(SecretValue::new("hello"), rsa_key().cert_pem.clone());
    assert!(not_pem.is_err());
    let no_chain = SpKeypair::validated(SecretValue::new(rsa_key().key_pem.clone()), String::new());
    assert!(no_chain.is_err());
}

fn sp_keys(current: &IdpKey, next: Option<&IdpKey>) -> SpKeys {
    let pair = |k: &IdpKey| {
        SpKeypair::validated(SecretValue::new(k.key_pem.clone()), k.cert_pem.clone()).unwrap()
    };
    SpKeys {
        current: pair(current),
        next: next.map(pair),
    }
}

fn query_of(url: &url::Url) -> std::collections::BTreeMap<String, String> {
    url.query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

fn inflated_request(query: &std::collections::BTreeMap<String, String>) -> String {
    use std::io::Read;
    let compressed = STANDARD.decode(&query["SAMLRequest"]).unwrap();
    let mut xml = String::new();
    flate2::read::DeflateDecoder::new(compressed.as_slice())
        .read_to_string(&mut xml)
        .unwrap();
    xml
}

#[test]
fn authn_request_is_unsigned_unless_the_provider_asks() {
    let cfg = config();
    let acs: url::Url = ACS.parse().unwrap();
    let (id, url) = BergshamraSamlVerifier::new()
        .authn_request(&cfg, None, &acs)
        .unwrap();
    let query = query_of(&url);
    assert_eq!(query["RelayState"], id);
    assert!(!query.contains_key("Signature") && !query.contains_key("SigAlg"));
    let xml = inflated_request(&query);
    assert!(xml.contains(&format!("ID=\"{id}\"")));
    assert!(xml.contains(&format!("AssertionConsumerServiceURL=\"{ACS}\"")));
    assert!(xml.contains(&format!("<saml:Issuer>{SP_ENTITY}</saml:Issuer>")));
    assert_eq!(url.host_str(), Some("idp.example.test"));
    let (other, _) = BergshamraSamlVerifier::new()
        .authn_request(&cfg, None, &acs)
        .unwrap();
    assert_ne!(other, id);
}

#[test]
fn authn_request_signature_covers_the_query_and_verifies_with_the_sp_certificate() {
    use rsa::pkcs8::DecodePublicKey;
    use rsa::signature::Verifier;
    let acs: url::Url = ACS.parse().unwrap();
    let signed = config_with(&[rsa_key()], json!({"authn_requests_signed": true}));
    let keys = sp_keys(rsa_key(), None);
    let (id, url) = BergshamraSamlVerifier::new()
        .authn_request(&signed, Some(&keys), &acs)
        .unwrap();
    let raw = url.query().unwrap();
    let (signed_part, signature_part) = raw.rsplit_once("&Signature=").unwrap();
    assert!(signed_part.starts_with("SAMLRequest="));
    let query = query_of(&url);
    assert_eq!(query["SigAlg"], RSA_SHA256);
    assert_eq!(query["RelayState"], id);
    let signature = STANDARD
        .decode(
            url::form_urlencoded::parse(format!("s={signature_part}").as_bytes())
                .next()
                .unwrap()
                .1
                .as_ref(),
        )
        .unwrap();
    let spki = bergshamra_keys::loader::load_x509_cert_der(&rsa_key().cert_der)
        .unwrap()
        .to_spki_der()
        .unwrap();
    let public = rsa::RsaPublicKey::from_public_key_der(&spki).unwrap();
    let verifier = rsa::pkcs1v15::VerifyingKey::<sha2::Sha256>::new(public);
    let sig = rsa::pkcs1v15::Signature::try_from(signature.as_slice()).unwrap();
    assert!(verifier.verify(signed_part.as_bytes(), &sig).is_ok());
    let tampered = signed_part.replace("RelayState=", "RelayState=x");
    assert!(verifier.verify(tampered.as_bytes(), &sig).is_err());

    let missing = BergshamraSamlVerifier::new().authn_request(&signed, None, &acs);
    assert_eq!(missing.unwrap_err(), SamlRejection::Configuration);
}

#[test]
fn sp_metadata_publishes_both_certificates_of_a_rotation() {
    let acs: url::Url = ACS.parse().unwrap();
    let cfg = config_with(&[rsa_key()], json!({"authn_requests_signed": true}));
    let keys = sp_keys(rsa_key(), Some(second_rsa_key()));
    let xml = BergshamraSamlVerifier::new()
        .sp_metadata(&cfg, Some(&keys), &acs)
        .unwrap();
    assert!(xml.contains(&rsa_key().cert_b64()));
    assert!(xml.contains(&second_rsa_key().cert_b64()));
    assert!(xml.contains("AuthnRequestsSigned=\"true\""));
    assert!(xml.contains(&format!("entityID=\"{SP_ENTITY}\"")));
    assert!(xml.contains(&format!("Location=\"{ACS}\"")));
    assert!(!xml.contains("use=\"encryption\""));
    let doc = uppsala::parse(&xml).unwrap();
    assert!(doc.document_element().is_some());
    let alone = BergshamraSamlVerifier::new()
        .sp_metadata(&cfg, Some(&sp_keys(rsa_key(), None)), &acs)
        .unwrap();
    assert!(!alone.contains(&second_rsa_key().cert_b64()));
}

#[test]
fn vendored_adfs_responses_pass_the_algorithm_tables_but_their_1024_bit_key_is_refused() {
    let dir = litellm_test_suite::workspace_root().join("tests/test_suite/fixtures/saml");
    let cases = [
        ("sha256", true),
        ("sha512", true),
        ("sha384", false),
        ("sha1", false),
    ];
    for (name, preflight_passes) in cases {
        let xml = std::fs::read_to_string(dir.join(format!("adfs_response_{name}.xml"))).unwrap();
        let signed = guard::parse_signed_document(xml.as_bytes()).unwrap();
        let allowed = ALLOWED_SIGNATURE_ALGORITHMS.map(str::to_owned);
        let preflight = guard::preflight_signatures(&signed.doc, &allowed);
        assert_eq!(preflight.is_ok(), preflight_passes, "{name}: {preflight:?}");
        if !preflight_passes {
            assert!(
                matches!(preflight, Err(SamlRejection::Algorithm(_))),
                "{name}"
            );
            continue;
        }
        let double_encoded = signed
            .doc
            .get_elements_by_tag_name("X509Certificate")
            .into_iter()
            .next()
            .map(|n| signed.doc.text_content_deep(n))
            .unwrap();
        let pem = STANDARD
            .decode(double_encoded.split_ascii_whitespace().collect::<String>())
            .unwrap();
        let der = STANDARD
            .decode(
                String::from_utf8(pem)
                    .unwrap()
                    .lines()
                    .filter(|l| !l.starts_with("-----"))
                    .collect::<String>(),
            )
            .unwrap();
        let mut manager = bergshamra_keys::KeysManager::new();
        manager.add_key(bergshamra_keys::loader::load_x509_cert_der(&der).unwrap());
        let ctx = bergshamra_dsig::DsigContext::new(manager);
        let results = bergshamra_dsig::verify::verify_all_document_with_source(
            &ctx,
            &signed.doc,
            Some(signed.text),
        )
        .unwrap();
        let bergshamra_dsig::VerifyResult::Invalid { reason } = &results[0] else {
            panic!("{name}: the 1024-bit ADFS sample key must be refused");
        };
        assert!(reason.contains("2048"), "{name}: {reason}");
    }
}

fn keycloak_response_case(
    case: &'static str,
) -> Option<litellm_test_suite::keycloak::KeycloakAdmin> {
    litellm_test_suite::keycloak::KeycloakAdmin::connect(case).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn genuine_response_verifies_keycloak() {
    let Some(admin) =
        keycloak_response_case("infra_identity::saml::genuine_response_verifies_keycloak")
    else {
        return;
    };
    for (sign_document, sign_assertions) in [(true, true), (false, true)] {
        let realm = admin.create_realm().await.unwrap();
        let outcome =
            keycloak_login(&realm, sign_document, sign_assertions, "RSA_SHA256", false).await;
        let verified = outcome.expect("keycloak response verifies");
        assert_eq!(
            verified.assertion.email.as_deref(),
            Some("bob@example.test")
        );
        assert_eq!(verified.assertion.email_verified, Some(true));
        realm.delete().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn keycloak_responses_with_sha1_encryption_or_document_only_signature_are_rejected() {
    let Some(admin) = keycloak_response_case(
        "infra_identity::saml::keycloak_responses_with_sha1_encryption_or_document_only_signature_are_rejected",
    ) else {
        return;
    };
    let realm = admin.create_realm().await.unwrap();
    let sha1 = keycloak_login(&realm, true, true, "RSA_SHA1", false).await;
    assert!(matches!(sha1, Err(SamlRejection::Algorithm(_))), "{sha1:?}");
    realm.delete().await.unwrap();

    let realm = admin.create_realm().await.unwrap();
    let encrypted = keycloak_login(&realm, true, true, "RSA_SHA256", true).await;
    assert_eq!(
        encrypted.unwrap_err(),
        SamlRejection::EncryptedAssertionUnsupported
    );
    realm.delete().await.unwrap();

    let realm = admin.create_realm().await.unwrap();
    let unsigned_assertion = keycloak_login(&realm, true, false, "RSA_SHA256", false).await;
    assert_eq!(
        structure(&unsigned_assertion.unwrap_err()),
        "unsigned_assertion"
    );
    realm.delete().await.unwrap();
}

async fn keycloak_login(
    realm: &litellm_test_suite::keycloak::Realm,
    sign_document: bool,
    sign_assertions: bool,
    signature_algorithm: &'static str,
    encrypt_assertions: bool,
) -> Result<VerifiedSaml, SamlRejection> {
    use litellm_test_suite::browser::{Browser, saml_post_form};
    use litellm_test_suite::keycloak::{SamlClientSpec, UserSpec};
    let client = realm
        .saml_client(SamlClientSpec {
            entity_id: SP_ENTITY.to_owned(),
            acs_url: ACS.parse().unwrap(),
            sign_document,
            sign_assertions,
            signature_algorithm,
            encrypt_assertions,
        })
        .await
        .unwrap();
    realm
        .user(UserSpec {
            username: "bob".to_owned(),
            email: "bob@example.test".to_owned(),
            email_verified: true,
            password: SecretValue::new("bob-pw-1"),
            groups: Vec::new(),
            attributes: Default::default(),
        })
        .await
        .unwrap();
    let cfg = {
        let json = json!({
            "idp_metadata_xml": client.idp_metadata_xml,
            "idp_entity_id": realm.issuer.as_str(),
            "sp_entity_id": SP_ENTITY,
            "max_issue_delay_s": 300,
        });
        let Ok(ProviderConfig::Saml(config)) =
            validate_config(ProviderKind::Saml, ProviderScope::Platform, &json)
        else {
            panic!("keycloak saml config must validate");
        };
        config
    };
    let (id, redirect) = BergshamraSamlVerifier::new()
        .authn_request(&cfg, None, &ACS.parse().unwrap())
        .unwrap();
    let mut browser = Browser::new(vec!["127.0.0.0/8".parse().unwrap()]).unwrap();
    let first = browser.get(&redirect).await.unwrap();
    let login_page = browser.follow(first, |_| false).await.unwrap();
    let done = browser
        .keycloak_login(&login_page, "bob", &SecretValue::new("bob-pw-1"))
        .await
        .unwrap();
    let post = saml_post_form(&done).unwrap();
    let mut exp = expectations(Timestamp::now());
    exp.in_response_to = Some(id);
    BergshamraSamlVerifier::new().verify(&cfg, None, &post.saml_response, &exp)
}

fn corpus() -> Vec<(String, String, &'static IdpKey)> {
    let mut samples: Vec<(String, String, &'static IdpKey)> = Vec::new();
    let rsa = rsa_key();
    let mut add = |name: &str, xml: String, key: &'static IdpKey| {
        samples.push((name.to_owned(), xml, key));
    };
    add("genuine_both", spec().xml(rsa), rsa);
    add(
        "genuine_assertion_only",
        Spec {
            sign: Sign::Assertion,
            ..spec()
        }
        .xml(rsa),
        rsa,
    );
    add(
        "genuine_response_only",
        Spec {
            sign: Sign::Response,
            ..spec()
        }
        .xml(rsa),
        rsa,
    );
    add(
        "genuine_ecdsa",
        Spec {
            signature_alg: ECDSA_SHA256.to_owned(),
            ..spec()
        }
        .xml(ec_key()),
        ec_key(),
    );
    add(
        "genuine_sha384",
        Spec {
            signature_alg: RSA_SHA384.to_owned(),
            digest_alg: SHA384.to_owned(),
            ..spec()
        }
        .xml(rsa),
        rsa,
    );
    add(
        "genuine_sha512",
        Spec {
            signature_alg: RSA_SHA512.to_owned(),
            digest_alg: SHA512.to_owned(),
            ..spec()
        }
        .xml(rsa),
        rsa,
    );
    add(
        "rsa_sha1_signature",
        Spec {
            signature_alg: RSA_SHA1.to_owned(),
            ..spec()
        }
        .xml(rsa),
        rsa,
    );
    add(
        "sha1_digest",
        Spec {
            digest_alg: SHA1.to_owned(),
            ..spec()
        }
        .xml(rsa),
        rsa,
    );
    add(
        "keyinfo_forgery",
        Spec {
            key_info: KeyInfo::Certificate(second_rsa_key().cert_b64()),
            ..spec()
        }
        .xml(second_rsa_key()),
        rsa,
    );
    let named = Spec {
        name_id: "admin@acme.example.evil.example".to_owned(),
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa);
    add(
        "comment_injection",
        named.replace(
            "admin@acme.example.evil.example",
            "admin@acme.example<!---->.evil.example",
        ),
        rsa,
    );
    for (name, xml) in xsw_variants() {
        add(name, xml, rsa);
    }
    samples
}

#[test]
fn crosscheck_corpus_is_written_for_the_xmlsec1_job() {
    let Some(vars) = litellm_test_suite::live::require(
        "infra_identity::saml::crosscheck_corpus_is_written_for_the_xmlsec1_job",
        &["LITELLM_SAML_CROSSCHECK_DIR"],
    )
    .unwrap() else {
        return;
    };
    let dir = std::path::PathBuf::from(&vars["LITELLM_SAML_CROSSCHECK_DIR"]);
    std::fs::create_dir_all(&dir).unwrap();
    let mut verdicts = String::new();
    for (name, xml, key) in corpus() {
        std::fs::write(dir.join(format!("{name}.xml")), &xml).unwrap();
        std::fs::write(dir.join(format!("{name}.cert.pem")), &key.cert_pem).unwrap();
        let parsed = uppsala::parse(&xml).unwrap();
        let context = bergshamra_dsig::DsigContext::new(manager_for_public(key));
        let first =
            bergshamra_dsig::verify::verify_document_with_source(&context, &parsed, Some(&xml));
        let valid = first.is_ok_and(|result| result.is_valid());
        verdicts.push_str(&format!(
            "{name}\t{}\n",
            if valid { "valid" } else { "invalid" }
        ));
    }
    std::fs::write(dir.join("verdicts.tsv"), verdicts).unwrap();
}

fn manager_for_public(key: &IdpKey) -> bergshamra_keys::KeysManager {
    let mut manager = bergshamra_keys::KeysManager::new();
    manager.add_key(bergshamra_keys::loader::load_x509_cert_der(&key.cert_der).unwrap());
    manager
}

fn signature_xml(signed_info: &str) -> String {
    format!(
        "<r xmlns:ds=\"http://www.w3.org/2000/09/xmldsig#\"><ds:Signature><ds:SignedInfo>{signed_info}</ds:SignedInfo></ds:Signature></r>"
    )
}

fn preflight(xml: &str) -> Result<(), SamlRejection> {
    let allowed = ALLOWED_SIGNATURE_ALGORITHMS.map(str::to_owned);
    let signed = guard::parse_signed_document(xml.as_bytes()).unwrap();
    guard::preflight_signatures(&signed.doc, &allowed)
}

#[test]
fn signatures_missing_an_algorithm_a_reference_or_naming_an_xpointer_are_rejected() {
    let c14n = format!("<ds:CanonicalizationMethod Algorithm=\"{EXC_C14N}\"/>");
    let method = format!("<ds:SignatureMethod Algorithm=\"{RSA_SHA256}\"/>");
    let digest = format!("<ds:DigestMethod Algorithm=\"{SHA256}\"/>");
    let reference = |uri: &str| format!("<ds:Reference URI=\"{uri}\">{digest}</ds:Reference>");

    let ok = signature_xml(&format!("{c14n}{method}{}", reference("#_abc-1.2")));
    assert_eq!(preflight(&ok), Ok(()));

    let no_algorithm = signature_xml(&format!(
        "{c14n}<ds:SignatureMethod/>{}",
        reference("#_abc")
    ));
    assert_eq!(
        preflight(&no_algorithm),
        Err(SamlRejection::Algorithm(String::new()))
    );
    let no_c14n_algorithm = signature_xml(&format!(
        "<ds:CanonicalizationMethod/>{method}{}",
        reference("#_abc")
    ));
    assert_eq!(
        preflight(&no_c14n_algorithm),
        Err(SamlRejection::Algorithm(String::new()))
    );
    let no_reference = signature_xml(&format!("{c14n}{method}"));
    assert_eq!(preflight(&no_reference), Err(SamlRejection::Signature));
    let no_signed_info =
        "<r xmlns:ds=\"http://www.w3.org/2000/09/xmldsig#\"><ds:Signature/></r>".to_owned();
    assert_eq!(preflight(&no_signed_info), Err(SamlRejection::Signature));
    for uri in [
        "#xpointer(id('x'))",
        "#xpointer(/)",
        "#a(b)",
        "#a b",
        "#",
        "other.xml",
    ] {
        let attack = signature_xml(&format!("{c14n}{method}{}", reference(uri)));
        assert_eq!(
            preflight(&attack),
            Err(SamlRejection::Structure("unexpected_reference_uri")),
            "{uri}"
        );
    }
}

#[test]
fn a_utf16_little_endian_document_type_is_found() {
    let utf16: Vec<u8> = std::iter::once(0xFEFFu16)
        .chain("<!DOCTYPE r [<!ENTITY e \"x\">]><r/>".encode_utf16())
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(guard::pre_parse(&utf16), Err(SamlRejection::Doctype));
    let clean: Vec<u8> = std::iter::once(0xFEFFu16)
        .chain("<r/>".encode_utf16())
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(guard::pre_parse(&clean), Err(SamlRejection::BadEncoding));
}

#[test]
fn a_response_without_a_status_code_or_with_oversized_attributes_is_rejected() {
    let doc = Spec {
        sign: Sign::Assertion,
        ..spec()
    }
    .xml(rsa_key());
    let no_status = doc.replace(
        "<samlp:StatusCode Value=\"urn:oasis:names:tc:SAML:2.0:status:Success\"/>",
        "",
    );
    assert_eq!(
        verify_xml(&no_status).unwrap_err(),
        SamlRejection::Status("missing".to_owned())
    );

    let flood = Spec {
        attributes: (0..129)
            .map(|i| (format!("a{i}"), vec!["v".to_owned()]))
            .collect(),
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        verify_xml(&flood).unwrap_err(),
        SamlRejection::TooManyAttributes
    );
    let many_values = Spec {
        attributes: vec![("g".to_owned(), (0..129).map(|i| format!("v{i}")).collect())],
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        verify_xml(&many_values).unwrap_err(),
        SamlRejection::TooManyAttributes
    );
    let long_value = Spec {
        attributes: vec![("g".to_owned(), vec!["x".repeat(4097)])],
        ..spec()
    }
    .xml(rsa_key());
    assert_eq!(
        structure(&verify_xml(&long_value).unwrap_err()),
        "value_too_long"
    );
}

#[test]
fn every_signed_authn_request_verifies_with_the_sp_certificate() {
    use rsa::pkcs8::DecodePublicKey;
    use rsa::signature::Verifier;
    let acs: url::Url = ACS.parse().unwrap();
    let signed = config_with(&[rsa_key()], json!({"authn_requests_signed": true}));
    let keys = sp_keys(rsa_key(), None);
    let spki = bergshamra_keys::loader::load_x509_cert_der(&rsa_key().cert_der)
        .unwrap()
        .to_spki_der()
        .unwrap();
    let verifier = rsa::pkcs1v15::VerifyingKey::<sha2::Sha256>::new(
        rsa::RsaPublicKey::from_public_key_der(&spki).unwrap(),
    );
    for _ in 0..2 {
        let (_, url) = BergshamraSamlVerifier::new()
            .authn_request(&signed, Some(&keys), &acs)
            .unwrap();
        let (signed_part, signature_part) =
            url.query().unwrap().rsplit_once("&Signature=").unwrap();
        let signature = STANDARD
            .decode(
                url::form_urlencoded::parse(format!("s={signature_part}").as_bytes())
                    .next()
                    .unwrap()
                    .1
                    .as_ref(),
            )
            .unwrap();
        let sig = rsa::pkcs1v15::Signature::try_from(signature.as_slice()).unwrap();
        assert!(verifier.verify(signed_part.as_bytes(), &sig).is_ok());
    }
}
