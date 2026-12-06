use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ipnet::IpNet;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::LicenseId;
use litellm_domain::license::clock::{ROLLBACK_TOLERANCE, is_rollback, startup_high_water, t_eval};
use litellm_domain::license::document::{
    DocError, KeyPurpose, LICENSE_FORMAT, ParsedLicense, ParsedSrl, Revocation, SRL_FORMAT,
    parse_envelope, parse_license_payload, parse_srl_payload, signing_input,
};
use litellm_domain::license::feature::{FeatureId, FeatureScope, FeatureSet, UnlicensedBehavior};
use litellm_domain::license::gate::{
    Entitlement, GatedConfig, IdpGate, LicenseEvaluation, WriteClass, classify_write, entitled,
    write_allowed,
};
use litellm_domain::license::limits::{
    LimitCounter, LimitOutcome, LimitPoint, Limits, UsageAfter, counters_for, limit_outcome,
    over_limit,
};
use litellm_domain::license::select::{
    Candidate, CandidateStatus, Selection, license_input, select_effective,
};
use litellm_domain::state::license::{
    LicenseInput, LicenseInvalidity, LicenseState, evaluate_state,
};
use serde_json::{Value, json};
use uuid::Uuid;

const TABLE_C_IDS: [&str; 43] = [
    "saml_sso",
    "org_idp",
    "scim",
    "jwt_auth",
    "jwt_key_mapping",
    "oauth2_introspection",
    "custom_sso_webhook",
    "mcp_idp_token_exchange",
    "scoped_ip_allowlist",
    "key_route_acl",
    "enforced_params",
    "key_duration_policy",
    "passthrough_route_acl",
    "custom_public_routes",
    "guardrail_opt_out",
    "guardrail_dynamic_params",
    "scoped_guardrails",
    "scoped_policies",
    "scoped_prompts",
    "ent_guardrail.llama_guard",
    "ent_guardrail.llm_guard",
    "ent_guardrail.secret_detection",
    "ent_guardrail.banned_keywords",
    "ent_guardrail.openai_moderation",
    "ent_guardrail.google_text_moderation",
    "team_metadata_validation_hook",
    "scoped_callbacks",
    "callback.gcs_bucket",
    "callback.azure_blob",
    "callback.gcs_pubsub",
    "alert.pagerduty",
    "alert.email_sendgrid",
    "alert.email_resend",
    "email_events",
    "request_callback_override",
    "priority_reservation",
    "email_branding",
    "ui_customization",
    "auto_router",
    "projects",
    "worker_registry",
    "admin_mcp",
    "console_admin_assistant",
];

const BLOCK: [&str; 19] = [
    "saml_sso",
    "org_idp",
    "scim",
    "jwt_auth",
    "jwt_key_mapping",
    "oauth2_introspection",
    "custom_sso_webhook",
    "mcp_idp_token_exchange",
    "scoped_guardrails",
    "scoped_policies",
    "scoped_prompts",
    "ent_guardrail.llama_guard",
    "ent_guardrail.llm_guard",
    "ent_guardrail.secret_detection",
    "ent_guardrail.banned_keywords",
    "ent_guardrail.openai_moderation",
    "ent_guardrail.google_text_moderation",
    "team_metadata_validation_hook",
    "admin_mcp",
];

const DENY: [&str; 8] = [
    "scoped_ip_allowlist",
    "key_route_acl",
    "enforced_params",
    "key_duration_policy",
    "passthrough_route_acl",
    "auto_router",
    "projects",
    "worker_registry",
];

const SKIP: [&str; 16] = [
    "custom_public_routes",
    "guardrail_opt_out",
    "guardrail_dynamic_params",
    "scoped_callbacks",
    "callback.gcs_bucket",
    "callback.azure_blob",
    "callback.gcs_pubsub",
    "alert.pagerduty",
    "alert.email_sendgrid",
    "alert.email_resend",
    "email_events",
    "request_callback_override",
    "priority_reservation",
    "email_branding",
    "ui_customization",
    "console_admin_assistant",
];

const PLATFORM: [&str; 15] = [
    "oauth2_introspection",
    "custom_sso_webhook",
    "custom_public_routes",
    "worker_registry",
    "admin_mcp",
    "ui_customization",
    "email_branding",
    "console_admin_assistant",
    "callback.gcs_bucket",
    "callback.azure_blob",
    "callback.gcs_pubsub",
    "alert.pagerduty",
    "alert.email_sendgrid",
    "alert.email_resend",
    "email_events",
];

const PLATFORM_OR_ORG: [&str; 14] = [
    "saml_sso",
    "org_idp",
    "scim",
    "jwt_auth",
    "jwt_key_mapping",
    "ent_guardrail.llama_guard",
    "ent_guardrail.llm_guard",
    "ent_guardrail.secret_detection",
    "ent_guardrail.banned_keywords",
    "ent_guardrail.openai_moderation",
    "ent_guardrail.google_text_moderation",
    "auto_router",
    "projects",
    "team_metadata_validation_hook",
];

const SCOPED: [&str; 11] = [
    "scoped_ip_allowlist",
    "key_route_acl",
    "enforced_params",
    "key_duration_policy",
    "passthrough_route_acl",
    "guardrail_opt_out",
    "scoped_guardrails",
    "scoped_policies",
    "scoped_prompts",
    "scoped_callbacks",
    "priority_reservation",
];

const REQUEST: [&str; 3] = [
    "guardrail_dynamic_params",
    "request_callback_override",
    "mcp_idp_token_exchange",
];

fn ids_where(pred: impl Fn(FeatureId) -> bool) -> BTreeSet<&'static str> {
    FeatureId::ALL
        .into_iter()
        .filter(|f| pred(*f))
        .map(|f| f.id())
        .collect()
}

fn names(list: &[&'static str]) -> BTreeSet<&'static str> {
    list.iter().copied().collect()
}

fn t0() -> Timestamp {
    Timestamp::from_str("2026-11-02T00:00:00Z").unwrap()
}

fn set_of(fs: &[FeatureId]) -> FeatureSet {
    let mut set = FeatureSet::empty();
    for f in fs {
        set.insert(*f);
    }
    set
}

fn eval(state: LicenseState, features: FeatureSet) -> LicenseEvaluation {
    LicenseEvaluation {
        state,
        features,
        ..LicenseEvaluation::community(t0())
    }
}

fn strs(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn net(s: &str) -> IpNet {
    s.parse().unwrap()
}

#[test]
fn feature_ids_match_design_table_c() {
    assert_eq!(FeatureId::ALL.len(), 43);
    let actual: Vec<&str> = FeatureId::ALL.iter().map(|f| f.id()).collect();
    assert_eq!(actual, TABLE_C_IDS);
    assert_eq!(actual.iter().collect::<BTreeSet<_>>().len(), 43);
    for f in FeatureId::ALL {
        assert_eq!(FeatureId::from_str(f.id()).unwrap(), f);
    }
    assert!(FeatureId::from_str("saml").is_err());
    assert!(FeatureId::from_str("").is_err());
    assert!(FeatureId::from_str("SAML_SSO").is_err());
}

#[test]
fn behaviors_match_design_table_c() {
    let block = ids_where(|f| f.behavior() == UnlicensedBehavior::BlockRequest);
    let deny = ids_where(|f| f.behavior() == UnlicensedBehavior::DenyNewConfig);
    let skip = ids_where(|f| f.behavior() == UnlicensedBehavior::SkipWithAlert);
    assert_eq!((block.len(), deny.len(), skip.len()), (19, 8, 16));
    assert_eq!(block, names(&BLOCK));
    assert_eq!(deny, names(&DENY));
    assert_eq!(skip, names(&SKIP));
}

#[test]
fn scopes_match_design_and_only_key_mapping_requires() {
    let by_scope = |scope| ids_where(move |f| f.scope() == scope);
    assert_eq!(by_scope(FeatureScope::Platform), names(&PLATFORM));
    assert_eq!(
        by_scope(FeatureScope::PlatformOrOrg),
        names(&PLATFORM_OR_ORG)
    );
    assert_eq!(by_scope(FeatureScope::Scoped), names(&SCOPED));
    assert_eq!(by_scope(FeatureScope::Request), names(&REQUEST));
    for f in FeatureId::ALL {
        let expected = (f == FeatureId::JwtKeyMapping).then_some(FeatureId::JwtAuth);
        assert_eq!(f.requires(), expected, "{}", f.id());
    }
}

#[test]
fn feature_set_semantics() {
    assert_eq!(FeatureSet::empty().iter().count(), 0);
    assert_eq!(FeatureSet::all().iter().collect::<Vec<_>>(), FeatureId::ALL);
    for f in FeatureId::ALL {
        assert!(!FeatureSet::empty().contains(f));
        assert!(FeatureSet::all().contains(f));
        let single = set_of(&[f]);
        assert_eq!(single.iter().collect::<Vec<_>>(), vec![f]);
        for other in FeatureId::ALL.into_iter().filter(|o| *o != f) {
            assert!(!single.contains(other));
        }
    }
    let mut set = set_of(&[FeatureId::Scim, FeatureId::AdminMcp]);
    set.insert(FeatureId::Scim);
    assert_eq!(
        set.iter().collect::<Vec<_>>(),
        vec![FeatureId::Scim, FeatureId::AdminMcp]
    );
}

#[test]
fn entitled_requires_available_state_feature_and_dependency() {
    let states = [
        (LicenseState::Community, false),
        (LicenseState::Pending, false),
        (LicenseState::Valid, true),
        (LicenseState::Expiring, true),
        (LicenseState::Grace, true),
        (LicenseState::OverLimitGrace, true),
        (LicenseState::Lapsed, false),
    ];
    for (state, available) in states {
        for f in FeatureId::ALL {
            let with = eval(state, set_of(&[f, FeatureId::JwtAuth]));
            let without = eval(state, FeatureSet::empty());
            let unlicensed = Entitlement::Unlicensed {
                behavior: f.behavior(),
            };
            let expected_with = if available {
                Entitlement::Entitled
            } else {
                unlicensed
            };
            assert_eq!(entitled(&with, f), expected_with, "{state:?} {}", f.id());
            assert_eq!(entitled(&without, f), unlicensed, "{state:?} {}", f.id());
        }
    }
    let only_mapping = eval(LicenseState::Valid, set_of(&[FeatureId::JwtKeyMapping]));
    assert_eq!(
        entitled(&only_mapping, FeatureId::JwtKeyMapping),
        Entitlement::Unlicensed {
            behavior: UnlicensedBehavior::BlockRequest
        }
    );
    let both = eval(
        LicenseState::Valid,
        set_of(&[FeatureId::JwtKeyMapping, FeatureId::JwtAuth]),
    );
    assert_eq!(
        entitled(&both, FeatureId::JwtKeyMapping),
        Entitlement::Entitled
    );
    assert_eq!(entitled(&both, FeatureId::JwtAuth), Entitlement::Entitled);
}

/// The four [ENT] rows of appendix A.3.2 and A.3.3 that the design puts in the core list (§8.17.2,
/// §8.20.11: `blocked_user_list` is the core end-user block, `aporia_ai` is merged into the core
/// `aporia` driver, managed files and vector stores are core managed resources): no license feature
/// names them, and the drivers that carry them need no feature.
#[test]
fn blocked_users_aporia_and_managed_resources_are_core_and_name_no_license_feature() {
    for id in FeatureId::ALL.iter().map(|f| f.id()) {
        for core in [
            "blocked_user",
            "blocked_end_user",
            "aporia",
            "managed_files",
            "managed_vector_stores",
        ] {
            assert!(!id.contains(core), "`{id}` would gate the core `{core}`");
        }
    }
    for legacy in ["aporia", "aporia_prompt_injection"] {
        let kind = litellm_domain::guardrails::driver_kind::DriverKind::from_name(legacy)
            .unwrap_or_else(|| panic!("`{legacy}` names the core aporia driver"));
        assert_eq!(
            kind.license_feature(),
            None,
            "`{legacy}` runs without a license"
        );
    }
}

#[test]
fn community_evaluation_entitles_nothing() {
    let community = LicenseEvaluation::community(t0());
    assert_eq!(community.state, LicenseState::Community);
    assert_eq!(community.t_eval, t0());
    assert!(community.effective_license.is_none());
    for f in FeatureId::ALL {
        assert!(matches!(
            entitled(&community, f),
            Entitlement::Unlicensed { .. }
        ));
    }
}

enum Shape {
    Cidrs,
    Routes,
    Mounts,
    Destinations,
    Idp,
    Enabled,
    Count,
    DurationCap,
    Opaque,
}

fn shape_of(f: FeatureId) -> Shape {
    match f {
        FeatureId::ScopedIpAllowlist => Shape::Cidrs,
        FeatureId::KeyRouteAcl | FeatureId::PassthroughRouteAcl | FeatureId::CustomPublicRoutes => {
            Shape::Routes
        }
        FeatureId::ScopedGuardrails
        | FeatureId::ScopedPolicies
        | FeatureId::ScopedPrompts
        | FeatureId::GuardrailOptOut
        | FeatureId::EnforcedParams
        | FeatureId::EntGuardrailLlamaGuard
        | FeatureId::EntGuardrailLlmGuard
        | FeatureId::EntGuardrailSecretDetection
        | FeatureId::EntGuardrailBannedKeywords
        | FeatureId::EntGuardrailOpenaiModeration
        | FeatureId::EntGuardrailGoogleTextModeration => Shape::Mounts,
        FeatureId::ScopedCallbacks
        | FeatureId::CallbackGcsBucket
        | FeatureId::CallbackAzureBlob
        | FeatureId::CallbackGcsPubsub
        | FeatureId::AlertPagerduty
        | FeatureId::AlertEmailSendgrid
        | FeatureId::AlertEmailResend => Shape::Destinations,
        FeatureId::SamlSso
        | FeatureId::OrgIdp
        | FeatureId::Scim
        | FeatureId::JwtAuth
        | FeatureId::JwtKeyMapping
        | FeatureId::Oauth2Introspection
        | FeatureId::CustomSsoWebhook
        | FeatureId::McpIdpTokenExchange => Shape::Idp,
        FeatureId::GuardrailDynamicParams
        | FeatureId::RequestCallbackOverride
        | FeatureId::TeamMetadataValidationHook
        | FeatureId::AdminMcp
        | FeatureId::ConsoleAdminAssistant
        | FeatureId::EmailEvents => Shape::Enabled,
        FeatureId::PriorityReservation
        | FeatureId::AutoRouter
        | FeatureId::Projects
        | FeatureId::WorkerRegistry => Shape::Count,
        FeatureId::KeyDurationPolicy => Shape::DurationCap,
        FeatureId::EmailBranding | FeatureId::UiCustomization => Shape::Opaque,
    }
}

fn idp(enabled: bool, mappings: &[&str], rank: u8) -> GatedConfig {
    GatedConfig::Idp(IdpGate {
        enabled,
        mappings: strs(mappings),
        max_role_rank: rank,
    })
}

/// `(base, wider)` where `wider` strictly widens `base`.
fn base_and_wider(shape: &Shape) -> (GatedConfig, GatedConfig) {
    match shape {
        Shape::Cidrs => (
            GatedConfig::Cidrs([net("10.0.0.0/8")].into()),
            GatedConfig::Cidrs([net("10.0.0.0/8"), net("192.168.0.0/16")].into()),
        ),
        Shape::Routes => (
            GatedConfig::Routes(strs(&["/v1/chat"])),
            GatedConfig::Routes(strs(&["/v1/chat", "/v1/embeddings"])),
        ),
        Shape::Mounts => (
            GatedConfig::Mounts(strs(&["team:a"])),
            GatedConfig::Mounts(strs(&["team:a", "key:b"])),
        ),
        Shape::Destinations => (
            GatedConfig::Destinations(strs(&["sink-a"])),
            GatedConfig::Destinations(strs(&["sink-a", "sink-b"])),
        ),
        Shape::Idp => (idp(true, &["g1"], 3), idp(true, &["g1", "g2"], 3)),
        Shape::Enabled => (GatedConfig::Enabled(false), GatedConfig::Enabled(true)),
        Shape::Count => (GatedConfig::Count(1), GatedConfig::Count(5)),
        Shape::DurationCap => (
            GatedConfig::DurationCap(Some(3600)),
            GatedConfig::DurationCap(None),
        ),
        Shape::Opaque => (GatedConfig::Opaque([1; 32]), GatedConfig::Opaque([2; 32])),
    }
}

#[test]
fn classify_write_matrix_for_every_feature() {
    for f in FeatureId::ALL {
        let shape = shape_of(f);
        let (base, wider) = base_and_wider(&shape);
        let ctx = f.id();
        assert_eq!(
            classify_write(f, None, Some(&base)),
            WriteClass::Create,
            "{ctx}"
        );
        assert_eq!(
            classify_write(f, Some(&base), None),
            WriteClass::Delete,
            "{ctx}"
        );
        assert_eq!(
            classify_write(f, Some(&base), Some(&base)),
            WriteClass::Neutral,
            "{ctx}"
        );
        assert_eq!(
            classify_write(f, Some(&base), Some(&wider)),
            WriteClass::Expand,
            "{ctx}"
        );
        let reverse = match shape {
            Shape::Enabled => WriteClass::Disable,
            Shape::Opaque => WriteClass::Expand,
            _ => WriteClass::Narrow,
        };
        assert_eq!(
            classify_write(f, Some(&wider), Some(&base)),
            reverse,
            "{ctx}"
        );

        let unlicensed = Entitlement::Unlicensed {
            behavior: f.behavior(),
        };
        for (class, allowed) in [
            (WriteClass::Create, false),
            (WriteClass::Expand, false),
            (WriteClass::Neutral, true),
            (WriteClass::Narrow, true),
            (WriteClass::Disable, true),
            (WriteClass::Delete, true),
        ] {
            assert_eq!(write_allowed(unlicensed, class), allowed, "{ctx} {class:?}");
            assert!(
                write_allowed(Entitlement::Entitled, class),
                "{ctx} {class:?}"
            );
        }
    }
}

#[test]
fn incomparable_or_unknown_changes_are_expand() {
    let f = FeatureId::ScopedIpAllowlist;
    let a = GatedConfig::Cidrs([net("10.0.0.0/8")].into());
    let b = GatedConfig::Cidrs([net("192.168.0.0/16")].into());
    assert_eq!(classify_write(f, Some(&a), Some(&b)), WriteClass::Expand);
    assert_eq!(
        classify_write(
            f,
            Some(&GatedConfig::Opaque([1; 32])),
            Some(&GatedConfig::Opaque([2; 32]))
        ),
        WriteClass::Expand
    );
    assert_eq!(
        classify_write(
            f,
            Some(&GatedConfig::Opaque([7; 32])),
            Some(&GatedConfig::Opaque([7; 32]))
        ),
        WriteClass::Neutral
    );
    assert_eq!(
        classify_write(f, Some(&a), Some(&GatedConfig::Count(1))),
        WriteClass::Expand
    );
    assert_eq!(
        classify_write(
            f,
            Some(&GatedConfig::Routes(strs(&["/a"]))),
            Some(&GatedConfig::Mounts(strs(&["/a"])))
        ),
        WriteClass::Expand
    );
    let overlapping_routes = classify_write(
        FeatureId::KeyRouteAcl,
        Some(&GatedConfig::Routes(strs(&["/a", "/b"]))),
        Some(&GatedConfig::Routes(strs(&["/b", "/c"]))),
    );
    assert_eq!(overlapping_routes, WriteClass::Expand);
}

#[test]
fn scalar_changes_follow_direction() {
    let f = FeatureId::KeyDurationPolicy;
    let cap = |s| GatedConfig::DurationCap(s);
    for (before, after, expected) in [
        (Some(100), Some(200), WriteClass::Expand),
        (Some(200), Some(100), WriteClass::Narrow),
        (Some(100), None, WriteClass::Expand),
        (None, Some(100), WriteClass::Narrow),
        (None, None, WriteClass::Neutral),
        (Some(100), Some(100), WriteClass::Neutral),
    ] {
        assert_eq!(
            classify_write(f, Some(&cap(before)), Some(&cap(after))),
            expected,
            "{before:?} -> {after:?}"
        );
    }
    let g = FeatureId::Projects;
    let count = GatedConfig::Count;
    assert_eq!(
        classify_write(g, Some(&count(2)), Some(&count(3))),
        WriteClass::Expand
    );
    assert_eq!(
        classify_write(g, Some(&count(3)), Some(&count(2))),
        WriteClass::Narrow
    );
    assert_eq!(
        classify_write(g, Some(&count(2)), Some(&count(2))),
        WriteClass::Neutral
    );
    let h = FeatureId::AdminMcp;
    let en = GatedConfig::Enabled;
    assert_eq!(
        classify_write(h, Some(&en(true)), Some(&en(false))),
        WriteClass::Disable
    );
    assert_eq!(
        classify_write(h, Some(&en(false)), Some(&en(true))),
        WriteClass::Expand
    );
    assert_eq!(
        classify_write(h, Some(&en(true)), Some(&en(true))),
        WriteClass::Neutral
    );
}

#[test]
fn idp_disable_and_mapping_changes() {
    let f = FeatureId::SamlSso;
    let member = 3;
    let org_admin = 1;
    let base = idp(true, &["g1", "g2"], member);
    let class = |after: GatedConfig| classify_write(f, Some(&base), Some(&after));
    assert_eq!(
        class(idp(false, &["g1", "g2"], member)),
        WriteClass::Disable
    );
    assert_eq!(
        class(idp(true, &["g1", "g2", "g3"], member)),
        WriteClass::Expand
    );
    assert_eq!(
        class(idp(true, &["g1", "g2"], org_admin)),
        WriteClass::Expand
    );
    assert_eq!(class(idp(true, &["g1"], member)), WriteClass::Narrow);
    assert_eq!(class(idp(true, &["g1", "g2"], 4)), WriteClass::Narrow);
    assert_eq!(class(idp(true, &["g1", "g2"], member)), WriteClass::Neutral);
    assert_eq!(class(idp(true, &["g1", "g3"], member)), WriteClass::Expand);
    assert_eq!(
        class(idp(false, &["g1", "g2", "g3"], member)),
        WriteClass::Expand
    );
    assert_eq!(
        class(idp(false, &["g1", "g2"], org_admin)),
        WriteClass::Expand
    );
    let disabled = idp(false, &["g1", "g2"], member);
    assert_eq!(
        classify_write(f, Some(&disabled), Some(&base)),
        WriteClass::Expand
    );
}

fn at(s: &str) -> Timestamp {
    Timestamp::from_str(s).unwrap()
}

fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn envelope_fields() -> serde_json::Map<String, Value> {
    let Value::Object(map) = json!({
        "format": LICENSE_FORMAT,
        "key_id": "lic-test-a",
        "payload": b64(b"{\"k\":1}"),
        "signature": b64(&[7u8; 64]),
    }) else {
        panic!("expected a json object")
    };
    map
}

fn envelope_with(edit: impl FnOnce(&mut serde_json::Map<String, Value>)) -> Vec<u8> {
    let mut map = envelope_fields();
    edit(&mut map);
    serde_json::to_vec(&Value::Object(map)).unwrap()
}

#[test]
fn envelope_rejects_malformed_inputs() {
    let ok = parse_envelope(&envelope_with(|_| {})).unwrap();
    assert_eq!(ok.purpose, KeyPurpose::License);
    assert_eq!(ok.key_id, "lic-test-a");
    assert_eq!(ok.payload, b"{\"k\":1}".to_vec());
    assert_eq!(ok.signature, [7u8; 64]);
    let srl = envelope_with(|m| {
        m.insert("format".into(), json!(SRL_FORMAT));
    });
    assert_eq!(parse_envelope(&srl).unwrap().purpose, KeyPurpose::Srl);

    for field in ["format", "key_id", "payload", "signature"] {
        let missing = envelope_with(|m| {
            m.remove(field);
        });
        assert!(
            matches!(parse_envelope(&missing), Err(DocError::Json(_))),
            "{field}"
        );
    }
    assert!(matches!(
        parse_envelope(b"not json"),
        Err(DocError::Json(_))
    ));

    for (field, value) in [
        ("payload", "ab+/".to_owned()),
        ("payload", URL_SAFE_NO_PAD.encode(b"ab") + "="),
        ("payload", "a".to_owned()),
        (
            "signature",
            base64::engine::general_purpose::STANDARD.encode([0xfbu8; 64]),
        ),
    ] {
        let bad = envelope_with(|m| {
            m.insert(field.into(), json!(value));
        });
        assert_eq!(
            parse_envelope(&bad),
            Err(DocError::BadBase64),
            "{field}={value}"
        );
    }

    for len in [0usize, 63, 65] {
        let bad = envelope_with(|m| {
            m.insert("signature".into(), json!(b64(&vec![1u8; len])));
        });
        assert_eq!(
            parse_envelope(&bad),
            Err(DocError::BadSignatureLength),
            "{len}"
        );
    }

    for format in [
        "litellm-rs-license/2",
        "litellm-rs-srl/1 ",
        "",
        "LITELLM-RS-LICENSE/1",
    ] {
        let bad = envelope_with(|m| {
            m.insert("format".into(), json!(format));
        });
        assert_eq!(parse_envelope(&bad), Err(DocError::Format), "{format:?}");
    }

    assert_eq!(KeyPurpose::License.format(), LICENSE_FORMAT);
    assert_eq!(KeyPurpose::Srl.format(), SRL_FORMAT);
    assert_eq!(
        KeyPurpose::from_format(LICENSE_FORMAT),
        Some(KeyPurpose::License)
    );
    assert_eq!(KeyPurpose::from_format(SRL_FORMAT), Some(KeyPurpose::Srl));
    assert_eq!(KeyPurpose::from_format("x"), None);
}

const LICENSE_A: &str = "01JGZ0000000000000000000AA";
const LICENSE_B: &str = "01JGZ0000000000000000000BB";

fn license_json(edits: Value) -> Vec<u8> {
    let Value::Object(mut base) = json!({
        "license_id": LICENSE_A,
        "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
        "issued_at": "2026-01-01T00:00:00Z",
        "not_before": "2026-01-01T00:00:00Z",
        "expires_at": "2026-12-01T00:00:00Z",
        "features": ["scim"],
    }) else {
        panic!("expected a json object")
    };
    let Value::Object(edits) = edits else {
        panic!("expected a json object")
    };
    for (k, v) in edits {
        if v.is_null() {
            base.remove(&k);
        } else {
            base.insert(k, v);
        }
    }
    serde_json::to_vec(&Value::Object(base)).unwrap()
}

fn parsed(edits: Value) -> Result<ParsedLicense, DocError> {
    parse_license_payload(&license_json(edits))
}

#[test]
fn payload_validation_bounds() {
    let base = parsed(json!({})).unwrap();
    assert_eq!(base.license_id, LicenseId::from_str(LICENSE_A).unwrap());
    assert_eq!(base.licensee_name, "Example Licensee");
    assert_eq!(base.licensee_contact, "ops@example.invalid");
    assert_eq!(base.install_id, None);
    assert_eq!(base.issued_at, at("2026-01-01T00:00:00Z"));
    assert_eq!(base.grace_days, 14);
    assert_eq!(base.limits, Limits::default());
    assert_eq!(base.min_srl_sequence, None);

    let window = |nb: &str, exp: &str| parsed(json!({"not_before": nb, "expires_at": exp}));
    assert!(window("2026-01-01T00:00:00Z", "2027-02-05T00:00:00Z").is_ok());
    assert_eq!(
        window("2026-01-01T00:00:00Z", "2027-02-05T00:00:01Z"),
        Err(DocError::Window)
    );
    assert!(window("2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z").is_ok());
    assert_eq!(
        window("2026-01-01T00:00:01Z", "2026-01-01T00:00:00Z"),
        Err(DocError::Window)
    );

    assert_eq!(parsed(json!({"grace_days": 30})).unwrap().grace_days, 30);
    assert_eq!(parsed(json!({"grace_days": 0})).unwrap().grace_days, 0);
    assert_eq!(
        parsed(json!({"grace_days": 31})),
        Err(DocError::GraceTooLong)
    );

    assert_eq!(
        parsed(json!({"crit": ["x"]})),
        Err(DocError::UnknownCritical("x".into()))
    );
    assert!(parsed(json!({"crit": []})).is_ok());
    assert_eq!(
        parsed(json!({"crit": ["x"], "features": "not-a-list", "expires_at": 1})),
        Err(DocError::UnknownCritical("x".into())),
        "crit is checked before the rest of the payload is interpreted"
    );

    let mixed = parsed(json!({"features": ["scim", "future_x"]})).unwrap();
    assert_eq!(
        mixed.features.iter().collect::<Vec<_>>(),
        vec![FeatureId::Scim]
    );
    assert_eq!(mixed.unknown_features, vec!["future_x".to_owned()]);
    let all = parsed(json!({"features": ["*"]})).unwrap();
    assert_eq!(all.features, FeatureSet::all());
    assert!(all.unknown_features.is_empty());
    assert_eq!(
        parsed(json!({"features": []})).unwrap().features,
        FeatureSet::empty()
    );

    let limited = parsed(json!({
        "limits": {"max_users": 5, "max_idp_users": 0, "max_widgets": 3, "max_orgs": null},
        "min_srl_sequence": 7,
        "install_id": "6f1c2a1e-6c5b-4d8e-9f5e-2b7f3c1d9a10",
    }))
    .unwrap();
    assert_eq!(
        limited.limits,
        Limits {
            max_users: Some(5),
            max_orgs: None,
            max_teams: None,
            max_idp_users: Some(0),
        }
    );
    assert_eq!(limited.unknown_limits, vec!["max_widgets".to_owned()]);
    assert_eq!(limited.min_srl_sequence, Some(7));
    assert_eq!(
        limited.install_id,
        Some(Uuid::from_str("6f1c2a1e-6c5b-4d8e-9f5e-2b7f3c1d9a10").unwrap())
    );

    for bad in [
        json!({"limits": {"max_users": -1}}),
        json!({"limits": {"max_teams": "10"}}),
        json!({"install_id": "not-a-uuid"}),
        json!({"license_id": "not-a-ulid"}),
        json!({"expires_at": "tomorrow"}),
        json!({"features": null}),
        json!({"licensee": null}),
        json!({"grace_days": -1}),
    ] {
        assert!(
            matches!(parsed(bad.clone()), Err(DocError::Json(_))),
            "{bad}"
        );
    }

    let srl = parse_srl_payload(
        &serde_json::to_vec(&json!({
            "srl_id": "srl-1",
            "sequence": 4,
            "issued_at": "2026-02-01T00:00:00Z",
            "revoked": [{"license_id": LICENSE_A, "revoked_at": "2026-01-15T00:00:00Z", "reason": "key leak"}],
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        srl,
        ParsedSrl {
            srl_id: "srl-1".into(),
            sequence: 4,
            issued_at: at("2026-02-01T00:00:00Z"),
            revoked: vec![Revocation {
                license_id: LicenseId::from_str(LICENSE_A).unwrap(),
                revoked_at: at("2026-01-15T00:00:00Z"),
                reason: "key leak".into(),
            }],
        }
    );
    assert!(matches!(
        parse_srl_payload(br#"{"srl_id":"s","issued_at":"2026-02-01T00:00:00Z","revoked":[]}"#),
        Err(DocError::Json(_))
    ));
}

#[test]
fn signing_inputs_are_domain_separated() {
    let p = b"{\"license_id\":\"x\"}";
    let lic = signing_input(LICENSE_FORMAT, p);
    let srl = signing_input(SRL_FORMAT, p);
    assert_ne!(lic, srl);
    assert_eq!(lic, [b"litellm-rs-license/1\x00".as_slice(), p].concat());
    assert_eq!(srl, [b"litellm-rs-srl/1\x00".as_slice(), p].concat());
    assert_eq!(
        signing_input(LICENSE_FORMAT, b""),
        b"litellm-rs-license/1\x00".to_vec()
    );
}

fn install() -> Uuid {
    Uuid::from_str("6f1c2a1e-6c5b-4d8e-9f5e-2b7f3c1d9a10").unwrap()
}

fn cand(id: &str, edits: Value) -> Candidate {
    let Value::Object(mut map) = edits else {
        panic!("expected a json object")
    };
    map.insert("license_id".into(), json!(id));
    Candidate {
        parsed: parsed(Value::Object(map)).unwrap(),
        signature_ok: true,
    }
}

fn lid(id: &str) -> LicenseId {
    LicenseId::from_str(id).unwrap()
}

fn effective_id(sel: &Selection) -> Option<LicenseId> {
    sel.effective.as_ref().map(|p| p.license_id)
}

fn srl_seq(sequence: u64, revoked: Vec<Revocation>) -> ParsedSrl {
    ParsedSrl {
        srl_id: "srl-test".into(),
        sequence,
        issued_at: at("2026-02-01T00:00:00Z"),
        revoked,
    }
}

const T_EVAL: &str = "2026-03-01T00:00:00Z";

fn state_of(cands: &[Candidate], srl: Option<&ParsedSrl>) -> (LicenseInput, LicenseState) {
    let sel = select_effective(cands, srl, install(), at(T_EVAL));
    let input = license_input(&sel, None);
    let state = evaluate_state(&input, at(T_EVAL));
    (input, state)
}

#[test]
fn selection_picks_latest_valid_without_merging() {
    let a = cand(
        LICENSE_A,
        json!({"issued_at": "2026-01-01T00:00:00Z", "features": ["scim"]}),
    );
    let b = cand(
        LICENSE_B,
        json!({"issued_at": "2026-02-01T00:00:00Z", "not_before": "2026-02-01T00:00:00Z", "features": ["saml_sso"]}),
    );
    for cands in [vec![a.clone(), b.clone()], vec![b.clone(), a.clone()]] {
        let sel = select_effective(&cands, None, install(), at(T_EVAL));
        assert_eq!(effective_id(&sel), Some(lid(LICENSE_B)));
        assert_eq!(
            sel.statuses,
            BTreeMap::from([
                (lid(LICENSE_A), CandidateStatus::Superseded),
                (lid(LICENSE_B), CandidateStatus::Effective),
            ])
        );
        let effective = sel.effective.clone().unwrap();
        assert_eq!(
            effective.features.iter().collect::<Vec<_>>(),
            vec![FeatureId::SamlSso]
        );
        assert_eq!(
            license_input(&sel, None),
            LicenseInput::Present(litellm_domain::state::license::LicenseFacts {
                not_before: b.parsed.not_before,
                expires_at: b.parsed.expires_at,
                grace_days: 14,
                over_limit_since: None,
                srl_pending: false,
            })
        );
    }

    let only_a = vec![a.clone()];
    let sel = select_effective(&only_a, None, install(), at(T_EVAL));
    assert_eq!(effective_id(&sel), Some(lid(LICENSE_A)));
    assert_eq!(state_of(&only_a, None).1, LicenseState::Valid);

    let tied_b = cand(LICENSE_B, json!({"issued_at": "2026-01-01T00:00:00Z"}));
    for cands in [
        vec![a.clone(), tied_b.clone()],
        vec![tied_b.clone(), a.clone()],
    ] {
        let sel = select_effective(&cands, None, install(), at(T_EVAL));
        assert_eq!(
            effective_id(&sel),
            Some(lid(LICENSE_B)),
            "tie goes to the larger id"
        );
        assert_eq!(
            sel.statuses.get(&lid(LICENSE_A)),
            Some(&CandidateStatus::Superseded)
        );
    }

    let since = at("2026-02-15T00:00:00Z");
    let sel = select_effective(&only_a, None, install(), at(T_EVAL));
    let LicenseInput::Present(facts) = license_input(&sel, Some(since)) else {
        panic!("expected present");
    };
    assert_eq!(facts.over_limit_since, Some(since));

    assert_eq!(
        state_of(&[], None),
        (LicenseInput::Absent, LicenseState::Community)
    );
}

#[test]
fn selection_excludes_revoked_mismatched_and_pending() {
    let revocation = |revoked_at: &str| Revocation {
        license_id: lid(LICENSE_A),
        revoked_at: at(revoked_at),
        reason: "test".into(),
    };
    let a = cand(LICENSE_A, json!({}));
    let b = cand(LICENSE_B, json!({"issued_at": "2025-12-01T00:00:00Z"}));
    let status = |cand: &Candidate, srl: Option<&ParsedSrl>| {
        select_effective(std::slice::from_ref(cand), srl, install(), at(T_EVAL))
            .statuses
            .get(&lid(LICENSE_A))
            .copied()
    };

    let revoked = srl_seq(1, vec![revocation("2026-02-28T23:59:59Z")]);
    assert_eq!(status(&a, Some(&revoked)), Some(CandidateStatus::Revoked));
    assert_eq!(
        state_of(std::slice::from_ref(&a), Some(&revoked)),
        (
            LicenseInput::Invalid(LicenseInvalidity::Revoked),
            LicenseState::Community
        )
    );
    let sel = select_effective(
        &[a.clone(), b.clone()],
        Some(&revoked),
        install(),
        at(T_EVAL),
    );
    assert_eq!(
        effective_id(&sel),
        Some(lid(LICENSE_B)),
        "older valid license resurfaces"
    );
    let at_eval = srl_seq(1, vec![revocation(T_EVAL)]);
    assert_eq!(status(&a, Some(&at_eval)), Some(CandidateStatus::Revoked));
    let future = srl_seq(1, vec![revocation("2026-03-01T00:00:01Z")]);
    assert_eq!(status(&a, Some(&future)), Some(CandidateStatus::Effective));

    let other = cand(
        LICENSE_A,
        json!({"install_id": "00000000-0000-4000-8000-000000000001"}),
    );
    assert_eq!(status(&other, None), Some(CandidateStatus::InstallMismatch));
    assert_eq!(
        state_of(&[other], None),
        (
            LicenseInput::Invalid(LicenseInvalidity::InstallIdMismatch),
            LicenseState::Community
        )
    );
    let mine = cand(LICENSE_A, json!({"install_id": install().to_string()}));
    assert_eq!(status(&mine, None), Some(CandidateStatus::Effective));

    let needs5 = cand(LICENSE_A, json!({"min_srl_sequence": 5}));
    for srl in [None, Some(srl_seq(4, vec![]))] {
        assert_eq!(
            status(&needs5, srl.as_ref()),
            Some(CandidateStatus::PendingSrl)
        );
        let (input, state) = state_of(std::slice::from_ref(&needs5), srl.as_ref());
        assert!(matches!(input, LicenseInput::Present(ref f) if f.srl_pending));
        assert_eq!(state, LicenseState::Pending);
    }
    assert_eq!(
        status(&needs5, Some(&srl_seq(5, vec![]))),
        Some(CandidateStatus::Effective)
    );
    let sel = select_effective(
        &[needs5.clone(), b.clone()],
        Some(&srl_seq(4, vec![])),
        install(),
        at(T_EVAL),
    );
    assert_eq!(effective_id(&sel), Some(lid(LICENSE_B)));
    assert_eq!(
        state_of(&[needs5, b.clone()], Some(&srl_seq(4, vec![]))).1,
        LicenseState::Valid
    );

    let early = cand(LICENSE_A, json!({"not_before": "2026-03-01T00:00:01Z"}));
    assert_eq!(status(&early, None), Some(CandidateStatus::NotYetValid));
    let (input, state) = state_of(&[early], None);
    assert!(matches!(input, LicenseInput::Present(ref f) if !f.srl_pending));
    assert_eq!(state, LicenseState::Pending);
    let on_time = cand(LICENSE_A, json!({"not_before": T_EVAL}));
    assert_eq!(status(&on_time, None), Some(CandidateStatus::Effective));

    let forged = Candidate {
        signature_ok: false,
        ..a.clone()
    };
    assert_eq!(status(&forged, None), Some(CandidateStatus::Invalid));
    assert_eq!(
        state_of(&[forged], None),
        (
            LicenseInput::Invalid(LicenseInvalidity::SignatureInvalid),
            LicenseState::Community
        )
    );
}

#[test]
fn selection_ignores_forged_duplicate_ids() {
    let good = cand(
        LICENSE_A,
        json!({"issued_at": "2026-01-01T00:00:00Z", "features": ["scim"]}),
    );
    let forged = Candidate {
        signature_ok: false,
        ..cand(
            LICENSE_A,
            json!({
                "issued_at": "2026-02-15T00:00:00Z",
                "not_before": "2026-02-15T00:00:00Z",
                "expires_at": "2027-01-01T00:00:00Z",
                "features": ["*"],
            }),
        )
    };
    for cands in [
        vec![good.clone(), forged.clone()],
        vec![forged.clone(), good.clone()],
    ] {
        let sel = select_effective(&cands, None, install(), at(T_EVAL));
        assert_eq!(sel.effective.as_ref(), Some(&good.parsed));
        assert_eq!(
            sel.statuses,
            BTreeMap::from([(lid(LICENSE_A), CandidateStatus::Effective)])
        );
        let LicenseInput::Present(facts) = license_input(&sel, None) else {
            panic!("expected present");
        };
        assert_eq!(facts.expires_at, good.parsed.expires_at);
    }

    let early = cand(
        LICENSE_A,
        json!({"issued_at": "2026-01-01T00:00:00Z", "not_before": "2026-03-01T00:00:01Z"}),
    );
    for cands in [
        vec![early.clone(), forged.clone()],
        vec![forged.clone(), early.clone()],
    ] {
        let sel = select_effective(&cands, None, install(), at(T_EVAL));
        assert_eq!(sel.effective, None);
        assert_eq!(
            sel.statuses,
            BTreeMap::from([(lid(LICENSE_A), CandidateStatus::NotYetValid)])
        );
        let LicenseInput::Present(facts) = license_input(&sel, None) else {
            panic!("expected present");
        };
        assert_eq!(facts.not_before, early.parsed.not_before);
        assert_eq!(
            evaluate_state(&license_input(&sel, None), at(T_EVAL)),
            LicenseState::Pending
        );
    }
}

const LICENSE_C: &str = "01JGZ0000000000000000000CC";
const LICENSE_D: &str = "01JGZ0000000000000000000DD";

#[test]
fn fallback_precedence_with_mixed_candidates() {
    let revoked = cand(LICENSE_A, json!({}));
    let srl = srl_seq(
        1,
        vec![Revocation {
            license_id: lid(LICENSE_A),
            revoked_at: at("2026-02-01T00:00:00Z"),
            reason: "test".into(),
        }],
    );
    let mismatch = cand(
        LICENSE_B,
        json!({"install_id": "00000000-0000-4000-8000-000000000001", "issued_at": "2026-02-01T00:00:00Z"}),
    );
    let forged = Candidate {
        signature_ok: false,
        ..cand(LICENSE_C, json!({"issued_at": "2026-02-10T00:00:00Z"}))
    };
    let input = |cands: &[Candidate]| {
        license_input(
            &select_effective(cands, Some(&srl), install(), at(T_EVAL)),
            None,
        )
    };
    let all = [revoked.clone(), mismatch.clone(), forged.clone()];
    for rotation in 0..all.len() {
        let mut cands = all.to_vec();
        cands.rotate_left(rotation);
        assert_eq!(
            input(&cands),
            LicenseInput::Invalid(LicenseInvalidity::Revoked)
        );
    }
    for cands in [
        [mismatch.clone(), forged.clone()],
        [forged.clone(), mismatch.clone()],
    ] {
        assert_eq!(
            input(&cands),
            LicenseInput::Invalid(LicenseInvalidity::InstallIdMismatch)
        );
    }

    let pending_srl = cand(
        LICENSE_D,
        json!({"min_srl_sequence": 2, "issued_at": "2026-01-20T00:00:00Z"}),
    );
    let (_, state) = state_of(
        &[revoked.clone(), forged.clone(), pending_srl.clone()],
        Some(&srl),
    );
    assert_eq!(state, LicenseState::Pending);

    let newer_not_yet = cand(
        LICENSE_B,
        json!({"issued_at": "2026-02-20T00:00:00Z", "not_before": "2026-03-02T00:00:00Z"}),
    );
    let older_not_yet = cand(
        LICENSE_B,
        json!({"issued_at": "2026-01-05T00:00:00Z", "not_before": "2026-03-02T00:00:00Z"}),
    );
    let srl_flag = |cands: &[Candidate]| match input(cands) {
        LicenseInput::Present(f) => f.srl_pending,
        other => panic!("expected present, got {other:?}"),
    };
    assert!(!srl_flag(&[pending_srl.clone(), newer_not_yet.clone()]));
    assert!(!srl_flag(&[newer_not_yet, pending_srl.clone()]));
    assert!(srl_flag(&[pending_srl.clone(), older_not_yet.clone()]));
    assert!(srl_flag(&[older_not_yet, pending_srl]));
}

const HARD: [LimitPoint; 8] = [
    LimitPoint::ScimProvision,
    LimitPoint::ScimReactivate,
    LimitPoint::ScimBulk,
    LimitPoint::ControlledJit,
    LimitPoint::JwtUpsert,
    LimitPoint::NewControlledLink,
    LimitPoint::InviteUser,
    LimitPoint::CreateTeamScim,
];

const SOFT: [LimitPoint; 4] = [
    LimitPoint::AdminCreateUser,
    LimitPoint::PlatformOidcJit,
    LimitPoint::CreateOrg,
    LimitPoint::CreateTeamAdmin,
];

fn expected_counters(point: &LimitPoint) -> Vec<LimitCounter> {
    use LimitCounter::*;
    match point {
        LimitPoint::ScimProvision
        | LimitPoint::ScimReactivate
        | LimitPoint::ScimBulk
        | LimitPoint::ControlledJit
        | LimitPoint::JwtUpsert => vec![Users, IdpUsers],
        LimitPoint::NewControlledLink => vec![IdpUsers],
        LimitPoint::AdminCreateUser | LimitPoint::InviteUser | LimitPoint::PlatformOidcJit => {
            vec![Users]
        }
        LimitPoint::CreateOrg => vec![Orgs],
        LimitPoint::CreateTeamAdmin | LimitPoint::CreateTeamScim => vec![Teams],
        LimitPoint::AutoRouterCreate { capability } => vec![AutoRouter(capability.clone())],
    }
}

fn usage(base: u64, overrides: &[(&LimitCounter, u64)]) -> UsageAfter {
    let get = |c: LimitCounter| {
        overrides
            .iter()
            .find(|(o, _)| **o == c)
            .map_or(base, |(_, v)| *v)
    };
    UsageAfter {
        users: get(LimitCounter::Users),
        orgs: get(LimitCounter::Orgs),
        teams: get(LimitCounter::Teams),
        idp_users: get(LimitCounter::IdpUsers),
        auto_router: overrides
            .iter()
            .filter_map(|(c, v)| match c {
                LimitCounter::AutoRouter(cap) => Some((cap.clone(), *v)),
                _ => None,
            })
            .collect(),
    }
}

#[test]
fn limit_points_follow_design_table() {
    let limit = 10u64;
    let limits = Limits {
        max_users: Some(limit),
        max_orgs: Some(limit),
        max_teams: Some(limit),
        max_idp_users: Some(limit),
    };
    let core = [
        LimitCounter::Users,
        LimitCounter::Orgs,
        LimitCounter::Teams,
        LimitCounter::IdpUsers,
    ];
    let at_limit = usage(limit, &[]);
    for (points, hard) in [(HARD.as_slice(), true), (SOFT.as_slice(), false)] {
        for point in points {
            let counters = counters_for(point);
            assert_eq!(counters, expected_counters(point), "{point:?}");
            assert_eq!(
                limit_outcome(point, &at_limit, Some(&limits), false),
                LimitOutcome::Allow,
                "{point:?}"
            );
            for counter in &counters {
                let over = usage(limit, &[(counter, limit + 1)]);
                let expected = if hard {
                    LimitOutcome::Reject {
                        counter: counter.clone(),
                    }
                } else {
                    LimitOutcome::AllowOverLimit {
                        counter: counter.clone(),
                    }
                };
                assert_eq!(
                    limit_outcome(point, &over, Some(&limits), true),
                    expected,
                    "{point:?}"
                );
                assert_eq!(
                    limit_outcome(point, &over, None, false),
                    LimitOutcome::Allow,
                    "community {point:?}"
                );
                assert_eq!(
                    limit_outcome(point, &over, Some(&Limits::default()), false),
                    LimitOutcome::Allow,
                    "unlimited {point:?}"
                );
            }
            let others: Vec<(&LimitCounter, u64)> = core
                .iter()
                .filter(|c| !counters.contains(c))
                .map(|c| (c, limit + 1))
                .collect();
            assert_eq!(
                limit_outcome(point, &usage(limit, &others), Some(&limits), false),
                LimitOutcome::Allow,
                "other counters do not apply to {point:?}"
            );
        }
    }

    let router = LimitPoint::AutoRouterCreate {
        capability: "chat".into(),
    };
    let counter = LimitCounter::AutoRouter("chat".into());
    assert_eq!(counters_for(&router), vec![counter.clone()]);
    let routers = |n: u64| usage(0, &[(&counter, n)]);
    for limits in [None, Some(&limits)] {
        assert_eq!(
            limit_outcome(&router, &routers(1), limits, false),
            LimitOutcome::Allow
        );
        assert_eq!(
            limit_outcome(&router, &routers(2), limits, false),
            LimitOutcome::Reject {
                counter: counter.clone()
            }
        );
        assert_eq!(
            limit_outcome(&router, &routers(100), limits, true),
            LimitOutcome::Allow
        );
    }
    let embed = LimitCounter::AutoRouter("embed".into());
    let missing_chat = usage(0, &[(&embed, 0)]);
    assert_eq!(
        limit_outcome(&router, &missing_chat, None, false),
        LimitOutcome::Reject {
            counter: counter.clone()
        },
        "a missing capability counter fails closed"
    );
    assert_eq!(
        limit_outcome(&router, &missing_chat, None, true),
        LimitOutcome::Allow
    );

    assert_eq!(
        [
            LimitCounter::Users,
            LimitCounter::Orgs,
            LimitCounter::Teams,
            LimitCounter::IdpUsers,
            counter,
        ]
        .map(|c| c.name()),
        ["users", "orgs", "teams", "idp_users", "auto_router:chat"].map(String::from)
    );

    assert!(!over_limit(&at_limit, &limits));
    for c in [LimitCounter::Users, LimitCounter::Orgs, LimitCounter::Teams] {
        let over = usage(limit, &[(&c, limit + 1)]);
        assert!(over_limit(&over, &limits), "{c:?}");
        assert!(!over_limit(&over, &Limits::default()), "{c:?}");
    }
    let idp_only = usage(limit, &[(&LimitCounter::IdpUsers, limit + 1)]);
    assert!(!over_limit(&idp_only, &limits));
}

#[test]
fn rollback_and_t_eval() {
    assert_eq!(ROLLBACK_TOLERANCE, SignedDuration::from_mins(10));
    let hw = at("2026-03-01T12:00:00Z");
    let ten = SignedDuration::from_mins(10);
    let one = SignedDuration::from_secs(1);
    assert!(!is_rollback(hw - ten, hw));
    assert!(is_rollback(hw - ten - one, hw));
    assert!(!is_rollback(hw, hw));
    assert!(!is_rollback(hw + ten + one, hw));

    let later = hw + one;
    assert_eq!(t_eval(later, hw), later);
    assert_eq!(t_eval(hw - ten - one, hw), hw);
    assert_eq!(t_eval(hw, hw), hw);

    let audit = hw + SignedDuration::from_hours(2);
    let spend = hw + SignedDuration::from_hours(3);
    assert_eq!(startup_high_water(hw, None, None), hw);
    assert_eq!(startup_high_water(hw, Some(audit), None), audit);
    assert_eq!(startup_high_water(hw, None, Some(spend)), spend);
    assert_eq!(startup_high_water(hw, Some(audit), Some(spend)), spend);
    assert_eq!(startup_high_water(hw, Some(spend), Some(audit)), spend);
    assert_eq!(startup_high_water(spend, Some(audit), Some(hw)), spend);
}

#[test]
fn write_class_names_and_the_absent_to_absent_write() {
    assert_eq!(
        classify_write(FeatureId::OrgIdp, None, None),
        WriteClass::Neutral
    );
    for (class, name) in [
        (WriteClass::Create, "create"),
        (WriteClass::Expand, "expand"),
        (WriteClass::Neutral, "neutral"),
        (WriteClass::Narrow, "narrow"),
        (WriteClass::Disable, "disable"),
        (WriteClass::Delete, "delete"),
    ] {
        assert_eq!(class.as_str(), name);
    }
}

#[test]
fn an_idp_gate_widens_with_every_step_up_the_role_ladder() {
    use litellm_domain::authz::Role;
    use litellm_domain::identity::mapping::idp_gate;

    let ladder = [
        Role::PlatformAdmin,
        Role::PlatformViewer,
        Role::OrgAdmin,
        Role::TeamAdmin,
        Role::ProjectAdmin,
        Role::Member,
        Role::Viewer,
        Role::BillingAdmin,
    ];
    for (idx, higher) in ladder.iter().enumerate() {
        for lower in &ladder[idx + 1..] {
            let low = GatedConfig::Idp(idp_gate(true, BTreeSet::new(), *lower));
            let high = GatedConfig::Idp(idp_gate(true, BTreeSet::new(), *higher));
            assert_eq!(
                classify_write(FeatureId::OrgIdp, Some(&low), Some(&high)),
                WriteClass::Expand,
                "{lower:?} -> {higher:?}"
            );
            assert_eq!(
                classify_write(FeatureId::OrgIdp, Some(&high), Some(&low)),
                WriteClass::Narrow,
                "{higher:?} -> {lower:?}"
            );
        }
    }
}
