use std::collections::BTreeSet;
use std::str::FromStr;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::license::feature::{FeatureId, FeatureScope, FeatureSet, UnlicensedBehavior};
use litellm_domain::license::gate::{
    Entitlement, GatedConfig, IdpGate, LicenseEvaluation, WriteClass, classify_write, entitled,
    write_allowed,
};
use litellm_domain::state::license::LicenseState;

const TABLE_C_IDS: [&str; 42] = [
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

const SKIP: [&str; 15] = [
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
    "request_callback_override",
    "priority_reservation",
    "email_branding",
    "ui_customization",
    "console_admin_assistant",
];

const PLATFORM: [&str; 14] = [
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
    assert_eq!(FeatureId::ALL.len(), 42);
    let actual: Vec<&str> = FeatureId::ALL.iter().map(|f| f.id()).collect();
    assert_eq!(actual, TABLE_C_IDS);
    assert_eq!(actual.iter().collect::<BTreeSet<_>>().len(), 42);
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
    assert_eq!((block.len(), deny.len(), skip.len()), (19, 8, 15));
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
        | FeatureId::ConsoleAdminAssistant => Shape::Enabled,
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
