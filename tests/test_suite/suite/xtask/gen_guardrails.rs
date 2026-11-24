use ::xtask::XtaskError;
use ::xtask::gen_integrations::{
    DRIVER_KIND_PATH, GUARDRAIL_MANIFEST, SERVER_REGISTRY_PATH, parse_manifest, render, run,
};
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_test_suite::workspace_root;

const P8_DRIVER: &str = r#"
[[driver]]
id = "fixture/vendor_x"
owner = "p8"
crate = "infra-guardrails-saas"
driver = "FixtureVendorDriver"
aliases = ["fixture_vendor_alias"]
legacy_names = ["fixture_vendor_old"]
supported_modes = ["pre_call", "during_call"]
inspects = ["texts"]
capabilities = ["block"]
cost_units = ["text_records"]
config_schema = "fixture_vendor_old"
secrets = ["api_key"]
request_overridable = []
data_categories = ["content"]
"#;

fn with_entry(extra: &str) -> String {
    let manifest = std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap();
    format!("{manifest}\n{extra}")
}

fn rejection(extra: &str) -> String {
    match parse_manifest(&with_entry(extra)) {
        Err(XtaskError::Manifest(why)) => why,
        other => panic!("expected a manifest error, got {other:?}"),
    }
}

#[test]
fn the_committed_manifest_parses_and_the_generated_files_are_current() {
    let stale = run(&workspace_root(), true).unwrap();
    assert!(stale.is_empty(), "run `xtask gen-integrations`: {stale:?}");
}

#[test]
fn every_manifest_name_resolves_through_the_generated_driver_kind() {
    let manifest = parse_manifest(
        &std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap(),
    )
    .unwrap();
    let listed: Vec<&str> = manifest.driver.iter().map(|d| d.id.as_str()).collect();
    let generated: Vec<&str> = DriverKind::ALL.iter().map(|k| k.name()).collect();
    assert_eq!(listed, generated);
    for kind in DriverKind::ALL {
        assert_eq!(DriverKind::from_name(kind.name()), Some(kind));
    }
    assert_eq!(DriverKind::from_name("unknown"), None);
}

#[test]
fn a_p8_driver_renders_the_server_registry_and_all_of_its_names() {
    let manifest = parse_manifest(&with_entry(P8_DRIVER)).unwrap();
    let files = render(&manifest);
    let kind = files.iter().find(|f| f.path == DRIVER_KIND_PATH).unwrap();
    for name in [
        "fixture/vendor_x",
        "fixture_vendor_alias",
        "fixture_vendor_old",
    ] {
        assert!(
            kind.content.contains(&format!("\"{name}\" => Some(")),
            "{name}"
        );
    }
    assert!(kind.content.contains("FixtureVendorX"));
    let registry = files
        .iter()
        .find(|f| f.path == SERVER_REGISTRY_PATH)
        .unwrap();
    assert!(registry.content.contains(
        "registry.register(&[\"fixture/vendor_x\", \"fixture_vendor_alias\", \"fixture_vendor_old\"], \
         Arc::new(litellm_infra_guardrails_saas::FixtureVendorDriver::new()))?"
    ));
}

#[test]
fn without_a_p8_driver_no_server_registry_is_generated() {
    let mut manifest = parse_manifest(&with_entry("")).unwrap();
    manifest
        .driver
        .retain(|entry| entry.owner == xtask::gen_integrations::Owner::P7);
    let paths: Vec<&str> = render(&manifest).iter().map(|f| f.path).collect();
    assert_eq!(paths, vec![DRIVER_KIND_PATH]);
}

#[test]
fn the_manifest_rejects_what_would_generate_a_broken_registry() {
    let cases: [(&str, String); 7] = [
        (
            "unknown license feature `no.such`",
            P8_DRIVER.replace(
                "data_categories = [\"content\"]",
                "data_categories = [\"content\"]\nlicense_feature = \"no.such\"",
            ),
        ),
        (
            "registered twice",
            P8_DRIVER.replace("fixture/vendor_x", "mcp_jwt_signer"),
        ),
        (
            "registered twice",
            P8_DRIVER.replace(
                "legacy_names = [\"fixture_vendor_old\"]",
                "legacy_names = [\"fixture_vendor_alias\"]",
            ),
        ),
        ("unknown mode", P8_DRIVER.replace("during_call", "mid_call")),
        (
            "unknown capability",
            P8_DRIVER.replace("\"block\"", "\"teleport\""),
        ),
        (
            "needs `crate`",
            P8_DRIVER.replace("crate = \"infra-guardrails-saas\"\n", ""),
        ),
        (
            "only reserves the name",
            P8_DRIVER.replace("owner = \"p8\"", "owner = \"p7\""),
        ),
    ];
    for (needle, entry) in cases {
        let why = rejection(&entry);
        assert!(why.contains(needle), "{needle}: {why}");
    }
}

#[test]
fn unknown_manifest_fields_and_bad_ids_are_refused() {
    let extra_field = P8_DRIVER.replace("owner = \"p8\"", "owner = \"p8\"\nsurprise = 1");
    assert!(matches!(
        parse_manifest(&with_entry(&extra_field)),
        Err(XtaskError::Manifest(_))
    ));
    let bad_id = P8_DRIVER.replace("fixture/vendor_x", "Azure Shield");
    assert!(rejection(&bad_id).contains("id must be"));
}

#[test]
fn the_generated_driver_kind_carries_every_rule_of_its_manifest_entry() {
    let manifest = parse_manifest(
        &std::fs::read_to_string(workspace_root().join(GUARDRAIL_MANIFEST)).unwrap(),
    )
    .unwrap();
    for entry in &manifest.driver {
        let kind = DriverKind::from_name(&entry.id).unwrap();
        let categories: Vec<&str> = kind.data_categories().iter().map(|c| c.as_str()).collect();
        assert_eq!(categories, entry.data_categories, "{}", entry.id);
        assert_eq!(
            kind.request_overridable(),
            entry.request_overridable.as_slice(),
            "{}",
            entry.id
        );
        assert_eq!(
            kind.license_feature().map(|f| f.id()),
            entry.license_feature.as_deref(),
            "{}",
            entry.id
        );
        assert_eq!(
            kind.default_api_base(),
            entry.default_api_base.as_deref(),
            "{}",
            entry.id
        );
    }
    assert_eq!(
        DriverKind::HideSecrets.license_feature().map(|f| f.id()),
        Some("ent_guardrail.secret_detection")
    );
    assert_eq!(
        DriverKind::Wingback.default_api_base(),
        Some("https://api.wingback.ai/connectors")
    );
    assert_eq!(DriverKind::GenericGuardrailApi.default_api_base(), None);
}

#[test]
fn a_manifest_license_feature_and_overridable_keys_render_into_the_driver_kind() {
    let entry = P8_DRIVER
        .replace(
            "request_overridable = []",
            "request_overridable = [\"threshold\"]",
        )
        .replace(
            "data_categories = [\"content\"]",
            "data_categories = [\"content\", \"tools\"]\nlicense_feature = \"ent_guardrail.llm_guard\"",
        );
    let files = render(&parse_manifest(&with_entry(&entry)).unwrap());
    let kind = files.iter().find(|f| f.path == DRIVER_KIND_PATH).unwrap();
    for line in [
        "DriverKind::FixtureVendorX => &[DataCategory::Content, DataCategory::Tools],",
        "DriverKind::FixtureVendorX => &[\"threshold\"],",
        "DriverKind::FixtureVendorX => Some(FeatureId::EntGuardrailLlmGuard),",
    ] {
        assert!(kind.content.contains(line), "{line}");
    }
}

#[test]
fn a_default_api_base_renders_and_must_be_an_http_url() {
    let entry = P8_DRIVER.replace(
        "request_overridable = []",
        "request_overridable = []\ndefault_api_base = \"https://vendor.example/api\"",
    );
    let files = render(&parse_manifest(&with_entry(&entry)).unwrap());
    let kind = files.iter().find(|f| f.path == DRIVER_KIND_PATH).unwrap();
    assert!(
        kind.content
            .contains("DriverKind::FixtureVendorX => Some(\"https://vendor.example/api\"),")
    );
    for bad in ["not a url", "ftp://vendor.example/api", ""] {
        let why = rejection(&P8_DRIVER.replace(
            "request_overridable = []",
            &format!("request_overridable = []\ndefault_api_base = \"{bad}\""),
        ));
        assert!(why.contains("default_api_base"), "{bad}: {why}");
    }
}

#[test]
fn a_preset_names_a_registered_driver_and_carries_its_own_license_feature() {
    let preset = |base: &str, feature: &str| {
        P8_DRIVER
            .replace(
                "owner = \"p8\"",
                &format!("owner = \"p8\"\npreset_of = \"{base}\""),
            )
            .replace("fixture/vendor_x", "a_preset")
            .replace("aliases = [\"fixture_vendor_alias\"]", "aliases = []")
            .replace(
                "legacy_names = [\"fixture_vendor_old\"]",
                "legacy_names = []",
            )
            + feature
    };
    let licensed = "license_feature = \"ent_guardrail.banned_keywords\"\n";
    assert!(parse_manifest(&with_entry(&preset("litellm_content_filter", licensed))).is_ok());
    assert!(rejection(&preset("no_such_driver", licensed)).contains("is not a registered driver"));
    assert!(rejection(&preset("litellm_content_filter", "")).contains("its own license feature"));
    assert!(
        rejection(&preset("banned_keywords", licensed)).contains("preset of a preset"),
        "the committed banned_keywords entry is itself a preset"
    );
}
