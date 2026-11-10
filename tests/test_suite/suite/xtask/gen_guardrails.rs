use ::xtask::XtaskError;
use ::xtask::gen_integrations::{
    DRIVER_KIND_PATH, GUARDRAIL_MANIFEST, SERVER_REGISTRY_PATH, parse_manifest, render, run,
};
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_test_suite::workspace_root;

const P8_DRIVER: &str = r#"
[[driver]]
id = "azure/prompt_shield"
owner = "p8"
crate = "infra-guardrails-saas"
driver = "PromptShieldDriver"
aliases = ["azure_prompt_shield"]
legacy_names = ["prompt_shield"]
supported_modes = ["pre_call", "during_call"]
inspects = ["texts"]
capabilities = ["block"]
cost_units = ["text_records"]
config_schema = "prompt_shield"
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
        "azure/prompt_shield",
        "azure_prompt_shield",
        "prompt_shield",
    ] {
        assert!(
            kind.content.contains(&format!("\"{name}\" => Some(")),
            "{name}"
        );
    }
    assert!(kind.content.contains("AzurePromptShield"));
    let registry = files
        .iter()
        .find(|f| f.path == SERVER_REGISTRY_PATH)
        .unwrap();
    assert!(registry.content.contains(
        "registry.register(&[\"azure/prompt_shield\", \"azure_prompt_shield\", \"prompt_shield\"], \
         Arc::new(litellm_infra_guardrails_saas::PromptShieldDriver::new()))?"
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
    let cases: [(&str, String); 6] = [
        (
            "registered twice",
            P8_DRIVER.replace("azure/prompt_shield", "mcp_jwt_signer"),
        ),
        (
            "registered twice",
            P8_DRIVER.replace(
                "legacy_names = [\"prompt_shield\"]",
                "legacy_names = [\"azure_prompt_shield\"]",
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
    let bad_id = P8_DRIVER.replace("azure/prompt_shield", "Azure Shield");
    assert!(rejection(&bad_id).contains("id must be"));
}
