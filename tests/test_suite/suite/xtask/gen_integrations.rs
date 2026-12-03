//! `xtask gen-integrations` for the integration manifest (design §8.19.6, appendix A.3.1): the
//! generated kinds and name tables stay current with the manifest, every legacy name has one
//! owner, and the manifest refuses what would generate a wrong registry.

use std::path::{Path, PathBuf};

use ::xtask::XtaskError;
use ::xtask::gen_integrations::{DRIVER_KIND_PATH, GUARDRAIL_MANIFEST};
use ::xtask::gen_integrations::{
    INTEGRATION_MANIFEST, KIND_GEN_PATH, LEGACY_NAMES, LEGACY_OWNERS, REGISTRY_GEN_PATH,
    SCHEMA_DIR, SCHEMA_TABLE_GEN_PATH, check_legacy_names, generate_integrations,
    parse_integration_manifest, parse_legacy_names, parse_legacy_owners, run,
};
use ::xtask::p8_guards::{self, SourceFile};
use litellm_domain::integrations::{IntegrationKind, LegacyTarget, legacy_target};
use litellm_domain::license::feature::FeatureId;
use litellm_test_suite::{dist_dir, workspace_root};

const BLOCK: &str = r#"
[[integration]]
id = "fake_sink"
aliases = ["fake_alias"]
family = "sinks"
delivery = "event"
consumes = ["usage"]
requires_content = "never"
scopes = ["org"]
feature = "core"
config_schema = "FakeSinkConfig"
legacy_names = ["fake_legacy"]

[integration.schema]
type = "object"
additionalProperties = false
"#;

const DRIVEN: &str = r#"
[[integration]]
id = "fake_sink"
family = "sinks"
crate = "infra-integrations-sinks"
driver = "fake::FakeSinkDriver"
delivery = "event"
consumes = ["usage"]
requires_content = "never"
scopes = ["org"]
feature = "core"
config_schema = "FakeSinkConfig"

[integration.schema]
type = "object"
additionalProperties = false
"#;

const UNDRIVEN: &str = r#"
[[integration]]
id = "idle_sink"
family = "sinks"
delivery = "event"
consumes = ["usage"]
requires_content = "never"
scopes = ["org"]
feature = "core"
config_schema = "IdleSinkConfig"

[integration.schema]
type = "object"
additionalProperties = false
"#;

fn read(relative: &str) -> String {
    std::fs::read_to_string(workspace_root().join(relative)).unwrap()
}

fn with_block(extra: &str) -> String {
    format!("{}\n{extra}", read(INTEGRATION_MANIFEST))
}

fn undriven(text: &str) -> String {
    text.replace("crate = \"infra-integrations-sinks\"\n", "")
        .replace("driver = \"generic_api::GenericApiDriver\"\n", "")
        .replace("crate = \"infra-integrations-tracing\"\n", "")
        .replace("crate = \"infra-integrations-finops\"\n", "")
        .replace("driver = \"otlp::OtlpDriver\"\n", "")
        .replace("driver = \"otlp::Arize\"\n", "")
        .replace("driver = \"otlp::ArizePhoenix\"\n", "")
        .replace("driver = \"otlp::Langfuse\"\n", "")
        .replace("driver = \"otlp::LangfuseOtel\"\n", "")
        .replace("driver = \"otlp::Langtrace\"\n", "")
        .replace("driver = \"otlp::Logfire\"\n", "")
        .replace("driver = \"otlp::WeaveOtel\"\n", "")
        .replace("driver = \"otlp::Levo\"\n", "")
        .replace("driver = \"otlp::Signoz\"\n", "")
        .replace("driver = \"otlp::Agentops\"\n", "")
        .replace("driver = \"otlp::Newrelic\"\n", "")
        .replace("driver = \"otlp::Mlflow\"\n", "")
        .replace("driver = \"otlp::Traceloop\"\n", "")
        .replace("driver = \"focus_export::FocusDriver\"\n", "")
        .replace("driver = \"vantage::VantageDriver\"\n", "")
        .replace("driver = \"mavvrik::MavvrikDriver\"\n", "")
        .replace("driver = \"ternary::TernaryDriver\"\n", "")
        .replace("driver = \"cloudzero::CloudZeroDriver\"\n", "")
        .replace("driver = \"datadog_cost::DatadogCostDriver\"\n", "")
        .replace("driver = \"s3::S3Driver\"\n", "")
        .replace("driver = \"sqs::SqsDriver\"\n", "")
        .replace("driver = \"dynamodb::DynamoDbDriver\"\n", "")
        .replace("driver = \"langsmith::LangsmithDriver\"\n", "")
        .replace("driver = \"opik::OpikDriver\"\n", "")
        .replace("driver = \"braintrust::BraintrustDriver\"\n", "")
        .replace("driver = \"posthog::PosthogDriver\"\n", "")
        .replace("driver = \"argilla::ArgillaDriver\"\n", "")
        .replace("driver = \"datadog_llm_obs::DatadogLlmObsDriver\"\n", "")
        .replace("driver = \"galileo::GalileoDriver\"\n", "")
        .replace("driver = \"literalai::LiteralAiDriver\"\n", "")
        .replace("driver = \"deepeval::DeepevalDriver\"\n", "")
        .replace("driver = \"helicone::HeliconeDriver\"\n", "")
        .replace("driver = \"lunary::LunaryDriver\"\n", "")
        .replace("driver = \"athina::AthinaDriver\"\n", "")
        .replace("driver = \"promptlayer::PromptlayerDriver\"\n", "")
        .replace("driver = \"greenscale::GreenscaleDriver\"\n", "")
        .replace("driver = \"gcs::GcsDriver\"\n", "")
        .replace("driver = \"pubsub::PubSubDriver\"\n", "")
        .replace("driver = \"azure_storage::AzureStorageDriver\"\n", "")
        .replace("driver = \"sentinel::SentinelDriver\"\n", "")
        .replace("driver = \"datadog::DatadogDriver\"\n", "")
        .replace("driver = \"datadog_metrics::DatadogMetricsDriver\"\n", "")
        .replace("driver = \"clickhouse::ClickhouseDriver\"\n", "")
        .replace("driver = \"zerobus::ZerobusDriver\"\n", "")
        .replace("driver = \"supabase::SupabaseDriver\"\n", "")
        .replace("driver = \"pointfive::PointfiveDriver\"\n", "")
        .replace("driver = \"lago::LagoDriver\"\n", "")
        .replace("driver = \"openmeter::OpenMeterDriver\"\n", "")
}

fn rejection(src: &str) -> String {
    match parse_integration_manifest(src) {
        Err(XtaskError::Manifest(why)) => why,
        other => panic!("expected a manifest error, got {other:?}"),
    }
}

fn committed() -> (
    ::xtask::gen_integrations::IntegrationManifest,
    ::xtask::gen_integrations::LegacyOwners,
    ::xtask::gen_integrations::LegacyNames,
) {
    (
        parse_integration_manifest(&read(INTEGRATION_MANIFEST)).unwrap(),
        parse_legacy_owners(&read(LEGACY_OWNERS)).unwrap(),
        parse_legacy_names(&read(LEGACY_NAMES)).unwrap(),
    )
}

fn sandbox(case: &str) -> PathBuf {
    let dir = dist_dir(case).unwrap();
    for relative in [
        GUARDRAIL_MANIFEST,
        INTEGRATION_MANIFEST,
        LEGACY_OWNERS,
        LEGACY_NAMES,
    ] {
        let target = dir.join(relative);
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(target, read(relative)).unwrap();
    }
    dir
}

fn edit(root: &Path, relative: &str, change: impl Fn(&str) -> String) {
    let path = root.join(relative);
    let current = std::fs::read_to_string(&path).unwrap();
    std::fs::write(path, change(&current)).unwrap();
}

#[test]
fn the_committed_integration_files_are_current() {
    let stale = run(&workspace_root(), true).unwrap();
    assert!(stale.is_empty(), "run `xtask gen-integrations`: {stale:?}");
}

#[test]
fn the_legacy_name_fixture_carries_the_documented_counts() {
    let (_, _, names) = committed();
    assert_eq!(names.literal.len(), 56);
    assert_eq!(names.outside_literal.len(), 13);
}

#[test]
pub(crate) fn every_legacy_name_maps_to_a_driver_or_an_owner() {
    let (manifest, owners, names) = committed();
    check_legacy_names(&manifest, &owners, &names).unwrap();
    for name in names.all() {
        assert!(
            legacy_target(name).is_some(),
            "the generated table does not know {name}"
        );
    }
    for (index, group) in owners.owner.iter().enumerate() {
        for name in group
            .names
            .iter()
            .filter(|name| names.all().any(|listed| listed == *name))
        {
            let mut without = owners.clone();
            without.owner[index].names.retain(|other| other != name);
            let why = match check_legacy_names(&manifest, &without, &names) {
                Err(XtaskError::Manifest(why)) => why,
                other => panic!("dropping {name} must fail, got {other:?}"),
            };
            assert!(why.contains(name.as_str()), "{name}: {why}");
        }
    }
    let mut extra = names.clone();
    extra.table_names.push("brand_new_callback".to_owned());
    assert!(matches!(
        check_legacy_names(&manifest, &owners, &extra),
        Err(XtaskError::Manifest(why)) if why.contains("brand_new_callback")
    ));
}

#[test]
fn a_name_owned_by_the_manifest_and_by_the_owners_file_is_refused() {
    let (manifest, mut owners, names) = committed();
    owners.owner[0].names.push("generic_api".to_owned());
    assert!(matches!(
        check_legacy_names(&manifest, &owners, &names),
        Err(XtaskError::Manifest(why)) if why.contains("generic_api")
    ));
    let doubled = read(LEGACY_OWNERS).replace(
        "names = [\"batch_redis_requests\"]",
        "names = [\"batch_redis_requests\", \"slack\"]",
    );
    assert!(matches!(
        parse_legacy_owners(&doubled),
        Err(XtaskError::Manifest(why)) if why.contains("slack")
    ));
}

#[test]
fn owner_groups_must_say_where_the_name_went() {
    let without_to = read(LEGACY_OWNERS).replace("to = \"infra-telemetry\"\n", "");
    assert!(matches!(
        parse_legacy_owners(&without_to),
        Err(XtaskError::Manifest(why)) if why.contains("needs `to`")
    ));
    let without_reason = read(LEGACY_OWNERS).replace(
        "reason = \"a misspelling in older documentation, the registered name is wandb\"\n",
        "",
    );
    assert!(matches!(
        parse_legacy_owners(&without_reason),
        Err(XtaskError::Manifest(why)) if why.contains("need `reason`")
    ));
}

#[test]
fn check_detects_stale_generated_files() {
    let root = sandbox("gen_integrations_stale");
    let first = run(&root, false).unwrap();
    assert!(first.contains(&KIND_GEN_PATH.to_owned()), "{first:?}");
    assert!(
        first.contains(&SCHEMA_TABLE_GEN_PATH.to_owned()),
        "{first:?}"
    );
    assert!(first.contains(&DRIVER_KIND_PATH.to_owned()), "{first:?}");
    assert_eq!(run(&root, true).unwrap(), Vec::<String>::new());

    edit(&root, KIND_GEN_PATH, |text| format!("{text}\n// drift\n"));
    assert_eq!(run(&root, true).unwrap(), vec![KIND_GEN_PATH.to_owned()]);
    assert_eq!(run(&root, false).unwrap(), vec![KIND_GEN_PATH.to_owned()]);
    assert_eq!(run(&root, true).unwrap(), Vec::<String>::new());

    edit(&root, INTEGRATION_MANIFEST, |text| {
        text.replacen(
            "aliases = [\"custom_callback_api\"]",
            "aliases = [\"custom_callback_api\", \"extra_alias\"]",
            1,
        )
    });
    assert_eq!(run(&root, true).unwrap(), vec![KIND_GEN_PATH.to_owned()]);
    run(&root, false).unwrap();

    let schema = format!("{SCHEMA_DIR}/generic_api.schema.json");
    edit(&root, &schema, |text| text.replace("ndjson", "csv"));
    assert_eq!(run(&root, true).unwrap(), vec![schema.clone()]);
    run(&root, false).unwrap();
    assert_eq!(run(&root, true).unwrap(), Vec::<String>::new());
}

#[test]
fn leftovers_of_removed_manifest_entries_count_as_stale() {
    let root = sandbox("gen_integrations_orphans");
    edit(&root, INTEGRATION_MANIFEST, undriven);
    run(&root, false).unwrap();
    let ghost = format!("{SCHEMA_DIR}/ghost.schema.json");
    std::fs::write(root.join(&ghost), "{}\n").unwrap();
    std::fs::create_dir_all(root.join(REGISTRY_GEN_PATH).parent().unwrap()).unwrap();
    std::fs::write(root.join(REGISTRY_GEN_PATH), "// no driver left\n").unwrap();
    let mut stale = run(&root, true).unwrap();
    stale.sort();
    assert_eq!(stale, vec![ghost.clone(), REGISTRY_GEN_PATH.to_owned()]);
    assert!(root.join(&ghost).exists(), "--check must not delete");
    run(&root, false).unwrap();
    assert!(!root.join(&ghost).exists());
    assert!(!root.join(REGISTRY_GEN_PATH).exists());
    assert_eq!(run(&root, true).unwrap(), Vec::<String>::new());
}

#[test]
fn aliases_resolve_to_one_id_and_duplicates_are_rejected() {
    assert_eq!(
        IntegrationKind::resolve("custom_callback_api"),
        Some(IntegrationKind::GenericApi)
    );
    assert_eq!(
        IntegrationKind::GenericApi.aliases(),
        &["custom_callback_api"]
    );
    assert_eq!(IntegrationKind::resolve("azure_storage"), None);
    assert_eq!(IntegrationKind::resolve("no_such_kind"), None);
    for kind in IntegrationKind::ALL {
        assert_eq!(IntegrationKind::resolve(kind.id()), Some(kind));
        for alias in kind.aliases() {
            assert_eq!(IntegrationKind::resolve(alias), Some(kind), "{alias}");
        }
    }

    let cases = [
        (
            "registered twice",
            BLOCK.replace("fake_alias", "custom_callback_api"),
        ),
        (
            "registered twice",
            BLOCK.replace("fake_sink", "generic_api"),
        ),
        (
            "registered twice",
            BLOCK.replace("fake_legacy", "azure_storage"),
        ),
        (
            "an alias repeats the id",
            BLOCK.replace("fake_alias", "fake_sink"),
        ),
        (
            "listed twice",
            BLOCK.replace("[\"fake_alias\"]", "[\"fake_alias\", \"fake_alias\"]"),
        ),
        (
            "listed twice",
            BLOCK.replace("[\"fake_legacy\"]", "[\"fake_legacy\", \"fake_legacy\"]"),
        ),
    ];
    for (needle, block) in cases {
        let why = rejection(&with_block(&block));
        assert!(why.contains(needle), "{needle}: {why}");
    }
}

#[test]
fn feature_must_be_a_known_feature_id() {
    assert!(parse_integration_manifest(&with_block(BLOCK)).is_ok());
    let known = BLOCK.replace("feature = \"core\"", "feature = \"callback.gcs_bucket\"");
    assert!(parse_integration_manifest(&with_block(&known)).is_ok());
    for unknown in ["callback.nope", "Core", ""] {
        let block = BLOCK.replace("feature = \"core\"", &format!("feature = \"{unknown}\""));
        let why = rejection(&with_block(&block));
        assert!(why.contains("known feature id"), "{unknown}: {why}");
    }
    assert_eq!(IntegrationKind::GenericApi.feature(), None);
    assert_eq!(
        IntegrationKind::GcsBucket.feature(),
        Some(FeatureId::CallbackGcsBucket)
    );
    assert_eq!(
        IntegrationKind::CONTROLLED,
        [
            IntegrationKind::GcsBucket,
            IntegrationKind::AzureBlob,
            IntegrationKind::GcsPubsub
        ]
    );
}

#[test]
fn custom_dotted_path_is_rejected_by_legacy_target() {
    let (_, owners, _) = committed();
    for name in [
        "my_package.handlers.MyLogger",
        "custom_callbacks.proxy_handler_instance",
        "a.b",
    ] {
        assert!(
            matches!(
                legacy_target(name),
                Some(LegacyTarget::Rejected(reason)) if reason == owners.dotted_path.reason
            ),
            "{name}"
        );
    }
    for misspelled in ["prompt_layer", "weights_biases"] {
        assert!(
            matches!(legacy_target(misspelled), Some(LegacyTarget::Rejected(_))),
            "{misspelled}"
        );
    }
    assert_eq!(legacy_target("no_such_callback"), None);
}

#[test]
fn sentry_and_slack_are_owned_elsewhere() {
    assert_eq!(
        legacy_target("sentry"),
        Some(LegacyTarget::Elsewhere("infra-telemetry"))
    );
    assert_eq!(
        legacy_target("slack"),
        Some(LegacyTarget::Elsewhere("app::alerting"))
    );
    assert_eq!(
        legacy_target("batch_redis_requests").map(|t| matches!(t, LegacyTarget::NotApplicable(_))),
        Some(true)
    );
}

#[test]
fn legacy_names_of_a_block_resolve_to_its_driver() {
    for (name, kind) in [
        ("generic_api", IntegrationKind::GenericApi),
        ("custom_callback_api", IntegrationKind::GenericApi),
        ("rubrik", IntegrationKind::GenericApi),
        ("sumologic", IntegrationKind::GenericApi),
        ("azure_storage", IntegrationKind::AzureBlob),
        ("azure_blob", IntegrationKind::AzureBlob),
        ("gcs_bucket", IntegrationKind::GcsBucket),
        ("gcs_pubsub", IntegrationKind::GcsPubsub),
    ] {
        assert_eq!(
            legacy_target(name),
            Some(LegacyTarget::Driver(kind)),
            "{name}"
        );
    }
}

#[test]
fn the_manifest_rejects_what_would_generate_a_wrong_registry() {
    let cases: [(&str, String); 16] = [
        ("unknown event kind", BLOCK.replace("[\"usage\"]", "[\"usages\"]")),
        ("listed twice", BLOCK.replace("[\"usage\"]", "[\"usage\", \"usage\"]")),
        ("at least one event kind", BLOCK.replace("[\"usage\"]", "[]")),
        ("at least one scope", BLOCK.replace("[\"org\"]", "[]")),
        ("id must be", BLOCK.replace("\"fake_sink\"", "\"Fake-Sink\"")),
        ("CamelCase", BLOCK.replace("FakeSinkConfig", "fake_sink_config")),
        (
            "set together or not at all",
            BLOCK.replace("legacy_names", "driver = \"fake::FakeSinkDriver\"\nlegacy_names"),
        ),
        (
            "set together or not at all",
            DRIVEN.replace("infra-integrations-sinks", "infra-integrations-core"),
        ),
        (
            "set together or not at all",
            DRIVEN.replace("fake::FakeSinkDriver", "FakeSinkDriver"),
        ),
        (
            "batch needs",
            BLOCK.replace(
                "legacy_names",
                "batch = { max_events = 0, max_bytes = \"4MiB\", max_linger = \"5s\" }\nlegacy_names",
            ),
        ),
        (
            "batch needs",
            BLOCK.replace(
                "legacy_names",
                "batch = { max_events = 1, max_bytes = \"4 megabytes\", max_linger = \"5s\" }\nlegacy_names",
            ),
        ),
        (
            "batch needs",
            BLOCK.replace(
                "legacy_names",
                "batch = { max_events = 1, max_bytes = \"4MiB\", max_linger = \"soon\" }\nlegacy_names",
            ),
        ),
        (
            "does not apply",
            BLOCK.replace("type = \"object\"", "type = \"object\"\nitems = { type = \"string\" }"),
        ),
        (
            "must close additionalProperties",
            BLOCK.replace("additionalProperties = false", "additionalProperties = true"),
        ),
        (
            "must close additionalProperties",
            BLOCK.replace("additionalProperties = false\n", ""),
        ),
        (
            "is not supported",
            BLOCK.replace("additionalProperties = false", "additionalProperties = false\npattern = \"x\""),
        ),
    ];
    for (needle, block) in cases {
        let why = rejection(&with_block(&block));
        assert!(why.contains(needle), "{needle}: {why}");
    }
}

#[test]
fn the_schema_vocabulary_is_closed_and_complete() {
    let property = |body: &str| format!("{BLOCK}\n[integration.schema.properties.field]\n{body}\n");
    let cases = [
        ("needs items", property("type = \"array\"")),
        ("needs a supported type", property("type = \"null\"")),
        ("needs a supported type", property("description = \"x\"")),
        (
            "non-empty list of strings",
            property("type = \"string\"\nenum = [1]"),
        ),
        (
            "non-empty list of strings",
            property("type = \"string\"\nenum = []"),
        ),
        (
            "does not apply",
            property("type = \"integer\"\nenum = [\"a\"]"),
        ),
        (
            "must be a table",
            property("type = \"array\"\nitems = \"string\""),
        ),
        (
            "not a declared property",
            BLOCK.replace(
                "additionalProperties = false",
                "additionalProperties = false\nrequired = [\"ghost\"]",
            ),
        ),
        (
            "list of names",
            BLOCK.replace(
                "additionalProperties = false",
                "additionalProperties = false\nrequired = 3",
            ),
        ),
    ];
    for (needle, block) in cases {
        let why = rejection(&with_block(&block));
        assert!(why.contains(needle), "{needle}: {why}");
    }
    let accepted = [
        property("type = \"integer\""),
        property("type = \"number\"\ndescription = \"a ratio\""),
        property("type = \"boolean\""),
        property("type = \"array\"\nitems = { type = \"string\" }"),
        BLOCK.replace(
            "additionalProperties = false",
            "additionalProperties = { type = \"string\" }",
        ),
    ];
    for block in accepted {
        assert!(
            parse_integration_manifest(&with_block(&block)).is_ok(),
            "{block}"
        );
    }
}

#[test]
fn the_schema_root_must_be_an_object() {
    let block = BLOCK.replace(
        "type = \"object\"\nadditionalProperties = false",
        "type = \"string\"",
    );
    let why = rejection(&with_block(&block));
    assert!(why.contains("root must be an object"), "{why}");
}

#[test]
fn unknown_manifest_fields_are_refused() {
    let block = BLOCK.replace("family = \"sinks\"", "family = \"sinks\"\nsurprise = 1");
    assert!(matches!(
        parse_integration_manifest(&with_block(&block)),
        Err(XtaskError::Manifest(_))
    ));
    let family = BLOCK.replace("family = \"sinks\"", "family = \"queues\"");
    assert!(matches!(
        parse_integration_manifest(&with_block(&family)),
        Err(XtaskError::Manifest(_))
    ));
}

#[test]
fn a_driver_renders_an_explicit_registry_without_implicit_registration() {
    let (_, owners, names) = committed();
    let manifest =
        parse_integration_manifest(&with_block(&format!("{DRIVEN}\n{UNDRIVEN}"))).unwrap();
    let files = generate_integrations(&manifest, &owners, &names).unwrap();
    let registry = files
        .iter()
        .find(|file| file.path == REGISTRY_GEN_PATH)
        .unwrap();
    assert!(registry.content.contains(
        "IntegrationKind::FakeSink => Some(Arc::new(litellm_infra_integrations_sinks::fake::FakeSinkDriver::new(deps))),"
    ));
    assert!(
        registry
            .content
            .contains("pub fn build_driver(kind: IntegrationKind, deps: &DriverDeps)")
    );
    assert!(
        registry
            .content
            .contains("pub fn build_export_driver(kind: IntegrationKind, deps: &DriverDeps)")
    );
    assert!(registry.content.contains("_ => None,"));
    assert!(registry.content.contains("match kind"));
    let swept = [SourceFile {
        path: REGISTRY_GEN_PATH.to_owned(),
        content: registry.content.clone(),
    }];
    assert_eq!(p8_guards::check(&swept), vec![]);
    let kinds = files
        .iter()
        .find(|file| file.path == KIND_GEN_PATH)
        .unwrap();
    assert!(kinds.content.contains("FakeSink,"));
    assert!(
        kinds
            .content
            .contains("\"fake_sink\" => Some(IntegrationKind::FakeSink)")
    );
}

#[test]
fn a_scheduled_driver_goes_to_the_export_builder() {
    let (_, owners, names) = committed();
    let scheduled = DRIVEN.replace("delivery = \"event\"", "delivery = \"scheduled\"");
    let base = undriven(&read(INTEGRATION_MANIFEST));
    let manifest = parse_integration_manifest(&format!("{base}\n{scheduled}")).unwrap();
    let files = generate_integrations(&manifest, &owners, &names).unwrap();
    let registry = &files
        .iter()
        .find(|file| file.path == REGISTRY_GEN_PATH)
        .unwrap()
        .content;
    let (event, export) = registry.split_once("pub fn build_export_driver").unwrap();
    assert!(!event.contains("FakeSink"), "{event}");
    assert!(
        export.contains("IntegrationKind::FakeSink => Some(Arc::new("),
        "{export}"
    );
    assert!(event.contains("_deps: &DriverDeps"));
}

#[test]
fn without_a_driver_no_registry_is_generated() {
    let (_, owners, names) = committed();
    let manifest = parse_integration_manifest(&undriven(&read(INTEGRATION_MANIFEST))).unwrap();
    let files = generate_integrations(&manifest, &owners, &names).unwrap();
    let mut paths: Vec<&str> = files.iter().map(|file| file.path.as_str()).collect();
    paths.sort_unstable();
    let mut expected = vec![KIND_GEN_PATH.to_owned(), SCHEMA_TABLE_GEN_PATH.to_owned()];
    expected.extend(
        manifest
            .integration
            .iter()
            .map(|entry| format!("{SCHEMA_DIR}/{}.schema.json", entry.id)),
    );
    expected.sort_unstable();
    assert_eq!(paths, expected);
}

#[test]
fn every_schema_document_is_a_standalone_json_schema() {
    let (manifest, owners, names) = committed();
    for file in generate_integrations(&manifest, &owners, &names).unwrap() {
        if !file.path.ends_with(".schema.json") {
            continue;
        }
        let document: serde_json::Value = serde_json::from_str(&file.content).unwrap();
        assert_eq!(
            document["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(document["type"], "object");
        assert_eq!(document["additionalProperties"], false);
        assert!(document["title"].as_str().unwrap().ends_with("Config"));
    }
}

#[test]
fn p8_guards_runner_reports_rule_violations() {
    let violating = [
        (
            "crates/server/src/registry_gen.rs",
            "inventory::submit! { Entry }",
        ),
        (
            "crates/server/src/guardrail_registry_gen.rs",
            "use linkme::distributed_slice;",
        ),
        (
            "crates/a/Cargo.toml",
            "[dependencies]\ninventory = \"0.3\"\n",
        ),
        (
            "crates/b/Cargo.toml",
            "[dependencies.linkme]\nversion = \"0.3\"\n",
        ),
        (
            "crates/c/Cargo.toml",
            "[dev-dependencies]\nreg = { package = \"inventory\", version = \"0.3\" }\n",
        ),
        ("Cargo.toml", "[workspace.dependencies]\nlinkme = \"0.3\"\n"),
        (
            "crates/d/Cargo.toml",
            "[target.'cfg(unix)'.build-dependencies]\nlinkme = \"0.3\"\n",
        ),
        ("crates/e/Cargo.toml", "this is not toml ["),
    ]
    .map(|(path, content)| SourceFile {
        path: path.to_owned(),
        content: content.to_owned(),
    });
    let violations = p8_guards::check(&violating);
    assert_eq!(violations.len(), violating.len(), "{violations:?}");
    assert!(violations.iter().all(|violation| violation.rule == "R1"));
    for file in &violating {
        assert!(
            violations
                .iter()
                .any(|violation| violation.path == file.path),
            "{}",
            file.path
        );
    }
    assert_eq!(p8_guards::exit_code(&violations), 1);

    let clean = [
        (
            "crates/server/src/registry_gen.rs",
            "match kind { IntegrationKind::GenericApi => None, _ => None }",
        ),
        ("crates/a/Cargo.toml", "[dependencies]\nserde = \"1\"\n"),
        ("crates/app/src/stock.rs", "let inventory = 1; // linkme"),
        ("README.md", "inventory"),
    ]
    .map(|(path, content)| SourceFile {
        path: path.to_owned(),
        content: content.to_owned(),
    });
    let none = p8_guards::check(&clean);
    assert_eq!(none, vec![]);
    assert_eq!(p8_guards::exit_code(&none), 0);
}

#[test]
fn the_workspace_passes_the_p8_guards() {
    let violations = p8_guards::run(&workspace_root()).unwrap();
    assert_eq!(violations, vec![]);
}

#[test]
fn p8_guards_keep_the_external_key_store_out_of_authentication() {
    let source = |path: &str, content: &str| SourceFile {
        path: path.to_owned(),
        content: content.to_owned(),
    };
    let violating = [
        source(
            "crates/app/src/auth/cache.rs",
            "let w: &dyn SecretWriter = writer;",
        ),
        source(
            "crates/infra-postgres/src/auth.rs",
            "use litellm_ports::key_storage::KeyStorageRepo;",
        ),
        source(
            "crates/app/src/auth/mod.rs",
            "fn f(r: &impl SecretResolver) {}",
        ),
    ];
    let found = p8_guards::check(&violating);
    assert_eq!(found.len(), violating.len(), "{found:?}");
    assert!(found.iter().all(|violation| violation.rule == "R2"));

    let clean = [
        source(
            "crates/app/src/auth/mod.rs",
            "// the SecretWriters module is elsewhere",
        ),
        source(
            "crates/app/src/admin/key_storage.rs",
            "use litellm_ports::secrets::SecretWriter;",
        ),
        source(
            "crates/infra-postgres/src/key_storage.rs",
            "use litellm_ports::key_storage::KeyStorageRepo;",
        ),
    ];
    assert_eq!(p8_guards::check(&clean), vec![]);
}
