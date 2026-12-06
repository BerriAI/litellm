//! `AppendedSpecs`, the served view of the specs appended from `providers.spec_dirs` (design
//! §7.4.6): what is pinned and aliased at startup, what a refresh does with an attestation, a
//! removed file and a name the built-in adapters own, and what `serves` says about each. It reads
//! real files of a temporary directory; no server is started.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use litellm_infra_providers_compat::appended::AppendedSpecs;
use litellm_infra_providers_compat::spec::Trust;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_tokenizer::builtin_names;
use litellm_ports::provider::ProviderRegistry;
use litellm_ports::spec_attestation::ServedSpecs;

const TEMPLATE: &str = r#"
schema_version = 1
id = "{ID}"
{ALIASES}
family = "compat_config"
trust = "{TRUST}"

[endpoint]
base_url = "https://api.acme.test/v1"

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[params.chat]
output_cap = "max_tokens"
supported = ["max_tokens", "stream", "stream_options"]

[usage]
source = "upstream"
mapping = "openai_chat"

[settlement]
proven_zero = [400]

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
"#;

fn spec(id: &str, aliases: &[&str], trust: &str) -> String {
    let aliases = if aliases.is_empty() {
        String::new()
    } else {
        format!("aliases = {aliases:?}")
    };
    TEMPLATE
        .replace("{ID}", id)
        .replace("{ALIASES}", &aliases)
        .replace("{TRUST}", trust)
}

fn dir(case: &str) -> PathBuf {
    litellm_test_suite::dist_dir(case).unwrap()
}

fn builtin() -> SpecSet {
    SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap()
}

fn load(dir: &PathBuf) -> Arc<AppendedSpecs> {
    AppendedSpecs::load(std::slice::from_ref(dir), &builtin(), builtin_names())
}

fn none() -> BTreeSet<(String, [u8; 32])> {
    BTreeSet::new()
}

fn trust_of(specs: &AppendedSpecs, id: &str) -> Trust {
    specs.loaded().get(id).unwrap().spec().trust
}

#[test]
fn the_startup_load_pins_the_files_and_names_their_aliases() {
    let d = dir("appended_specs_startup");
    std::fs::write(d.join("a.toml"), spec("acme_ai", &["acme"], "unverified")).unwrap();
    let specs = load(&d);
    assert_eq!(
        specs.aliases(),
        [("acme_ai".to_owned(), BTreeSet::from(["acme".to_owned()]))]
    );
    let stored = specs.stored();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].spec_id, "acme_ai");
    assert!(specs.loaded().get("acme_ai").is_some());
}

#[test]
fn a_spec_that_asks_to_be_attested_is_served_unattested_until_the_attestation_is_read() {
    let d = dir("appended_specs_attestation");
    std::fs::write(d.join("a.toml"), spec("acme_ai", &[], "attested")).unwrap();
    let specs = load(&d);
    assert_eq!(trust_of(&specs, "acme_ai"), Trust::Unverified);
    assert!(specs.loaded().attested("acme_ai").is_none());

    let hash = specs.loaded().get("acme_ai").unwrap().hash();
    let attested = BTreeSet::from([("acme_ai".to_owned(), hash)]);
    let report = specs.refresh(&attested);
    assert!(report.rejected.is_empty(), "{:?}", report.rejected);
    assert_eq!(trust_of(&specs, "acme_ai"), Trust::Attested);
    assert_eq!(
        specs.loaded().attested("acme_ai"),
        Some(("acme_ai".to_owned(), hash))
    );

    let report = specs.refresh(&none());
    assert!(report.rejected.is_empty());
    assert_eq!(
        trust_of(&specs, "acme_ai"),
        Trust::Unverified,
        "a flagged attestation stops counting"
    );
    assert!(specs.loaded().attested("acme_ai").is_none());

    let other = BTreeSet::from([("acme_ai".to_owned(), [0u8; 32])]);
    specs.refresh(&other);
    assert_eq!(
        trust_of(&specs, "acme_ai"),
        Trust::Unverified,
        "an attestation of another hash is not this spec's"
    );
}

#[test]
fn a_removed_file_is_unserved_once_its_adapter_was_built() {
    let d = dir("appended_specs_removed");
    std::fs::write(d.join("a.toml"), spec("acme_ai", &["acme"], "unverified")).unwrap();
    let specs = load(&d);
    assert!(specs.serves("acme_ai") && specs.serves("anything"));
    specs.built(&Arc::new(ProviderRegistry::default()));
    assert!(specs.serves("acme_ai") && specs.serves("acme"));

    std::fs::remove_file(d.join("a.toml")).unwrap();
    let report = specs.refresh(&none());
    assert_eq!(
        report.unavailable,
        BTreeSet::from(["acme_ai".to_owned(), "acme".to_owned()])
    );
    assert!(!specs.serves("acme_ai"));
    assert!(
        !specs.serves("acme"),
        "an alias of a removed spec goes with it"
    );
    assert!(
        specs.serves("mistral"),
        "a built-in provider is always served"
    );
    assert!(
        specs.serves("never_heard_of"),
        "only names an appended spec served are tracked"
    );

    std::fs::write(d.join("a.toml"), spec("acme_ai", &["acme"], "unverified")).unwrap();
    specs.refresh(&none());
    assert!(specs.serves("acme_ai"), "a returned file serves again");
}

#[test]
fn a_file_naming_a_builtin_id_or_alias_is_refused_and_never_served() {
    let d = dir("appended_specs_shadow");
    std::fs::write(d.join("a.toml"), spec("mistral", &[], "unverified")).unwrap();
    std::fs::write(
        d.join("b.toml"),
        spec("fine_ai", &["text-completion-inception"], "unverified"),
    )
    .unwrap();
    std::fs::write(d.join("c.toml"), spec("ok_ai", &[], "unverified")).unwrap();
    let specs = load(&d);
    let loaded = specs.loaded();
    assert!(loaded.get("mistral").is_none());
    assert!(loaded.get("fine_ai").is_none());
    assert!(loaded.get("ok_ai").is_some());
    assert_eq!(specs.stored().len(), 1);
}

#[test]
fn an_edited_file_that_no_longer_validates_keeps_its_last_good_version_served() {
    let d = dir("appended_specs_last_good");
    std::fs::write(d.join("a.toml"), spec("acme_ai", &[], "unverified")).unwrap();
    let specs = load(&d);
    specs.built(&Arc::new(ProviderRegistry::default()));
    std::fs::write(d.join("a.toml"), "this is not a spec").unwrap();
    let report = specs.refresh(&none());
    assert_eq!(report.rejected.len(), 1);
    assert_eq!(report.kept_last_good, ["acme_ai"]);
    assert!(specs.serves("acme_ai"));
    assert!(specs.loaded().get("acme_ai").is_some());
}

fn hash_of(specs: &AppendedSpecs, id: &str) -> [u8; 32] {
    specs.loaded().get(id).unwrap().hash()
}

#[test]
fn a_breach_is_charged_to_the_attestation_of_the_spec_the_running_adapter_was_built_from() {
    let d = dir("appended_specs_running_attestation");
    std::fs::write(d.join("a.toml"), spec("acme_ai", &["acme"], "attested")).unwrap();
    let specs = load(&d);
    let built_hash = hash_of(&specs, "acme_ai");
    specs.refresh(&BTreeSet::from([("acme_ai".to_owned(), built_hash)]));
    assert!(
        specs.attested("acme_ai").is_none(),
        "no adapter runs before the registry is built"
    );
    specs.built(&Arc::new(ProviderRegistry::default()));
    let running = Some(("acme_ai".to_owned(), built_hash));
    assert_eq!(specs.attested("acme_ai"), running);
    assert_eq!(
        specs.attested("acme"),
        running,
        "an alias names the same spec"
    );

    // The file changes and its new hash is attested too: the adapter still runs the old spec,
    // so a breach is charged to the old attestation, not to one of a spec that never ran.
    let edited = spec("acme_ai", &["acme"], "attested").replace("api.acme.test", "api2.acme.test");
    std::fs::write(d.join("a.toml"), edited).unwrap();
    specs.refresh(&none());
    let edited_hash = hash_of(&specs, "acme_ai");
    assert_ne!(edited_hash, built_hash);
    specs.refresh(&BTreeSet::from([
        ("acme_ai".to_owned(), built_hash),
        ("acme_ai".to_owned(), edited_hash),
    ]));
    assert_eq!(trust_of(&specs, "acme_ai"), Trust::Attested);
    assert_eq!(specs.attested("acme_ai"), running);

    // The edited file without any attestation leaves the running adapter's answer unchanged.
    specs.refresh(&none());
    assert_eq!(trust_of(&specs, "acme_ai"), Trust::Unverified);
    assert_eq!(specs.attested("acme_ai"), running);
    assert!(specs.serves("acme_ai"));
}

#[test]
fn a_spec_added_after_the_adapters_were_built_has_no_attestation_to_charge() {
    let d = dir("appended_specs_added_after_build");
    std::fs::write(d.join("a.toml"), spec("acme_ai", &[], "unverified")).unwrap();
    let specs = load(&d);
    specs.built(&Arc::new(ProviderRegistry::default()));
    std::fs::write(d.join("b.toml"), spec("beta_ai", &[], "attested")).unwrap();
    specs.refresh(&none());
    let added = hash_of(&specs, "beta_ai");
    specs.refresh(&BTreeSet::from([("beta_ai".to_owned(), added)]));
    assert_eq!(trust_of(&specs, "beta_ai"), Trust::Attested);
    assert!(
        specs.attested("beta_ai").is_none(),
        "no adapter runs the added spec before the next start"
    );
    assert!(
        specs.attested("acme_ai").is_none(),
        "an unverified spec has no attestation"
    );
}
