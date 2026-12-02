//! Specs appended at runtime from `providers.spec_dirs` (plan P5 Task 12 a, design §7.4.6).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use litellm_app::providers::attestation::deployments_without_spec;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec, SpecError, Trust};
use litellm_infra_providers_compat::spec_loader::{
    LoadReport, LoadedSpecs, Refusal, Unreadable, load,
};
use litellm_infra_providers_compat::validate::validate_appended;

use super::wire::Target;

const TEMPLATE: &str = r#"
schema_version = 1
id = "{ID}"
family = "compat_config"
trust = "{TRUST}"
{TOP}

[endpoint]
base_url = "https://api.acme.test/v1"
base_url_override = "deployment"
{ENDPOINT}

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[params.chat]
output_cap = "max_tokens"
supported = ["temperature", "max_tokens", "stream", "stream_options"]

[usage]
source = "upstream"
mapping = "openai_chat"

[settlement]
proven_zero = [400, 401, 429]
{SETTLEMENT}

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
{TAIL}
"#;

const EVIDENCE: &str = "[[settlement.contract_evidence]]\nurl = \"https://docs.acme.test/billing\"\nchecked_on = \"2026-11-10\"\nquote = \"a 503 is never billed\"\n";

#[derive(Default)]
struct Fixture {
    id: &'static str,
    trust: &'static str,
    top: &'static str,
    endpoint: &'static str,
    settlement: &'static str,
    tail: &'static str,
}

impl Fixture {
    fn new(id: &'static str) -> Fixture {
        Fixture {
            id,
            trust: "unverified",
            ..Fixture::default()
        }
    }

    fn render(&self) -> String {
        TEMPLATE
            .replace("{ID}", self.id)
            .replace("{TRUST}", self.trust)
            .replace("{TOP}", self.top)
            .replace("{ENDPOINT}", self.endpoint)
            .replace("{SETTLEMENT}", self.settlement)
            .replace("{TAIL}", self.tail)
    }
}

fn dir(case: &str) -> PathBuf {
    litellm_test_suite::dist_dir(case).unwrap()
}

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(name), text).unwrap();
}

fn never(_: &str, _: &[u8; 32]) -> bool {
    false
}

fn run(
    dirs: &[PathBuf],
    known: &KnownIds,
    attested: &dyn Fn(&str, &[u8; 32]) -> bool,
    previous: &LoadedSpecs,
) -> (LoadedSpecs, LoadReport) {
    load(
        dirs,
        known,
        &["o200k_base"],
        builtin_registry(),
        attested,
        previous,
    )
}

fn fresh(dir: &Path, known: &KnownIds) -> (LoadedSpecs, LoadReport) {
    run(&[dir.to_path_buf()], known, &never, &LoadedSpecs::default())
}

fn errors_of(report: &LoadReport) -> Vec<SpecError> {
    report
        .rejected
        .iter()
        .flat_map(|r| match &r.refusal {
            Refusal::Invalid(errors) => errors.clone(),
            Refusal::Unreadable(_) | Refusal::Unparsable { .. } => Vec::new(),
        })
        .collect()
}

fn builtin_names() -> KnownIds {
    KnownIds::new(["mistral".to_owned(), "mistral_ai".to_owned()])
}

#[test]
fn appended_spec_cannot_shadow_a_builtin_id_or_alias() {
    let d = dir("p5_loader_shadow");
    write(&d, "id.toml", &Fixture::new("mistral").render());
    write(
        &d,
        "alias.toml",
        &Fixture {
            top: "aliases = [\"mistral_ai\"]",
            ..Fixture::new("acme_ai")
        }
        .render(),
    );
    let (served, report) = fresh(&d, &builtin_names());
    assert!(served.names().is_empty());
    let errors = errors_of(&report);
    assert!(errors.contains(&SpecError::IdConflict("mistral".to_owned())));
    assert!(errors.contains(&SpecError::IdConflict("mistral_ai".to_owned())));
}

#[test]
fn appended_spec_cannot_reference_a_quirk_hook() {
    let d = dir("p5_loader_hook");
    write(
        &d,
        "hook.toml",
        &Fixture {
            top: "quirks = \"mistral\"",
            ..Fixture::new("acme_ai")
        }
        .render()
        .replace("compat_config", "compat_quirks"),
    );
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(served.names().is_empty());
    assert!(errors_of(&report).contains(&SpecError::AppendedHook));
}

#[test]
fn appended_spec_cannot_declare_builtin_trust() {
    let d = dir("p5_loader_trust");
    write(
        &d,
        "builtin.toml",
        &Fixture {
            trust: "builtin",
            ..Fixture::new("acme_ai")
        }
        .render(),
    );
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(served.names().is_empty());
    assert!(errors_of(&report).contains(&SpecError::AppendedTrustBuiltin));
}

#[test]
fn appended_spec_cannot_allow_private_network() {
    let d = dir("p5_loader_private");
    write(
        &d,
        "private.toml",
        &Fixture {
            endpoint: "allow_private_network = true",
            ..Fixture::new("acme_ai")
        }
        .render(),
    );
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(served.names().is_empty());
    assert!(errors_of(&report).contains(&SpecError::PrivateNetworkNotAllowed));
}

#[test]
fn unverified_spec_cannot_declare_proven_zero_5xx() {
    let d = dir("p5_loader_zero_5xx");
    write(
        &d,
        "zero.toml",
        &Fixture {
            settlement: "proven_zero_5xx = [503]",
            tail: EVIDENCE,
            ..Fixture::new("acme_ai")
        }
        .render(),
    );
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(served.names().is_empty());
    assert!(errors_of(&report).contains(&SpecError::ProvenZero5xxUntrusted));
}

#[test]
fn unverified_spec_is_unboundable_under_hard_budget() {
    let d = dir("p5_loader_unboundable");
    write(&d, "acme.toml", &Fixture::new("acme_ai").render());
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(report.rejected.is_empty());
    assert!(served.get("acme_ai").unwrap().unboundable());
}

#[test]
fn an_attested_spec_is_served_as_attested_only_for_its_exact_hash() {
    let d = dir("p5_loader_attested");
    let text = Fixture {
        trust: "attested",
        settlement: "proven_zero_5xx = [503]",
        tail: EVIDENCE,
        ..Fixture::new("acme_ai")
    }
    .render();
    write(&d, "acme.toml", &text);
    let known = KnownIds::default();
    let hash = validate_appended(
        ProviderSpec::from_toml(&text).unwrap(),
        &known,
        &["o200k_base"],
        builtin_registry(),
    )
    .unwrap()
    .hash();

    let asked = Mutex::new(Vec::new());
    let record = |id: &str, hash: &[u8; 32]| {
        asked.lock().unwrap().push((id.to_owned(), *hash));
        true
    };
    let (served, _) = run(
        std::slice::from_ref(&d),
        &known,
        &record,
        &LoadedSpecs::default(),
    );
    let spec = served.get("acme_ai").unwrap();
    assert_eq!(spec.spec().trust, Trust::Attested);
    assert!(!spec.unboundable());
    assert!(spec.spec().settlement.proven_zero_5xx.contains(&503));
    assert_eq!(*asked.lock().unwrap(), [("acme_ai".to_owned(), hash)]);

    let (served, report) = fresh(&d, &known);
    assert!(report.rejected.is_empty());
    let spec = served.get("acme_ai").unwrap();
    assert_eq!(spec.spec().trust, Trust::Unverified);
    assert!(spec.unboundable());
    assert!(spec.spec().settlement.proven_zero_5xx.is_empty());
    assert_eq!(spec.hash(), hash);
}

#[test]
fn one_invalid_file_does_not_affect_others_and_keeps_last_good() {
    let d = dir("p5_loader_last_good");
    write(&d, "a.toml", &Fixture::new("a_ai").render());
    write(&d, "b.toml", &Fixture::new("b_ai").render());
    let known = KnownIds::default();
    let (first, report) = fresh(&d, &known);
    assert_eq!(report.loaded, ["a_ai", "b_ai"]);
    let b_hash = first.get("b_ai").unwrap().hash();

    write(
        &d,
        "b.toml",
        &Fixture::new("b_ai")
            .render()
            .replace("schema_version = 1", "schema_version = 2"),
    );
    write(&d, "c.toml", "this is not a spec");
    let (second, report) = run(std::slice::from_ref(&d), &known, &never, &first);
    assert!(report.loaded.is_empty());
    assert_eq!(report.kept_last_good, ["b_ai"]);
    assert_eq!(report.rejected.len(), 2);
    assert!(report.unavailable.is_empty());
    assert_eq!(second.names(), first.names());
    assert_eq!(second.get("b_ai").unwrap().hash(), b_hash);
    assert!(second.get("a_ai").is_some());
}

#[test]
fn an_edited_file_is_reported_once_and_an_untouched_one_never() {
    let d = dir("p5_loader_changed");
    write(&d, "a.toml", &Fixture::new("a_ai").render());
    write(&d, "b.toml", &Fixture::new("b_ai").render());
    let known = KnownIds::default();
    let (first, _) = fresh(&d, &known);
    write(
        &d,
        "b.toml",
        &Fixture::new("b_ai")
            .render()
            .replace("\"temperature\", ", ""),
    );
    let (second, report) = run(std::slice::from_ref(&d), &known, &never, &first);
    assert_eq!(report.loaded, ["b_ai"]);
    assert_ne!(
        second.get("b_ai").unwrap().hash(),
        first.get("b_ai").unwrap().hash()
    );
    let (_, again) = run(std::slice::from_ref(&d), &known, &never, &second);
    assert!(again.loaded.is_empty());
}

#[test]
fn two_files_cannot_claim_one_id() {
    let d = dir("p5_loader_duplicate");
    write(&d, "a.toml", &Fixture::new("acme_ai").render());
    write(&d, "b.toml", &Fixture::new("acme_ai").render());
    let (served, report) = fresh(&d, &KnownIds::default());
    assert_eq!(served.names(), BTreeSet::from(["acme_ai".to_owned()]));
    assert_eq!(report.rejected.len(), 1);
    assert!(report.rejected[0].path.ends_with("b.toml"));
    assert!(errors_of(&report).contains(&SpecError::IdConflict("acme_ai".to_owned())));
}

#[test]
fn removed_spec_disables_deployments_that_reference_it() {
    let d = dir("p5_loader_removed");
    write(
        &d,
        "a.toml",
        &Fixture {
            top: "aliases = [\"acme_alias\"]",
            ..Fixture::new("a_ai")
        }
        .render(),
    );
    write(&d, "b.toml", &Fixture::new("b_ai").render());
    let known = KnownIds::default();
    let (first, _) = fresh(&d, &known);
    std::fs::remove_file(d.join("a.toml")).unwrap();
    let (second, report) = run(std::slice::from_ref(&d), &known, &never, &first);
    assert!(second.get("a_ai").is_none());
    assert_eq!(
        report.unavailable,
        BTreeSet::from(["a_ai".to_owned(), "acme_alias".to_owned()])
    );

    let gone = Target::new("a_ai", "https://api.acme.test/v1", "m");
    let alias = Target::new("acme_alias", "https://api.acme.test/v1", "m");
    let kept = Target::new("b_ai", "https://api.acme.test/v1", "m");
    let mut off = Target::new("a_ai", "https://api.acme.test/v1", "m");
    off.row.enabled = false;
    let rows = [gone.row.clone(), alias.row.clone(), kept.row, off.row];
    assert_eq!(
        deployments_without_spec(&rows, &|provider| !report.unavailable.contains(provider)),
        [gone.row.id, alias.row.id]
    );
}

#[test]
fn an_unreadable_directory_keeps_what_it_served() {
    let d = dir("p5_loader_unreadable");
    write(&d, "a.toml", &Fixture::new("a_ai").render());
    let known = KnownIds::default();
    let (first, _) = fresh(&d, &known);
    std::fs::remove_dir_all(&d).unwrap();
    let (second, report) = run(std::slice::from_ref(&d), &known, &never, &first);
    assert!(second.get("a_ai").is_some());
    assert!(report.unavailable.is_empty());
    assert!(matches!(
        report.rejected[0].refusal,
        Refusal::Unreadable(Unreadable::Io(_))
    ));
}

#[cfg(unix)]
#[test]
fn a_symlinked_spec_is_refused() {
    let d = dir("p5_loader_symlink");
    let outside = dir("p5_loader_symlink_target");
    write(&outside, "real.toml", &Fixture::new("acme_ai").render());
    std::os::unix::fs::symlink(outside.join("real.toml"), d.join("link.toml")).unwrap();
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(served.names().is_empty());
    assert_eq!(
        report.rejected[0].refusal,
        Refusal::Unreadable(Unreadable::NotRegular)
    );
}

#[test]
fn spec_dirs_load_failure_never_logs_file_contents() {
    const MARKER: &str = "MARKERSECRET0123456789";
    let d = dir("p5_loader_contents");
    write(&d, "syntax.toml", &format!("id = \"acme\" {MARKER} = = ="));
    write(
        &d,
        "field.toml",
        &Fixture::new("acme_ai").render().replace(
            "schema_version = 1",
            &format!("schema_version = \"{MARKER}\""),
        ),
    );
    write(
        &d,
        "unknown.toml",
        &format!("{}\n{MARKER} = 1\n", Fixture::new("other_ai").render()),
    );
    let mut bytes = MARKER.as_bytes().to_vec();
    bytes.extend([0xff, 0xfe]);
    std::fs::write(d.join("binary.toml"), bytes).unwrap();
    let (served, report) = fresh(&d, &KnownIds::default());
    assert!(served.names().is_empty());
    assert_eq!(report.rejected.len(), 4);
    assert!(!format!("{report:?}").contains(MARKER));
}
