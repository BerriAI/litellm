//! The machine-checkable copy of design appendix A.1 (plan P5 Task 7, `fixtures/provider_ledger.toml`).
//! Each row is `{ id, family, crate, mode, task, tier, status, deferred_to, note }`; the family and
//! crate columns equal the design's A.1 table, the rest follows plan appendix B.

use std::collections::{BTreeMap, BTreeSet};

use litellm_app::providers::aliases::builtin_aliases;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_tokenizer::builtin_names;

const TOTAL: usize = 215;
const SPECS_IN_COMPAT: usize = 158;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Row {
    id: String,
    family: String,
    krate: String,
    mode: String,
    tier: String,
    status: String,
    deferred_to: String,
    note: String,
    reason: String,
    live: String,
}

fn ledger() -> Vec<Row> {
    let text =
        std::fs::read_to_string(litellm_test_suite::fixture_path("provider_ledger.toml")).unwrap();
    let doc: toml::Value = toml::from_str(&text).unwrap();
    doc["row"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let field = |name: &str| row[name].as_str().unwrap().to_owned();
            let optional = |name: &str| {
                row.get(name)
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned()
            };
            Row {
                id: field("id"),
                family: field("family"),
                krate: field("crate"),
                mode: field("mode"),
                tier: field("tier"),
                status: field("status"),
                deferred_to: field("deferred_to"),
                note: field("note"),
                reason: optional("reason"),
                live: optional("live"),
            }
        })
        .collect()
}

fn design_a1() -> Vec<(String, String, String)> {
    let path = litellm_test_suite::workspace_root()
        .join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md");
    let text = std::fs::read_to_string(path).unwrap();
    let start = text.find("### A.1 Provider").unwrap();
    text[start..]
        .lines()
        .skip(1)
        .take_while(|line| !line.starts_with("### A.2"))
        .filter(|line| line.starts_with("| `"))
        .filter_map(|line| {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            (cells.len() == 10).then(|| {
                (
                    cells[1].trim_matches('`').to_owned(),
                    cells[2].to_owned(),
                    cells[6].to_owned(),
                )
            })
        })
        .collect()
}

fn registered_spec_ids() -> Vec<String> {
    let set = SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap();
    set.iter()
        .flat_map(|spec| {
            std::iter::once(spec.spec().id.clone()).chain(spec.spec().aliases.iter().cloned())
        })
        .collect()
}

fn unledgered(rows: &[Row], registered: &[String]) -> Vec<String> {
    let implemented: BTreeSet<&str> = rows
        .iter()
        .filter(|row| row.status == "implemented")
        .map(|row| row.id.as_str())
        .collect();
    registered
        .iter()
        .filter(|id| !implemented.contains(id.as_str()))
        .cloned()
        .collect()
}

fn unregistered_compat_rows(rows: &[Row], registered: &[String]) -> Vec<String> {
    let registered: BTreeSet<&str> = registered.iter().map(String::as_str).collect();
    rows.iter()
        .filter(|row| row.status == "implemented" && row.krate == "infra-providers-compat")
        .filter(|row| !registered.contains(row.id.as_str()))
        .map(|row| row.id.clone())
        .collect()
}

#[test]
fn ledger_ids_are_unique_and_total_215() {
    let rows = ledger();
    assert_eq!(rows.len(), TOTAL);
    let ids: BTreeSet<&str> = rows.iter().map(|row| row.id.as_str()).collect();
    assert_eq!(ids.len(), TOTAL);
}

#[test]
fn every_registered_builtin_spec_id_is_in_the_ledger_as_implemented() {
    let rows = ledger();
    let registered = registered_spec_ids();
    assert!(!registered.is_empty());
    assert_eq!(unledgered(&rows, &registered), Vec::<String>::new());
    let mut extra = registered;
    extra.push("a_spec_the_ledger_never_heard_of".to_owned());
    assert_eq!(
        unledgered(&rows, &extra),
        ["a_spec_the_ledger_never_heard_of"]
    );
}

#[test]
fn every_implemented_ledger_row_has_a_registered_adapter_or_spec() {
    let rows = ledger();
    let registered = registered_spec_ids();
    assert_eq!(
        unregistered_compat_rows(&rows, &registered),
        Vec::<String>::new()
    );
    let mut marked = rows.clone();
    marked.iter_mut().find(|row| row.id == "groq").unwrap().id = "groq_without_a_spec".to_owned();
    assert_eq!(
        unregistered_compat_rows(&marked, &registered),
        ["groq_without_a_spec"]
    );
}

#[test]
fn deferred_rows_name_the_owning_phase() {
    for row in ledger() {
        if row.mode == "deferred" {
            assert_eq!(row.status, "n/a", "{}", row.id);
            assert!(
                ["P4", "P7", "P9"].contains(&row.deferred_to.as_str()),
                "{}: {:?}",
                row.id,
                row.deferred_to
            );
        } else {
            assert!(row.deferred_to.is_empty(), "{}", row.id);
            assert_ne!(row.status, "n/a", "{}", row.id);
        }
    }
}

#[test]
fn ledger_tier_is_one_of_t0_to_t3_or_dash() {
    for row in ledger() {
        assert!(
            ["T0", "T1", "T2", "T3", "-"].contains(&row.tier.as_str()),
            "{}: {:?}",
            row.id,
            row.tier
        );
    }
}

#[test]
fn ledger_matches_the_design_a1_table_row_for_row() {
    let design = design_a1();
    assert_eq!(design.len(), TOTAL);
    let ledger: Vec<(String, String, String)> = ledger()
        .into_iter()
        .map(|row| (row.id, row.family, row.krate))
        .collect();
    assert_eq!(ledger, design);
}

#[test]
fn compat_crate_spec_count_matches_the_ledger() {
    let rows = ledger();
    let mut by_crate: BTreeMap<&str, usize> = BTreeMap::new();
    for row in &rows {
        *by_crate.entry(row.krate.as_str()).or_default() += 1;
    }
    assert_eq!(by_crate["infra-providers-compat"], SPECS_IN_COMPAT);
}

#[test]
fn implemented_native_rows_are_exactly_the_adapters_the_crates_register() {
    let aliases: Vec<String> = builtin_aliases()
        .into_iter()
        .flat_map(|declared| declared.aliases)
        .collect();
    let registered: BTreeSet<&str> = BTreeSet::from([
        litellm_infra_providers_agents::a2a::PROVIDER_ID,
        litellm_infra_providers_agents::platforms::LANGGRAPH_ID,
        litellm_infra_providers_agents::platforms::LANGFLOW_ID,
        litellm_infra_providers_agents::platforms::DATABRICKS_AGENT_ID,
        litellm_infra_providers_agents::microsoft_365_copilot::PROVIDER_ID,
        litellm_infra_providers_native::ollama::PROVIDER_ID,
        litellm_infra_providers_anthropic::PROVIDER_ID,
        litellm_infra_providers_openai::OPENAI_ID,
        litellm_infra_providers_openai::AZURE_ID,
        litellm_infra_providers_openai::PG_VECTOR_ID,
        litellm_infra_providers_google::gemini::PROVIDER_ID,
        litellm_infra_providers_google::vertex::PROVIDER_ID,
        litellm_infra_providers_aws::PROVIDER_ID,
        litellm_infra_providers_aws::POLLY_ID,
        litellm_infra_providers_aws::DECIDER_ID,
        litellm_infra_providers_aws::AGENTCORE_ID,
        litellm_infra_providers_aws::TEXTRACT_ID,
        litellm_infra_providers_azure_ai::PROVIDER_ID,
        litellm_infra_providers_native::cohere::PROVIDER_ID,
        litellm_infra_providers_native::manus::PROVIDER_ID,
        litellm_infra_providers_native::petals::PROVIDER_ID,
        litellm_infra_providers_native::replicate::PROVIDER_ID,
        litellm_infra_providers_native::triton::PROVIDER_ID,
        litellm_infra_providers_native::nlp_cloud::PROVIDER_ID,
        litellm_infra_providers_native::predibase::PROVIDER_ID,
        litellm_infra_providers_native::oci::PROVIDER_ID,
        litellm_infra_providers_native::sagemaker::PROVIDER_ID,
        litellm_infra_providers_native::sap::PROVIDER_ID,
        litellm_infra_providers_native::watsonx::PROVIDER_ID,
        litellm_infra_providers_native::watsonx::TEXT_PROVIDER_ID,
        litellm_infra_providers_native::gigachat::PROVIDER_ID,
        litellm_infra_providers_native::reducto::PROVIDER_ID,
        litellm_infra_providers_native::scaledown::PROVIDER_ID,
        litellm_infra_providers_media::riva::PROVIDER_ID,
        litellm_infra_providers_aws::SAGEMAKER_CHAT_ID,
        litellm_infra_providers_aws::SAGEMAKER_NOVA_ID,
        litellm_infra_providers_aws::S3_VECTORS_ID,
        litellm_infra_providers_vector::MONGODB_ID,
        litellm_infra_providers_vector::OPENSEARCH_ID,
        litellm_infra_providers_vector::VALKEY_ID,
        litellm_infra_providers_vector::MILVUS_ID,
    ]);
    let registered: BTreeSet<&str> = registered
        .into_iter()
        .chain(aliases.iter().map(String::as_str))
        .collect();
    let rows = ledger();
    let implemented: BTreeSet<&str> = rows
        .iter()
        .filter(|row| row.status == "implemented" && row.krate != "infra-providers-compat")
        .map(|row| row.id.as_str())
        .collect();
    assert_eq!(implemented, registered);
}

const STATUSES: [&str; 4] = ["implemented", "not_implemented", "deferred", "n/a"];

/// The phase-exit rule of the ledger: no row is still `not_started`, a row that is not implemented
/// or is deferred says why, and a row that is neither carries no reason.
fn phase_exit_errors(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .filter_map(|row| {
            let status = row.status.as_str();
            let problem = if !STATUSES.contains(&status) {
                Some("status is not one of the phase-exit vocabulary")
            } else if ["not_implemented", "deferred"].contains(&status)
                && row.reason.trim().is_empty()
            {
                Some("has no reason")
            } else if !["not_implemented", "deferred"].contains(&status) && !row.reason.is_empty() {
                Some("carries a reason it should not")
            } else {
                None
            };
            problem.map(|problem| format!("{}: {problem}", row.id))
        })
        .collect()
}

#[test]
fn ledger_has_no_not_started_rows_at_phase_exit() {
    let rows = ledger();
    assert_eq!(phase_exit_errors(&rows), Vec::<String>::new());
    let mut started = rows.clone();
    started
        .iter_mut()
        .find(|row| row.id == "tavily")
        .unwrap()
        .status = "not_started".to_owned();
    assert_eq!(
        phase_exit_errors(&started),
        ["tavily: status is not one of the phase-exit vocabulary"]
    );
    let mut silent = rows.clone();
    let row = silent
        .iter_mut()
        .find(|row| row.status == "not_implemented")
        .unwrap();
    let id = row.id.clone();
    row.reason.clear();
    assert_eq!(phase_exit_errors(&silent), [format!("{id}: has no reason")]);
    let mut gone = rows;
    let row = gone
        .iter_mut()
        .filter(|row| row.status == "not_implemented")
        .nth(1)
        .unwrap();
    let id = row.id.clone();
    row.status = "deferred".to_owned();
    row.reason = "  ".to_owned();
    assert_eq!(phase_exit_errors(&gone), [format!("{id}: has no reason")]);
}

fn live_errors(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .filter(|row| row.status == "implemented")
        .filter(|row| !(row.live.starts_with("e2e::") || row.live.starts_with("exception: ")))
        .map(|row| row.id.clone())
        .collect()
}

#[test]
fn every_implemented_row_has_a_live_test_name_or_a_recorded_exception() {
    let rows = ledger();
    assert_eq!(live_errors(&rows), Vec::<String>::new());
    let mut broken = rows;
    broken
        .iter_mut()
        .find(|row| row.id == "tavily")
        .unwrap()
        .live
        .clear();
    assert_eq!(live_errors(&broken), ["tavily"]);
}

#[test]
fn ledger_family_counts_match_the_design_statistics_line() {
    let path = litellm_test_suite::workspace_root()
        .join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md");
    let text = std::fs::read_to_string(path).unwrap();
    let line = text
        .lines()
        .find(|line| line.starts_with("家族统计："))
        .unwrap()
        .trim_start_matches("家族统计：")
        .trim_end_matches('。');
    let stated: BTreeMap<&str, usize> = line
        .split('，')
        .map(|part| {
            let (name, count) = part.rsplit_once(' ').unwrap();
            (name, count.parse().unwrap())
        })
        .collect();
    let mut counted: BTreeMap<&str, usize> = BTreeMap::new();
    let rows = ledger();
    for row in &rows {
        *counted.entry(row.family.as_str()).or_default() += 1;
    }
    assert_eq!(counted, stated);
    assert_eq!(counted.values().sum::<usize>(), TOTAL);
}
