use std::path::{Path, PathBuf};

use ::xtask::replay_gate::manifest::{ReconciliationStatus, load};
use ::xtask::replay_gate::o2::{O2Outcome, cost_within, estimated_usage_within, usage_within};
use litellm_test_suite::dist_dir;

const MANIFEST: &str = "batch_id = \"b1\"\nprovider = \"openai\"\nsamples = [\"s1\", \"s2\"]\nwindow_start = \"2026-11-01T10:00:00Z\"\nwindow_end = \"2026-11-01T11:00:00Z\"\ngateway_tip_sha = \"abc123\"\nprice_version = \"pv-1\"\ncredential_label = \"bench-credential\"\nrecorder = \"alice\"\nreviewer = \"bob\"\n\n[reconciliation]\nstatus = \"reconciled\"\nprovider_usage_total = 1000.0\nusage_granularity = 0.0\nusage_rows = 4\n";

fn place(case: &str, body: &str) -> PathBuf {
    let dir = dist_dir(case)
        .unwrap()
        .join("tests/test_suite/fixtures/replay/openai/batches/b1");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("manifest.toml");
    std::fs::write(&path, body).unwrap();
    path
}

#[test]
fn manifest_loads_the_adr_036_location_and_rejects_unknown_fields() {
    let path = place("replay_gate_manifest_ok", MANIFEST);
    assert!(path.ends_with("openai/batches/b1/manifest.toml"));
    let manifest = load(&path).unwrap();
    assert_eq!(manifest.batch_id, "b1");
    assert_eq!(manifest.discount_factor, 1.0);
    assert_eq!(manifest.samples, ["s1", "s2"]);
    assert_eq!(
        manifest.reconciliation.unwrap().status,
        ReconciliationStatus::Reconciled
    );
    assert!(manifest.window_end > manifest.window_start);
    let unknown = place(
        "replay_gate_manifest_unknown",
        &format!("{MANIFEST}surprise = 1\n"),
    );
    assert!(load(&unknown).is_err());
}

#[test]
fn manifest_skeleton_with_empty_windows_is_not_a_ready_batch() {
    let skeleton = MANIFEST
        .replace("2026-11-01T10:00:00Z", "")
        .replace("2026-11-01T11:00:00Z", "");
    assert!(load(&place("replay_gate_manifest_skeleton", &skeleton)).is_err());
}

#[test]
fn manifest_refuses_a_non_positive_discount_factor() {
    let body = format!("discount_factor = 0.0\n{MANIFEST}");
    assert!(load(&place("replay_gate_manifest_discount", &body)).is_err());
}

#[test]
fn usage_tolerance_is_zero_for_whole_token_exports() {
    assert!(usage_within(1000.0, 1000.0, 0.0, 12));
    assert!(!usage_within(1001.0, 1000.0, 0.0, 12));
    assert!(usage_within(1003.0, 1000.0, 0.5, 6));
    assert!(!usage_within(1004.0, 1000.0, 0.5, 6));
}

#[test]
fn estimated_usage_tolerance_is_five_percent() {
    assert!(estimated_usage_within(1049.0, 1000.0));
    assert!(!estimated_usage_within(1051.0, 1000.0));
    assert!(estimated_usage_within(951.0, 1000.0));
    assert!(!estimated_usage_within(949.0, 1000.0));
}

#[test]
fn cost_below_five_usd_is_not_reconcilable() {
    assert_eq!(
        cost_within(1.0, 4.0, 4.99, 10, 0.01, 0.0),
        O2Outcome::NotReconcilable
    );
    assert_eq!(
        cost_within(1.0, 10.0, 10.0, 10, 0.01, 0.0),
        O2Outcome::Within
    );
}

#[test]
fn cost_tolerance_combines_the_quantum_the_relative_band_and_estimated_samples() {
    assert_eq!(
        cost_within(1.0, 100.05, 100.0, 10, 0.01, 0.0),
        O2Outcome::Within
    );
    assert_eq!(
        cost_within(1.0, 100.2, 100.0, 10, 0.01, 0.0),
        O2Outcome::Outside
    );
    assert_eq!(
        cost_within(1.0, 100.2, 100.0, 10, 0.01, 4.0),
        O2Outcome::Within
    );
}

#[test]
fn discount_factor_scales_the_gateway_sum() {
    assert_eq!(
        cost_within(0.8, 125.0, 100.0, 10, 0.01, 0.0),
        O2Outcome::Within
    );
    assert_eq!(
        cost_within(1.0, 125.0, 100.0, 10, 0.01, 0.0),
        O2Outcome::Outside
    );
}

/// What keeps one committed batch manifest from passing adr_010 section 6: its `[reconciliation]`
/// record must be filled in (`reconciled` with the export figures of section 5, or
/// `not_reconcilable` with the reason and the reviewer's price evidence) and the raw O2 export must
/// sit in the batch's `o2/` directory. `None` when the batch is reconciled.
fn unreconciled(manifest: &Path) -> Option<String> {
    let loaded = match load(manifest) {
        Ok(loaded) => loaded,
        Err(err) => return Some(err.to_string()),
    };
    let subject = format!("{}/{}", loaded.provider, loaded.batch_id);
    let o2_files = manifest
        .parent()
        .and_then(|batch| std::fs::read_dir(batch.join("o2")).ok())
        .map_or(0, |entries| entries.filter_map(Result::ok).count());
    if let Some(gap) = loaded.reconciliation_gap() {
        return Some(format!("{subject}: {gap}"));
    }
    let reconciled = loaded
        .reconciliation
        .as_ref()
        .is_some_and(|record| record.status == ReconciliationStatus::Reconciled);
    (reconciled && o2_files == 0).then(|| format!("{subject}: no raw O2 export in o2/"))
}

/// The O2 reconciliation of every recorded batch (plan P3 Task 33 Step 3, adr_010 sections 5 and
/// 6, register group G17): it needs the provider's own export, read no earlier than 72 hours after
/// the window. Without a recorded batch, or while a batch waits for its export, the case is
/// skipped (`local`) or fails (`release`).
#[test]
fn every_recorded_batch_is_reconciled_with_the_providers_own_export() {
    let test = litellm_test_suite::test_id!();
    let fixtures = litellm_test_suite::workspace_root().join("tests/test_suite/fixtures/replay");
    let manifests: Vec<PathBuf> = std::fs::read_dir(&fixtures)
        .unwrap()
        .filter_map(Result::ok)
        .filter_map(|provider| std::fs::read_dir(provider.path().join("batches")).ok())
        .flatten()
        .filter_map(Result::ok)
        .map(|batch| batch.path().join("manifest.toml"))
        .filter(|manifest| manifest.is_file())
        .collect();
    let mut missing: Vec<String> = manifests
        .iter()
        .filter_map(|manifest| unreconciled(manifest.as_path()))
        .collect();
    if manifests.is_empty() {
        missing.push("a recorded batch under tests/test_suite/fixtures/replay".to_owned());
    }
    let names: Vec<&str> = missing.iter().map(String::as_str).collect();
    let mode = litellm_test_suite::live::mode().unwrap();
    let log = litellm_test_suite::live::skip_log().unwrap();
    litellm_test_suite::live::evaluate(mode, &test, &names, log).unwrap();
}

mod gate {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use ::xtask::parity::ledger::Approvers;
    use ::xtask::parity::rows::{Row, RowId, RowStatus, extract_a1_a2};
    use ::xtask::replay_gate::manifest::{Manifest, ReconciliationStatus, WaiverRecord, load};
    use ::xtask::replay_gate::{
        CellFacts, CheckInputs, NMin, OpenInput, ReplayFinding, ReplayResult, ReplayResults,
        ReplayRule, Scope, check, evaluate_scope, load_manifests, load_rehearsal, load_results,
        n_min,
    };
    use ::xtask::repo::source_tip;
    use jiff::Timestamp;
    use litellm_test_suite::{dist_dir, workspace_root};

    use super::{MANIFEST, place};

    const DESIGN: &str = "docs/superpowers/specs/2026-10-31-rust-rewrite-design.md";
    const CATALOG: &str = "crates/infra-catalog/data/model_prices_and_context_window.json";
    const DAY: i64 = 86_400;

    fn design() -> String {
        std::fs::read_to_string(workspace_root().join(DESIGN)).unwrap()
    }

    fn a1() -> Vec<Row> {
        extract_a1_a2(&design())
            .unwrap()
            .rows
            .into_iter()
            .filter(|row| row.id.0.starts_with("A1:"))
            .collect()
    }

    fn crates() -> PathBuf {
        workspace_root().join("crates")
    }

    fn catalog() -> PathBuf {
        workspace_root().join(CATALOG)
    }

    fn empty_fixtures(case: &str) -> PathBuf {
        let dir = dist_dir(case).unwrap().join("replay_fixtures");
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn manifest(case: &str) -> Manifest {
        load(&place(case, MANIFEST)).unwrap()
    }

    fn cell(provider: &str, family: &str, sample: bool, stream: bool) -> CellFacts {
        CellFacts {
            provider: provider.to_owned(),
            family: family.to_owned(),
            sample_provider: sample,
            modes: Some((true, stream)),
            meters: Some(1),
            token_metered: Some(true),
        }
    }

    fn result(id: &str, cell: &str, pass: bool, mismatches: &[&str]) -> ReplayResult {
        ReplayResult {
            id: id.to_owned(),
            cell: cell.to_owned(),
            pass,
            mismatches: mismatches.iter().map(|m| (*m).to_owned()).collect(),
        }
    }

    fn row(id: &str, status: RowStatus) -> Row {
        Row {
            id: RowId(id.to_owned()),
            status: (status, None),
            reason_cell: None,
            enterprise: false,
            credentials_ready: None,
            marker: false,
            endpoints: Vec::new(),
        }
    }

    fn resolved(floor: u64) -> NMin {
        NMin {
            terms: vec![("success", floor)],
            open: Vec::new(),
            pairs: Vec::new(),
            unresolved: Vec::new(),
        }
    }

    struct Fixture {
        manifests: Vec<Manifest>,
        results: ReplayResults,
        a1: Vec<Row>,
        floor: NMin,
        tip: String,
        design: String,
        as_of: Timestamp,
        approvers: Approvers,
    }

    impl Fixture {
        fn new(case: &str) -> Fixture {
            let manifests = vec![manifest(case)];
            let end = manifests[0].window_end.as_second();
            Fixture {
                manifests,
                results: ReplayResults {
                    samples: Vec::new(),
                },
                a1: Vec::new(),
                floor: resolved(0),
                tip: source_tip(&workspace_root()).unwrap(),
                design: design(),
                as_of: Timestamp::from_second(end + DAY).unwrap(),
                approvers: Approvers(vec!["alice".to_owned(), "bob".to_owned()]),
            }
        }

        fn run(&self) -> Vec<ReplayFinding> {
            check(&CheckInputs {
                manifests: &self.manifests,
                results: &self.results,
                as_of: self.as_of,
                a1: &self.a1,
                design: &self.design,
                n_min: &self.floor,
                rehearsal_source_tip: &self.tip,
                root: &workspace_root(),
                approvers: &self.approvers,
            })
        }
    }

    fn rules(findings: &[ReplayFinding]) -> Vec<ReplayRule> {
        findings.iter().map(|finding| finding.rule).collect()
    }

    fn waiver(anchor: &str, proposer: &str, approver: &str) -> WaiverRecord {
        WaiverRecord {
            id: "w1".to_owned(),
            samples: vec!["s1".to_owned()],
            fields: vec!["F5".to_owned()],
            observed: "a".to_owned(),
            expected: "b".to_owned(),
            root_cause: "c".to_owned(),
            anchor: anchor.to_owned(),
            proposer: proposer.to_owned(),
            approver: approver.to_owned(),
            expect_hash: "h".to_owned(),
        }
    }

    #[test]
    fn n_min_formula_sums_every_term_of_the_adr() {
        let scope = Scope {
            cells: vec![
                cell("openai", "chat", true, true),
                cell("acme", "emb", false, false),
            ],
            tiers: 3,
            gateway_error_rows: Some(4),
            bridge_lossy_rows: 88,
        };
        let (terms, open) = evaluate_scope(&scope);
        assert!(open.is_empty());
        let get = |name: &str| terms.iter().find(|(n, _)| *n == name).unwrap().1;
        assert_eq!(get("success"), 2 * 10 + 3);
        assert_eq!(get("stream_truncation"), 2);
        assert_eq!(get("meter_coverage"), 2);
        assert_eq!(get("required_errors"), 6);
        assert_eq!(get("context_window_errors"), 2);
        assert_eq!(get("tier_coverage"), 3);
        assert_eq!(get("gateway_errors"), 8);
        // 15 bridges under user ruling 72 (2026-12-06): the B10 a2a bridge is deleted.
        assert_eq!(get("bridges"), 88 + 2 * 2 * 15);
        assert_eq!(get("routing"), 12);
        assert_eq!(
            terms.iter().map(|(_, count)| count).sum::<u64>(),
            23 + 2 + 2 + 6 + 2 + 3 + 8 + 148 + 12
        );
    }

    #[test]
    fn a_family_that_is_not_token_metered_has_no_context_window_class() {
        let mut metered = cell("openai", "chat", true, false);
        metered.token_metered = Some(false);
        let scope = Scope {
            cells: vec![metered],
            gateway_error_rows: Some(0),
            ..Scope::default()
        };
        let (terms, _) = evaluate_scope(&scope);
        let count = terms
            .iter()
            .find(|(n, _)| *n == "context_window_errors")
            .unwrap()
            .1;
        assert_eq!(count, 0);
    }

    #[test]
    fn unknown_inputs_are_reported_open_and_leave_the_floor_undefined() {
        let mut unknown = cell("openai", "chat", true, false);
        unknown.modes = None;
        unknown.meters = None;
        unknown.token_metered = None;
        let scope = Scope {
            cells: vec![unknown],
            ..Scope::default()
        };
        let (terms, open) = evaluate_scope(&scope);
        assert_eq!(
            open,
            [
                OpenInput::StreamModes,
                OpenInput::Meters,
                OpenInput::TokenMeteredFamilies,
                OpenInput::GatewayErrorRows
            ]
        );
        assert!(terms.iter().all(|(name, _)| *name != "success"));
        let floor = NMin {
            terms,
            open,
            pairs: Vec::new(),
            unresolved: Vec::new(),
        };
        assert_eq!(floor.floor(), None);
    }

    #[test]
    fn n_min_takes_sample_providers_and_bridge_rows_from_the_design() {
        let design = design();
        let floor = n_min(
            &design,
            &a1(),
            &catalog(),
            &crates(),
            &empty_fixtures("replay_gate_nmin_design"),
        )
        .unwrap();
        assert!(!floor.pairs.is_empty());
        let samples: BTreeSet<&str> = [
            "openai",
            "azure",
            "azure_ai",
            "anthropic",
            "bedrock",
            "vertex_ai",
            "gemini",
            "mistral",
            "cohere",
            "deepseek",
            "xai",
            "groq",
            "fireworks_ai",
            "together_ai",
            "ollama",
        ]
        .into_iter()
        .collect();
        for (provider, _, minimum) in &floor.pairs {
            let base = if samples.contains(provider.as_str()) {
                10
            } else {
                3
            };
            assert!(*minimum == base || *minimum == 2 * base, "{provider}");
        }
        let region: Vec<&str> = design
            .lines()
            .skip_while(|line| !line.starts_with("#### 7.5.3 "))
            .skip(1)
            .take_while(|line| !line.starts_with("#### 7.5.4 "))
            .filter(|line| line.starts_with('|'))
            .collect();
        let bridges = floor.terms.iter().find(|(n, _)| *n == "bridges").unwrap().1;
        // ADR 010: one sample per lossy row (the table lines but the 9 headers and separators), and 2
        // successes per (bridge, stream mode) over the 15 bridges and 2 modes.
        assert_eq!(bridges, region.len() as u64 - 18 + 2 * 2 * 15);
        assert_eq!(
            floor
                .terms
                .iter()
                .find(|(n, _)| *n == "tier_coverage")
                .unwrap()
                .1,
            0
        );
        assert!(!floor.open.contains(&OpenInput::StreamModes));
        assert!(!floor.open.contains(&OpenInput::TokenMeteredFamilies));
        assert!(!floor.open.contains(&OpenInput::GatewayErrorRows));
    }

    #[test]
    fn a_provider_row_marked_not_applicable_has_no_cells() {
        let mut rows = a1();
        let target = rows
            .iter_mut()
            .find(|row| !row.endpoints.is_empty())
            .unwrap();
        let name = target.id.0.trim_start_matches("A1:").to_owned();
        target.status.0 = RowStatus::NotApplicable;
        let floor = n_min(
            &design(),
            &rows,
            &catalog(),
            &crates(),
            &empty_fixtures("replay_gate_nmin_na"),
        )
        .unwrap();
        assert!(floor.pairs.iter().all(|(provider, _, _)| *provider != name));
    }

    #[test]
    fn tier_coverage_counts_provider_and_threshold_pairs_of_recorded_models() {
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(catalog()).unwrap()).unwrap();
        let (model, provider, expected) = document
            .as_object()
            .unwrap()
            .iter()
            .filter(|(name, _)| !name.contains('/'))
            .find_map(|(name, entry)| {
                let provider = entry.get("litellm_provider")?.as_str()?.to_owned();
                let fields = entry
                    .as_object()?
                    .iter()
                    .filter(|(key, value)| {
                        !value.is_null()
                            && (*key == "tiered_pricing"
                                || (key.contains("_above_") && key.ends_with("k_tokens")))
                    })
                    .count();
                (fields > 0).then(|| (name.clone(), provider, fields))
            })
            .unwrap();
        let fixtures = dist_dir("replay_gate_tiers")
            .unwrap()
            .join("replay_fixtures");
        let sample = fixtures.join(&provider).join("chat/non_stream/s1");
        std::fs::create_dir_all(&sample).unwrap();
        std::fs::write(
            sample.join("request.json"),
            format!("{{\"model\":\"{model}\"}}"),
        )
        .unwrap();
        let floor = n_min(&design(), &a1(), &catalog(), &crates(), &fixtures).unwrap();
        let tiers = floor
            .terms
            .iter()
            .find(|(n, _)| *n == "tier_coverage")
            .unwrap()
            .1;
        assert!(tiers >= expected as u64, "{tiers} < {expected}");
    }

    #[test]
    fn batch_older_than_90_days_fails() {
        let mut fixture = Fixture::new("replay_gate_stale");
        let end = fixture.manifests[0].window_end.as_second();
        fixture.as_of = Timestamp::from_second(end + 89 * DAY).unwrap();
        assert!(fixture.run().is_empty());
        fixture.as_of = Timestamp::from_second(end + 91 * DAY).unwrap();
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchStale]);
    }

    #[test]
    fn recorder_equal_to_reviewer_fails() {
        let mut fixture = Fixture::new("replay_gate_same_person");
        fixture.manifests[0].reviewer = fixture.manifests[0].recorder.clone();
        assert_eq!(rules(&fixture.run()), [ReplayRule::RecorderIsReviewer]);
    }

    /// adr_010 section 6 and ruling 130: a batch passes only with a complete O2 record, so a
    /// missing or pending `[reconciliation]` record refuses the cut-over, as does a record that
    /// claims a status without its figures or evidence.
    #[test]
    fn a_batch_whose_reconciliation_is_missing_or_pending_fails_at_cutover() {
        let mut fixture = Fixture::new("replay_gate_unreconciled");
        assert!(fixture.run().is_empty(), "the reconciled fixture passes");
        let complete = fixture.manifests[0].reconciliation.clone().unwrap();
        fixture.manifests[0].reconciliation = None;
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchUnreconciled]);
        let mut pending = complete.clone();
        pending.status = ReconciliationStatus::Pending;
        fixture.manifests[0].reconciliation = Some(pending);
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchUnreconciled]);
        let mut no_figures = complete.clone();
        no_figures.usage_rows = None;
        fixture.manifests[0].reconciliation = Some(no_figures);
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchUnreconciled]);
        let mut cost_without_quantum = complete.clone();
        cost_without_quantum.billed_cost = Some(12.0);
        fixture.manifests[0].reconciliation = Some(cost_without_quantum);
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchUnreconciled]);
    }

    #[test]
    fn a_not_reconcilable_batch_passes_only_with_its_reason_and_price_evidence() {
        let mut fixture = Fixture::new("replay_gate_not_reconcilable");
        let mut record = fixture.manifests[0].reconciliation.clone().unwrap();
        record.status = ReconciliationStatus::NotReconcilable;
        record.not_reconcilable_reason = Some("bill under USD 5.00".to_owned());
        record.price_evidence = Vec::new();
        fixture.manifests[0].reconciliation = Some(record.clone());
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchUnreconciled]);
        record.not_reconcilable_reason = Some("  ".to_owned());
        record.price_evidence = vec!["price page snapshot".to_owned()];
        fixture.manifests[0].reconciliation = Some(record.clone());
        assert_eq!(rules(&fixture.run()), [ReplayRule::BatchUnreconciled]);
        record.not_reconcilable_reason = Some("bill under USD 5.00".to_owned());
        fixture.manifests[0].reconciliation = Some(record);
        assert!(fixture.run().is_empty());
    }

    #[test]
    fn waiver_anchored_to_a_non_not_applicable_row_fails() {
        let mut fixture = Fixture::new("replay_gate_anchor");
        fixture.a1 = vec![
            row("A1:live", RowStatus::InProgress),
            row("A1:gone", RowStatus::NotApplicable),
        ];
        fixture.manifests[0].waivers = vec![waiver("A1:live", "p", "q")];
        assert_eq!(rules(&fixture.run()), [ReplayRule::WaiverAnchorMissing]);
        fixture.manifests[0].waivers = vec![waiver("A1:gone", "p", "q")];
        assert!(fixture.run().is_empty());
        fixture.manifests[0].waivers = vec![waiver("§7.5.3 B1", "p", "q")];
        assert!(fixture.run().is_empty());
        fixture.manifests[0].waivers = vec![waiver("§99.99", "p", "q")];
        assert_eq!(rules(&fixture.run()), [ReplayRule::WaiverAnchorMissing]);
    }

    #[test]
    fn waiver_approver_equal_to_proposer_fails() {
        let mut fixture = Fixture::new("replay_gate_approver");
        fixture.manifests[0].waivers = vec![waiver("§7.5.3", "p", "p")];
        assert_eq!(
            rules(&fixture.run()),
            [ReplayRule::WaiverApproverIsProposer]
        );
    }

    #[test]
    fn single_listed_approver_may_record_review_propose_and_approve_and_anyone_else_may_not() {
        let mut fixture = Fixture::new("replay_gate_sole_approver");
        let recorder = fixture.manifests[0].recorder.clone();
        fixture.manifests[0].reviewer = recorder.clone();
        fixture.manifests[0].waivers = vec![waiver("§7.5.3", &recorder, &recorder)];
        fixture.approvers = Approvers(vec![recorder.clone()]);
        assert!(fixture.run().is_empty());
        fixture.approvers = Approvers(vec!["someone else".to_owned()]);
        assert_eq!(
            rules(&fixture.run()),
            [
                ReplayRule::RecorderIsReviewer,
                ReplayRule::WaiverApproverIsProposer
            ]
        );
    }

    #[test]
    fn actual_sample_count_below_n_min_fails() {
        let mut fixture = Fixture::new("replay_gate_floor");
        fixture.floor = resolved(2);
        fixture.results.samples = vec![result("a", "x/chat/non_stream", true, &[])];
        assert_eq!(rules(&fixture.run()), [ReplayRule::BelowNMin]);
        fixture
            .results
            .samples
            .push(result("b", "x/chat/non_stream", true, &[]));
        assert!(fixture.run().is_empty());
    }

    #[test]
    fn an_undefined_floor_fails_closed() {
        let mut fixture = Fixture::new("replay_gate_undefined_floor");
        fixture.floor.open = vec![OpenInput::Meters];
        assert_eq!(rules(&fixture.run()), [ReplayRule::NMinUnresolved]);
    }

    #[test]
    fn unmatched_outbound_request_fails() {
        let mut fixture = Fixture::new("replay_gate_f2");
        fixture.results.samples = vec![result(
            "a",
            "x/chat/non_stream",
            false,
            &["F2: unmatched POST /v1/chat"],
        )];
        let found = rules(&fixture.run());
        assert!(found.contains(&ReplayRule::UnmatchedOutbound));
        assert!(found.contains(&ReplayRule::SampleFailed));
    }

    #[test]
    fn rehearsal_with_an_invalid_source_tip_fails() {
        let mut fixture = Fixture::new("replay_gate_rehearsal");
        assert!(fixture.run().is_empty());
        fixture.tip = "0000000000000000000000000000000000000000".to_owned();
        assert_eq!(rules(&fixture.run()), [ReplayRule::RehearsalTipInvalid]);
    }

    #[test]
    fn a_cell_below_its_minimum_fails_and_a_missing_cell_is_named() {
        let mut fixture = Fixture::new("replay_gate_cells");
        fixture.floor.pairs = vec![
            ("openai".to_owned(), "chat".to_owned(), 10),
            ("acme".to_owned(), "emb".to_owned(), 3),
        ];
        fixture.results.samples = (0..9)
            .map(|n| result(&format!("s{n}"), "openai/chat/non_stream", true, &[]))
            .collect();
        let found = fixture.run();
        assert_eq!(
            rules(&found),
            [ReplayRule::CellBelowMinimum, ReplayRule::CellMissing]
        );
    }

    #[test]
    fn empty_fixtures_directory_reports_every_cell_missing() {
        let fixtures = empty_fixtures("replay_gate_empty");
        let a1 = a1();
        let floor = n_min(&design(), &a1, &catalog(), &crates(), &fixtures).unwrap();
        assert!(!floor.pairs.is_empty());
        let mut fixture = Fixture::new("replay_gate_empty_check");
        fixture.manifests = load_manifests(&fixtures).unwrap();
        assert!(fixture.manifests.is_empty());
        fixture.a1 = a1;
        fixture.floor = floor;
        let missing = fixture
            .run()
            .iter()
            .filter(|finding| finding.rule == ReplayRule::CellMissing)
            .count();
        assert_eq!(missing, fixture.floor.pairs.len());
    }

    #[test]
    fn manifests_are_found_at_the_adr_036_location() {
        let manifest = place("replay_gate_found", MANIFEST);
        // `dist_dir` starts a case from nothing, so the root is read off the placed file.
        let root = manifest.ancestors().nth(4).unwrap().to_path_buf();
        assert!(root.ends_with("tests/test_suite/fixtures/replay"));
        let found = load_manifests(&root).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].batch_id, "b1");
    }

    fn write(case: &str, name: &str, body: &str) -> PathBuf {
        let path: PathBuf = dist_dir(case).unwrap().join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn results_and_rehearsal_records_are_parsed_and_unknown_fields_are_refused() {
        let ok = write(
            "replay_gate_results",
            "replay_results.json",
            r#"[{"id":"s1","cell":"openai/chat/non_stream","pass":true},{"id":"s2","cell":"openai/chat/stream","pass":false,"mismatches":["F6 usage"]}]"#,
        );
        let results = load_results(&ok).unwrap();
        assert_eq!(results.samples.len(), 2);
        assert_eq!(results.samples[1].mismatches, ["F6 usage"]);
        let bad = write(
            "replay_gate_results_bad",
            "replay_results.json",
            r#"[{"id":"s1","cell":"a/b/c","pass":true,"extra":1}]"#,
        );
        assert!(load_results(&bad).is_err());
        let rehearsal = write(
            "replay_gate_rehearsal_file",
            "rehearsal.toml",
            "source_tip = \"abc\"\nenvironment = \"staging\"\ndate = \"2026-11-20\"\n[[families]]\nfamily = \"files\"\nprovider = \"openai\"\nlifecycle_steps = [\"create\", \"delete\"]\ntest_ids = [\"t1\"]\n",
        );
        let loaded = load_rehearsal(&rehearsal).unwrap();
        assert_eq!(loaded.source_tip, "abc");
        assert_eq!(loaded.families.len(), 1);
        let unknown = write(
            "replay_gate_rehearsal_bad",
            "rehearsal.toml",
            "source_tip = \"a\"\nenvironment = \"e\"\ndate = \"2026-11-20\"\nsurprise = 1\n",
        );
        assert!(load_rehearsal(&unknown).is_err());
    }
}

mod derivation {
    use std::path::{Path, PathBuf};

    use ::xtask::parity::rows::{Row, RowId, RowStatus, extract_a1_a2};
    use ::xtask::replay_gate::{NMin, OpenInput, n_min};
    use litellm_test_suite::{dist_dir, workspace_root};

    const DESIGN: &str = "docs/superpowers/specs/2026-10-31-rust-rewrite-design.md";

    fn design() -> String {
        std::fs::read_to_string(workspace_root().join(DESIGN)).unwrap()
    }

    fn provider_row(provider: &str, endpoints: &[&str]) -> Row {
        Row {
            id: RowId(format!("A1:{provider}")),
            status: (RowStatus::InProgress, None),
            reason_cell: None,
            enterprise: false,
            credentials_ready: Some(false),
            marker: false,
            endpoints: endpoints.iter().map(|e| (*e).to_owned()).collect(),
        }
    }

    fn workdir(case: &str) -> PathBuf {
        dist_dir(case).unwrap().join("work")
    }

    fn write(path: &Path, body: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    fn term(floor: &NMin, name: &str) -> u64 {
        floor.terms.iter().find(|(n, _)| *n == name).unwrap().1
    }

    /// Two priced chat meters (a batch variant, a tier and a zero price must not count) and one
    /// embedding meter for provider `acme`.
    const CATALOG: &str = r#"{
        "acme-chat": {"litellm_provider":"acme","mode":"chat","input_cost_per_token":1e-6,
            "output_cost_per_token":2e-6,"input_cost_per_token_batches":5e-7,
            "input_cost_per_token_above_200k_tokens":3e-6,"cache_read_input_token_cost":0.0},
        "acme-embed": {"litellm_provider":"acme","mode":"embedding","input_cost_per_token":1e-7}
    }"#;

    fn run_cells(case: &str, endpoints: &[&str], spec: Option<&str>) -> NMin {
        let dir = workdir(case);
        write(&dir.join("catalog.json"), CATALOG);
        let crates = dir.join("crates");
        std::fs::create_dir_all(&crates).unwrap();
        if let Some(spec) = spec {
            write(&crates.join("infra-providers-x/specs/acme.toml"), spec);
        }
        let fixtures = dir.join("fixtures");
        std::fs::create_dir_all(&fixtures).unwrap();
        n_min(
            &design(),
            &[provider_row("acme", endpoints)],
            &dir.join("catalog.json"),
            &crates,
            &fixtures,
        )
        .unwrap()
    }

    #[test]
    fn family_facts_follow_design_table_a() {
        let floor = run_cells("derive_families", &["chat", "emb", "ct"], None);
        // chat has both modes at 3, emb and ct one mode each.
        assert_eq!(term(&floor, "success"), 6 + 3 + 3);
        assert_eq!(term(&floor, "stream_truncation"), 2);
        // chat has the input and output meters, emb one, ct is not billed.
        assert_eq!(term(&floor, "meter_coverage"), 2 + 1);
        // chat and emb are token-metered, ct is not.
        assert_eq!(term(&floor, "context_window_errors"), 2);
        assert_eq!(term(&floor, "required_errors"), 9);
        assert!(floor.open.is_empty(), "{:?}", floor.unresolved);
        assert!(floor.floor().is_some());
    }

    #[test]
    fn a_spec_that_declares_no_stream_removes_the_stream_mode() {
        let spec = "id = \"acme\"\n[protocols.chat]\nstream = false\n";
        let floor = run_cells("derive_spec_no_stream", &["chat"], Some(spec));
        assert_eq!(term(&floor, "success"), 3);
        assert_eq!(term(&floor, "stream_truncation"), 0);
        let streaming = "id = \"acme\"\n[protocols.chat]\nstream = true\n";
        let floor = run_cells("derive_spec_stream", &["chat"], Some(streaming));
        assert_eq!(term(&floor, "success"), 6);
        assert_eq!(term(&floor, "stream_truncation"), 2);
    }

    #[test]
    fn a_family_without_catalog_prices_leaves_the_meter_input_unresolved() {
        let floor = run_cells("derive_no_prices", &["rerank"], None);
        assert_eq!(floor.floor(), None);
        assert!(
            floor
                .unresolved
                .iter()
                .any(|u| u.starts_with("acme/rerank: priced meters"))
        );
    }

    #[test]
    fn gateway_error_rows_are_the_design_6_5_rows_a_call_can_hit() {
        let design = design();
        let table: Vec<&str> = design
            .lines()
            .skip_while(|line| !line.starts_with("### 6.5 "))
            .skip_while(|line| !line.starts_with('|'))
            .take_while(|line| line.starts_with('|'))
            .skip(2)
            .collect();
        let excluded = table
            .iter()
            .filter(|line| {
                let name = line.trim_start_matches('|').trim();
                name.starts_with("IdempotencyMismatch") || name.starts_with("Upstream")
            })
            .count();
        assert_eq!(excluded, 2);
        let floor = run_cells("derive_error_rows", &["chat"], None);
        assert_eq!(
            term(&floor, "gateway_errors"),
            2 * (table.len() - excluded) as u64
        );
    }

    #[test]
    fn the_real_repository_resolves_modes_token_metering_and_error_rows() {
        let root = workspace_root();
        let design = design();
        let a1 = extract_a1_a2(&design).unwrap().rows;
        let fixtures = dist_dir("derive_real").unwrap().join("fixtures");
        std::fs::create_dir_all(&fixtures).unwrap();
        let floor = n_min(
            &design,
            &a1,
            &root.join("crates/infra-catalog/data/model_prices_and_context_window.json"),
            &root.join("crates"),
            &fixtures,
        )
        .unwrap();
        assert!(!floor.open.contains(&OpenInput::StreamModes));
        assert!(!floor.open.contains(&OpenInput::TokenMeteredFamilies));
        assert!(!floor.open.contains(&OpenInput::GatewayErrorRows));
        assert!(floor.pairs.iter().all(|(_, _, minimum)| *minimum >= 3));
    }
}

mod rehearsal {
    use std::collections::{BTreeMap, BTreeSet};

    use ::xtask::parity::results::{Run, TestOutcome};
    use ::xtask::parity::rows::{Row, RowId, RowStatus};
    use ::xtask::replay_gate::{
        Rehearsal, RehearsalFamily, ReplayRule, check_rehearsal, required_rehearsal_pairs,
    };

    fn row(provider: &str, endpoints: &[&str], status: RowStatus) -> Row {
        Row {
            id: RowId(format!("A1:{provider}")),
            status: (status, None),
            reason_cell: None,
            enterprise: false,
            credentials_ready: Some(false),
            marker: false,
            endpoints: endpoints.iter().map(|e| (*e).to_owned()).collect(),
        }
    }

    fn pair(family: &str, provider: &str) -> BTreeSet<(String, String)> {
        BTreeSet::from([(family.to_owned(), provider.to_owned())])
    }

    fn record(steps: &[&str], tests: &[&str]) -> Rehearsal {
        Rehearsal {
            source_tip: "abc".to_owned(),
            environment: "staging".to_owned(),
            date: jiff::civil::date(2026, 11, 20),
            families: vec![RehearsalFamily {
                family: "files".to_owned(),
                provider: "openai".to_owned(),
                lifecycle_steps: steps.iter().map(|s| (*s).to_owned()).collect(),
                test_ids: tests.iter().map(|t| (*t).to_owned()).collect(),
            }],
        }
    }

    fn run(outcome: TestOutcome) -> Run {
        Run {
            listed: BTreeSet::new(),
            outcomes: BTreeMap::from([("e2e::files".to_owned(), outcome)]),
            skipped: Vec::new(),
        }
    }

    const FULL: [&str; 7] = ["create", "use", "query", "poll", "cancel", "expire", "x"];

    #[test]
    fn required_pairs_are_the_stateful_native_endpoints_of_applicable_rows() {
        let rows = vec![
            row("openai", &["chat", "files", "batch"], RowStatus::InProgress),
            row("gone", &["files"], RowStatus::NotApplicable),
            row("acme", &["chat"], RowStatus::InProgress),
        ];
        let pairs = required_rehearsal_pairs(&rows);
        assert_eq!(
            pairs,
            BTreeSet::from([
                ("files".to_owned(), "openai".to_owned()),
                ("batch".to_owned(), "openai".to_owned()),
            ])
        );
    }

    #[test]
    fn rehearsal_with_a_missing_lifecycle_step_fails() {
        let complete = record(&FULL, &["e2e::files"]);
        assert!(
            check_rehearsal(
                &complete,
                &pair("files", "openai"),
                Some(&run(TestOutcome::Ok))
            )
            .is_empty()
        );
        let no_cancel = record(
            &["create", "use", "query", "poll", "expire"],
            &["e2e::files"],
        );
        let findings = check_rehearsal(
            &no_cancel,
            &pair("files", "openai"),
            Some(&run(TestOutcome::Ok)),
        );
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule, ReplayRule::RehearsalStepMissing);
    }

    #[test]
    fn rehearsal_for_a_family_without_a_provider_pair_is_incomplete() {
        let complete = record(&FULL, &["e2e::files"]);
        let findings = check_rehearsal(
            &complete,
            &pair("files", "azure"),
            Some(&run(TestOutcome::Ok)),
        );
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule, ReplayRule::RehearsalPairMissing);
        assert_eq!(findings[0].subject, "files/azure");
    }

    #[test]
    fn rehearsal_test_ids_must_be_ok_in_the_record_mode_run() {
        let complete = record(&FULL, &["e2e::files"]);
        for failing in [
            Some(run(TestOutcome::Failed)),
            Some(run(TestOutcome::Ignored)),
            None,
        ] {
            let findings = check_rehearsal(&complete, &pair("files", "openai"), failing.as_ref());
            assert_eq!(findings.len(), 1);
            assert_eq!(findings[0].rule, ReplayRule::RehearsalTestNotOk);
        }
    }
}
