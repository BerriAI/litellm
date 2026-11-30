use std::path::PathBuf;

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

mod gate {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use ::xtask::parity::rows::{Row, RowId, RowStatus, extract_a1_a2};
    use ::xtask::replay_gate::manifest::{Manifest, WaiverRecord, load};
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
        assert_eq!(get("bridges"), 88 + 2 * 2 * 18);
        assert_eq!(get("routing"), 12);
        assert_eq!(
            terms.iter().map(|(_, count)| count).sum::<u64>(),
            23 + 2 + 2 + 6 + 2 + 3 + 8 + 160 + 12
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
            assert_eq!(
                *minimum,
                if samples.contains(provider.as_str()) {
                    10
                } else {
                    3
                },
                "{provider}"
            );
        }
        let region: Vec<&str> = design
            .lines()
            .skip_while(|line| !line.starts_with("#### 7.5.3 "))
            .skip(1)
            .take_while(|line| !line.starts_with("#### 7.5.4 "))
            .filter(|line| line.starts_with('|'))
            .collect();
        let bridges = floor.terms.iter().find(|(n, _)| *n == "bridges").unwrap().1;
        assert_eq!(bridges, region.len() as u64 - 20 + 144);
        assert_eq!(
            floor
                .terms
                .iter()
                .find(|(n, _)| *n == "tier_coverage")
                .unwrap()
                .1,
            0
        );
        assert_eq!(floor.floor(), None);
        assert_eq!(floor.open.len(), 4);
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
        let floor = n_min(&design(), &a1(), &catalog(), &fixtures).unwrap();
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
        let floor = n_min(&design(), &a1, &catalog(), &fixtures).unwrap();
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
        place("replay_gate_found", MANIFEST);
        let root = dist_dir("replay_gate_found")
            .unwrap()
            .join("tests/test_suite/fixtures/replay");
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
