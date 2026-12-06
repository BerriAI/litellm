use ::xtask::gates::calibration::{Attestation, Calibration, ENVELOPE, Primitive};
use ::xtask::gates::ceilings::{
    G5_MIN_PER_INSTANCE_MINUTE, Quantile, Shape, g1_ceiling_ms, g2_ceiling_ms, g3_bounds_ms,
    g4_ceiling_ms, g5_model_per_minute,
};
use litellm_test_suite::dist_dir;

use crate::bench::{ATTESTATION, ENVELOPE as ENVELOPE_FILE};

fn write(case: &str, name: &str, text: &str) -> std::path::PathBuf {
    let path = dist_dir(case).unwrap().join(name);
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn calibration_round_trips_the_bench_smoke_file() {
    let path = write(
        "gates_calibration_roundtrip",
        "calibration.toml",
        ENVELOPE_FILE,
    );
    let loaded = Calibration::load(&path).unwrap();
    assert_eq!(loaded, ENVELOPE);

    let rewritten = write(
        "gates_calibration_roundtrip_again",
        "calibration.toml",
        &toml::to_string(&loaded).unwrap(),
    );
    assert_eq!(Calibration::load(&rewritten).unwrap(), loaded);
}

#[test]
fn theta_max_at_the_envelope_is_200_rps() {
    assert!((ENVELOPE.theta_max_rps() - 200.0).abs() < 1e-9);
    assert!((ENVELOPE.h_adm_ms() - 2.3).abs() < 1e-9);
    assert!((ENVELOPE.h_set_ms() - 2.7).abs() < 1e-9);
}

#[test]
fn incomplete_attestation_is_rejected() {
    let complete = write(
        "gates_attestation_complete",
        "attestation.toml",
        ATTESTATION,
    );
    Attestation::load(&complete).unwrap();

    let incomplete =
        ATTESTATION.replace("synchronous_standby_names = \"FIRST 1 (standby1)\"\n", "");
    assert_ne!(incomplete, ATTESTATION);
    let path = write(
        "gates_attestation_incomplete",
        "attestation.toml",
        &incomplete,
    );
    let err = Attestation::load(&path).unwrap_err().to_string();
    assert!(err.contains("synchronous_standby_names"), "{err}");
}

#[test]
fn attestation_with_an_unknown_field_is_rejected() {
    let extra = format!("{ATTESTATION}\nsurprise = 1\n");
    let path = write(
        "gates_attestation_unknown_field",
        "attestation.toml",
        &extra,
    );
    assert!(Attestation::load(&path).is_err());
}

#[test]
fn calibration_outside_the_envelope_is_detected_at_either_percentile() {
    assert!(ENVELOPE.within_envelope());
    let slower_median = Calibration {
        commit: Primitive {
            p50_ms: 1.6,
            ..ENVELOPE.commit
        },
        ..ENVELOPE
    };
    let slower_tail = Calibration {
        net: Primitive {
            p99_ms: 0.9,
            ..ENVELOPE.net
        },
        ..ENVELOPE
    };
    assert!(!slower_median.within_envelope());
    assert!(!slower_tail.within_envelope());
}

#[test]
fn calibration_with_p99_below_p50_or_non_positive_values_is_rejected() {
    let with = |commit: &str| ENVELOPE_FILE.replace("p50_ms = 1.50\np99_ms = 4.00", commit);
    assert_ne!(with("p50_ms = 1.50\np99_ms = 1.00"), ENVELOPE_FILE);
    for (case, bad) in [
        (
            "gates_calibration_tail_below_median",
            "p50_ms = 1.50\np99_ms = 1.00",
        ),
        (
            "gates_calibration_zero_median",
            "p50_ms = 0.0\np99_ms = 1.00",
        ),
    ] {
        let path = write(case, "calibration.toml", &with(bad));
        assert!(Calibration::load(&path).is_err(), "{case}");
    }
}

const SHAPES: [Shape; 6] = [
    Shape::CallNonStream,
    Shape::CallStream,
    Shape::AsyncJobCreate,
    Shape::ResourceCreate,
    Shape::BackgroundCreate,
    Shape::PollOrResourceGet,
];

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

fn scaled(c: &Calibration, factor: f64) -> Calibration {
    let scale = |p: Primitive| Primitive {
        p50_ms: p.p50_ms * factor,
        p99_ms: p.p99_ms * factor,
    };
    Calibration {
        net: scale(c.net),
        redis: scale(c.redis),
        statement: scale(c.statement),
        commit: scale(c.commit),
    }
}

#[test]
fn g1_ceilings_at_the_envelope_match_adr_007() {
    let expected = [
        (Shape::CallNonStream, 11.8, 36.2),
        (Shape::CallStream, 11.55, 35.4),
        (Shape::AsyncJobCreate, 11.0, 33.8),
        (Shape::ResourceCreate, 6.7, 21.4),
        (Shape::BackgroundCreate, 5.75, 19.0),
        (Shape::PollOrResourceGet, 1.95, 8.0),
    ];
    for (shape, p50, p99) in expected {
        close(g1_ceiling_ms(shape, Quantile::P50, &ENVELOPE), p50);
        close(g1_ceiling_ms(shape, Quantile::P99, &ENVELOPE), p99);
    }
}

#[test]
fn g2_ceiling_at_the_envelope_is_7_45_and_23_2() {
    close(g2_ceiling_ms(Quantile::P50, &ENVELOPE), 7.45);
    close(g2_ceiling_ms(Quantile::P99, &ENVELOPE), 23.2);
}

#[test]
fn g3_bounds_at_the_envelope_are_21_8_and_76_2_for_non_stream() {
    let (p50, p99) = g3_bounds_ms(Shape::CallNonStream, &ENVELOPE).unwrap();
    close(p50, 21.8);
    close(p99, 76.2);
    assert!(g3_bounds_ms(Shape::CallStream, &ENVELOPE).is_some());
    for shape in [
        Shape::AsyncJobCreate,
        Shape::ResourceCreate,
        Shape::BackgroundCreate,
        Shape::PollOrResourceGet,
    ] {
        assert!(g3_bounds_ms(shape, &ENVELOPE).is_none());
    }
}

#[test]
fn g3_q99_bound_uses_h_at_p50() {
    let tail_heavy = Calibration {
        statement: Primitive {
            p99_ms: 3.0,
            ..ENVELOPE.statement
        },
        commit: Primitive {
            p99_ms: 9.0,
            ..ENVELOPE.commit
        },
        ..ENVELOPE
    };
    let (_, p99) = g3_bounds_ms(Shape::CallNonStream, &tail_heavy).unwrap();
    let h = ENVELOPE.h_adm_ms() + ENVELOPE.h_set_ms();
    close(
        p99 - g1_ceiling_ms(Shape::CallNonStream, Quantile::P99, &tail_heavy),
        8.0 * h,
    );
    let (p50, _) = g3_bounds_ms(Shape::CallNonStream, &tail_heavy).unwrap();
    close(p50, 21.8);
}

#[test]
fn g4_ceiling_at_the_envelope_is_5_8_and_17_0() {
    close(g4_ceiling_ms(Quantile::P50, &ENVELOPE), 5.8);
    close(g4_ceiling_ms(Quantile::P99, &ENVELOPE), 17.0);
}

#[test]
fn g5_model_is_about_37_500_per_minute_at_the_envelope() {
    let model = g5_model_per_minute(&ENVELOPE);
    assert!((model - 37_500.0).abs() < 100.0, "{model}");
    assert!(model > G5_MIN_PER_INSTANCE_MINUTE as f64);
}

#[test]
fn faster_environment_tightens_every_ceiling() {
    let faster = scaled(&ENVELOPE, 0.5);
    for shape in SHAPES {
        for q in [Quantile::P50, Quantile::P99] {
            assert!(g1_ceiling_ms(shape, q, &faster) < g1_ceiling_ms(shape, q, &ENVELOPE));
        }
    }
    for q in [Quantile::P50, Quantile::P99] {
        assert!(g2_ceiling_ms(q, &faster) < g2_ceiling_ms(q, &ENVELOPE));
        assert!(g4_ceiling_ms(q, &faster) < g4_ceiling_ms(q, &ENVELOPE));
    }
    let (fast50, fast99) = g3_bounds_ms(Shape::CallNonStream, &faster).unwrap();
    let (slow50, slow99) = g3_bounds_ms(Shape::CallNonStream, &ENVELOPE).unwrap();
    assert!(fast50 < slow50 && fast99 < slow99);
    assert!(g5_model_per_minute(&faster) > g5_model_per_minute(&ENVELOPE));
}

mod verdict_support {
    use ::xtask::gates::calibration::{Attestation, Calibration, ENVELOPE};
    use ::xtask::gates::ceilings::{Quantile, Shape, g1_ceiling_ms};
    use ::xtask::gates::verdict::{Measurement, RunInput, ShapeLatency, Traffic, VerdictInputs};

    use crate::bench::ATTESTATION;

    pub fn attestation() -> Attestation {
        toml::from_str(ATTESTATION).unwrap()
    }

    pub fn traffic(
        requests: u64,
        failed_requests: u64,
        dropped_iterations: u64,
    ) -> Option<Traffic> {
        Some(Traffic {
            requests,
            failed_requests,
            dropped_iterations,
        })
    }

    pub fn g1_within(factor: f64) -> Measurement {
        let shapes = [
            Shape::CallNonStream,
            Shape::CallStream,
            Shape::AsyncJobCreate,
            Shape::ResourceCreate,
            Shape::BackgroundCreate,
            Shape::PollOrResourceGet,
        ]
        .into_iter()
        .map(|shape| ShapeLatency {
            shape,
            p50_ms: g1_ceiling_ms(shape, Quantile::P50, &ENVELOPE) * factor,
            p99_ms: g1_ceiling_ms(shape, Quantile::P99, &ENVELOPE) * factor,
        })
        .collect();
        Measurement::G1 { shapes }
    }

    pub fn g4(p50_ms: f64, p99_ms: f64) -> Measurement {
        Measurement::G4 { p50_ms, p99_ms }
    }

    pub fn g3(
        completed_rps: f64,
        hot_p50_ms: f64,
        hot_p99_ms: f64,
        theta_hot_rps: f64,
    ) -> Measurement {
        Measurement::G3 {
            completed_rps,
            hot_p50_ms,
            hot_p99_ms,
            theta_hot_rps,
        }
    }

    pub fn all_gates_passing() -> Vec<Measurement> {
        vec![
            g1_within(0.5),
            Measurement::G2 {
                added_p50_ms: 1.0,
                added_p99_ms: 5.0,
            },
            g3(150.0, 10.0, 40.0, 190.0),
            g4(2.0, 8.0),
            Measurement::G5 {
                min_bucket_jobs_per_instance_minute: 20_000.0,
            },
            Measurement::G6a {
                p50_ms: 20.0,
                p99_ms: 80.0,
            },
            Measurement::G6b {
                events_per_s: 60_000.0,
            },
            Measurement::G6c {
                p50_ms: 100.0,
                p99_ms: 400.0,
            },
            Measurement::G7 {
                max_rss_bytes: 90_000_000,
            },
            Measurement::G8 { max_startup_s: 1.0 },
            Measurement::G9 {
                uncertain: 0,
                stale_non_terminal: 0,
            },
        ]
    }

    pub fn run(measurements: Vec<Measurement>) -> RunInput {
        RunInput {
            calibration_before: ENVELOPE,
            calibration_after: ENVELOPE,
            traffic: traffic(100_000, 0, 0),
            measurements,
        }
    }

    pub fn inputs(runs: Vec<RunInput>) -> VerdictInputs {
        VerdictInputs {
            source_tip: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            k6_version: "k6 v0.0.0 (test)".to_owned(),
            attestation: Some(attestation()),
            runs,
        }
    }

    pub fn three(measurements: impl Fn() -> Vec<Measurement>) -> Vec<RunInput> {
        (0..3).map(|_| run(measurements())).collect()
    }

    pub fn slower(base: &Calibration, commit_p99_ms: f64) -> Calibration {
        let mut slower = *base;
        slower.commit.p99_ms = commit_p99_ms;
        slower
    }
}

use ::xtask::gates::verdict::{Advice, Conclusion, Environment, Measurement, evaluate};
use verdict_support::{all_gates_passing, g1_within, g3, g4, inputs, run, slower, three, traffic};

#[test]
fn outside_envelope_yields_no_verdict() {
    let mut runs = three(|| vec![g4(2.0, 8.0)]);
    runs[1].calibration_after = slower(&ENVELOPE, 4.5);
    let verdict = evaluate(&inputs(runs)).unwrap();
    let gate = verdict.gate("g4").unwrap();
    assert_eq!(gate.environment, Environment::NonConforming);
    assert_eq!(gate.conclusion, Conclusion::NoVerdict);

    let mut failing = three(|| vec![g4(2.0, 999.0)]);
    failing[0].calibration_before = slower(&ENVELOPE, 4.5);
    let verdict = evaluate(&inputs(failing)).unwrap();
    assert_eq!(
        verdict.gate("g4").unwrap().conclusion,
        Conclusion::NoVerdict
    );

    let mut unattested = inputs(three(|| vec![g4(2.0, 8.0)]));
    unattested.attestation = None;
    let verdict = evaluate(&unattested).unwrap();
    assert_eq!(
        verdict.gate("g4").unwrap().conclusion,
        Conclusion::NoVerdict
    );
}

#[test]
fn calibration_inside_the_envelope_is_never_declared_invalid_afterwards() {
    let verdict = evaluate(&inputs(three(|| vec![g4(2.0, 999.0)]))).unwrap();
    let gate = verdict.gate("g4").unwrap();
    assert_eq!(gate.environment, Environment::Conforming);
    assert_eq!(gate.conclusion, Conclusion::Fail);
}

#[test]
fn one_failing_run_of_three_fails_the_gate() {
    let mut runs = three(|| vec![g4(2.0, 8.0)]);
    runs[1] = run(vec![g4(2.0, 17.5)]);
    let verdict = evaluate(&inputs(runs)).unwrap();
    let gate = verdict.gate("g4").unwrap();
    assert_eq!(gate.conclusion, Conclusion::Fail);
    assert_eq!(gate.runs.iter().filter(|r| r.passed).count(), 2);

    let all = evaluate(&inputs(three(|| vec![g4(2.0, 16.9)]))).unwrap();
    assert_eq!(all.gate("g4").unwrap().conclusion, Conclusion::Pass);

    let two = evaluate(&inputs(vec![
        run(vec![g4(2.0, 8.0)]),
        run(vec![g4(2.0, 8.0)]),
    ]))
    .unwrap();
    assert_eq!(two.gate("g4").unwrap().conclusion, Conclusion::NoVerdict);
}

#[test]
fn dropped_iterations_fail_the_run() {
    let mut runs = three(|| vec![g4(2.0, 8.0)]);
    runs[2].traffic = traffic(100_000, 0, 1);
    let verdict = evaluate(&inputs(runs)).unwrap();
    assert_eq!(verdict.gate("g4").unwrap().conclusion, Conclusion::Fail);
}

#[test]
fn error_ratio_above_one_in_ten_thousand_fails_the_run_and_exactly_that_passes() {
    let with = |failed: u64| {
        let mut runs = three(|| vec![g4(2.0, 8.0)]);
        runs[0].traffic = traffic(10_000, failed, 0);
        evaluate(&inputs(runs))
            .unwrap()
            .gate("g4")
            .unwrap()
            .conclusion
    };
    assert_eq!(with(1), Conclusion::Pass);
    assert_eq!(with(2), Conclusion::Fail);
}

#[test]
fn a_run_with_no_request_counters_or_no_requests_fails_for_request_driven_gates() {
    let mut missing = three(|| vec![g4(2.0, 8.0)]);
    missing[0].traffic = None;
    assert_eq!(
        evaluate(&inputs(missing))
            .unwrap()
            .gate("g4")
            .unwrap()
            .conclusion,
        Conclusion::Fail
    );
    let mut empty = three(|| vec![g4(2.0, 8.0)]);
    empty[0].traffic = traffic(0, 0, 0);
    assert_eq!(
        evaluate(&inputs(empty))
            .unwrap()
            .gate("g4")
            .unwrap()
            .conclusion,
        Conclusion::Fail
    );
}

#[test]
fn an_infinite_latency_fails_the_run() {
    let verdict = evaluate(&inputs(three(|| vec![g4(2.0, f64::INFINITY)]))).unwrap();
    assert_eq!(verdict.gate("g4").unwrap().conclusion, Conclusion::Fail);
}

#[test]
fn a_g1_run_missing_a_shape_fails() {
    let mut measurement = g1_within(0.5);
    if let Measurement::G1 { shapes } = &mut measurement {
        shapes.pop();
    }
    let verdict = evaluate(&inputs(three(|| vec![measurement.clone()]))).unwrap();
    assert_eq!(verdict.gate("g1").unwrap().conclusion, Conclusion::Fail);
}

#[test]
fn g3_failure_with_efficiency_below_0_7_says_fix_the_implementation() {
    let verdict = evaluate(&inputs(three(|| vec![g3(120.0, 10.0, 40.0, 100.0)]))).unwrap();
    let gate = verdict.gate("g3").unwrap();
    assert_eq!(gate.conclusion, Conclusion::Fail);
    assert_eq!(gate.advice, Some(Advice::FixImplementation));
    let efficiency = gate.runs[0].efficiency.unwrap();
    assert!((efficiency - 0.5).abs() < 1e-9, "{efficiency}");
}

#[test]
fn g3_failure_with_efficiency_at_or_above_0_7_says_sharding_review() {
    let verdict = evaluate(&inputs(three(|| vec![g3(120.0, 10.0, 40.0, 150.0)]))).unwrap();
    let gate = verdict.gate("g3").unwrap();
    assert_eq!(gate.conclusion, Conclusion::Fail);
    assert_eq!(gate.advice, Some(Advice::ShardingReview));
}

#[test]
fn a_passing_g3_carries_theta_hot_and_efficiency_but_no_advice() {
    let verdict = evaluate(&inputs(three(|| vec![g3(150.0, 10.0, 40.0, 190.0)]))).unwrap();
    let gate = verdict.gate("g3").unwrap();
    assert_eq!(gate.conclusion, Conclusion::Pass);
    assert_eq!(gate.advice, None);
    assert_eq!(gate.runs[0].theta_hot_rps, Some(190.0));
}

#[test]
fn g6_requires_all_three_of_a_b_c() {
    let a = || Measurement::G6a {
        p50_ms: 20.0,
        p99_ms: 80.0,
    };
    let b = || Measurement::G6b {
        events_per_s: 60_000.0,
    };
    let c = |p99_ms: f64| Measurement::G6c {
        p50_ms: 100.0,
        p99_ms,
    };

    let partial = evaluate(&inputs(three(|| vec![a(), b()]))).unwrap();
    assert_eq!(partial.gate("g6a").unwrap().conclusion, Conclusion::Pass);
    assert_eq!(partial.gate("g6b").unwrap().conclusion, Conclusion::Pass);
    assert_eq!(
        partial.gate("g6").unwrap().conclusion,
        Conclusion::NoVerdict
    );

    let complete = evaluate(&inputs(three(|| vec![a(), b(), c(400.0)]))).unwrap();
    assert_eq!(complete.gate("g6").unwrap().conclusion, Conclusion::Pass);

    let slow_lag = evaluate(&inputs(three(|| vec![a(), b(), c(1_500.0)]))).unwrap();
    assert_eq!(slow_lag.gate("g6c").unwrap().conclusion, Conclusion::Fail);
    assert_eq!(slow_lag.gate("g6").unwrap().conclusion, Conclusion::Fail);
}

#[test]
fn every_gate_is_present_and_missing_ones_have_no_verdict() {
    let verdict = evaluate(&inputs(three(|| vec![g4(2.0, 8.0)]))).unwrap();
    let names: Vec<&str> = verdict.gates.iter().map(|g| g.gate.as_str()).collect();
    assert_eq!(
        names,
        [
            "g1", "g2", "g3", "g4", "g5", "g6a", "g6b", "g6c", "g6", "g7", "g8", "g9"
        ]
    );
    assert!(!verdict.all_pass());
    assert_eq!(
        verdict.gate("g7").unwrap().conclusion,
        Conclusion::NoVerdict
    );
}

#[test]
fn a_verdict_missing_a_gate_or_with_no_gates_does_not_pass() {
    let complete = evaluate(&inputs(three(all_gates_passing))).unwrap();
    assert!(
        complete.gate_set_problems().is_empty(),
        "{:?}",
        complete.gates
    );
    assert!(complete.all_pass());
    let mut missing = complete.clone();
    missing.gates.retain(|gate| gate.gate != "g7");
    assert!(
        missing
            .gates
            .iter()
            .all(|gate| gate.conclusion == Conclusion::Pass)
    );
    assert!(!missing.all_pass());
    assert_eq!(missing.gate_set_problems(), ["missing gate `g7`"]);
    let mut empty = complete;
    empty.gates.clear();
    assert!(!empty.all_pass());
    assert_eq!(empty.gate_set_problems().len(), 12);
}

#[test]
fn a_verdict_with_a_duplicate_or_unknown_gate_does_not_pass() {
    let complete = evaluate(&inputs(three(all_gates_passing))).unwrap();
    let mut duplicate = complete.clone();
    duplicate.gates.push(complete.gates[0].clone());
    assert!(!duplicate.all_pass());
    assert_eq!(duplicate.gate_set_problems(), ["duplicate gate `g1`"]);
    let mut unknown = complete.clone();
    let mut extra = complete.gates[0].clone();
    extra.gate = "g10".to_owned();
    unknown.gates.push(extra);
    assert!(!unknown.all_pass());
    assert_eq!(unknown.gate_set_problems(), ["unknown gate `g10`"]);
}

#[test]
fn the_bench_stage_refuses_an_incomplete_verdict_in_cutover_and_reports_it_in_rc() {
    use ::xtask::parity::gate::Profile;
    use ::xtask::release::{Context, Stage, bench_verdicts_stage};

    let root = dist_dir("bench_stage_incomplete_verdict").unwrap();
    let dir = root.join("docs/bench/results/2026-12-06");
    std::fs::create_dir_all(&dir).unwrap();
    let mut verdict = evaluate(&inputs(three(all_gates_passing))).unwrap();
    assert!(verdict.attestation.is_some());
    verdict.gates.retain(|gate| gate.gate != "g9");
    std::fs::write(dir.join("verdict.toml"), verdict.to_toml().unwrap()).unwrap();
    for (profile, ok) in [(Profile::Cutover, false), (Profile::Rc, true)] {
        let ctx = Context {
            root: root.clone(),
            profile,
            out: std::path::PathBuf::from("dist/release"),
            runs: Vec::new(),
            rc_report: None,
            images: Vec::new(),
        };
        let outcome = bench_verdicts_stage(&ctx, "HEAD");
        assert_eq!(outcome.stage, Stage::BenchVerdicts);
        assert_eq!(outcome.ok, ok, "{profile:?}");
        assert!(
            outcome.detail.contains("missing gate `g9`"),
            "{}",
            outcome.detail
        );
    }
}

#[test]
fn all_gates_passing_in_three_runs_passes_everything() {
    let verdict = evaluate(&inputs(three(all_gates_passing))).unwrap();
    assert!(verdict.all_pass(), "{:?}", verdict.gates);
}

#[test]
fn idle_memory_at_the_limit_slow_startup_and_a_stale_operation_fail() {
    let at_limit = evaluate(&inputs(three(|| {
        vec![Measurement::G7 {
            max_rss_bytes: 150_000_000,
        }]
    })))
    .unwrap();
    assert_eq!(at_limit.gate("g7").unwrap().conclusion, Conclusion::Fail);
    let slow = evaluate(&inputs(three(|| {
        vec![Measurement::G8 { max_startup_s: 2.0 }]
    })))
    .unwrap();
    assert_eq!(slow.gate("g8").unwrap().conclusion, Conclusion::Fail);
    let stale = evaluate(&inputs(three(|| {
        vec![Measurement::G9 {
            uncertain: 0,
            stale_non_terminal: 1,
        }]
    })))
    .unwrap();
    assert_eq!(stale.gate("g9").unwrap().conclusion, Conclusion::Fail);
}

#[test]
fn verdict_records_tip_sha_and_tool_versions() {
    let mut runs = three(|| vec![g4(2.0, 8.0)]);
    runs[0].calibration_before = slower(&ENVELOPE, 3.0);
    runs[0].calibration_after = slower(&ENVELOPE, 3.5);
    let verdict = evaluate(&inputs(runs)).unwrap();
    let text = verdict.to_toml().unwrap();
    assert!(text.contains("0123456789abcdef0123456789abcdef01234567"));
    assert!(text.contains("k6 v0.0.0 (test)"));
    assert_eq!(verdict.calibration.len(), 3);
    assert!((verdict.calibration[0].used.commit.p99_ms - 3.5).abs() < 1e-9);
    assert!((verdict.calibration[0].before.commit.p99_ms - 3.0).abs() < 1e-9);
    assert!(verdict.attestation.is_some());
    let reread = ::xtask::gates::verdict::Verdict::from_toml(&text).unwrap();
    assert_eq!(reread, verdict);
}

#[test]
fn a_verdict_without_a_source_tip_or_k6_version_is_refused() {
    let mut no_tip = inputs(three(|| vec![g4(2.0, 8.0)]));
    no_tip.source_tip = " ".to_owned();
    assert!(evaluate(&no_tip).is_err());
    let mut no_k6 = inputs(three(|| vec![g4(2.0, 8.0)]));
    no_k6.k6_version = String::new();
    assert!(evaluate(&no_k6).is_err());
}

use ::xtask::gates::compare::{diff, warnings};

fn g4_verdict(p50_ms: f64, p99_ms: f64) -> ::xtask::gates::verdict::Verdict {
    evaluate(&inputs(three(|| vec![g4(p50_ms, p99_ms)]))).unwrap()
}

#[test]
fn compare_reports_margin_shrink_per_metric() {
    let deltas = diff(&g4_verdict(2.0, 8.0), &g4_verdict(2.0, 12.0)).unwrap();
    let p99 = deltas
        .iter()
        .find(|d| d.metric == "g4.session_txn.p99")
        .unwrap();
    assert_eq!((p99.base, p99.head), (8.0, 12.0));
    assert!(
        (p99.margin_shrink - 4.0 / 17.0).abs() < 1e-9,
        "{}",
        p99.margin_shrink
    );
    let p50 = deltas
        .iter()
        .find(|d| d.metric == "g4.session_txn.p50")
        .unwrap();
    assert!(p50.margin_shrink.abs() < 1e-12);
    let improved = diff(&g4_verdict(2.0, 8.0), &g4_verdict(2.0, 4.0)).unwrap();
    let p99 = improved
        .iter()
        .find(|d| d.metric == "g4.session_txn.p99")
        .unwrap();
    assert!(p99.margin_shrink < 0.0);
}

#[test]
fn compare_uses_the_worst_run_of_each_side() {
    let mut runs = three(|| vec![g4(2.0, 8.0)]);
    runs[2] = run(vec![g4(2.0, 9.0)]);
    let base = evaluate(&inputs(runs)).unwrap();
    let deltas = diff(&base, &g4_verdict(2.0, 12.0)).unwrap();
    let p99 = deltas
        .iter()
        .find(|d| d.metric == "g4.session_txn.p99")
        .unwrap();
    assert_eq!(p99.base, 9.0);
}

#[test]
fn compare_only_reports_metrics_present_on_both_sides() {
    let base = g4_verdict(2.0, 8.0);
    let head = evaluate(&inputs(three(|| {
        vec![g4(2.0, 8.0), Measurement::G8 { max_startup_s: 1.0 }]
    })))
    .unwrap();
    let deltas = diff(&base, &head).unwrap();
    assert!(deltas.iter().all(|d| d.gate == "g4"));
    assert!(!deltas.is_empty());
}

#[test]
fn compare_never_changes_a_gate_conclusion() {
    let base = g4_verdict(2.0, 8.0);
    let head = g4_verdict(2.0, 20.0);
    let (base_before, head_before) = (base.clone(), head.clone());
    let deltas = diff(&base, &head).unwrap();
    assert!(!warnings(&deltas, 0.2).is_empty());
    assert_eq!(base, base_before);
    assert_eq!(head, head_before);
    assert_eq!(base.gate("g4").unwrap().conclusion, Conclusion::Pass);
    assert_eq!(head.gate("g4").unwrap().conclusion, Conclusion::Fail);
}

#[test]
fn compare_warns_only_at_or_above_the_threshold() {
    let deltas = diff(&g4_verdict(2.0, 8.0), &g4_verdict(2.0, 12.0)).unwrap();
    let warned: Vec<&str> = warnings(&deltas, 0.2)
        .iter()
        .map(|d| d.metric.as_str())
        .collect();
    assert_eq!(warned, ["g4.session_txn.p99"]);
    assert!(warnings(&deltas, 0.3).is_empty());
}

#[test]
fn compare_refuses_verdicts_from_different_environments() {
    let base = g4_verdict(2.0, 8.0);
    let mut other = g4_verdict(2.0, 8.0);
    if let Some(attestation) = other.attestation.as_mut() {
        attestation.gateway.tokio_worker_threads += 4;
    }
    assert!(diff(&base, &other).is_err());
    let mut unattested = g4_verdict(2.0, 8.0);
    unattested.attestation = None;
    assert!(diff(&base, &unattested).is_err());
    assert!(diff(&unattested, &base).is_err());
}

#[test]
fn compare_warns_when_the_shrink_equals_the_threshold() {
    let deltas = diff(&g4_verdict(2.0, 8.0), &g4_verdict(2.0, 12.0)).unwrap();
    let shrink = deltas
        .iter()
        .find(|d| d.metric == "g4.session_txn.p99")
        .unwrap()
        .margin_shrink;
    let warned: Vec<&str> = warnings(&deltas, shrink)
        .iter()
        .map(|d| d.metric.as_str())
        .collect();
    assert_eq!(warned, ["g4.session_txn.p99"]);
}

#[test]
fn g3_completion_floor_is_99_percent_of_the_offered_rate() {
    let completed = |rps: f64| {
        evaluate(&inputs(three(|| vec![g3(rps, 10.0, 40.0, 190.0)])))
            .unwrap()
            .gate("g3")
            .unwrap()
            .conclusion
    };
    assert_eq!(completed(149.0), Conclusion::Pass);
    assert_eq!(completed(148.0), Conclusion::Fail);
}

mod span_quantiles {
    use std::io::Cursor;

    use ::xtask::span_quantiles::compute;

    // Minimal samples in the OTLP JSON shape the Collector file exporter writes (field names
    // from the OTLP specification). They are hand-made inputs for the parser, not a recorded run.
    fn line(spans: &[(&str, u64, u64)]) -> String {
        let spans: Vec<serde_json::Value> = spans
            .iter()
            .map(|(name, start, end)| {
                serde_json::json!({
                    "traceId": "00000000000000000000000000000001",
                    "spanId": "0000000000000001",
                    "name": name,
                    "startTimeUnixNano": start.to_string(),
                    "endTimeUnixNano": end.to_string(),
                })
            })
            .collect();
        serde_json::json!({"resourceSpans": [{"resource": {}, "scopeSpans": [{"scope": {}, "spans": spans}]}]})
            .to_string()
    }

    #[test]
    fn span_quantiles_use_nearest_rank_over_raw_durations() {
        let spans: Vec<(&str, u64, u64)> = (1..=100u64)
            .map(|ms| ("billing.session_turn_txn", 1_000, 1_000 + ms * 1_000_000))
            .collect();
        let input = format!("{}\n{}\n", line(&spans[..50]), line(&spans[50..]));
        let quantiles = compute(Cursor::new(input), "billing.session_turn_txn").unwrap();
        assert_eq!(quantiles.count, 100);
        assert!((quantiles.p50_ms - 50.0).abs() < 1e-9);
        assert!((quantiles.p99_ms - 99.0).abs() < 1e-9);
    }

    #[test]
    fn span_quantiles_fail_on_an_absent_span_name() {
        let input = line(&[("other.span", 0, 1_000_000)]);
        assert!(compute(Cursor::new(input), "outbox.sequencer_batch").is_err());
        assert!(compute(Cursor::new(""), "outbox.sequencer_batch").is_err());
    }

    #[test]
    fn span_quantiles_ignore_other_spans() {
        let input = line(&[
            ("outbox.sequencer_batch", 0, 10_000_000),
            ("billing.session_turn_txn", 0, 900_000_000),
        ]);
        let quantiles = compute(Cursor::new(input), "outbox.sequencer_batch").unwrap();
        assert_eq!(quantiles.count, 1);
        assert!((quantiles.p99_ms - 10.0).abs() < 1e-9);
    }

    #[test]
    fn span_quantiles_refuse_a_span_that_ends_before_it_starts() {
        let input = line(&[("outbox.sequencer_batch", 10, 5)]);
        assert!(compute(Cursor::new(input), "outbox.sequencer_batch").is_err());
    }
}

mod host_probe {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::time::Duration;

    use ::xtask::host_probe::{parse_vmrss_bytes, rss_samples, startup_runs};
    use litellm_test_suite::live;

    #[test]
    fn vmrss_line_is_parsed_into_bytes() {
        let status = "Name:\tx\nVmPeak:\t  9000 kB\nVmRSS:\t  1234 kB\nThreads:\t1\n";
        assert_eq!(parse_vmrss_bytes(status).unwrap(), 1234 * 1024);
        assert!(parse_vmrss_bytes("Name:\tx\n").is_err());
        assert!(parse_vmrss_bytes("VmRSS:\tmany kB\n").is_err());
    }

    #[test]
    fn rss_sampler_reads_vmrss_of_a_real_child_process() {
        const TEST: &str = "gates::host_probe::rss_sampler_reads_vmrss_of_a_real_child_process";
        let missing: &[&str] = if cfg!(target_os = "linux") {
            &[]
        } else {
            &["linux_proc_filesystem"]
        };
        let run = live::evaluate(
            live::mode().unwrap(),
            TEST,
            missing,
            live::skip_log().unwrap(),
        )
        .unwrap();
        if !run {
            return;
        }
        let mut child = Command::new("sleep")
            .arg("20")
            .stdin(Stdio::null())
            .spawn()
            .unwrap();
        let report = rss_samples(
            child.id(),
            Duration::from_millis(0),
            Duration::from_millis(200),
            Duration::from_millis(40),
        );
        child.kill().unwrap();
        child.wait().unwrap();
        let report = report.unwrap();
        assert!(report.samples >= 2);
        assert!(report.max_rss_bytes > 0);
    }

    #[test]
    fn rss_sampler_refuses_a_missing_pid() {
        let err = rss_samples(
            u32::MAX,
            Duration::from_millis(0),
            Duration::from_millis(10),
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert!(err.to_string().contains("host probe"));
    }

    fn serve_after(delay: Duration) -> u16 {
        let port = {
            let probe = TcpListener::bind("127.0.0.1:0").unwrap();
            probe.local_addr().unwrap().port()
        };
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            for stream in listener.incoming().take(64).flatten() {
                let mut stream = stream;
                let mut buffer = [0u8; 512];
                if stream.read(&mut buffer).unwrap_or(0) == 0 {
                    continue;
                }
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                    .ok();
            }
        });
        port
    }

    #[test]
    fn startup_probe_times_a_real_http_server_to_first_200() {
        let port = serve_after(Duration::from_millis(200));
        let report = startup_runs(
            Path::new("sleep"),
            &["30".to_owned()],
            &format!("http://127.0.0.1:{port}/health/ready"),
            2,
        )
        .unwrap();
        assert_eq!(report.seconds.len(), 2);
        assert!(report.seconds[0] >= 0.2, "{:?}", report.seconds);
        assert!(report.max_s >= report.seconds[0]);
        assert!(report.max_s >= report.seconds[1]);
    }

    #[test]
    fn startup_probe_reports_a_process_that_exits_before_it_is_ready() {
        let port = serve_after(Duration::from_secs(60));
        let err = startup_runs(
            Path::new("true"),
            &[],
            &format!("http://127.0.0.1:{port}/health/ready"),
            1,
        )
        .unwrap_err();
        assert!(err.to_string().contains("exited before it was ready"));
    }

    #[test]
    fn startup_probe_refuses_zero_runs() {
        assert!(startup_runs(Path::new("true"), &[], "http://127.0.0.1:1/", 0).is_err());
    }
}

mod verdict_directory {
    use ::xtask::gates::verdict::{Conclusion, Environment, evaluate, load_inputs};
    use litellm_test_suite::dist_dir;

    use super::verdict_support::{all_gates_passing, g4, inputs, three};
    use crate::bench::ATTESTATION;

    const META: &str = "source_tip = \"0123456789abcdef0123456789abcdef01234567\"\n\
                        k6_version = \"k6 v0.0.0 (test)\"\n";

    /// Writes `meta.toml`, optionally the attestation, and `run-<n>.toml` for each run number.
    fn results_dir(case: &str, attestation: bool, run_numbers: &[usize]) -> std::path::PathBuf {
        let dir = dist_dir(case).unwrap();
        std::fs::write(dir.join("meta.toml"), META).unwrap();
        if attestation {
            std::fs::write(dir.join("attestation.toml"), ATTESTATION).unwrap();
        }
        let runs = three(all_gates_passing);
        for (run, number) in runs.iter().zip(run_numbers) {
            std::fs::write(
                dir.join(format!("run-{number}.toml")),
                toml::to_string(run).unwrap(),
            )
            .unwrap();
        }
        dir
    }

    #[test]
    fn a_directory_of_three_passing_runs_loads_and_every_gate_passes() {
        let dir = results_dir("bench_verdict_pass", true, &[1, 2, 3]);
        let loaded = load_inputs(&dir).unwrap();
        assert_eq!(loaded, inputs(three(all_gates_passing)));
        let verdict = evaluate(&loaded).unwrap();
        assert!(verdict.all_pass(), "{:?}", verdict.gates);
    }

    #[test]
    fn a_directory_with_a_gap_in_the_run_numbers_is_refused() {
        let dir = results_dir("bench_verdict_gap", true, &[1, 3, 4]);
        let err = load_inputs(&dir).unwrap_err().to_string();
        assert!(err.contains("without gaps"), "{err}");
    }

    #[test]
    fn a_directory_without_runs_or_without_meta_is_refused() {
        let empty = results_dir("bench_verdict_empty", true, &[]);
        assert!(load_inputs(&empty).is_err());
        let no_meta = results_dir("bench_verdict_no_meta", true, &[1, 2, 3]);
        std::fs::remove_file(no_meta.join("meta.toml")).unwrap();
        assert!(load_inputs(&no_meta).is_err());
    }

    #[test]
    fn a_directory_without_an_attestation_has_no_verdict() {
        let dir = results_dir("bench_verdict_no_attestation", false, &[1, 2, 3]);
        let verdict = evaluate(&load_inputs(&dir).unwrap()).unwrap();
        assert!(verdict.attestation.is_none());
        let g4 = verdict.gate("g4").unwrap();
        assert_eq!(g4.environment, Environment::NonConforming);
        assert_eq!(g4.conclusion, Conclusion::NoVerdict);
        assert!(!verdict.all_pass());
    }

    #[test]
    fn the_summary_names_each_gate_and_the_failing_metric() {
        let mut runs = three(all_gates_passing);
        runs[1].measurements.retain(|m| m.gate() != "g4");
        runs[1].measurements.push(g4(50.0, 90.0));
        let verdict = evaluate(&inputs(runs)).unwrap();
        let lines = verdict.summary_lines();
        assert!(lines.iter().any(|l| l == "g4 conforming fail"), "{lines:?}");
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with("g4 run 2: g4.session_txn.p50 observed 50")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l == "g1 conforming pass"), "{lines:?}");
    }
}
