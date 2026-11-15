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
    let path = write("gates_calibration_roundtrip", "calibration.toml", ENVELOPE_FILE);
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
    let complete = write("gates_attestation_complete", "attestation.toml", ATTESTATION);
    Attestation::load(&complete).unwrap();

    let incomplete = ATTESTATION.replace("synchronous_standby_names = \"FIRST 1 (standby1)\"\n", "");
    assert_ne!(incomplete, ATTESTATION);
    let path = write("gates_attestation_incomplete", "attestation.toml", &incomplete);
    let err = Attestation::load(&path).unwrap_err().to_string();
    assert!(err.contains("synchronous_standby_names"), "{err}");
}

#[test]
fn attestation_with_an_unknown_field_is_rejected() {
    let extra = format!("{ATTESTATION}\nsurprise = 1\n");
    let path = write("gates_attestation_unknown_field", "attestation.toml", &extra);
    assert!(Attestation::load(&path).is_err());
}

#[test]
fn calibration_outside_the_envelope_is_detected_at_either_percentile() {
    assert!(ENVELOPE.within_envelope());
    let slower_median = Calibration {
        commit: Primitive { p50_ms: 1.6, ..ENVELOPE.commit },
        ..ENVELOPE
    };
    let slower_tail = Calibration {
        net: Primitive { p99_ms: 0.9, ..ENVELOPE.net },
        ..ENVELOPE
    };
    assert!(!slower_median.within_envelope());
    assert!(!slower_tail.within_envelope());
}

#[test]
fn calibration_with_p99_below_p50_or_non_positive_values_is_rejected() {
    let with = |commit: &str| {
        ENVELOPE_FILE.replace("p50_ms = 1.50\np99_ms = 4.00", commit)
    };
    assert_ne!(with("p50_ms = 1.50\np99_ms = 1.00"), ENVELOPE_FILE);
    for (case, bad) in [
        ("gates_calibration_tail_below_median", "p50_ms = 1.50\np99_ms = 1.00"),
        ("gates_calibration_zero_median", "p50_ms = 0.0\np99_ms = 1.00"),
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
        statement: Primitive { p99_ms: 3.0, ..ENVELOPE.statement },
        commit: Primitive { p99_ms: 9.0, ..ENVELOPE.commit },
        ..ENVELOPE
    };
    let (_, p99) = g3_bounds_ms(Shape::CallNonStream, &tail_heavy).unwrap();
    let h = ENVELOPE.h_adm_ms() + ENVELOPE.h_set_ms();
    close(p99 - g1_ceiling_ms(Shape::CallNonStream, Quantile::P99, &tail_heavy), 8.0 * h);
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
