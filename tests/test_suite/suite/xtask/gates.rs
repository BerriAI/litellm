use ::xtask::gates::calibration::{Attestation, Calibration, ENVELOPE, Primitive};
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
