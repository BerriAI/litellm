//! A store sharing `PROMETHEUS_MULTIPROC_DIR` writes the bytes `prometheus_client` writes for the
//! same operations, so `MultiProcessCollector` merges the Rust process's files with the Python
//! workers'. `multiproc/python.json` holds the used bytes of each file prometheus_client 0.20.0
//! wrote, as pid 4242.

use std::{collections::BTreeMap, fmt::Write};

use litellm_callbacks_prometheus::{
    FamilySpec, GaugeMode, Kind, ManualClock, Op, SeriesLimits, Store, multiproc::Files,
};
use rstest::{fixture, rstest};
use serde::Deserialize;

const PYTHON: &str = include_str!("multiproc/python.json");

#[derive(Debug, Deserialize, PartialEq)]
struct Written {
    size: u64,
    used: String,
}

#[derive(Deserialize)]
struct Captured {
    files: BTreeMap<String, Written>,
}

fn spec(
    kind: Kind,
    declared: &str,
    documentation: &str,
    labelnames: &[&str],
    buckets: &[f64],
    mode: GaugeMode,
) -> FamilySpec {
    FamilySpec {
        declared: declared.to_owned(),
        documentation: documentation.to_owned(),
        kind,
        labelnames: labelnames.iter().map(|name| (*name).to_owned()).collect(),
        excluded: Vec::new(),
        buckets: buckets.to_vec(),
        mode,
        is_wrapped: false,
        is_overflow_shared: kind != Kind::Gauge,
    }
}

fn labels(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

fn written(directory: &std::path::Path) -> BTreeMap<String, Written> {
    std::fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("{error}"))
        .map(|entry| {
            let entry = entry.unwrap_or_else(|error| panic!("{error}"));
            let data = std::fs::read(entry.path()).unwrap_or_else(|error| panic!("{error}"));
            let used = usize::try_from(i32::from_ne_bytes([data[0], data[1], data[2], data[3]]))
                .unwrap_or_else(|error| panic!("{error}"));
            let name = entry
                .file_name()
                .into_string()
                .unwrap_or_else(|name| panic!("{name:?}"));
            (
                name,
                Written {
                    size: data.len() as u64,
                    used: hex(&data[..used]),
                },
            )
        })
        .collect()
}

#[fixture]
fn directory() -> tempfile::TempDir {
    tempfile::tempdir().unwrap_or_else(|error| panic!("{error}"))
}

#[rstest]
fn the_files_hold_the_bytes_prometheus_client_writes(directory: tempfile::TempDir) {
    let clock = ManualClock::default();
    clock.set(0.0, 1_700_000_000.25);
    let store = Store::new(SeriesLimits::default(), Box::new(clock));
    store.share(Files::new(directory.path(), 4242));
    let register = |spec: FamilySpec| {
        store
            .register(spec)
            .unwrap_or_else(|error| panic!("{error}"))
    };
    let record = |id, values: &[&str], op| {
        store
            .record(id, &labels(values), op)
            .unwrap_or_else(|error| panic!("{error}"));
    };
    let counter = register(spec(
        Kind::Counter,
        "litellm_requests_metric",
        "Total requests",
        &["team", "model"],
        &[],
        GaugeMode::All,
    ));
    record(counter, &["t1", "claude"], Op::Inc(2.0));
    record(counter, &["caf\u{e9} \"q\"\n", "m"], Op::Inc(1.0));
    let unlabeled = register(spec(
        Kind::Gauge,
        "litellm_total_users",
        "Total users",
        &[],
        &[],
        GaugeMode::All,
    ));
    record(unlabeled, &[], Op::Set(3.5));
    let share = register(spec(
        Kind::Gauge,
        "litellm_dynamic_limiter_share_tokens",
        "Share",
        &["team"],
        &[],
        GaugeMode::LiveMostRecent,
    ));
    record(share, &["t1"], Op::Set(7.0));
    let latency = register(spec(
        Kind::Histogram,
        "litellm_latency",
        "Latency",
        &["team"],
        &[0.1, 1.0, 10.0],
        GaugeMode::All,
    ));
    record(latency, &["t1"], Op::Observe(0.5));
    record(latency, &["t1"], Op::Observe(20.0));
    store
        .remove(counter, &labels(&["t1", "claude"]))
        .unwrap_or_else(|error| panic!("{error}"));
    record(counter, &["t1", "claude"], Op::Inc(1.0));

    let captured: Captured = serde_json::from_str(PYTHON).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(written(directory.path()), captured.files);
}
