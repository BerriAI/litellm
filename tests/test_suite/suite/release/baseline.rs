//! The alert baseline `docs/parity/alert_baseline.toml` (design §8.9, decision OD-8): its
//! metrics exist, its categories are complete and the on-call thresholds are tighter.

use std::collections::BTreeSet;

use litellm_test_suite::workspace_root;
use serial_test::serial;

use crate::server::{Fixture, STARTUP};

const BASELINE: &str = "docs/parity/alert_baseline.toml";
const STARTUP_EXPOSURE: &str = "startup";
const FIRST_EVENT_EXPOSURE: &str = "on_first_event";
/// The six categories of design §8.9.
const CATEGORIES: [&str; 6] = [
    "request",
    "billing",
    "config_propagation",
    "background_jobs",
    "outbox_destinations",
    "authz_mcp",
];

struct Rule {
    name: String,
    category: String,
    metric: String,
    exposure: String,
    threshold_normal: f64,
    threshold_on_call: f64,
}

fn text(table: &toml::Table, key: &str) -> String {
    table
        .get(key)
        .and_then(toml::Value::as_str)
        .unwrap_or_else(|| panic!("a rule has no string `{key}`: {table:?}"))
        .to_owned()
}

fn number(table: &toml::Table, key: &str) -> f64 {
    match table.get(key) {
        Some(toml::Value::Float(value)) => *value,
        Some(toml::Value::Integer(value)) => *value as f64,
        other => panic!("a rule has no number `{key}`: {other:?}"),
    }
}

fn rules() -> Vec<Rule> {
    let raw = std::fs::read_to_string(workspace_root().join(BASELINE)).unwrap();
    let document: toml::Table = toml::from_str(&raw).unwrap();
    let rules = document["rule"].as_array().unwrap();
    rules
        .iter()
        .map(|rule| {
            let table = rule.as_table().unwrap();
            for key in ["window", "severity"] {
                text(table, key);
            }
            Rule {
                name: text(table, "name"),
                category: text(table, "category"),
                metric: text(table, "metric"),
                exposure: text(table, "exposure"),
                threshold_normal: number(table, "threshold_normal"),
                threshold_on_call: number(table, "threshold_on_call"),
            }
        })
        .collect()
}

/// Every `.rs` file under `crates/`, concatenated.
fn code() -> String {
    let mut text = String::new();
    let mut stack = vec![workspace_root().join("crates")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                text.push_str(&std::fs::read_to_string(&path).unwrap());
            }
        }
    }
    text
}

/// The metric names of an exposition text, from its `# TYPE` lines and its samples.
fn exposed_names(exposition: &str) -> BTreeSet<String> {
    exposition
        .lines()
        .filter_map(|line| {
            let line = line.strip_prefix("# TYPE ").unwrap_or(line);
            let name: String = line
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
                .collect();
            (!name.is_empty() && !line.starts_with('#')).then_some(name)
        })
        .flat_map(|name| {
            let family = ["_bucket", "_sum", "_count"]
                .iter()
                .find_map(|suffix| name.strip_suffix(suffix))
                .map(str::to_owned);
            [Some(name), family].into_iter().flatten()
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn every_baseline_metric_is_exposed_by_a_running_server() {
    let rules = rules();
    let fx = Fixture::new("release_baseline_exposed");
    let server = fx.spawn("release_baseline_exposed", &fx.config(), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let (status, body) = server.get_metrics("/metrics", &[]).await.unwrap();
    assert_eq!(status, 200);
    let exposed = exposed_names(&body);
    let sources = code();
    let mut problems = Vec::new();
    for rule in &rules {
        match rule.exposure.as_str() {
            STARTUP_EXPOSURE if !exposed.contains(&rule.metric) => problems.push(format!(
                "{}: `{}` is not in the scrape of a fresh server",
                rule.name, rule.metric
            )),
            FIRST_EVENT_EXPOSURE if !sources.contains(&format!("\"{}\"", rule.metric)) => {
                problems.push(format!(
                    "{}: `{}` is not registered in the code",
                    rule.name, rule.metric
                ));
            }
            STARTUP_EXPOSURE | FIRST_EVENT_EXPOSURE => {}
            other => problems.push(format!("{}: unknown exposure `{other}`", rule.name)),
        }
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

#[test]
fn every_section_8_9_category_has_at_least_one_rule() {
    let rules = rules();
    let unknown: Vec<&str> = rules
        .iter()
        .filter(|rule| !CATEGORIES.contains(&rule.category.as_str()))
        .map(|rule| rule.name.as_str())
        .collect();
    assert!(
        unknown.is_empty(),
        "rules in an unknown category: {unknown:?}"
    );
    for category in CATEGORIES {
        assert!(
            rules.iter().any(|rule| rule.category == category),
            "no rule in category {category}"
        );
    }
    let names: BTreeSet<&str> = rules.iter().map(|rule| rule.name.as_str()).collect();
    assert_eq!(names.len(), rules.len(), "rule names must be unique");
}

#[test]
fn on_call_thresholds_are_never_looser_than_normal() {
    let rules = rules();
    let looser: Vec<&str> = rules
        .iter()
        .filter(|rule| rule.threshold_on_call > rule.threshold_normal)
        .map(|rule| rule.name.as_str())
        .collect();
    assert!(looser.is_empty(), "looser on-call thresholds: {looser:?}");
}

#[test]
fn the_exposition_name_reader_keeps_histogram_families() {
    let sample = "# HELP a_seconds h\n# TYPE a_seconds histogram\na_seconds_bucket{le=\"1\"} 0\na_seconds_sum 0\na_seconds_count 0\nb_total{x=\"y\"} 1\n";
    let names = exposed_names(sample);
    for expected in [
        "a_seconds",
        "a_seconds_bucket",
        "a_seconds_count",
        "b_total",
    ] {
        assert!(names.contains(expected), "{expected}");
    }
    assert!(!names.contains("HELP"));
}
