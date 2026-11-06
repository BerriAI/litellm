//! The SLO alert rules (plan Task 36, design §8.9): every rule points at a metric the gateway
//! really exposes, every metric family of §8.9 has a rule, thresholds and durations are named
//! variables and every alert carries a runbook.
//!
//! The exposed names come from two real sources: a running server (the scrape sources registered
//! at startup and the counters a request creates) and a registry driven through every emitter of
//! the three metric traits (the families that only exist once an event happened). The ledger
//! reads of the second source are a typed snapshot: the SQL behind them is proven in
//! `infra_telemetry::platform_sources` against PostgreSQL.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_infra_telemetry::export::{ExportSource, ExportStats};
use litellm_infra_telemetry::ledger_sources::LedgerSource;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{
    AttemptOutcome, CursorLag, DeliveryOutcome, DeploymentLabel, LedgerSnapshot, LedgerStats,
    Metrics, OperationGauge, PlatformMetrics, RequestLabels, RequestOutcome, ServiceMetrics,
    StatsError, StatusClass, Surface, TenantDims,
};
use litellm_test_suite::workspace_root;
use rust_decimal::Decimal;
use serde_yaml::Value;
use serial_test::serial;

use crate::server::p3_wiring::Gateway;

const RULES: &str = "deploy/prometheus/rules/litellm-slo.yaml";
const THRESHOLD: &str = "litellm:slo:threshold:";
const WINDOW: &str = "litellm:slo:window";
const POLL_METRIC: &str = "litellm_async_job_poll_total";

struct Rule {
    alert: Option<String>,
    record: Option<String>,
    expr: String,
    hold: Option<String>,
    labels: BTreeMap<String, String>,
    annotations: BTreeMap<String, String>,
}

fn text(node: Option<&Value>) -> Option<String> {
    node.and_then(Value::as_str).map(str::to_owned)
}

fn texts(node: Option<&Value>) -> BTreeMap<String, String> {
    node.and_then(Value::as_mapping)
        .map(|map| {
            map.iter()
                .filter_map(|(key, value)| {
                    Some((key.as_str()?.to_owned(), value.as_str()?.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn rules() -> Vec<Rule> {
    let raw = std::fs::read_to_string(workspace_root().join(RULES)).unwrap();
    let document: Value = serde_yaml::from_str(&raw).unwrap();
    let groups = document["groups"].as_sequence().unwrap();
    groups
        .iter()
        .flat_map(|group| group["rules"].as_sequence().unwrap())
        .map(|rule| Rule {
            alert: text(rule.get("alert")),
            record: text(rule.get("record")),
            expr: text(rule.get("expr")).unwrap(),
            hold: text(rule.get("for")),
            labels: texts(rule.get("labels")),
            annotations: texts(rule.get("annotations")),
        })
        .collect()
}

fn alerts(rules: &[Rule]) -> Vec<&Rule> {
    rules.iter().filter(|rule| rule.alert.is_some()).collect()
}

const KEYWORDS: [&str; 14] = [
    "by",
    "without",
    "on",
    "ignoring",
    "group_left",
    "group_right",
    "bool",
    "offset",
    "and",
    "or",
    "unless",
    "inf",
    "nan",
    "le",
];

/// Removes what is not a metric name: string literals, label matchers, ranges and the label
/// lists of grouping and matching clauses.
fn without_non_metrics(expr: &str) -> String {
    let mut out = String::new();
    let mut closing: Option<char> = None;
    for c in expr.chars() {
        match (closing, c) {
            (Some(end), c) if c == end => {
                closing = None;
                out.push(' ');
            }
            (Some(_), _) => {}
            (None, '"') => closing = Some('"'),
            (None, '\'') => closing = Some('\''),
            (None, '{') => closing = Some('}'),
            (None, '[') => closing = Some(']'),
            (None, c) => out.push(c),
        }
    }
    remove_label_lists(&out)
}

/// Cuts `by (...)`, `without (...)`, `on (...)`, `ignoring (...)`, `group_left (...)` and
/// `group_right (...)`.
fn remove_label_lists(expr: &str) -> String {
    let mut text = expr.to_owned();
    for keyword in [
        "by",
        "without",
        "on",
        "ignoring",
        "group_left",
        "group_right",
    ] {
        let mut from = 0;
        while let Some(found) = find_word(&text, keyword, from) {
            let after = found + keyword.len();
            let rest = text[after..].trim_start();
            if let Some(list) = rest.strip_prefix('(')
                && let Some(close) = list.find(')')
            {
                let consumed = text.len() - rest.len() + 1 + close + 1;
                text.replace_range(found..consumed, " ");
                from = found;
            } else {
                from = after;
            }
        }
    }
    text
}

fn is_identifier_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == ':'
}

fn find_word(text: &str, word: &str, from: usize) -> Option<usize> {
    let mut start = from;
    while let Some(offset) = text[start..].find(word) {
        let begin = start + offset;
        let end = begin + word.len();
        let before = text[..begin].chars().next_back();
        let after = text[end..].chars().next();
        if !before.is_some_and(is_identifier_char) && !after.is_some_and(is_identifier_char) {
            return Some(begin);
        }
        start = end;
    }
    None
}

/// The metric names and recording rule names an expression selects.
fn names_in(expr: &str) -> BTreeSet<String> {
    let cleaned = without_non_metrics(expr);
    let chars: Vec<char> = cleaned.chars().collect();
    let mut names = BTreeSet::new();
    let mut index = 0;
    while index < chars.len() {
        if !(chars[index].is_ascii_alphabetic() || chars[index] == '_' || chars[index] == ':') {
            index += 1;
            continue;
        }
        let start = index;
        while index < chars.len() && is_identifier_char(chars[index]) {
            index += 1;
        }
        let word: String = chars[start..index].iter().collect();
        let call = chars[index..]
            .iter()
            .find(|c| !c.is_whitespace())
            .is_some_and(|c| *c == '(');
        if !call && !KEYWORDS.contains(&word.as_str()) {
            names.insert(word);
        }
    }
    names
}

#[test]
fn names_are_taken_from_selectors_and_not_from_labels_functions_or_strings() {
    let names = names_in(
        r#"histogram_quantile(0.99, sum by (le, model_group) (rate(litellm_x_bucket{provider="a_b",state=~"c|d"}[5m])))
             > on() group_left() litellm:slo:threshold:y and litellm_z > 0"#,
    );
    assert_eq!(
        names,
        BTreeSet::from([
            "litellm_x_bucket".to_owned(),
            "litellm:slo:threshold:y".to_owned(),
            "litellm_z".to_owned(),
        ])
    );
}

fn missing_from(rules: &[Rule], exposed: &BTreeSet<String>) -> BTreeSet<String> {
    let recorded: BTreeSet<&str> = rules
        .iter()
        .filter_map(|rule| rule.record.as_deref())
        .collect();
    rules
        .iter()
        .flat_map(|rule| names_in(&rule.expr))
        .filter(|name| {
            if name.contains(':') {
                !recorded.contains(name.as_str())
            } else {
                !exposed.contains(name)
            }
        })
        .collect()
}

#[test]
fn the_guard_flags_a_metric_that_nothing_exposes() {
    let rule = Rule {
        alert: Some("X".to_owned()),
        record: None,
        expr: "sum(rate(litellm_no_such_total[5m])) > 0 and litellm_known > 1".to_owned(),
        hold: None,
        labels: BTreeMap::new(),
        annotations: BTreeMap::new(),
    };
    let exposed = BTreeSet::from(["litellm_known".to_owned()]);
    assert_eq!(
        missing_from(&[rule], &exposed),
        BTreeSet::from(["litellm_no_such_total".to_owned()])
    );
}

fn sample_names(body: &str) -> BTreeSet<String> {
    body.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .filter_map(|line| line.split(['{', ' ']).next())
        .map(str::to_owned)
        .collect()
}

struct FixedLedger;

impl LedgerStats for FixedLedger {
    fn snapshot(&self) -> BoxFuture<'_, Result<LedgerSnapshot, StatsError>> {
        Box::pin(async {
            Ok(LedgerSnapshot {
                operations: vec![OperationGauge {
                    state: "reserved".to_owned(),
                    count: 1,
                    oldest_age_seconds: Some(5.0),
                }],
                recovery_lag_seconds: 0.0,
                event_log_backlog: 0,
                cursor_lag: vec![CursorLag {
                    kind: "generic_api".to_owned(),
                    seconds: 1.0,
                }],
            })
        })
    }
}

fn labels() -> RequestLabels {
    RequestLabels {
        org: None,
        model_group: "chat".to_owned(),
        provider: "openai".to_owned(),
        surface: Surface::Call(Protocol::Chat),
        tenant: TenantDims::default(),
    }
}

fn outcome(status_class: StatusClass) -> RequestOutcome {
    RequestOutcome {
        status_class,
        e2e: Duration::from_millis(5),
        upstream: Some(Duration::from_millis(3)),
        ttft: Some(Duration::from_millis(1)),
        overhead: Duration::from_millis(2),
        tokens_in: 3,
        tokens_out: 4,
        cost: Decimal::ONE,
        extra_tokens: Default::default(),
    }
}

/// Every name the registry exposes once each emitter of the three metric traits has fired.
async fn driven_registry_names() -> BTreeSet<String> {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let l = labels();
    registry.request(&l, &outcome(StatusClass::Success));
    registry.request(&l, &outcome(StatusClass::ServerError));
    let deployment = DeploymentLabel {
        org: None,
        model_group: "chat".to_owned(),
        provider: "openai".to_owned(),
        deployment: "01DEPLOYMENT".to_owned(),
    };
    registry.deployment_attempt(&deployment, AttemptOutcome::Failure);
    registry.fallback_outcome(false);
    registry.integration_delivery("generic_api", DeliveryOutcome::Retryable);
    registry.integration_dlq("generic_api");
    registry.outbox_depth(3);
    registry.price_missing(1);
    registry.admission_took(Duration::from_millis(2));
    registry.settlement_took(Duration::from_millis(2));
    registry.lock_wait(Duration::from_millis(1));
    registry.config_notify_latency(Duration::from_millis(5));
    registry.config_listen_reconnect();
    registry.register_source(
        "ledger",
        Arc::new(LedgerSource::new(
            Arc::new(FixedLedger),
            Duration::from_secs(60),
        )),
    );
    registry.register_source(
        "platform_export",
        Arc::new(ExportSource::new(vec![ExportStats::new("otlp")])),
    );
    sample_names(&registry.scrape().await)
}

/// Every name a running server exposes once a request has been counted.
async fn server_names() -> BTreeSet<String> {
    let gateway = Gateway::open_configured(
        "slo_rules_registry",
        "http://127.0.0.1:9/v1",
        "mistral-small-latest",
        None,
        |_, _| {},
    )
    .await;
    gateway.chat_model("chat-main").await;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, body) = gateway.server().get_metrics("/metrics", &[]).await.unwrap();
        assert_eq!(status, 200, "{body}");
        if body.contains("litellm_requests_total{") {
            return sample_names(&body);
        }
        assert!(
            Instant::now() < deadline,
            "the request was never counted:\n{body}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn every_referenced_metric_exists_in_the_registry_render() {
    let mut exposed = server_names().await;
    exposed.extend(driven_registry_names().await);
    let rules = rules();
    let missing = missing_from(&rules, &exposed);
    assert!(
        missing.is_empty(),
        "rules reference metrics that nothing exposes: {missing:?}"
    );
    assert!(
        !exposed.contains(POLL_METRIC),
        "{POLL_METRIC} is exposed now, add its rule"
    );
}

/// Each metric family of §8.9 and the metrics an alert must watch for it.
const FAMILIES: [(&str, &[&str]); 12] = [
    (
        "request errors",
        &["litellm_requests_total", "litellm_request_failures_total"],
    ),
    (
        "request and upstream latency",
        &[
            "litellm_request_duration_seconds_bucket",
            "litellm_upstream_duration_seconds_bucket",
            "litellm_gateway_overhead_seconds_bucket",
        ],
    ),
    (
        "deployment state and fallbacks",
        &[
            "litellm_deployment_state",
            "litellm_deployment_failed_fallbacks_total",
        ],
    ),
    (
        "open operations by age and count",
        &[
            "litellm_billing_oldest_operation_age_seconds",
            "litellm_billing_operations",
        ],
    ),
    ("recovery lag", &["litellm_billing_recovery_lag_seconds"]),
    (
        "outbox and event log backlog",
        &["litellm_outbox_depth", "litellm_event_log_backlog"],
    ),
    (
        "destination cursor lag",
        &["litellm_integration_cursor_lag_seconds"],
    ),
    ("price_missing", &["litellm_price_missing_total"]),
    (
        "admission and settlement latency and lock wait",
        &[
            "litellm_admission_seconds_bucket",
            "litellm_settlement_seconds_bucket",
            "litellm_lock_wait_seconds_bucket",
        ],
    ),
    (
        "configuration snapshot age and notify latency",
        &[
            "litellm_config_snapshot_age_seconds",
            "litellm_config_notify_latency_seconds_bucket",
            "litellm_config_listen_reconnects_total",
        ],
    ),
    (
        "background job success, failures and leader",
        &[
            "litellm_job_last_success_timestamp_seconds",
            "litellm_job_failures_total",
            "litellm_job_leader",
        ],
    ),
    (
        "platform export",
        &["litellm_platform_export_dropped_total"],
    ),
];

#[test]
fn every_section_8_9_metric_family_has_a_rule() {
    let rules = rules();
    let watched: BTreeSet<String> = alerts(&rules)
        .iter()
        .flat_map(|rule| names_in(&rule.expr))
        .collect();
    for (family, metrics) in FAMILIES {
        for metric in metrics {
            assert!(
                watched.contains(*metric),
                "{family}: no alert watches {metric}"
            );
        }
    }
}

fn is_duration(text: &str) -> bool {
    let mut digits = false;
    let mut unit = String::new();
    let mut parts = 0;
    for c in text.chars() {
        if c.is_ascii_digit() {
            if !unit.is_empty() {
                if !["ms", "s", "m", "h", "d", "w", "y"].contains(&unit.as_str()) {
                    return false;
                }
                unit.clear();
                parts += 1;
            }
            digits = true;
        } else if digits && c.is_ascii_lowercase() {
            unit.push(c);
        } else {
            return false;
        }
    }
    digits && ["ms", "s", "m", "h", "d", "w", "y"].contains(&unit.as_str()) && parts < 4
}

#[test]
fn rules_have_runbook_annotations_and_valid_durations() {
    let rules = rules();
    let windows: BTreeSet<String> = rules
        .iter()
        .filter(|rule| rule.record.as_deref() == Some(WINDOW))
        .flat_map(|rule| rule.labels.values().cloned())
        .collect();
    assert!(!windows.is_empty(), "no named durations");
    for window in &windows {
        assert!(is_duration(window), "named duration {window}");
    }
    let mut seen = BTreeSet::new();
    for rule in alerts(&rules) {
        let name = rule.alert.as_deref().unwrap();
        assert!(name.starts_with("Litellm"), "{name}");
        assert!(seen.insert(name), "{name} is defined twice");
        let hold = rule.hold.as_deref().unwrap_or_default();
        assert!(is_duration(hold), "{name}: for = {hold:?}");
        assert!(
            windows.contains(hold),
            "{name}: {hold} is not a named duration"
        );
        let runbook = rule.annotations.get("runbook").map_or("", String::as_str);
        assert!(runbook.len() >= 40, "{name}: runbook {runbook:?}");
        let summary = rule.annotations.get("summary").map_or("", String::as_str);
        assert!(!summary.is_empty(), "{name}: no summary");
        let severity = rule.labels.get("severity").map_or("", String::as_str);
        assert!(["page", "ticket"].contains(&severity), "{name}: {severity}");
    }
}

#[test]
fn thresholds_are_named_variables_that_are_defined_and_used() {
    let rules = rules();
    let defined: BTreeSet<String> = rules
        .iter()
        .filter_map(|rule| rule.record.clone())
        .filter(|name| name.starts_with(THRESHOLD))
        .collect();
    let used: BTreeSet<String> = alerts(&rules)
        .iter()
        .flat_map(|rule| names_in(&rule.expr))
        .filter(|name| name.starts_with(THRESHOLD))
        .collect();
    assert_eq!(defined, used, "defined only or used only");
    let fixed: Vec<&str> = alerts(&rules)
        .iter()
        .filter(|rule| {
            !names_in(&rule.expr)
                .iter()
                .any(|n| n.starts_with(THRESHOLD))
        })
        .filter_map(|rule| rule.alert.as_deref())
        .collect();
    assert_eq!(
        fixed,
        ["LitellmDeploymentCoolingDown", "LitellmUncertainOperations"],
        "alerts with a literal threshold"
    );
}

#[test]
fn alert_router_lag_rule_exists() {
    let rules = rules();
    let rule = rules
        .iter()
        .find(|rule| rule.alert.as_deref() == Some("LitellmAlertRouterLag"))
        .expect("the D27 rule");
    assert!(rule.expr.contains("litellm_integration_cursor_lag_seconds"));
    assert!(rule.expr.contains(r#"integration_kind="internal""#));
    assert!(
        rule.expr
            .contains("litellm:slo:threshold:alert_router_lag_seconds")
    );
    assert_eq!(
        rule.labels.get("severity").map(String::as_str),
        Some("page")
    );
    let threshold = rules
        .iter()
        .find(|rule| {
            rule.record.as_deref() == Some("litellm:slo:threshold:alert_router_lag_seconds")
        })
        .unwrap();
    assert_eq!(
        threshold.expr, "vector(300)",
        "ROUTER_STALL_AFTER is five minutes"
    );
}
