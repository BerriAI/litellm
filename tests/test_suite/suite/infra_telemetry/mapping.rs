//! The legacy Prometheus name mapping with bounded tenant labels (plan Task 34, design §8.19.7):
//! every row of the disposition table, the per-deployment and ledger-backed families, and the
//! series cap of the tenant labels. The rows driven through the pipeline are in
//! `app::inference::metrics`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::ids::OrgId;
use litellm_infra_telemetry::budget_sources::{COUNTS_TTL, OrgBudgetSource, PlatformCountsSource};
use litellm_infra_telemetry::mapping::{
    ABSENT_BY_DESIGN, MappingError, PrometheusConfig, TENANT_METRICS, is_absent_by_design,
};
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{
    AttemptOutcome, DeliveryOutcome, DeploymentLabel, MEDIA_IMAGES_GENERATED, MEDIA_VIDEO_SECONDS,
    Metrics, OrgBudgetBalance, PlatformCounts, PlatformStats, RequestLabels, RequestOutcome,
    ScrapeSource, ServiceMetrics, StatsError, StatusClass, Surface, TenantDims,
};
use rust_decimal::Decimal;
use ulid::Ulid;

use super::deployment_state::{group, start};

fn labels(org: Option<OrgId>, tenant: TenantDims) -> RequestLabels {
    RequestLabels {
        org,
        model_group: "gpt-4o".to_owned(),
        provider: "openai".to_owned(),
        surface: Surface::Call(Protocol::Chat),
        tenant,
    }
}

fn listed_org() -> OrgId {
    OrgId::new(Ulid::from_parts(1, 1))
}

fn caller() -> TenantDims {
    TenantDims {
        org: Some(listed_org()),
        ..TenantDims::default()
    }
}

fn team(name: &str) -> TenantDims {
    TenantDims {
        team: Some(name.to_owned()),
        ..caller()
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
    }
}

fn deployment(org: Option<OrgId>, id: &str) -> DeploymentLabel {
    DeploymentLabel {
        org,
        model_group: "chat".to_owned(),
        provider: "openai".to_owned(),
        deployment: id.to_owned(),
    }
}

fn config(tenant_labels: &[&str], cap: usize) -> PrometheusConfig {
    let labels: Vec<String> = tenant_labels
        .iter()
        .map(|label| (*label).to_owned())
        .collect();
    PrometheusConfig::new(&labels, cap, &BTreeMap::new()).unwrap()
}

fn tenant_registry(tenant_labels: &[&str], cap: usize) -> MetricsRegistry {
    MetricsRegistry::with_prometheus(BTreeSet::from([listed_org()]), &config(tenant_labels, cap))
        .unwrap()
}

fn series_of(text: &str, name: &str) -> Vec<String> {
    let prefix = format!("{name}{{");
    text.lines()
        .filter(|line| line.starts_with(&prefix))
        .map(str::to_owned)
        .collect()
}

fn value_of(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(series))
        .and_then(|rest| rest.trim().parse().ok())
        .unwrap_or_else(|| panic!("no series {series} in:\n{text}"))
}

fn sum_of(text: &str, name: &str) -> f64 {
    series_of(text, name)
        .iter()
        .filter_map(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
        .sum()
}

fn exposes(text: &str, name: &str) -> bool {
    let header = format!("# TYPE {name} ");
    text.lines().any(|line| line.starts_with(&header))
}

fn exposed_names(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.strip_prefix("# TYPE "))
        .filter_map(|rest| rest.split(' ').next())
        .map(str::to_owned)
        .collect()
}

struct FakeStats {
    counts: PlatformCounts,
    budgets: Vec<OrgBudgetBalance>,
    count_reads: AtomicUsize,
    budget_asks: AtomicUsize,
}

impl FakeStats {
    fn new(budgets: Vec<OrgBudgetBalance>) -> Arc<FakeStats> {
        Arc::new(FakeStats {
            counts: PlatformCounts {
                active_users: 7,
                total_users: 9,
                teams: 3,
                team_members: 11,
            },
            budgets,
            count_reads: AtomicUsize::new(0),
            budget_asks: AtomicUsize::new(0),
        })
    }
}

impl PlatformStats for FakeStats {
    fn counts(&self) -> BoxFuture<'_, Result<PlatformCounts, StatsError>> {
        self.count_reads.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Ok(self.counts) })
    }

    fn org_budgets<'a>(
        &'a self,
        _orgs: &'a [OrgId],
    ) -> BoxFuture<'a, Result<Vec<OrgBudgetBalance>, StatsError>> {
        self.budget_asks.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Ok(self.budgets.clone()) })
    }
}

fn balance(org: OrgId, remaining: i64, max: i64, hours: Option<f64>) -> OrgBudgetBalance {
    OrgBudgetBalance {
        org,
        remaining: Decimal::from(remaining),
        max: Decimal::from(max),
        remaining_hours: hours,
    }
}

enum Row {
    Exposed(&'static str, &'static [&'static str]),
    Absent(&'static str, &'static [&'static str]),
}

/// The disposition table of plan Task 34, one row per old metric (or family of them).
const ROWS: &[Row] = &[
    Row::Exposed(
        "litellm_proxy_total_requests_metric, litellm_proxy_failed_requests_metric, litellm_requests_metric",
        &["litellm_requests_total", "litellm_request_failures_total"],
    ),
    Row::Exposed(
        "litellm_llm_api_failed_requests_metric",
        &["litellm_upstream_failures_total"],
    ),
    Row::Exposed(
        "litellm_llm_api_latency_metric, litellm_request_total_latency_metric, litellm_llm_api_time_to_first_token_metric, litellm_overhead_latency_metric",
        &[
            "litellm_upstream_duration_seconds",
            "litellm_request_duration_seconds",
            "litellm_ttft_seconds",
            "litellm_gateway_overhead_seconds",
        ],
    ),
    Row::Exposed(
        "litellm_overhead_with_guardrails_latency_metric",
        &["litellm_overhead_with_guardrails_seconds"],
    ),
    Row::Absent(
        "litellm_request_queue_time_seconds",
        &["litellm_request_queue_time_seconds"],
    ),
    Row::Exposed("litellm_spend_metric", &["litellm_spend_total"]),
    Row::Exposed("litellm_*_tokens_metric", &["litellm_tokens_total"]),
    Row::Exposed(
        "litellm_images_generated_metric, litellm_video_duration_seconds_metric",
        &[
            "litellm_images_generated_total",
            "litellm_video_duration_seconds_total",
        ],
    ),
    Row::Exposed("litellm_deployment_state", &["litellm_deployment_state"]),
    Row::Exposed(
        "litellm_deployment_tpm_limit, litellm_deployment_rpm_limit",
        &[
            "litellm_deployment_tpm_limit",
            "litellm_deployment_rpm_limit",
        ],
    ),
    Row::Exposed(
        "litellm_deployment_cooled_down",
        &["litellm_deployment_cooled_down"],
    ),
    Row::Exposed(
        "litellm_deployment_success_responses, litellm_deployment_failure_responses, litellm_deployment_total_requests",
        &[
            "litellm_deployment_success_responses_total",
            "litellm_deployment_failure_responses_total",
            "litellm_deployment_total_requests_total",
        ],
    ),
    Row::Exposed(
        "litellm_deployment_successful_fallbacks, litellm_deployment_failed_fallbacks",
        &[
            "litellm_deployment_successful_fallbacks_total",
            "litellm_deployment_failed_fallbacks_total",
        ],
    ),
    Row::Exposed(
        "litellm_deployment_latency_per_output_token",
        &["litellm_deployment_latency_per_output_token_seconds"],
    ),
    Row::Absent(
        "litellm_remaining_*_budget_metric, *_max_budget_metric, *_budget_remaining_hours_metric of team, key, user, customer",
        &[
            "litellm_remaining_team_budget_metric",
            "litellm_team_max_budget_metric",
            "litellm_team_budget_remaining_hours_metric",
            "litellm_remaining_api_key_budget_metric",
            "litellm_api_key_max_budget_metric",
            "litellm_api_key_budget_remaining_hours_metric",
            "litellm_remaining_user_budget_metric",
            "litellm_remaining_customer_budget_metric",
        ],
    ),
    Row::Exposed(
        "the whitelisted organization version of the budget metrics",
        &[
            "litellm_org_remaining_budget",
            "litellm_org_max_budget",
            "litellm_org_budget_remaining_hours",
        ],
    ),
    Row::Absent(
        "litellm_provider_remaining_budget_metric",
        &["litellm_provider_remaining_budget_metric"],
    ),
    Row::Absent(
        "litellm_remaining_requests/tokens_metric, *_rate_limit_allowed/used_metric",
        &[
            "litellm_remaining_requests_metric",
            "litellm_remaining_tokens_metric",
            "litellm_requests_rate_limit_allowed_metric",
            "litellm_tokens_rate_limit_used_metric",
        ],
    ),
    Row::Exposed(
        "the rate limit gauges, renamed",
        &["litellm_ratelimit_rejections_total"],
    ),
    Row::Exposed(
        "litellm_guardrail_latency_seconds, _errors_total, _requests_total",
        &[
            "litellm_guardrail_latency_seconds",
            "litellm_guardrail_errors_total",
            "litellm_guardrail_requests_total",
        ],
    ),
    Row::Exposed(
        "litellm_mcp_tool_calls_total, litellm_mcp_tool_call_spend_metric",
        &[
            "litellm_mcp_tool_calls_total",
            "litellm_mcp_tool_call_spend_metric",
        ],
    ),
    Row::Exposed(
        "litellm_cache_hits/misses_metric",
        &["litellm_cache_hits_total", "litellm_cache_misses_total"],
    ),
    Row::Exposed(
        "litellm_callback_logging_failures_metric",
        &[
            "litellm_integration_delivery_failures_total",
            "litellm_integration_lag_seconds",
            "litellm_integration_dlq_total",
        ],
    ),
    Row::Exposed(
        "litellm_zero_cost_requests_total",
        &["litellm_zero_cost_requests_total"],
    ),
    Row::Exposed(
        "litellm_active_users, litellm_total_users, litellm_teams_count, litellm_team_members_metric",
        &[
            "litellm_active_users",
            "litellm_total_users",
            "litellm_teams_count",
            "litellm_team_members_metric",
        ],
    ),
    Row::Exposed(
        "the service metrics litellm_{service}_*",
        &["litellm_dependency_latency_seconds"],
    ),
    Row::Absent(
        "the redis circuit breaker metrics",
        &[
            "litellm_redis_circuit_breaker_state",
            "litellm_redis_circuit_breaker_transitions",
            "litellm_redis_circuit_breaker_failures",
        ],
    ),
    Row::Absent(
        "*_spend_update_queue_size",
        &[
            "litellm_in_memory_spend_update_queue_size",
            "litellm_redis_spend_update_queue_size",
        ],
    ),
    Row::Exposed(
        "litellm_managed_file_*, litellm_managed_batch_*, litellm_check_batch_cost_*",
        &[
            "litellm_managed_file_created_total",
            "litellm_managed_batch_created_total",
            "litellm_check_batch_cost_checks_total",
        ],
    ),
];

const TABLE_ABSENT: [&str; 11] = [
    "litellm_request_queue_time_seconds",
    "litellm_remaining_*_budget_metric",
    "*_max_budget_metric",
    "*_budget_remaining_hours_metric",
    "litellm_provider_remaining_budget_metric",
    "litellm_remaining_requests_metric",
    "litellm_remaining_tokens_metric",
    "*_rate_limit_allowed_metric",
    "*_rate_limit_used_metric",
    "litellm_redis_circuit_breaker_*",
    "*_spend_update_queue_size",
];

const FAMILY_LABELS: &[&str] = &["server"];

fn register_other_phase_families(registry: &MetricsRegistry) {
    for (name, help) in [
        ("litellm_mcp_tool_calls_total", "MCP tool calls."),
        ("litellm_mcp_tool_call_spend_metric", "MCP tool call spend."),
        ("litellm_managed_file_created_total", "Managed files."),
        ("litellm_managed_batch_created_total", "Managed batches."),
        (
            "litellm_check_batch_cost_checks_total",
            "Batch cost checks.",
        ),
    ] {
        registry
            .register_family(name, help, FAMILY_LABELS)
            .unwrap()
            .with_label_values(&["s1"])
            .inc();
    }
}

fn drive(registry: &MetricsRegistry, listed: OrgId) {
    let l = labels(None, TenantDims::default());
    registry.request(&l, &outcome(StatusClass::Success));
    registry.request(&l, &outcome(StatusClass::ServerError));
    registry.cache(&l, true);
    registry.cache(&l, false);
    registry.upstream_failure(&l, StatusClass::ServerError);
    registry.overhead_with_guardrails(&l, Duration::from_millis(4));
    let d = deployment(Some(listed), "01DEPLOYMENT");
    registry.media_units(MEDIA_IMAGES_GENERATED, &d, 2);
    registry.media_units(MEDIA_VIDEO_SECONDS, &d, 3);
    registry.deployment_attempt(&d, AttemptOutcome::Success);
    registry.deployment_attempt(&d, AttemptOutcome::Failure);
    registry.fallback_outcome(true);
    registry.fallback_outcome(false);
    registry.latency_per_output_token(&d, Duration::from_millis(7));
    registry.zero_cost_request(&d);
    registry.ratelimit_rejected("team");
    registry.guardrail(
        "content_filter",
        Mode::PreCall,
        GuardrailStatus::FailedOpen,
        Duration::from_millis(9),
    );
    registry.integration_delivery("webhook", DeliveryOutcome::Retryable);
    registry.integration_lag("webhook", Duration::from_secs(12));
    registry.integration_dlq("webhook");
    registry.dependency_latency("postgres", Duration::from_millis(2));
    register_other_phase_families(registry);
}

#[test]
fn absent_by_design_is_the_tables_list() {
    assert_eq!(ABSENT_BY_DESIGN.as_slice(), TABLE_ABSENT.as_slice());
}

#[tokio::test]
async fn every_row_of_the_disposition_table_is_registered_renamed_or_listed_absent() {
    let listed = OrgId::new(Ulid::new());
    let mut world = crate::app::router::fixture::World::new();
    let g = group(&mut world, "chat");
    world.deployment_with(g, "openai", |d| {
        d.rpm = Some(60);
        d.tpm = Some(1_000);
    });
    let t = start(world, "map_rows", BTreeSet::new()).await;
    let registry = MetricsRegistry::new(BTreeSet::from([listed])).unwrap();
    registry.register_source("deployment_state", Arc::new(t.source));
    registry.register_source("deployment_capacity", Arc::new(t.capacity));
    let stats = FakeStats::new(vec![balance(listed, 75, 100, Some(12.5))]);
    registry.register_source(
        "platform_counts",
        Arc::new(PlatformCountsSource::new(stats.clone(), COUNTS_TTL)),
    );
    registry.register_source(
        "org_budget",
        Arc::new(OrgBudgetSource::new(stats, &BTreeSet::from([listed]))),
    );
    drive(&registry, listed);
    let text = registry.scrape().await;

    for row in ROWS {
        match row {
            Row::Exposed(old, names) => {
                for name in *names {
                    assert!(
                        exposes(&text, name),
                        "{old}: {name} is not exposed:\n{text}"
                    );
                }
            }
            Row::Absent(old, names) => {
                for name in *names {
                    assert!(
                        is_absent_by_design(name),
                        "{old}: {name} is not listed absent"
                    );
                    assert!(!exposes(&text, name), "{old}: {name} is exposed:\n{text}");
                }
            }
        }
    }
    for name in exposed_names(&text) {
        assert!(
            !is_absent_by_design(&name),
            "{name} is exposed but listed absent"
        );
    }
    drop(t.fx);
}

#[test]
fn deployment_counters_and_latency_per_output_token_follow_attempt_settlement() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let d = deployment(None, "01DEP");
    registry.deployment_attempt(&d, AttemptOutcome::Failure);
    registry.deployment_attempt(&d, AttemptOutcome::Success);
    registry.latency_per_output_token(&d, Duration::from_millis(20));
    let text = registry.render();
    let series = r#"{deployment="01DEP",model_group="chat",provider="openai"}"#;
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_deployment_failure_responses_total{series}")
        ),
        1.0,
        "{text}"
    );
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_deployment_success_responses_total{series}")
        ),
        1.0,
        "{text}"
    );
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_deployment_total_requests_total{series}")
        ),
        2.0,
        "{text}"
    );
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_deployment_latency_per_output_token_seconds_count{series}")
        ),
        1.0,
        "{text}"
    );
    registry.fallback_outcome(true);
    registry.fallback_outcome(true);
    registry.fallback_outcome(false);
    let text = registry.render();
    assert!(
        text.contains("litellm_deployment_successful_fallbacks_total 2\n"),
        "{text}"
    );
    assert!(
        text.contains("litellm_deployment_failed_fallbacks_total 1\n"),
        "{text}"
    );
}

#[test]
fn private_org_deployments_and_failures_fold_unless_whitelisted() {
    let listed = OrgId::new(Ulid::new());
    let private = OrgId::new(Ulid::new());
    let registry = MetricsRegistry::new(BTreeSet::from([listed])).unwrap();
    for org in [listed, private] {
        let mut d = deployment(Some(org), &format!("dep-of-{org}"));
        d.model_group = format!("alias-of-{org}");
        d.provider = format!("provider-of-{org}");
        registry.deployment_attempt(&d, AttemptOutcome::Failure);
        registry.latency_per_output_token(&d, Duration::from_millis(1));
        let l = RequestLabels {
            model_group: d.model_group.clone(),
            provider: d.provider.clone(),
            ..labels(Some(org), TenantDims::default())
        };
        registry.upstream_failure(&l, StatusClass::ClientError);
    }
    let text = registry.render();
    assert!(text.contains(&format!("dep-of-{listed}")), "{text}");
    assert!(!text.contains(&private.to_string()), "{text}");
    assert!(
        text.contains(
            r#"litellm_deployment_failure_responses_total{deployment="org_private",model_group="org_private",provider="org_private"} 1"#
        ),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_upstream_failures_total{model_group="org_private",provider="org_private",status_class="4xx"} 1"#
        ),
        "{text}"
    );
}

#[tokio::test]
async fn capacity_gauges_skip_unknown_limits() {
    let mut world = crate::app::router::fixture::World::new();
    let g = group(&mut world, "chat");
    let sized = world.deployment_with(g, "openai", |d| {
        d.rpm = Some(120);
        d.tpm = Some(50_000);
    });
    let unknown = world.deployment(g, "anthropic");
    let t = start(world, "map_capacity", BTreeSet::new()).await;
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.register_source("deployment_capacity", Arc::new(t.capacity));
    let text = registry.scrape().await;
    let line =
        |name: &str, id| format!(r#"{name}{{deployment="{id}",model_group="chat",provider="#);
    assert!(
        text.contains(&line("litellm_deployment_rpm_limit", sized)),
        "{text}"
    );
    assert!(
        text.contains(&line("litellm_deployment_tpm_limit", sized)),
        "{text}"
    );
    for name in [
        "litellm_deployment_rpm_limit",
        "litellm_deployment_tpm_limit",
    ] {
        assert!(
            !text.contains(&line(name, unknown)),
            "{name} of the unknown one:\n{text}"
        );
    }
    assert!(
        text.contains(&line("litellm_deployment_cooled_down", unknown)),
        "{text}"
    );
    drop(t.fx);
}

#[tokio::test]
async fn org_budget_gauges_exist_only_for_whitelisted_orgs() {
    let listed = OrgId::new(Ulid::new());
    let other = OrgId::new(Ulid::new());
    let stats = FakeStats::new(vec![
        balance(listed, 75, 100, Some(12.5)),
        balance(other, 1, 2, Some(1.0)),
    ]);
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.register_source(
        "org_budget",
        Arc::new(OrgBudgetSource::new(
            stats.clone(),
            &BTreeSet::from([listed]),
        )),
    );
    let text = registry.scrape().await;
    assert!(
        text.contains(&format!(
            r#"litellm_org_remaining_budget{{org="{listed}"}} 75"#
        )),
        "{text}"
    );
    assert!(
        text.contains(&format!(r#"litellm_org_max_budget{{org="{listed}"}} 100"#)),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            r#"litellm_org_budget_remaining_hours{{org="{listed}"}} 12.5"#
        )),
        "{text}"
    );
    assert!(!text.contains(&other.to_string()), "{text}");

    let none = MetricsRegistry::new(BTreeSet::new()).unwrap();
    none.register_source(
        "org_budget",
        Arc::new(OrgBudgetSource::new(stats.clone(), &BTreeSet::new())),
    );
    let before = stats.budget_asks.load(Ordering::SeqCst);
    let text = none.scrape().await;
    assert!(!text.contains("litellm_org_"), "{text}");
    assert_eq!(
        stats.budget_asks.load(Ordering::SeqCst),
        before,
        "no whitelist, no read"
    );
}

#[tokio::test]
async fn a_budget_that_never_resets_has_no_remaining_hours() {
    let listed = OrgId::new(Ulid::new());
    let stats = FakeStats::new(vec![balance(listed, 5, 10, None)]);
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.register_source(
        "org_budget",
        Arc::new(OrgBudgetSource::new(stats, &BTreeSet::from([listed]))),
    );
    let text = registry.scrape().await;
    assert!(text.contains("litellm_org_remaining_budget{"), "{text}");
    assert!(
        !text.contains("litellm_org_budget_remaining_hours"),
        "{text}"
    );
}

#[test]
fn guardrail_label_is_the_driver_name_not_the_instance_name() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.guardrail(
        "content_filter",
        Mode::PostCall,
        GuardrailStatus::Success,
        Duration::from_millis(3),
    );
    registry.guardrail(
        "content_filter",
        Mode::PostCall,
        GuardrailStatus::FailedClosed,
        Duration::from_millis(3),
    );
    let text = registry.render();
    let series = r#"{guardrail_name="content_filter",mode="post_call","#;
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_guardrail_requests_total{series}status=\"success\"}}")
        ),
        1.0,
        "{text}"
    );
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_guardrail_requests_total{series}status=\"failed_closed\"}}")
        ),
        1.0,
        "{text}"
    );
    assert_eq!(
        value_of(
            &text,
            &format!("litellm_guardrail_errors_total{series}status=\"failed_closed\"}}")
        ),
        1.0,
        "{text}"
    );
    assert!(
        !text.contains(r#"litellm_guardrail_errors_total{guardrail_name="content_filter",mode="post_call",status="success""#),
        "a success is not an error: {text}"
    );
    assert_eq!(
        series_of(&text, "litellm_guardrail_latency_seconds_count").len(),
        2,
        "{text}"
    );
}

#[test]
fn guardrail_and_integration_names_are_never_labels() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.guardrail(
        "content_filter",
        Mode::PreCall,
        GuardrailStatus::Flagged,
        Duration::from_millis(1),
    );
    registry.integration_delivery("webhook", DeliveryOutcome::PermanentBatch);
    registry.integration_delivery("webhook", DeliveryOutcome::Delivered);
    registry.integration_dlq("webhook");
    let text = registry.render();
    assert!(!text.contains("tenant_secret_name"), "{text}");
    assert_eq!(
        value_of(
            &text,
            r#"litellm_integration_delivery_failures_total{integration_kind="webhook"}"#
        ),
        1.0,
        "a delivered batch is not a failure: {text}"
    );
    for line in text
        .lines()
        .filter(|line| line.starts_with("litellm_integration_"))
    {
        assert!(line.contains("integration_kind=\"webhook\""), "{line}");
        assert!(
            !line.contains("destination") && !line.contains("integration_id"),
            "{line}"
        );
    }
}

#[test]
fn defaults_have_no_tenant_labels() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let dims = TenantDims {
        org: Some(listed_org()),
        team: Some("team-a".to_owned()),
        key_alias: Some("key-a".to_owned()),
        user: Some("user-a".to_owned()),
        end_user: Some("end-a".to_owned()),
        tag: Some("tag-a".to_owned()),
    };
    registry.request(&labels(None, dims), &outcome(StatusClass::ServerError));
    let text = registry.render();
    for forbidden in [
        "team",
        "key_alias",
        "user",
        "end_user",
        "tag-a",
        "request_id",
    ] {
        assert!(!text.contains(forbidden), "{forbidden} in:\n{text}");
    }
    assert!(
        !exposes(&text, "litellm_metric_series_folded_total")
            || series_of(&text, "litellm_metric_series_folded_total").is_empty()
    );
    assert_eq!(PrometheusConfig::default().max_series_per_metric(), 10_000);
}

#[test]
fn tenant_labels_fold_at_the_series_cap() {
    let registry = tenant_registry(&["team"], 10);
    for index in 0..11 {
        registry.request(
            &labels(None, team(&format!("team-{index:02}"))),
            &outcome(StatusClass::Success),
        );
    }
    let text = registry.render();
    let requests = series_of(&text, "litellm_requests_total");
    assert_eq!(requests.len(), 11, "{text}");
    assert_eq!(
        requests
            .iter()
            .filter(|line| line.contains(r#"team="other""#))
            .count(),
        1,
        "{text}"
    );
    assert!(
        !requests.iter().any(|line| line.contains("team-10")),
        "the 11th team has no series of its own: {text}"
    );
    assert_eq!(
        value_of(
            &text,
            r#"litellm_metric_series_folded_total{metric="litellm_requests_total"}"#
        ),
        1.0,
        "{text}"
    );

    registry.request(
        &labels(None, team("team-10")),
        &outcome(StatusClass::Success),
    );
    registry.request(
        &labels(None, team("team-00")),
        &outcome(StatusClass::Success),
    );
    let text = registry.render();
    assert_eq!(
        series_of(&text, "litellm_requests_total").len(),
        11,
        "{text}"
    );
    assert_eq!(
        value_of(
            &text,
            r#"litellm_metric_series_folded_total{metric="litellm_requests_total"}"#
        ),
        2.0,
        "{text}"
    );
    let known = series_of(&text, "litellm_requests_total")
        .into_iter()
        .find(|line| line.contains(r#"team="team-00""#))
        .unwrap();
    assert!(
        known.ends_with(" 2"),
        "a team that had its series keeps it: {known}"
    );
    let other = series_of(&text, "litellm_requests_total")
        .into_iter()
        .find(|line| line.contains(r#"team="other""#))
        .unwrap();
    assert!(other.ends_with(" 2"), "{other}");
    for name in TENANT_METRICS {
        assert!(series_of(&text, name).len() <= 12, "{name}: {text}");
    }
}

#[test]
fn series_count_is_bounded_under_adversarial_label_values() {
    let cap = 1_000;
    let registry = tenant_registry(&["team", "tag"], cap);
    for index in 0..10_000 {
        let dims = TenantDims {
            team: Some(format!("{index}\"\n\\{}", "x".repeat(5_000))),
            tag: Some(format!("tag-{index}")),
            ..caller()
        };
        registry.request(&labels(None, dims), &outcome(StatusClass::ServerError));
    }
    let text = registry.render();
    for name in TENANT_METRICS {
        let series = series_of(&text, name);
        assert!(series.len() <= cap + 2, "{name}: {} series", series.len());
    }
    assert!(
        text.lines().all(|line| line.len() < 1_024),
        "label values are bounded in length"
    );
    let folded = value_of(
        &text,
        r#"litellm_metric_series_folded_total{metric="litellm_requests_total"}"#,
    );
    assert_eq!(folded, 9_000.0, "every request beyond the cap folds");
}

#[test]
fn request_id_label_is_rejected_by_config_validation() {
    let refused = PrometheusConfig::new(
        &["team".to_owned(), "request_id".to_owned()],
        100,
        &BTreeMap::new(),
    );
    assert_eq!(refused, Err(MappingError::RequestIdLabel));
    let per_metric = BTreeMap::from([(
        "litellm_requests_total".to_owned(),
        vec!["request_id".to_owned()],
    )]);
    assert_eq!(
        PrometheusConfig::new(&["team".to_owned()], 100, &per_metric),
        Err(MappingError::RequestIdLabel)
    );
    assert_eq!(
        PrometheusConfig::new(&["colour".to_owned()], 100, &BTreeMap::new()),
        Err(MappingError::UnknownTenantLabel("colour".to_owned()))
    );
    assert_eq!(
        PrometheusConfig::new(&[], 0, &BTreeMap::new()),
        Err(MappingError::ZeroSeriesCap)
    );
}

#[test]
fn per_metric_label_subset_cannot_widen() {
    let widen = BTreeMap::from([(
        "litellm_requests_total".to_owned(),
        vec!["team".to_owned(), "user".to_owned()],
    )]);
    assert!(matches!(
        PrometheusConfig::new(&["team".to_owned()], 100, &widen),
        Err(MappingError::WidenedLabels { .. })
    ));
    let unknown = BTreeMap::from([(
        "litellm_cache_hits_total".to_owned(),
        vec!["team".to_owned()],
    )]);
    assert!(matches!(
        PrometheusConfig::new(&["team".to_owned()], 100, &unknown),
        Err(MappingError::UnknownMetric(_))
    ));

    let narrow = BTreeMap::from([("litellm_requests_total".to_owned(), vec!["team".to_owned()])]);
    let config =
        PrometheusConfig::new(&["team".to_owned(), "user".to_owned()], 100, &narrow).unwrap();
    let registry =
        MetricsRegistry::with_prometheus(BTreeSet::from([listed_org()]), &config).unwrap();
    let dims = TenantDims {
        team: Some("team-a".to_owned()),
        user: Some("user-a".to_owned()),
        ..caller()
    };
    registry.request(&labels(None, dims), &outcome(StatusClass::Success));
    let text = registry.render();
    let requests = series_of(&text, "litellm_requests_total");
    assert!(
        requests[0].contains(r#"team="team-a""#) && !requests[0].contains("user="),
        "{text}"
    );
    let spend = series_of(&text, "litellm_spend_total");
    assert!(
        spend[0].contains(r#"team="team-a""#) && spend[0].contains(r#"user="user-a""#),
        "a counter without a subset keeps all the tenant labels: {text}"
    );
}

#[test]
fn tenant_values_missing_from_a_request_are_none() {
    let registry = tenant_registry(&["team", "end_user"], 10);
    registry.request(
        &labels(None, team("team-a")),
        &outcome(StatusClass::Success),
    );
    let text = registry.render();
    assert!(
        text.contains(r#"end_user="none""#) && text.contains(r#"team="team-a""#),
        "{text}"
    );
}

#[test]
fn registered_families_are_idempotent_and_limited_to_the_reserved_prefixes() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    let first = registry
        .register_family(
            "litellm_mcp_tool_calls_total",
            "MCP tool calls.",
            FAMILY_LABELS,
        )
        .unwrap();
    let second = registry
        .register_family(
            "litellm_mcp_tool_calls_total",
            "MCP tool calls.",
            FAMILY_LABELS,
        )
        .unwrap();
    first.with_label_values(&["a"]).inc();
    second.with_label_values(&["a"]).inc();
    let text = registry.render();
    assert!(
        text.contains(r#"litellm_mcp_tool_calls_total{server="a"} 2"#),
        "{text}"
    );
    assert_eq!(
        registry
            .register_family("litellm_mcp_tool_calls_total", "MCP tool calls.", &["tool"])
            .unwrap_err(),
        MappingError::FamilyLabelMismatch("litellm_mcp_tool_calls_total".to_owned())
    );
    assert_eq!(
        registry
            .register_family("litellm_requests_total", "Not reserved.", FAMILY_LABELS)
            .unwrap_err(),
        MappingError::NotReserved("litellm_requests_total".to_owned())
    );
}

#[tokio::test]
async fn global_counters_have_no_labels() {
    let stats = FakeStats::new(Vec::new());
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.register_source(
        "platform_counts",
        Arc::new(PlatformCountsSource::new(stats.clone(), COUNTS_TTL)),
    );
    let text = registry.scrape().await;
    for (name, value) in [
        ("litellm_active_users", 7),
        ("litellm_total_users", 9),
        ("litellm_teams_count", 3),
        ("litellm_team_members_metric", 11),
    ] {
        assert!(
            text.contains(&format!("\n{name} {value}\n")),
            "{name}:\n{text}"
        );
        assert!(
            !text.contains(&format!("{name}{{")),
            "{name} carries labels:\n{text}"
        );
    }
}

#[tokio::test]
async fn platform_counts_are_read_once_per_ttl() {
    let stats = FakeStats::new(Vec::new());
    let cached = PlatformCountsSource::new(stats.clone(), Duration::from_secs(3_600));
    cached.collect().await;
    cached.collect().await;
    assert_eq!(stats.count_reads.load(Ordering::SeqCst), 1);

    let uncached = PlatformCountsSource::new(stats.clone(), Duration::ZERO);
    uncached.collect().await;
    uncached.collect().await;
    assert_eq!(stats.count_reads.load(Ordering::SeqCst), 3);
}

fn other_org() -> OrgId {
    OrgId::new(Ulid::from_parts(2, 2))
}

fn asserted(org: Option<OrgId>) -> TenantDims {
    TenantDims {
        org,
        team: Some("secret-team".to_owned()),
        key_alias: Some("secret-key".to_owned()),
        user: Some("secret-user".to_owned()),
        end_user: Some("forged-end-user".to_owned()),
        tag: Some("forged-tag".to_owned()),
    }
}

#[test]
fn a_caller_outside_the_whitelist_gets_org_private_for_every_tenant_label() {
    let registry = tenant_registry(&["team", "key_alias", "user", "end_user", "tag"], 10);
    for org in [Some(other_org()), None] {
        registry.request(
            &labels(None, asserted(org)),
            &outcome(StatusClass::ServerError),
        );
    }
    let text = registry.render();
    for label in ["team", "key_alias", "user", "end_user", "tag"] {
        assert!(
            text.contains(&format!(r#"{label}="org_private""#)),
            "{label}: {text}"
        );
    }
    for leaked in [
        "secret-team",
        "secret-key",
        "secret-user",
        "forged-end-user",
        "forged-tag",
    ] {
        assert!(!text.contains(leaked), "{leaked} leaked:\n{text}");
    }
    assert!(
        series_of(&text, "litellm_metric_series_folded_total").is_empty(),
        "a caller outside the whitelist uses no quota: {text}"
    );
}

#[test]
fn a_whitelisted_caller_keeps_the_values_it_asserts() {
    let registry = tenant_registry(&["team", "tag"], 10);
    registry.request(
        &labels(None, asserted(Some(listed_org()))),
        &outcome(StatusClass::Success),
    );
    let text = registry.render();
    assert!(
        text.contains(r#"tag="forged-tag""#) && text.contains(r#"team="secret-team""#),
        "{text}"
    );
}

#[test]
fn one_orgs_quota_does_not_take_another_orgs_series() {
    let first = listed_org();
    let second = OrgId::new(Ulid::from_parts(3, 3));
    let registry =
        MetricsRegistry::with_prometheus(BTreeSet::from([first, second]), &config(&["team"], 2))
            .unwrap();
    let dims = |org: OrgId, name: &str| TenantDims {
        org: Some(org),
        team: Some(name.to_owned()),
        ..TenantDims::default()
    };
    for index in 0..5 {
        registry.request(
            &labels(None, dims(first, &format!("first-{index}"))),
            &outcome(StatusClass::Success),
        );
    }
    registry.request(
        &labels(None, dims(second, "second-own")),
        &outcome(StatusClass::Success),
    );
    let text = registry.render();
    let requests = series_of(&text, "litellm_requests_total");
    assert!(
        requests
            .iter()
            .any(|line| line.contains(r#"team="second-own""#)),
        "the other organization still gets its own series: {text}"
    );
    assert_eq!(
        value_of(
            &text,
            r#"litellm_metric_series_folded_total{metric="litellm_requests_total"}"#
        ),
        3.0,
        "only the organization that filled its quota folds: {text}"
    );
}

#[test]
fn private_deployments_do_not_name_their_provider_in_zero_cost_and_media() {
    let registry = MetricsRegistry::new(BTreeSet::from([listed_org()])).unwrap();
    let with = |org: Option<OrgId>, provider: &str| DeploymentLabel {
        org,
        model_group: "chat".to_owned(),
        provider: provider.to_owned(),
        deployment: "01DEP".to_owned(),
    };
    for deployment in [
        with(None, "platform-provider"),
        with(Some(listed_org()), "listed-provider"),
        with(Some(other_org()), "tenant-provider"),
    ] {
        registry.zero_cost_request(&deployment);
        registry.media_units(MEDIA_IMAGES_GENERATED, &deployment, 1);
        registry.media_units(MEDIA_VIDEO_SECONDS, &deployment, 1);
    }
    let text = registry.render();
    assert!(!text.contains("tenant-provider"), "{text}");
    for name in [
        "litellm_zero_cost_requests_total",
        "litellm_images_generated_total",
        "litellm_video_duration_seconds_total",
    ] {
        for provider in ["platform-provider", "listed-provider", "org_private"] {
            assert_eq!(
                value_of(&text, &format!(r#"{name}{{provider="{provider}"}}"#)),
                1.0,
                "{name} {provider}: {text}"
            );
        }
    }
}
