//! The daily spend capture check (plan Task 67, design §8.22.2): the gateway's captured spend
//! against the provider's bill, its gauge and its alert, and the OpenAI costs request.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use jiff::civil::Date;
use litellm_app::alerting::{ProviderBill, SpendCaptureCheck};
use litellm_infra_alerting::OpenAiCosts;
use litellm_infra_alerting::openai_costs::{COSTS_URL, check_endpoint, parse_total};
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_infra_postgres::spend_alerts::PgSpendAlerts;
use litellm_ports::alerting::{BillingSource, BillingSourceError};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::telemetry::ServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::{
    Behavior, FakeGuardrailVendor, LoopbackEgressProvider,
};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use url::Url;

use crate::infra_alerting::basic::Db;
use crate::support::bounded;

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

struct Bill(Result<Decimal, BillingSourceError>);

impl BillingSource for Bill {
    fn billed(&self, _day: Date) -> BoxFuture<'_, Result<Decimal, BillingSourceError>> {
        let answer = self.0.clone();
        Box::pin(async move { answer })
    }
}

#[derive(Default)]
struct Gauge(Mutex<BTreeMap<String, Option<f64>>>);

impl Gauge {
    fn get(&self, provider: &str) -> Option<Option<f64>> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(provider)
            .copied()
    }
}

impl ServiceMetrics for Gauge {
    fn spend_capture_rate(&self, provider: &str, ratio: Option<f64>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(provider.to_owned(), ratio);
    }

    fn integration_delivery(&self, _: &'static str, _: litellm_ports::telemetry::DeliveryOutcome) {}
    fn integration_lag(&self, _: &'static str, _: std::time::Duration) {}
    fn integration_dlq(&self, _: &'static str) {}
    fn license_deferred_events(&self, _: &'static str, _: u64) {}
    fn guardrail(
        &self,
        _: &'static str,
        _: litellm_domain::guardrails::Mode,
        _: litellm_domain::guardrails::failure::GuardrailStatus,
        _: std::time::Duration,
    ) {
    }
    fn alert_sent(
        &self,
        _: litellm_domain::alerting::AlertType,
        _: litellm_domain::alerting::Level,
    ) {
    }
    fn alert_suppressed(
        &self,
        _: litellm_domain::alerting::AlertType,
        _: litellm_ports::telemetry::Suppressed,
    ) {
    }
    fn outbox_depth(&self, _: u64) {}
    fn deployment_cooldown_opened(&self, _: &str) {}
    fn deployment_attempt(
        &self,
        _: &litellm_ports::telemetry::DeploymentLabel,
        _: litellm_ports::telemetry::AttemptOutcome,
    ) {
    }
    fn fallback_outcome(&self, _: bool) {}
    fn k8s_pods(&self, _: &str, _: u32) {}
    fn k8s_dns_error(&self) {}
    fn upstream_failure(
        &self,
        _: &litellm_ports::telemetry::RequestLabels,
        _: litellm_ports::telemetry::StatusClass,
    ) {
    }
    fn latency_per_output_token(
        &self,
        _: &litellm_ports::telemetry::DeploymentLabel,
        _: std::time::Duration,
    ) {
    }
    fn zero_cost_request(&self, _: &litellm_ports::telemetry::DeploymentLabel) {}
    fn ratelimit_rejected(&self, _: &'static str) {}
    fn dependency_latency(&self, _: &'static str, _: std::time::Duration) {}
    fn overhead_with_guardrails(
        &self,
        _: &litellm_ports::telemetry::RequestLabels,
        _: std::time::Duration,
    ) {
    }
    fn media_units(&self, _: &'static str, _: &litellm_ports::telemetry::DeploymentLabel, _: u64) {}
    fn oversize_input(&self, _: &'static str) {}
    fn metric_series_folded(&self, _: &'static str) {}
    fn session_summary_write_failed(&self) {}
}

struct Now(jiff::Timestamp);

impl Clock for Now {
    fn now(&self) -> jiff::Timestamp {
        self.0
    }
}

struct Rig {
    db: Db,
    gauge: Arc<Gauge>,
    spend: Arc<PgSpendAlerts>,
    clock: Arc<dyn Clock>,
}

async fn rig(case: &str) -> Rig {
    let db = Db::open(case).await;
    let clock: Arc<dyn Clock> = Arc::new(Now("2026-11-21T01:15:00Z".parse().unwrap()));
    let spend = Arc::new(PgSpendAlerts::new(&db.pools));
    Rig {
        db,
        gauge: Arc::new(Gauge::default()),
        spend,
        clock,
    }
}

impl Rig {
    fn check(&self, providers: Vec<ProviderBill>, threshold: &str) -> SpendCaptureCheck {
        SpendCaptureCheck::new(
            self.spend.clone(),
            providers,
            Arc::new(PgOpsAlertWriter::new(&self.db.pools, self.clock.clone())),
            self.gauge.clone(),
            self.clock.clone(),
            dec(threshold),
        )
    }

    async fn rollup(&self, provider: &str, day: &str, cost: &str) {
        sqlx::query!(
            "INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start, resource_kind,
                                        resource_id, provider, cost)
             VALUES ('org_team', gen_random_uuid()::text, 'day', $1::text::date, 'model_group',
                     gen_random_uuid(), $2, $3)",
            day,
            provider,
            dec(cost)
        )
        .execute(&self.db.pool)
        .await
        .unwrap();
    }

    async fn rows(&self) -> Vec<(String, Decimal, Decimal, Option<Decimal>)> {
        sqlx::query!(
            r#"SELECT provider, captured, billed, ratio FROM spend_capture_checks ORDER BY provider"#
        )
        .fetch_all(&self.db.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| (row.provider, row.captured, row.billed, row.ratio))
        .collect()
    }

    async fn alerts(&self) -> Vec<Value> {
        sqlx::query_scalar!(
            r#"SELECT metadata AS "metadata!" FROM event_outbox
                WHERE kind = 'ops' AND metadata->>'alert_type' = 'failed_tracking_spend'
                ORDER BY created_seq"#
        )
        .fetch_all(&self.db.pool)
        .await
        .unwrap()
    }
}

fn billed(amount: &str) -> Option<Arc<dyn BillingSource>> {
    Some(Arc::new(Bill(Ok(dec(amount)))))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unconfigured_provider_does_not_run_and_clears_the_gauge() {
    bounded(async {
        let rig = rig("capture_unconfigured").await;
        rig.gauge.spend_capture_rate("anthropic", Some(0.5));
        rig.rollup("anthropic", "2026-11-20", "5").await;
        let check = rig.check(
            vec![ProviderBill {
                provider: "anthropic".to_owned(),
                source: None,
            }],
            "0.95",
        );
        check.run().await.unwrap();
        assert_eq!(rig.gauge.get("anthropic"), Some(None));
        assert!(rig.rows().await.is_empty());
        assert!(rig.alerts().await.is_empty());
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ratio_below_threshold_alerts_and_writes_the_check_row() {
    bounded(async {
        let rig = rig("capture_ratio").await;
        rig.rollup("openai", "2026-11-20", "6").await;
        rig.rollup("openai", "2026-11-20", "3").await;
        rig.rollup("openai", "2026-11-19", "100").await;
        rig.rollup("anthropic", "2026-11-20", "10").await;
        let check = rig.check(
            vec![
                ProviderBill {
                    provider: "openai".to_owned(),
                    source: billed("10"),
                },
                ProviderBill {
                    provider: "anthropic".to_owned(),
                    source: billed("10"),
                },
            ],
            "0.95",
        );
        check.run().await.unwrap();
        check.run().await.unwrap();
        let rows = rig.rows().await;
        assert_eq!(
            rows,
            [
                ("anthropic".to_owned(), dec("10"), dec("10"), Some(dec("1"))),
                ("openai".to_owned(), dec("9"), dec("10"), Some(dec("0.9"))),
            ]
        );
        assert_eq!(rig.gauge.get("openai"), Some(Some(0.9)));
        assert_eq!(rig.gauge.get("anthropic"), Some(Some(1.0)));
        let alerts = rig.alerts().await;
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0]["detail"]["reason"], "capture_rate_low");
        assert_eq!(alerts[0]["detail"]["provider"], "openai");
        assert_eq!(alerts[0]["detail"]["day"], "2026-11-20");
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn missed_day_is_not_backfilled_silently() {
    bounded(async {
        let rig = rig("capture_missed").await;
        rig.rollup("openai", "2026-11-20", "9").await;
        let check = rig.check(
            vec![ProviderBill {
                provider: "openai".to_owned(),
                source: Some(Arc::new(Bill(Err(BillingSourceError::Unavailable)))),
            }],
            "0.95",
        );
        check.run().await.unwrap();
        assert!(rig.rows().await.is_empty());
        let alerts = rig.alerts().await;
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0]["detail"]["reason"], "bill_unreadable");
        assert_eq!(alerts[0]["detail"]["day"], "2026-11-20");
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_zero_bill_has_no_ratio_and_no_alert() {
    bounded(async {
        let rig = rig("capture_zero_bill").await;
        rig.rollup("openai", "2026-11-20", "1").await;
        rig.check(
            vec![ProviderBill {
                provider: "openai".to_owned(),
                source: billed("0"),
            }],
            "0.95",
        )
        .run()
        .await
        .unwrap();
        assert_eq!(
            rig.rows().await,
            [("openai".to_owned(), dec("1"), dec("0"), None)]
        );
        assert_eq!(rig.gauge.get("openai"), Some(None));
        assert!(rig.alerts().await.is_empty());
        let _ = PgAlerts::new(&rig.db.pools);
        rig.db.close().await;
    })
    .await;
}

struct Canned(Mutex<Vec<http::Request<Bytes>>>, u16, &'static str);

impl Egress for Canned {
    fn send<'a>(
        &'a self,
        req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(req);
            Ok(EgressResponse {
                status: self.1,
                headers: http::HeaderMap::new(),
                body: Bytes::from(self.2),
            })
        })
    }
}

#[tokio::test]
async fn billing_source_request_construction_uses_credential_reference_only() {
    let egress = Arc::new(Canned(
        Mutex::new(Vec::new()),
        200,
        r#"{"data":[{"results":[{"amount":{"value":1.25,"currency":"usd"}},{"amount":{"value":0.5,"currency":"USD"}}]},{"results":[]}],"has_more":false}"#,
    ));
    let source = OpenAiCosts::new(
        egress.clone(),
        costs_url(),
        SecretValue::new("sk-admin-secret"),
    )
    .unwrap();
    let day: Date = "2026-11-20".parse().unwrap();
    let total = source.billed(day).await.unwrap();
    assert_eq!(total, dec("1.75"));
    let sent = egress.0.lock().unwrap();
    let request = &sent[0];
    assert_eq!(request.method(), http::Method::GET);
    assert!(
        request
            .uri()
            .to_string()
            .starts_with("https://api.openai.com/")
    );
    assert!(!request.uri().to_string().contains("sk-admin-secret"));
    assert!(request.uri().to_string().contains("start_time=1795132800"));
    assert_eq!(request.headers()["authorization"], "Bearer sk-admin-secret");
    assert!(request.headers()["authorization"].is_sensitive());
    assert!(!format!("{source:?}").contains("sk-admin-secret"));
}

#[tokio::test]
async fn billing_source_failures_are_classified() {
    let day: Date = "2026-11-20".parse().unwrap();
    let down = OpenAiCosts::new(
        Arc::new(Canned(Mutex::new(Vec::new()), 503, "")),
        costs_url(),
        SecretValue::new("k"),
    )
    .unwrap();
    assert_eq!(down.billed(day).await, Err(BillingSourceError::Unavailable));
    let garbled = OpenAiCosts::new(
        Arc::new(Canned(Mutex::new(Vec::new()), 200, "not json")),
        costs_url(),
        SecretValue::new("k"),
    )
    .unwrap();
    assert_eq!(
        garbled.billed(day).await,
        Err(BillingSourceError::Unreadable)
    );
    assert_eq!(
        parse_total(br#"{"data":[],"has_more":false}"#),
        Ok(Decimal::ZERO)
    );
}

fn costs_url() -> Url {
    Url::parse(COSTS_URL).unwrap()
}

#[test]
fn bill_that_is_paged_or_not_in_usd_is_unreadable() {
    let usd = r#"{"amount":{"value":1,"currency":"usd"}}"#;
    let eur = r#"{"amount":{"value":1,"currency":"eur"}}"#;
    let page = |results: &str, more: bool| {
        format!(r#"{{"data":[{{"results":[{results}]}}],"has_more":{more}}}"#)
    };
    assert_eq!(parse_total(page(usd, false).as_bytes()), Ok(dec("1")));
    assert_eq!(
        parse_total(page(usd, true).as_bytes()),
        Err(BillingSourceError::Unreadable),
        "a page with more behind it is a partial bill"
    );
    assert_eq!(
        parse_total(page(&format!("{usd},{eur}"), false).as_bytes()),
        Err(BillingSourceError::Unreadable),
        "one foreign currency result poisons the total"
    );
    assert_eq!(
        parse_total(br#"{"data":[{"results":[]}]}"#),
        Err(BillingSourceError::Unreadable),
        "an answer that does not say whether more follows is not trusted"
    );
}

#[test]
fn admin_key_is_only_sent_to_endpoints_that_cannot_leak_it() {
    for refused in [
        "http://api.example.com/v1/organization/costs",
        "http://10.0.0.5/v1/organization/costs",
        "ftp://api.example.com/costs",
        "https://user:pass@api.example.com/costs",
        "https://user@api.example.com/costs",
        "https://:pass@api.example.com/costs",
        "https://api.example.com/costs?redirect=https://evil.example",
        "https://api.example.com/costs#frag",
    ] {
        let url = Url::parse(refused).unwrap();
        assert!(check_endpoint(&url).is_err(), "{refused}");
        let egress = Arc::new(Canned(Mutex::new(Vec::new()), 200, "{}"));
        assert!(OpenAiCosts::new(egress, url, SecretValue::new("k")).is_err());
    }
    for accepted in [
        COSTS_URL,
        "https://openai-proxy.example.com/v1/organization/costs",
        "http://127.0.0.1:9/costs",
        "http://localhost:9/costs",
    ] {
        assert!(
            check_endpoint(&Url::parse(accepted).unwrap()).is_ok(),
            "{accepted}"
        );
    }
}

#[tokio::test]
async fn costs_are_read_from_a_configured_endpoint_through_the_platform_egress() {
    bounded(async {
        let vendor = FakeGuardrailVendor::start().await.unwrap();
        let provider = LoopbackEgressProvider::new();
        let source = OpenAiCosts::open(
            &provider,
            vendor.base().unwrap(),
            SecretValue::new("sk-admin-loopback"),
        )
        .unwrap();
        assert_eq!(
            provider.provided(),
            1,
            "the bill goes out through egress_for"
        );
        let day: Date = "2026-11-20".parse().unwrap();

        vendor
            .then(Behavior::Json(json!({
                "data": [{ "results": [
                    { "amount": { "value": 2.5, "currency": "usd" } },
                    { "amount": { "value": 0.25, "currency": "usd" } }
                ] }],
                "has_more": false
            })))
            .then(Behavior::Json(json!({
                "data": [{ "results": [{ "amount": { "value": 1, "currency": "usd" } }] }],
                "has_more": true
            })))
            .then(Behavior::Json(json!({
                "data": [{ "results": [{ "amount": { "value": 1, "currency": "eur" } }] }],
                "has_more": false
            })))
            .then(Behavior::Status(503))
            .then(Behavior::Redirect(
                "http://127.0.0.1:9/elsewhere".to_owned(),
            ));

        assert_eq!(source.billed(day).await, Ok(dec("2.75")));
        assert_eq!(
            source.billed(day).await,
            Err(BillingSourceError::Unreadable)
        );
        assert_eq!(
            source.billed(day).await,
            Err(BillingSourceError::Unreadable)
        );
        assert_eq!(
            source.billed(day).await,
            Err(BillingSourceError::Unavailable)
        );
        assert_eq!(
            source.billed(day).await,
            Err(BillingSourceError::Unavailable)
        );

        let seen = vendor.requests();
        assert_eq!(seen.len(), 5, "a redirect is not followed");
        let first = &seen[0];
        assert_eq!(first.path, "/api");
        let query = first.query.clone().unwrap();
        assert!(query.contains("start_time=1795132800"), "{query}");
        assert!(query.contains("end_time=1795219200"), "{query}");
        assert!(query.contains("bucket_width=1d"), "{query}");
        assert_eq!(first.headers["authorization"], "Bearer sk-admin-loopback");
        assert!(!query.contains("sk-admin-loopback"));
    })
    .await;
}
