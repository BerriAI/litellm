use std::io::Read;
use std::sync::Arc;

use flate2::read::GzDecoder;
use jiff::Timestamp;
use litellm_domain::ids::{EventId, IntegrationId};
use litellm_domain::integrations::export::Cadence;
use litellm_domain::integrations::{
    DeliveryError, IntegrationKind, IntegrationScope, LegacyTarget, legacy_target,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_finops::cloudzero::CloudZeroDriver;
use litellm_infra_integrations_finops::datadog_cost::DatadogCostDriver;
use litellm_infra_integrations_finops::mavvrik::{MavvrikConfig, MavvrikDriver};
use litellm_infra_integrations_finops::signed_target;
use litellm_infra_integrations_finops::ternary::TernaryDriver;
use litellm_infra_integrations_finops::vantage::VantageDriver;
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{
    ConfigSchemas, DeliveryCx, ExportDriver, ExportReceipt, ExportRow, ExportWindow, ResolvedConfig,
};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::generic_api::registry_gen;
use super::rest_support::{factory, manifest, secrets_of, tenant_scopes, u};
use crate::support::bounded;

const DAY: &str = "2026-11-08";
const KEY: &str = "finops-secret-canary-4417";
const TOKEN: &str = "vantage-token-canary-9021";
const APP_KEY: &str = "datadog-app-canary-3308";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vendor {
    Vantage,
    Mavvrik,
    Ternary,
    CloudZero,
    Datadog,
}

impl Vendor {
    const ALL: [Vendor; 5] = [
        Vendor::Vantage,
        Vendor::Mavvrik,
        Vendor::Ternary,
        Vendor::CloudZero,
        Vendor::Datadog,
    ];

    fn kind(self) -> IntegrationKind {
        match self {
            Vendor::Vantage => IntegrationKind::Vantage,
            Vendor::Mavvrik => IntegrationKind::Mavvrik,
            Vendor::Ternary => IntegrationKind::Ternary,
            Vendor::CloudZero => IntegrationKind::Cloudzero,
            Vendor::Datadog => IntegrationKind::DatadogCostManagement,
        }
    }

    fn driver(self) -> Box<dyn ExportDriver> {
        let mut deps = DriverDeps::default();
        deps.egress = Some(Arc::new(factory()) as Arc<dyn EgressProvider>);
        match self {
            Vendor::Vantage => Box::new(VantageDriver::new(&deps)),
            Vendor::Mavvrik => Box::new(MavvrikDriver::new(&deps)),
            Vendor::Ternary => Box::new(TernaryDriver::new(&deps)),
            Vendor::CloudZero => Box::new(CloudZeroDriver::new(&deps)),
            Vendor::Datadog => Box::new(DatadogCostDriver::new(&deps)),
        }
    }

    fn config(self, base: &str) -> Value {
        match self {
            Vendor::Vantage | Vendor::Datadog => json!({ "endpoint": base }),
            Vendor::Mavvrik | Vendor::Ternary | Vendor::CloudZero => {
                json!({ "endpoint": base, "connection_id": "conn-1" })
            }
        }
    }

    fn secrets(self) -> Vec<(&'static str, &'static str)> {
        match self {
            Vendor::Vantage => vec![("api_key", KEY), ("integration_token", TOKEN)],
            Vendor::Datadog => vec![("api_key", KEY), ("app_key", APP_KEY)],
            _ => vec![("api_key", KEY)],
        }
    }

    fn script(self, base: &str) -> Behavior {
        match self {
            Vendor::Mavvrik => Behavior::Script(vec![
                Behavior::Reply(200, br#"{"metricsMarker":0}"#.to_vec()),
                Behavior::Reply(
                    200,
                    json!({ "url": format!("{base}/signed/metrics") })
                        .to_string()
                        .into_bytes(),
                ),
                Behavior::Ok,
            ]),
            Vendor::Ternary => Behavior::Script(vec![
                Behavior::Reply(
                    200,
                    json!({
                        "url": format!("{base}/signed/day"),
                        "method": "PUT",
                        "headers": { "content-type": "text/csv", "x-goog-meta-source": "litellm" },
                    })
                    .to_string()
                    .into_bytes(),
                ),
                Behavior::Ok,
            ]),
            _ => Behavior::Ok,
        }
    }
}

fn window(day: &str) -> ExportWindow {
    let from: Timestamp = format!("{day}T00:00:00Z").parse().unwrap();
    ExportWindow {
        from,
        to: from + jiff::SignedDuration::from_hours(24),
    }
}

fn row(n: u64, org: u64, cost: &str) -> ExportRow {
    ExportRow {
        event_id: EventId::new(u(n)),
        at: window(DAY).from,
        values: json!({
            "org_id": u(org).to_string(),
            "day": DAY,
            "resource_kind": "model_group",
            "resource_id": u(100 + n).to_string(),
            "provider": "openai",
            "cost": cost,
            "metered_only_cost": "0",
            "input_tokens": 1200 + n,
            "output_tokens": 300,
            "cache_read_tokens": 40,
            "cache_write_tokens": 7,
            "requests": 7,
        }),
    }
}

fn rows() -> Vec<ExportRow> {
    vec![row(1, 4, "0.1"), row(2, 4, "0.2"), row(3, 5, "1.5")]
}

async fn export(
    vendor: Vendor,
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
    rows: &[ExportRow],
) -> Result<ExportReceipt, DeliveryError> {
    let endpoint = Url::parse(config["endpoint"].as_str().unwrap()).unwrap();
    let egress: Arc<dyn Egress> = factory()
        .egress_for(&IntegrationScope::Global, &endpoint, None)
        .unwrap();
    let cfg = ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind: vendor.kind(),
        scope,
        config: config.clone(),
        secrets: secrets_of(secrets),
    };
    let cx = DeliveryCx {
        cfg: &cfg,
        egress: egress.as_ref(),
        now: Timestamp::now(),
    };
    bounded(vendor.driver().export(&cx, window(DAY), rows)).await
}

async fn run(
    vendor: Vendor,
    rows: &[ExportRow],
) -> (Result<ExportReceipt, DeliveryError>, Vec<Received>) {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(vendor.script(&dest.url("")));
    let result = export(
        vendor,
        &vendor.config(&dest.url("")),
        IntegrationScope::Global,
        &vendor.secrets(),
        rows,
    )
    .await;
    (result, dest.received())
}

fn many(count: u64) -> Vec<ExportRow> {
    (1..=count).map(|n| row(n, 4, "0.01")).collect()
}

fn csv_of_part(request: &Received) -> String {
    let text = String::from_utf8(request.body.to_vec()).unwrap();
    let start = text.find("\r\n\r\n").unwrap() + 4;
    let end = text.rfind("\r\n--").unwrap();
    text[start..end].to_owned()
}

fn lines(csv: &str) -> Vec<&str> {
    csv.split("\r\n").filter(|line| !line.is_empty()).collect()
}

fn gunzip(bytes: &[u8]) -> String {
    let mut out = String::new();
    GzDecoder::new(bytes).read_to_string(&mut out).unwrap();
    out
}

#[tokio::test]
async fn vantage_chunks_at_10k_rows_or_2mb() {
    let (result, sent) = run(Vendor::Vantage, &many(10_001)).await;
    assert_eq!(result.unwrap().rows, 10_001);
    assert_eq!(sent.len(), 2);
    let first = csv_of_part(&sent[0]);
    let second = csv_of_part(&sent[1]);
    assert_eq!(lines(&first).len(), 10_001);
    assert_eq!(lines(&second).len(), 2);
    assert_eq!(lines(&first)[0], lines(&second)[0]);

    let mut heavy = many(120);
    for row in &mut heavy {
        row.values["resource_id"] = json!("r".repeat(30_000));
    }
    let (result, sent) = run(Vendor::Vantage, &heavy).await;
    assert_eq!(result.unwrap().rows, 120);
    assert!(sent.len() >= 2);
    let mut total = 0;
    for request in &sent {
        let csv = csv_of_part(request);
        assert!(csv.len() <= 2 * 1024 * 1024, "{}", csv.len());
        total += lines(&csv).len() - 1;
    }
    assert_eq!(total, 120);
}

#[tokio::test]
async fn vantage_sends_only_the_columns_it_reads_to_the_integration_of_the_token() {
    let (result, sent) = run(Vendor::Vantage, &rows()).await;
    result.unwrap();
    assert_eq!(sent.len(), 1);
    let request = &sent[0];
    assert_eq!(request.method, http::Method::POST);
    assert_eq!(request.uri, format!("/v2/integrations/{TOKEN}/costs.csv"));
    assert_eq!(
        request.headers.get("authorization").unwrap(),
        &format!("Bearer {KEY}")
    );
    assert!(
        request
            .headers
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("multipart/form-data; boundary=")
    );
    let csv = csv_of_part(request);
    let header = lines(&csv)[0].split(',').collect::<Vec<_>>();
    for dropped in [
        "ProviderName",
        "PublisherName",
        "InvoiceIssuerName",
        "x_InputTokens",
        "BillingPeriodStart",
    ] {
        assert!(!header.contains(&dropped), "{dropped}");
    }
    for kept in [
        "BilledCost",
        "ChargePeriodStart",
        "ServiceName",
        "ChargeCategory",
    ] {
        assert!(header.contains(&kept), "{kept}");
    }
    assert!(!String::from_utf8_lossy(&request.body).contains(KEY));
}

#[tokio::test]
async fn vantage_refuses_an_integration_token_that_is_not_a_plain_token() {
    let dest = FakeDestination::start().await.unwrap();
    let result = export(
        Vendor::Vantage,
        &Vendor::Vantage.config(&dest.url("")),
        IntegrationScope::Global,
        &[
            ("api_key", KEY),
            ("integration_token", "../../other/integration"),
        ],
        &rows(),
    )
    .await;
    assert!(matches!(result, Err(DeliveryError::PermanentBatch { .. })));
    assert!(dest.received().is_empty());
}

#[test]
fn mavvrik_endpoint_must_be_https_on_the_configured_domain() {
    let org = tenant_scopes()[0].1;
    let config = |endpoint: &str| json!({ "endpoint": endpoint, "connection_id": "conn-1" });
    for refused in [
        "http://api.mavvrik.dev/tenant",
        "https://api.mavvrik.dev.evil.example/tenant",
        "https://example.com/tenant",
        "https://mavvrik.dev.example.org",
    ] {
        assert!(
            MavvrikConfig::parse(&config(refused), &org).is_err(),
            "{refused}"
        );
    }
    for accepted in [
        "https://api.mavvrik.dev/tenant",
        "https://api.mavvrik.ai/tenant",
        "https://eu.api.mavvrik.app",
    ] {
        assert!(
            MavvrikConfig::parse(&config(accepted), &org).is_ok(),
            "{accepted}"
        );
    }
    assert!(
        MavvrikConfig::parse(
            &json!({ "endpoint": "https://api.mavvrik.dev", "connection_id": "a/b" }),
            &org
        )
        .is_err()
    );
    assert!(
        MavvrikConfig::parse(&json!({ "endpoint": "https://api.mavvrik.dev", "connection_id": "c", "cadence": "hourly" }), &org).is_err()
    );
}

#[tokio::test]
async fn mavvrik_registers_asks_for_the_url_puts_the_gzip_and_moves_the_marker() {
    let (result, sent) = run(Vendor::Mavvrik, &rows()).await;
    let receipt = result.unwrap();
    assert_eq!(receipt.rows, 3);
    assert_eq!(receipt.remote_ref.as_deref(), Some(DAY));
    let steps = sent
        .iter()
        .map(|request| (request.method.as_str(), request.uri.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        steps,
        vec![
            ("POST", "/metrics/agent/ai/conn-1"),
            (
                "GET",
                "/metrics/agent/ai/conn-1/upload-url?name=2026-11-08&type=metrics&datetime=2026-11-08"
            ),
            ("PUT", "/signed/metrics"),
            ("PATCH", "/metrics/agent/ai/conn-1"),
        ]
    );
    assert_eq!(sent[0].headers.get("x-api-key").unwrap(), KEY);
    assert!(
        sent[2].headers.get("x-api-key").is_none(),
        "the key is not sent to the signed url"
    );
    assert!(sent[2].headers.get("authorization").is_none());
    assert_eq!(lines(&gunzip(&sent[2].body)).len(), 4);
    let marker: Value = serde_json::from_slice(&sent[3].body).unwrap();
    assert_eq!(marker["metricsMarker"], window(DAY).from.as_second());
}

#[tokio::test]
async fn mavvrik_an_empty_day_only_moves_the_marker() {
    let (result, sent) = run(Vendor::Mavvrik, &[]).await;
    assert_eq!(result.unwrap().rows, 0);
    let steps = sent
        .iter()
        .map(|request| request.method.as_str())
        .collect::<Vec<_>>();
    assert_eq!(steps, vec!["POST", "PATCH"]);
}

#[tokio::test]
async fn mavvrik_a_disconnected_connector_is_permanent() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Status(410));
    let result = export(
        Vendor::Mavvrik,
        &Vendor::Mavvrik.config(&dest.url("")),
        IntegrationScope::Global,
        &Vendor::Mavvrik.secrets(),
        &rows(),
    )
    .await;
    assert!(
        matches!(result, Err(DeliveryError::PermanentBatch { .. })),
        "{result:?}"
    );
    assert_eq!(dest.received().len(), 1);
}

#[tokio::test]
async fn mavvrik_signed_url_put_is_not_sent_through_the_policy_exempt_path() {
    for target in [
        "http://10.255.255.1/signed",
        "ftp://127.0.0.1/signed",
        "http://user:pass@127.0.0.1:9/signed",
    ] {
        let dest = FakeDestination::start().await.unwrap();
        dest.set(Behavior::Script(vec![
            Behavior::Reply(200, br#"{"metricsMarker":0}"#.to_vec()),
            Behavior::Reply(200, json!({ "url": target }).to_string().into_bytes()),
        ]));
        let result = export(
            Vendor::Mavvrik,
            &Vendor::Mavvrik.config(&dest.url("")),
            IntegrationScope::Global,
            &Vendor::Mavvrik.secrets(),
            &rows(),
        )
        .await;
        assert!(result.is_err(), "{target}: {result:?}");
        let methods = dest
            .received()
            .iter()
            .map(|r| r.method.to_string())
            .collect::<Vec<_>>();
        assert_eq!(methods, vec!["POST", "GET"], "{target}");
    }
}

#[test]
fn a_tenant_is_only_handed_google_cloud_storage_upload_urls() {
    let org = tenant_scopes()[0].1;
    for refused in [
        "https://example.com/upload",
        "https://storage.googleapis.com.evil.example/upload",
        "http://storage.googleapis.com/upload",
        "https://evilstorage.googleapis.com.example/upload",
    ] {
        assert!(signed_target(refused, &org).is_err(), "{refused}");
    }
    for accepted in [
        "https://storage.googleapis.com/bucket/object?X-Goog-Signature=abc",
        "https://bucket.storage.googleapis.com/object",
    ] {
        assert!(signed_target(accepted, &org).is_ok(), "{accepted}");
    }
    assert!(signed_target("http://127.0.0.1:9/upload", &IntegrationScope::Global).is_ok());
}

#[tokio::test]
async fn ternary_two_step_upload() {
    let (result, sent) = run(Vendor::Ternary, &rows()).await;
    let receipt = result.unwrap();
    assert_eq!(receipt.rows, 3);
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].method, http::Method::POST);
    assert_eq!(sent[0].uri, "/external-cost-sources/v1/conn-1/upload-url");
    assert_eq!(
        sent[0].headers.get("authorization").unwrap(),
        &format!("Bearer {KEY}")
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&sent[0].body).unwrap(),
        json!({ "day": DAY })
    );
    assert_eq!(sent[1].method, http::Method::PUT);
    assert_eq!(sent[1].uri, "/signed/day");
    assert_eq!(
        sent[1].headers.get("x-goog-meta-source").unwrap(),
        "litellm"
    );
    assert_eq!(sent[1].headers.get("content-type").unwrap(), "text/csv");
    assert!(
        sent[1].headers.get("authorization").is_none(),
        "the key does not follow the signed url"
    );
    let csv = String::from_utf8(sent[1].body.to_vec()).unwrap();
    let rows = lines(&csv);
    assert!(rows[0].ends_with(",Tags"));
    assert!(rows[1].contains("prompt_tokens") && rows[1].contains("cache_creation_input_tokens"));
    assert_eq!(rows.len(), 4);
}

#[tokio::test]
async fn ternary_refuses_what_a_storage_upload_cannot_need() {
    let cases = [
        json!({ "url": "SIGNED", "method": "POST", "headers": {} }),
        json!({ "url": "SIGNED", "method": "PUT", "headers": { "authorization": "Bearer x" } }),
        json!({ "url": "SIGNED", "method": "PUT", "headers": { "host": "evil.example" } }),
        json!({ "url": "SIGNED", "method": "PUT" }),
    ];
    for case in cases {
        let dest = FakeDestination::start().await.unwrap();
        let answer = case.to_string().replace("SIGNED", &dest.url("/signed/day"));
        dest.set(Behavior::Script(vec![
            Behavior::Reply(200, answer.into_bytes()),
            Behavior::Ok,
        ]));
        let result = export(
            Vendor::Ternary,
            &Vendor::Ternary.config(&dest.url("")),
            IntegrationScope::Global,
            &Vendor::Ternary.secrets(),
            &rows(),
        )
        .await;
        assert!(
            matches!(result, Err(DeliveryError::PermanentBatch { .. })),
            "{case}: {result:?}"
        );
        assert_eq!(dest.received().len(), 1, "{case}");
    }
}

#[tokio::test]
async fn cloudzero_lookback_replaces_the_hour_and_caps_rows() {
    let (result, sent) = run(Vendor::CloudZero, &rows()).await;
    assert_eq!(result.unwrap().rows, 3);
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0].uri,
        "/v2/connections/billing/anycost/conn-1/billing_drops"
    );
    let body: Value = serde_json::from_slice(&sent[0].body).unwrap();
    assert_eq!(body["month"], "2026-11");
    assert_eq!(body["operation"], "replace_hourly");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 3);
    assert_eq!(data[0]["cost/cost"], "0.1");
    assert_eq!(data[0]["time/usage_start"], "2026-11-08T00:00:00Z");
    assert_eq!(data[0]["usage/amount"], "1501");
    assert_eq!(data[0]["usage/units"], "tokens");

    let (refused, sent) = run(Vendor::CloudZero, &many(50_001)).await;
    assert!(matches!(refused, Err(DeliveryError::PermanentBatch { .. })));
    assert!(sent.is_empty());
}

#[test]
fn the_default_cadence_follows_the_destination() {
    for (kind, cadence) in [
        (IntegrationKind::Focus, Cadence::Hourly),
        (IntegrationKind::Vantage, Cadence::Hourly),
        (IntegrationKind::Cloudzero, Cadence::Hourly),
        (IntegrationKind::Mavvrik, Cadence::Daily),
        (IntegrationKind::Ternary, Cadence::Daily),
        (IntegrationKind::DatadogCostManagement, Cadence::Daily),
    ] {
        assert_eq!(Cadence::default_for(kind), cadence, "{kind:?}");
    }
}

#[tokio::test]
async fn datadog_cost_aggregates_per_day() {
    let (result, sent) = run(Vendor::Datadog, &rows()).await;
    assert_eq!(result.unwrap().rows, 3);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method, http::Method::PUT);
    assert_eq!(sent[0].uri, "/api/v2/cost/custom_costs");
    assert_eq!(sent[0].headers.get("dd-api-key").unwrap(), KEY);
    assert_eq!(sent[0].headers.get("dd-application-key").unwrap(), APP_KEY);
    let text = String::from_utf8(sent[0].body.to_vec()).unwrap();
    assert!(!text.contains(KEY) && !text.contains(APP_KEY));
    assert!(text.contains("\"BilledCost\":0.3,"), "{text}");
    assert!(text.contains("\"BilledCost\":1.5,"), "{text}");
    let entries: Vec<Value> = serde_json::from_str(&text).unwrap();
    assert_eq!(
        entries.len(),
        2,
        "two rows of one organization are one entry"
    );
    assert!(
        entries
            .iter()
            .all(|entry| entry["ChargePeriodStart"] == DAY && entry["ChargePeriodEnd"] == DAY)
    );
    assert!(
        entries
            .iter()
            .all(|entry| entry["BillingCurrency"] == "USD")
    );
    assert_eq!(entries[0]["Tags"]["provider"], "openai");
}

#[tokio::test]
async fn every_driver_export_is_idempotent_for_the_same_window() {
    for vendor in Vendor::ALL {
        let (first, one) = run(vendor, &rows()).await;
        let (second, two) = run(vendor, &rows()).await;
        assert_eq!(first.unwrap(), second.unwrap(), "{vendor:?}");
        let shape = |sent: &[Received]| {
            sent.iter()
                .map(|r| (r.method.to_string(), r.uri.clone(), r.body.to_vec()))
                .collect::<Vec<_>>()
        };
        assert!(!one.is_empty(), "{vendor:?}");
        assert_eq!(shape(&one), shape(&two), "{vendor:?}");
    }
}

#[tokio::test]
async fn a_missing_secret_is_permanent_and_nothing_is_sent() {
    for vendor in Vendor::ALL {
        let dest = FakeDestination::start().await.unwrap();
        let all = vendor.secrets();
        for missing in 0..all.len() {
            let kept: Vec<_> = all
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != missing)
                .map(|(_, pair)| *pair)
                .collect();
            let result = export(
                vendor,
                &vendor.config(&dest.url("")),
                IntegrationScope::Global,
                &kept,
                &rows(),
            )
            .await;
            assert!(
                matches!(result, Err(DeliveryError::PermanentBatch { .. })),
                "{vendor:?} without {}",
                all[missing].0
            );
        }
        assert!(dest.received().is_empty(), "{vendor:?}");
    }
}

#[tokio::test]
async fn a_day_without_rows_sends_nothing_except_the_mavvrik_marker() {
    for vendor in [
        Vendor::Vantage,
        Vendor::Ternary,
        Vendor::CloudZero,
        Vendor::Datadog,
    ] {
        let (result, sent) = run(vendor, &[]).await;
        assert_eq!(result.unwrap().rows, 0, "{vendor:?}");
        assert!(sent.is_empty(), "{vendor:?}");
    }
}

#[tokio::test]
async fn a_tenant_destination_must_be_https_and_failures_are_classified() {
    let dest = FakeDestination::start().await.unwrap();
    for vendor in Vendor::ALL {
        for (_, scope) in tenant_scopes() {
            let result = export(
                vendor,
                &vendor.config(&dest.url("")),
                scope,
                &vendor.secrets(),
                &rows(),
            )
            .await;
            assert!(result.is_err(), "{vendor:?}");
        }
    }
    assert!(dest.received().is_empty());
    for vendor in [Vendor::Vantage, Vendor::CloudZero, Vendor::Datadog] {
        for (status, retryable) in [(503, true), (500, true), (403, false), (400, false)] {
            let dest = FakeDestination::start().await.unwrap();
            dest.set(Behavior::Status(status));
            let result = export(
                vendor,
                &vendor.config(&dest.url("")),
                IntegrationScope::Global,
                &vendor.secrets(),
                &rows(),
            )
            .await;
            assert_eq!(
                matches!(result, Err(DeliveryError::Retryable { .. })),
                retryable,
                "{vendor:?} {status}"
            );
            assert!(result.is_err());
        }
    }
}

#[test]
fn the_manifest_schema_the_registry_and_the_drivers_agree() {
    let schemas = ManifestSchemas::load().unwrap();
    let entries = manifest().integration;
    let deps = DriverDeps::default();
    for vendor in Vendor::ALL {
        let kind = vendor.kind();
        let id = kind.id();
        let documented = vendor.config("https://api.example.org");
        assert_eq!(schemas.check(kind, &documented), Ok(()), "{id}");
        let mut surprise = documented.clone();
        surprise["surprise"] = json!(1);
        assert!(schemas.check(kind, &surprise).is_err(), "{id}");
        assert_eq!(legacy_target(id), Some(LegacyTarget::Driver(kind)), "{id}");
        assert!(
            registry_gen::build_export_driver(kind, &deps)
                .is_some_and(|driver| driver.kind() == kind),
            "{id}"
        );
        assert!(registry_gen::build_driver(kind, &deps).is_none(), "{id}");
        let entry = entries.iter().find(|entry| entry.id == id).unwrap();
        assert_eq!(
            entry.delivery,
            ::xtask::gen_integrations::Delivery::Scheduled,
            "{id}"
        );
        assert_eq!(entry.consumes, ["usage"], "{id}");
        assert_eq!(entry.feature, "core", "{id}");
        let secrets: Vec<&str> = vendor.secrets().iter().map(|(name, _)| *name).collect();
        assert_eq!(entry.secrets, secrets, "{id}");
    }
}

fn with_team(mut row: ExportRow, team: u64) -> ExportRow {
    row.values["team_id"] = json!(u(team).to_string());
    row
}

#[tokio::test]
async fn datadog_and_cloudzero_keep_the_teams_apart() {
    let teamed = vec![
        with_team(row(1, 4, "0.1"), 20),
        with_team(row(2, 4, "0.2"), 21),
        with_team(row(3, 4, "0.3"), 21),
    ];
    let (result, sent) = run(Vendor::Datadog, &teamed).await;
    result.unwrap();
    let entries: Vec<Value> = serde_json::from_slice(&sent[0].body).unwrap();
    assert_eq!(entries.len(), 2, "one entry per team");
    let teams: Vec<&Value> = entries.iter().map(|e| &e["Tags"]["team_id"]).collect();
    assert!(
        teams.contains(&&json!(u(20).to_string())) && teams.contains(&&json!(u(21).to_string()))
    );
    let text = String::from_utf8(sent[0].body.to_vec()).unwrap();
    assert!(text.contains("\"BilledCost\":0.5,"), "{text}");

    let (result, sent) = run(Vendor::CloudZero, &teamed).await;
    result.unwrap();
    let body: Value = serde_json::from_slice(&sent[0].body).unwrap();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data[0]["action/operation"], u(20).to_string());
    assert_eq!(data[0]["resource/tag:team_id"], u(20).to_string());
    let (result, sent) = run(Vendor::CloudZero, &rows()).await;
    result.unwrap();
    let body: Value = serde_json::from_slice(&sent[0].body).unwrap();
    assert!(
        body["data"][0].get("resource/tag:team_id").is_none(),
        "no team, no team tag"
    );
}
