use std::sync::Arc;

use bytes::Bytes;
use jiff::Timestamp;
use litellm_domain::ids::{EventId, IntegrationId};
use litellm_domain::integrations::{
    DeliveryError, IntegrationKind, IntegrationScope, LegacyTarget, legacy_target,
};
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{CloudTokens, DriverDeps, TokenError};
use litellm_infra_integrations_finops::focus::{COLUMNS, rows_of, to_csv, to_parquet};
use litellm_infra_integrations_finops::focus_export::FocusDriver;
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{
    ConfigSchemas, DeliveryCx, ExportDriver, ExportReceipt, ExportRow, ExportWindow, ResolvedConfig,
};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, SignatureRule};
use litellm_test_suite::sigv4::SigV4Credentials;
use litellm_util::secret::SecretValue;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::rest_support::{factory, manifest, secrets_of, tenant_scopes, u};
use crate::support::bounded;

const ACCESS: &str = "AKIDEXAMPLE";
const SECRET: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";
const GCP_KEY: &str = r#"{"type":"service_account","marker":"SA-KEY-CANARY-3317"}"#;
const GCP_TOKEN: &str = "gcp-token-canary-6120";
const BUCKET: &str = "finops-exports";
const DAY: &str = "2026-11-08";

#[derive(Debug)]
struct Tokens;

impl CloudTokens for Tokens {
    fn gcp<'a>(
        &'a self,
        service_account_json: &'a SecretValue,
        scope: &'a str,
    ) -> futures_util::future::BoxFuture<'a, Result<SecretValue, TokenError>> {
        assert_eq!(service_account_json.expose(), GCP_KEY);
        assert_eq!(
            scope,
            "https://www.googleapis.com/auth/devstorage.read_write"
        );
        Box::pin(async { Ok(SecretValue::new(GCP_TOKEN)) })
    }

    fn azure<'a>(
        &'a self,
        _tenant: &'a str,
        _client_id: &'a str,
        _client_secret: &'a SecretValue,
        _scope: &'a str,
    ) -> futures_util::future::BoxFuture<'a, Result<SecretValue, TokenError>> {
        Box::pin(async { Err(TokenError::Refused) })
    }
}

fn driver() -> FocusDriver {
    let mut deps = DriverDeps::default();
    deps.cloud_tokens = Some(Arc::new(Tokens) as Arc<dyn CloudTokens>);
    FocusDriver::new(&deps)
}

fn window(day: &str) -> ExportWindow {
    let from: Timestamp = format!("{day}T00:00:00Z").parse().unwrap();
    ExportWindow {
        from,
        to: from + jiff::SignedDuration::from_hours(24),
    }
}

fn row(n: u64, cost: &str, metered: &str) -> ExportRow {
    ExportRow {
        event_id: EventId::new(u(n)),
        at: window(DAY).from,
        values: json!({
            "org_id": u(4).to_string(),
            "day": DAY,
            "resource_kind": "model_group",
            "resource_id": u(100 + n).to_string(),
            "provider": "openai",
            "cost": cost,
            "metered_only_cost": metered,
            "input_tokens": 1200 + n,
            "output_tokens": 300,
            "cache_read_tokens": 40,
            "cache_write_tokens": 0,
            "requests": 7,
        }),
    }
}

fn rows() -> Vec<ExportRow> {
    vec![
        row(1, "0.000000000000000001", "0.5"),
        row(2, "123456789.123456789012345678", "0"),
        row(3, "1.5", "0.25"),
    ]
}

fn s3_config(base: &str, format: &str) -> Value {
    json!({
        "endpoint": base,
        "store": "s3",
        "bucket": BUCKET,
        "prefix": "exports/litellm",
        "format": format,
        "region": "us-east-1",
    })
}

fn gcs_config(base: &str) -> Value {
    json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "format": "csv" })
}

fn s3_secrets() -> Vec<(&'static str, &'static str)> {
    vec![("access_key_id", ACCESS), ("secret_access_key", SECRET)]
}

async fn export(
    driver: &FocusDriver,
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
    day: &str,
    rows: &[ExportRow],
) -> Result<ExportReceipt, DeliveryError> {
    let endpoint = Url::parse(config["endpoint"].as_str().unwrap()).unwrap();
    let egress: Arc<dyn Egress> = factory()
        .egress_for(&IntegrationScope::Global, &endpoint, None)
        .unwrap();
    let cfg = ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::Focus,
        scope,
        config: config.clone(),
        secrets: secrets_of(secrets),
    };
    let cx = DeliveryCx {
        cfg: &cfg,
        egress: egress.as_ref(),
        now: Timestamp::now(),
    };
    bounded(driver.export(&cx, window(day), rows)).await
}

fn sigv4() -> SigV4Credentials {
    SigV4Credentials {
        access_key: ACCESS.to_owned(),
        secret_key: SECRET.to_owned(),
        region: "us-east-1".to_owned(),
        service: "s3".to_owned(),
    }
}

fn read_parquet(bytes: &Bytes) -> Vec<arrow_array::RecordBatch> {
    ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn decimals(batches: &[arrow_array::RecordBatch], column: &str) -> Vec<i128> {
    batches
        .iter()
        .flat_map(|batch| {
            let array = batch
                .column_by_name(column)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Decimal128Array>()
                .unwrap();
            array.values().iter().copied().collect::<Vec<_>>()
        })
        .collect()
}

fn csv_lines(body: &[u8]) -> Vec<String> {
    String::from_utf8(body.to_vec())
        .unwrap()
        .split("\r\n")
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

#[tokio::test]
async fn s3_parquet_keeps_money_exact_and_the_key_names_the_day() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::RequireSignature(SignatureRule::SigV4(sigv4())));
    let receipt = export(
        &driver(),
        &s3_config(&dest.url(""), "parquet"),
        IntegrationScope::Global,
        &s3_secrets(),
        DAY,
        &rows(),
    )
    .await
    .unwrap();
    let key = format!("exports/litellm/date={DAY}/focus.parquet");
    assert_eq!(receipt.rows, 3);
    assert_eq!(receipt.remote_ref.as_deref(), Some(key.as_str()));

    let sent = dest.received();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].status, 200);
    assert_eq!(sent[0].method, http::Method::PUT);
    assert!(
        sent[0]
            .uri
            .starts_with(&format!("/{BUCKET}/exports/litellm/date"))
    );
    assert_eq!(sent[0].sigv4(&sigv4()), Ok(()));

    let batches = read_parquet(&sent[0].body);
    let scale = 10i128.pow(18);
    assert_eq!(
        decimals(&batches, "BilledCost"),
        vec![
            1,
            123_456_789 * scale + 123_456_789_012_345_678,
            scale + scale / 2
        ]
    );
    assert_eq!(
        decimals(&batches, "x_MeteredOnlyCost"),
        vec![scale / 2, 0, scale / 4]
    );
    assert_eq!(batches[0].num_columns(), COLUMNS.len());
}

#[tokio::test]
async fn a_wrong_secret_is_refused_and_nothing_is_stored() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::RequireSignature(SignatureRule::SigV4(sigv4())));
    let result = export(
        &driver(),
        &s3_config(&dest.url(""), "csv"),
        IntegrationScope::Global,
        &[
            ("access_key_id", ACCESS),
            ("secret_access_key", "another-secret-value"),
        ],
        DAY,
        &rows(),
    )
    .await;
    assert!(
        matches!(result, Err(DeliveryError::PermanentBatch { .. })),
        "{result:?}"
    );
}

#[tokio::test]
async fn csv_is_rfc4180_with_the_header_and_exact_decimals() {
    let dest = FakeDestination::start().await.unwrap();
    export(
        &driver(),
        &s3_config(&dest.url(""), "csv"),
        IntegrationScope::Global,
        &s3_secrets(),
        DAY,
        &rows(),
    )
    .await
    .unwrap();
    let sent = dest.received();
    assert!(sent[0].uri.ends_with("focus.csv"));
    assert_eq!(sent[0].headers.get("content-type").unwrap(), "text/csv");
    let lines = csv_lines(&sent[0].body);
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0], COLUMNS.join(","));
    assert!(lines[1].starts_with("0.000000000000000001,"));
    assert!(lines[2].starts_with("123456789.123456789012345678,"));
}

#[tokio::test]
async fn an_empty_window_writes_a_file_with_the_header_only() {
    let dest = FakeDestination::start().await.unwrap();
    let csv = export(
        &driver(),
        &s3_config(&dest.url(""), "csv"),
        IntegrationScope::Global,
        &s3_secrets(),
        DAY,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(csv.rows, 0);
    let parquet = export(
        &driver(),
        &s3_config(&dest.url(""), "parquet"),
        IntegrationScope::Global,
        &s3_secrets(),
        DAY,
        &[],
    )
    .await
    .unwrap();
    assert_eq!(parquet.rows, 0);
    let sent = dest.received();
    assert_eq!(csv_lines(&sent[0].body), vec![COLUMNS.join(",")]);
    let builder = ParquetRecordBatchReaderBuilder::try_new(sent[1].body.clone()).unwrap();
    assert_eq!(builder.schema().fields().len(), COLUMNS.len());
    assert_eq!(
        read_parquet(&sent[1].body)
            .iter()
            .map(|b| b.num_rows())
            .sum::<usize>(),
        0
    );
}

#[tokio::test]
async fn gcs_uploads_with_a_bearer_token_from_the_chain_and_no_aws_signature() {
    let dest = FakeDestination::start().await.unwrap();
    let receipt = export(
        &driver(),
        &gcs_config(&dest.url("")),
        IntegrationScope::Global,
        &[("service_account", GCP_KEY)],
        DAY,
        &rows(),
    )
    .await
    .unwrap();
    assert_eq!(
        receipt.remote_ref.as_deref(),
        Some(format!("date={DAY}/focus.csv").as_str())
    );
    let sent = dest.received();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method, http::Method::POST);
    assert!(sent[0].uri.starts_with(&format!(
        "/upload/storage/v1/b/{BUCKET}/o?uploadType=media&name="
    )));
    assert!(sent[0].uri.ends_with(&format!("date%3D{DAY}%2Ffocus.csv")));
    assert_eq!(
        sent[0].headers.get("authorization").unwrap(),
        &format!("Bearer {GCP_TOKEN}")
    );
    assert!(sent[0].headers.get("x-amz-content-sha256").is_none());
    assert!(!String::from_utf8_lossy(&sent[0].body).contains(GCP_TOKEN));
}

#[tokio::test]
async fn a_missing_secret_is_permanent_and_sends_nothing() {
    let dest = FakeDestination::start().await.unwrap();
    let s3 = export(
        &driver(),
        &s3_config(&dest.url(""), "csv"),
        IntegrationScope::Global,
        &[("access_key_id", ACCESS)],
        DAY,
        &rows(),
    )
    .await;
    let gcs = export(
        &driver(),
        &gcs_config(&dest.url("")),
        IntegrationScope::Global,
        &[],
        DAY,
        &rows(),
    )
    .await;
    assert!(matches!(s3, Err(DeliveryError::PermanentBatch { .. })));
    assert!(matches!(gcs, Err(DeliveryError::PermanentBatch { .. })));
    assert!(dest.received().is_empty());
}

#[tokio::test]
async fn upstream_failures_are_classified() {
    for (behavior, retryable) in [
        (Behavior::Status(503), true),
        (Behavior::Status(500), true),
        (Behavior::Status(403), false),
        (Behavior::Status(400), false),
    ] {
        let dest = FakeDestination::start().await.unwrap();
        dest.set(behavior);
        let result = export(
            &driver(),
            &s3_config(&dest.url(""), "csv"),
            IntegrationScope::Global,
            &s3_secrets(),
            DAY,
            &rows(),
        )
        .await;
        assert_eq!(
            matches!(result, Err(DeliveryError::Retryable { .. })),
            retryable,
            "{result:?}"
        );
        assert!(result.is_err());
    }
}

#[tokio::test]
async fn a_tenant_destination_must_be_https() {
    let dest = FakeDestination::start().await.unwrap();
    for (_, scope) in tenant_scopes() {
        let result = export(
            &driver(),
            &s3_config(&dest.url(""), "csv"),
            scope,
            &s3_secrets(),
            DAY,
            &rows(),
        )
        .await;
        assert!(result.is_err(), "{scope:?}");
    }
    assert!(dest.received().is_empty());
}

#[tokio::test]
async fn bad_configuration_is_refused_before_any_request() {
    let dest = FakeDestination::start().await.unwrap();
    let base = dest.url("");
    let bad = [
        json!({ "endpoint": base, "store": "s3", "bucket": BUCKET }),
        json!({ "endpoint": base, "store": "s3", "bucket": BUCKET, "region": "nowhere" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "region": "us-east-1" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": "A" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "prefix": "../up" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "format": "xml" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "billing_currency": "usd" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "cadence": "weekly" }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "backfill_days": 32 }),
        json!({ "endpoint": base, "store": "gcs", "bucket": BUCKET, "surprise": 1 }),
        json!({ "endpoint": format!("{base}/nested"), "store": "gcs", "bucket": BUCKET }),
    ];
    for config in &bad {
        let result = export(
            &driver(),
            config,
            IntegrationScope::Global,
            &[("service_account", GCP_KEY)],
            DAY,
            &rows(),
        )
        .await;
        assert!(result.is_err(), "{config}");
    }
    assert!(dest.received().is_empty());
}

#[test]
fn rollup_rows_carry_the_totals_into_both_formats() {
    let focus = rows_of(&rows(), "EUR").unwrap();
    let billed: Decimal = focus.iter().map(|row| row.billed_cost).sum();
    assert_eq!(billed, "123456790.623456789012345679".parse().unwrap());
    let csv = csv_lines(&to_csv(&focus));
    let parquet = read_parquet(&Bytes::from(to_parquet(&focus).unwrap()));
    let total: i128 = decimals(&parquet, "BilledCost").iter().sum();
    assert_eq!(csv.len(), focus.len() + 1);
    assert_eq!(
        total,
        123_456_790 * 10i128.pow(18) + 623_456_789_012_345_679
    );
    assert!(csv.iter().skip(1).all(|line| line.contains("EUR")));
}

#[test]
fn a_malformed_row_fails_the_batch_instead_of_dropping_it() {
    let mut broken = rows();
    broken[1].values["cost"] = json!("not-a-number");
    assert!(rows_of(&broken, "USD").is_err());
}

#[test]
fn the_manifest_schema_the_registry_and_the_driver_agree() {
    let schemas = ManifestSchemas::load().unwrap();
    let documented = s3_config("https://s3.example.org", "parquet");
    assert_eq!(schemas.check(IntegrationKind::Focus, &documented), Ok(()));
    let mut surprise = documented.clone();
    surprise["surprise"] = json!(1);
    assert!(schemas.check(IntegrationKind::Focus, &surprise).is_err());
    assert_eq!(
        legacy_target("focus"),
        Some(LegacyTarget::Driver(IntegrationKind::Focus))
    );
    let entry = manifest()
        .integration
        .into_iter()
        .find(|entry| entry.id == "focus")
        .unwrap();
    assert_eq!(
        entry.delivery,
        ::xtask::gen_integrations::Delivery::Scheduled
    );
    assert_eq!(entry.consumes, ["usage"]);
    assert_eq!(
        entry.secrets,
        ["access_key_id", "secret_access_key", "service_account"]
    );
    assert_eq!(entry.feature, "core");
}

#[test]
fn the_team_is_the_sub_account_in_both_formats() {
    let team = u(9).to_string();
    let mut with_team = row(1, "1.5", "0");
    with_team.values["team_id"] = json!(team);
    let without = row(2, "0.5", "0");
    let focus = rows_of(&[with_team, without], "USD").unwrap();

    let csv = csv_lines(&to_csv(&focus));
    let header: Vec<&str> = csv[0].split(',').collect();
    let column = header
        .iter()
        .position(|name| *name == "SubAccountId")
        .unwrap();
    assert_eq!(csv[1].split(',').nth(column).unwrap(), team);
    assert_eq!(csv[2].split(',').nth(column).unwrap(), "");

    let batches = read_parquet(&Bytes::from(to_parquet(&focus).unwrap()));
    let values: Vec<String> = batches
        .iter()
        .flat_map(|batch| {
            let array = batch
                .column_by_name("SubAccountId")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .unwrap();
            array
                .iter()
                .map(|value| value.unwrap_or_default().to_owned())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(values, vec![team, String::new()]);
}
