//! The FinOps FOCUS rows of a window and their files (plan Task 30). A row is one organization,
//! day, resource and provider of the rollups. Money is a `Decimal` all the way: CSV carries it as
//! written, parquet as `Decimal128(38, 18)`. The totals of the rows are the totals of the
//! rollups: `BilledCost` is the rollup `cost` and `x_MeteredOnlyCost` its `metered_only_cost`.
//! FOCUS asks for effective, contracted and list cost as well, the gateway has no discount or
//! list price on a rollup, so those three equal `BilledCost`.

use std::str::FromStr;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Decimal128Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, TimeUnit};
use jiff::{Timestamp, tz::TimeZone};
use litellm_ports::integration::ExportRow;
use parquet::arrow::ArrowWriter;
use parquet::errors::ParquetError;
use rust_decimal::Decimal;
use serde_json::Value;

pub const DECIMAL_PRECISION: u8 = 38;
pub const DECIMAL_SCALE: i8 = 18;

const SERVICE_CATEGORY: &str = "AI and Machine Learning";
const CHARGE_CATEGORY: &str = "Usage";
const INVOICE_ISSUER: &str = "LiteLLM";

#[derive(Debug, thiserror::Error)]
pub enum FocusError {
    #[error("a rollup row is malformed: {0}")]
    Row(&'static str),
    #[error("a cost does not fit Decimal128(38, 18)")]
    Overflow,
    #[error("parquet encoding failed")]
    Parquet,
}

impl From<ArrowError> for FocusError {
    fn from(_: ArrowError) -> Self {
        FocusError::Parquet
    }
}

impl From<ParquetError> for FocusError {
    fn from(_: ParquetError) -> Self {
        FocusError::Parquet
    }
}

/// One FOCUS row.
#[derive(Debug, Clone, PartialEq)]
pub struct FocusRow {
    pub billed_cost: Decimal,
    pub effective_cost: Decimal,
    pub contracted_cost: Decimal,
    pub list_cost: Decimal,
    pub metered_only_cost: Decimal,
    pub billing_account_id: String,
    pub sub_account_id: String,
    pub billing_currency: String,
    pub billing_period_start: Timestamp,
    pub billing_period_end: Timestamp,
    pub charge_period_start: Timestamp,
    pub charge_period_end: Timestamp,
    pub charge_category: &'static str,
    pub charge_description: String,
    pub invoice_issuer_name: &'static str,
    pub provider_name: String,
    pub publisher_name: String,
    pub service_category: &'static str,
    pub service_name: String,
    pub resource_id: String,
    pub resource_type: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub requests: i64,
}

/// The column names, in file order.
pub const COLUMNS: [&str; 26] = [
    "BilledCost",
    "EffectiveCost",
    "ContractedCost",
    "ListCost",
    "x_MeteredOnlyCost",
    "BillingAccountId",
    "SubAccountId",
    "BillingCurrency",
    "BillingPeriodStart",
    "BillingPeriodEnd",
    "ChargePeriodStart",
    "ChargePeriodEnd",
    "ChargeCategory",
    "ChargeDescription",
    "InvoiceIssuerName",
    "ProviderName",
    "PublisherName",
    "ServiceCategory",
    "ServiceName",
    "ResourceId",
    "ResourceType",
    "x_InputTokens",
    "x_OutputTokens",
    "x_CacheReadTokens",
    "x_CacheWriteTokens",
    "x_Requests",
];

fn text<'a>(values: &'a Value, key: &'static str) -> Result<&'a str, FocusError> {
    values
        .get(key)
        .and_then(Value::as_str)
        .ok_or(FocusError::Row(key))
}

fn money(values: &Value, key: &'static str) -> Result<Decimal, FocusError> {
    Decimal::from_str(text(values, key)?).map_err(|_| FocusError::Row(key))
}

fn count(values: &Value, key: &'static str) -> Result<i64, FocusError> {
    values
        .get(key)
        .and_then(Value::as_i64)
        .ok_or(FocusError::Row(key))
}

fn utc_midnight(day: &str) -> Result<Timestamp, FocusError> {
    day.parse::<jiff::civil::Date>()
        .ok()
        .and_then(|date| date.to_zoned(TimeZone::UTC).ok())
        .map(|zoned| zoned.timestamp())
        .ok_or(FocusError::Row("day"))
}

fn month_bounds(day: &str) -> Result<(Timestamp, Timestamp), FocusError> {
    let date = day
        .parse::<jiff::civil::Date>()
        .map_err(|_| FocusError::Row("day"))?;
    let first = date.first_of_month();
    let next = first
        .checked_add(jiff::Span::new().months(1))
        .map_err(|_| FocusError::Row("day"))?;
    let at = |date: jiff::civil::Date| {
        date.to_zoned(TimeZone::UTC)
            .map(|zoned| zoned.timestamp())
            .map_err(|_| FocusError::Row("day"))
    };
    Ok((at(first)?, at(next)?))
}

impl FocusRow {
    pub fn of(row: &ExportRow, currency: &str) -> Result<FocusRow, FocusError> {
        let values = &row.values;
        let day = text(values, "day")?;
        let start = utc_midnight(day)?;
        let end = start
            .checked_add(jiff::SignedDuration::from_hours(24))
            .map_err(|_| FocusError::Row("day"))?;
        let (period_start, period_end) = month_bounds(day)?;
        let cost = money(values, "cost")?;
        let provider = text(values, "provider")?.to_owned();
        let kind = text(values, "resource_kind")?.to_owned();
        Ok(FocusRow {
            billed_cost: cost,
            effective_cost: cost,
            contracted_cost: cost,
            list_cost: cost,
            metered_only_cost: money(values, "metered_only_cost")?,
            billing_account_id: text(values, "org_id")?.to_owned(),
            sub_account_id: values
                .get("team_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            billing_currency: currency.to_owned(),
            billing_period_start: period_start,
            billing_period_end: period_end,
            charge_period_start: start,
            charge_period_end: end,
            charge_category: CHARGE_CATEGORY,
            charge_description: format!("{kind} usage through {provider}"),
            invoice_issuer_name: INVOICE_ISSUER,
            publisher_name: provider.clone(),
            provider_name: provider,
            service_category: SERVICE_CATEGORY,
            service_name: kind.clone(),
            resource_id: text(values, "resource_id")?.to_owned(),
            resource_type: kind,
            input_tokens: count(values, "input_tokens")?,
            output_tokens: count(values, "output_tokens")?,
            cache_read_tokens: count(values, "cache_read_tokens")?,
            cache_write_tokens: count(values, "cache_write_tokens")?,
            requests: count(values, "requests")?,
        })
    }
}

pub fn rows_of(rows: &[ExportRow], currency: &str) -> Result<Vec<FocusRow>, FocusError> {
    rows.iter().map(|row| FocusRow::of(row, currency)).collect()
}

fn iso(at: Timestamp) -> String {
    at.strftime("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub(crate) fn quoted(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_owned()
    }
}

/// The CSV fields of a row in `COLUMNS` order, already quoted.
pub(crate) fn fields(row: &FocusRow) -> [String; 26] {
    [
        row.billed_cost.to_string(),
        row.effective_cost.to_string(),
        row.contracted_cost.to_string(),
        row.list_cost.to_string(),
        row.metered_only_cost.to_string(),
        quoted(&row.billing_account_id),
        quoted(&row.sub_account_id),
        quoted(&row.billing_currency),
        iso(row.billing_period_start),
        iso(row.billing_period_end),
        iso(row.charge_period_start),
        iso(row.charge_period_end),
        row.charge_category.to_owned(),
        quoted(&row.charge_description),
        row.invoice_issuer_name.to_owned(),
        quoted(&row.provider_name),
        quoted(&row.publisher_name),
        row.service_category.to_owned(),
        quoted(&row.service_name),
        quoted(&row.resource_id),
        quoted(&row.resource_type),
        row.input_tokens.to_string(),
        row.output_tokens.to_string(),
        row.cache_read_tokens.to_string(),
        row.cache_write_tokens.to_string(),
        row.requests.to_string(),
    ]
}

/// A header line and records as RFC 4180 CSV.
pub(crate) fn csv_text<I: IntoIterator<Item = Vec<String>>>(
    header: &[&str],
    records: I,
) -> Vec<u8> {
    let mut out = header.join(",");
    out.push_str("\r\n");
    for record in records {
        out.push_str(&record.join(","));
        out.push_str("\r\n");
    }
    out.into_bytes()
}

/// The rows as RFC 4180 CSV with a header line, also for no rows.
pub fn to_csv(rows: &[FocusRow]) -> Vec<u8> {
    csv_text(&COLUMNS, rows.iter().map(|row| fields(row).to_vec()))
}

/// A cost scaled to the parquet decimal: at most 18 places are kept (the rest rounds), a value
/// that needs more than 38 digits is an error.
pub(crate) fn scaled(value: Decimal) -> Result<i128, FocusError> {
    let rounded = value.round_dp(u32::try_from(DECIMAL_SCALE).unwrap_or(18));
    let shift = u32::try_from(DECIMAL_SCALE)
        .unwrap_or(18)
        .checked_sub(rounded.scale())
        .ok_or(FocusError::Overflow)?;
    let factor = 10i128.checked_pow(shift).ok_or(FocusError::Overflow)?;
    let scaled = rounded
        .mantissa()
        .checked_mul(factor)
        .ok_or(FocusError::Overflow)?;
    let limit = 10i128
        .checked_pow(u32::from(DECIMAL_PRECISION))
        .ok_or(FocusError::Overflow)?;
    if scaled.abs() >= limit {
        return Err(FocusError::Overflow);
    }
    Ok(scaled)
}

fn utc(name: &'static str) -> Field {
    Field::new(
        name,
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        false,
    )
}

fn schema() -> Schema {
    let money = |name: &'static str| {
        Field::new(
            name,
            DataType::Decimal128(DECIMAL_PRECISION, DECIMAL_SCALE),
            false,
        )
    };
    let string = |name: &'static str| Field::new(name, DataType::Utf8, false);
    let int = |name: &'static str| Field::new(name, DataType::Int64, false);
    Schema::new(vec![
        money("BilledCost"),
        money("EffectiveCost"),
        money("ContractedCost"),
        money("ListCost"),
        money("x_MeteredOnlyCost"),
        string("BillingAccountId"),
        string("SubAccountId"),
        string("BillingCurrency"),
        utc("BillingPeriodStart"),
        utc("BillingPeriodEnd"),
        utc("ChargePeriodStart"),
        utc("ChargePeriodEnd"),
        string("ChargeCategory"),
        string("ChargeDescription"),
        string("InvoiceIssuerName"),
        string("ProviderName"),
        string("PublisherName"),
        string("ServiceCategory"),
        string("ServiceName"),
        string("ResourceId"),
        string("ResourceType"),
        int("x_InputTokens"),
        int("x_OutputTokens"),
        int("x_CacheReadTokens"),
        int("x_CacheWriteTokens"),
        int("x_Requests"),
    ])
}

fn decimals(
    rows: &[FocusRow],
    pick: impl Fn(&FocusRow) -> Decimal,
) -> Result<ArrayRef, FocusError> {
    let values = rows
        .iter()
        .map(|row| scaled(pick(row)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::new(
        Decimal128Array::from(values).with_precision_and_scale(DECIMAL_PRECISION, DECIMAL_SCALE)?,
    ))
}

fn strings<'a>(rows: &'a [FocusRow], pick: impl Fn(&'a FocusRow) -> &'a str) -> ArrayRef {
    Arc::new(StringArray::from(rows.iter().map(pick).collect::<Vec<_>>()))
}

fn times(rows: &[FocusRow], pick: impl Fn(&FocusRow) -> Timestamp) -> ArrayRef {
    Arc::new(
        TimestampMicrosecondArray::from(
            rows.iter()
                .map(|row| pick(row).as_microsecond())
                .collect::<Vec<_>>(),
        )
        .with_timezone("UTC"),
    )
}

fn ints(rows: &[FocusRow], pick: impl Fn(&FocusRow) -> i64) -> ArrayRef {
    Arc::new(Int64Array::from(rows.iter().map(pick).collect::<Vec<_>>()))
}

/// The rows as one parquet file; for no rows a file with the schema and no row group.
pub fn to_parquet(rows: &[FocusRow]) -> Result<Vec<u8>, FocusError> {
    let schema = Arc::new(schema());
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, Arc::clone(&schema), None)?;
    if !rows.is_empty() {
        let columns: Vec<ArrayRef> = vec![
            decimals(rows, |row| row.billed_cost)?,
            decimals(rows, |row| row.effective_cost)?,
            decimals(rows, |row| row.contracted_cost)?,
            decimals(rows, |row| row.list_cost)?,
            decimals(rows, |row| row.metered_only_cost)?,
            strings(rows, |row| &row.billing_account_id),
            strings(rows, |row| &row.sub_account_id),
            strings(rows, |row| &row.billing_currency),
            times(rows, |row| row.billing_period_start),
            times(rows, |row| row.billing_period_end),
            times(rows, |row| row.charge_period_start),
            times(rows, |row| row.charge_period_end),
            strings(rows, |row| row.charge_category),
            strings(rows, |row| &row.charge_description),
            strings(rows, |row| row.invoice_issuer_name),
            strings(rows, |row| &row.provider_name),
            strings(rows, |row| &row.publisher_name),
            strings(rows, |row| row.service_category),
            strings(rows, |row| &row.service_name),
            strings(rows, |row| &row.resource_id),
            strings(rows, |row| &row.resource_type),
            ints(rows, |row| row.input_tokens),
            ints(rows, |row| row.output_tokens),
            ints(rows, |row| row.cache_read_tokens),
            ints(rows, |row| row.cache_write_tokens),
            ints(rows, |row| row.requests),
        ];
        writer.write(&RecordBatch::try_new(schema, columns)?)?;
    }
    writer.close()?;
    Ok(out)
}
