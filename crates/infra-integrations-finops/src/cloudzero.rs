//! The `cloudzero` export driver (§8.19.2 D): the rollup rows of one UTC day as CloudZero Billing
//! Format records, posted as one billing drop of the day's month with
//! `operation: replace_hourly`. Every run of a window carries the whole day, so a refresh
//! replaces what the previous one wrote. A day with more than 50 000 rows is refused whole, a
//! billing drop that dropped rows would under-report.

use futures_util::future::BoxFuture;
use http::Method;
use http::header::AUTHORIZATION;
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{clean_endpoint, config_failure};
use litellm_ports::integration::{
    ConfigError, DeliveryCx, ExportDriver, ExportReceipt, ExportRow, ExportWindow,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::focus::{FocusRow, rows_of};
use crate::usage::{
    API_KEY, bearer, call, check_schedule, invalid, is_token, json_body, outcome, permanent,
    request_with, secret,
};

const MAX_ROWS: usize = 50_000;
const OPERATION: &str = "replace_hourly";
const CURRENCY: &str = "USD";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    connection_id: String,
    cadence: Option<String>,
    backfill_days: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct CloudZeroConfig {
    pub endpoint: Url,
    pub connection_id: String,
}

impl CloudZeroConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        check_schedule(wire.cadence.as_deref(), wire.backfill_days, true)?;
        if !is_token(&wire.connection_id, 128) {
            return Err(invalid("connection_id"));
        }
        Ok(CloudZeroConfig {
            endpoint: clean_endpoint(&wire.endpoint, scope)?,
            connection_id: wire.connection_id,
        })
    }
}

pub struct CloudZeroDriver;

impl CloudZeroDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

fn record(row: &FocusRow) -> Value {
    let tokens = row.input_tokens.saturating_add(row.output_tokens);
    let mut fields = Map::new();
    let mut put = |key: &str, value: String| {
        fields.insert(key.to_owned(), Value::String(value));
    };
    put(
        "time/usage_start",
        row.charge_period_start
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            .to_string(),
    );
    put("cost/cost", row.billed_cost.to_string());
    put("resource/id", row.resource_id.clone());
    put("usage/amount", tokens.to_string());
    put("usage/units", "tokens".to_owned());
    put("resource/service", row.service_name.clone());
    put("resource/account", row.billing_account_id.clone());
    put("action/operation", row.sub_account_id.clone());
    put("resource/usage_family", row.provider_name.clone());
    put("lineitem/type", "Usage".to_owned());
    put("resource/tag:provider", row.provider_name.clone());
    if !row.sub_account_id.is_empty() {
        put("resource/tag:team_id", row.sub_account_id.clone());
    }
    put("resource/tag:prompt_tokens", row.input_tokens.to_string());
    put(
        "resource/tag:completion_tokens",
        row.output_tokens.to_string(),
    );
    put("resource/tag:api_requests", row.requests.to_string());
    Value::Object(fields)
}

impl CloudZeroDriver {
    async fn run(
        &self,
        cx: &DeliveryCx<'_>,
        window: ExportWindow,
        rows: &[ExportRow],
    ) -> Result<ExportReceipt, DeliveryError> {
        let config = CloudZeroConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let key = secret(cx, API_KEY)?;
        let focus = rows_of(rows, CURRENCY).map_err(|_| permanent("malformed_rows"))?;
        if focus.is_empty() {
            return Ok(ExportReceipt {
                rows: 0,
                remote_ref: None,
            });
        }
        if focus.len() > MAX_ROWS {
            return Err(permanent("row_cap_exceeded"));
        }
        let body = json!({
            "month": window.from.strftime("%Y-%m").to_string(),
            "operation": OPERATION,
            "data": focus.iter().map(record).collect::<Vec<_>>(),
        });
        let request = request_with(
            Method::POST,
            &format!(
                "{}/v2/connections/billing/anycost/{}/billing_drops",
                config.endpoint.as_str().trim_end_matches('/'),
                config.connection_id
            ),
            vec![(AUTHORIZATION, bearer(key)?)],
            "application/json",
            json_body(&body)?,
        )?;
        outcome(&call(cx, request).await?, cx.now)?;
        Ok(ExportReceipt {
            rows: u64::try_from(focus.len()).unwrap_or(u64::MAX),
            remote_ref: None,
        })
    }
}

impl ExportDriver for CloudZeroDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Cloudzero
    }

    fn export<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        window: ExportWindow,
        rows: &'a [ExportRow],
    ) -> BoxFuture<'a, Result<ExportReceipt, DeliveryError>> {
        Box::pin(self.run(cx, window, rows))
    }
}
