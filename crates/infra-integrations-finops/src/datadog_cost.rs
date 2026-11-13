//! The `datadog_cost_management` export driver (§8.19.2 D): the rollup rows of one UTC day
//! aggregated by organization, provider and resource kind, uploaded as Datadog custom costs
//! with a `PUT` to `/api/v2/cost/custom_costs`. The keys travel as headers, never in the body.
//! The cost is written as the decimal literal it was priced to.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use http::{HeaderName, Method};
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{clean_endpoint, config_failure};
use litellm_ports::integration::{
    ConfigError, DeliveryCx, ExportDriver, ExportReceipt, ExportRow, ExportWindow,
};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::focus::{FocusRow, rows_of};
use crate::usage::{
    API_KEY, call, check_schedule, invalid, outcome, permanent, request_with, secret, sensitive,
};

const APP_KEY: &str = "app_key";
const DEFAULT_CURRENCY: &str = "USD";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    billing_currency: Option<String>,
    cadence: Option<String>,
    backfill_days: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct DatadogCostConfig {
    pub endpoint: Url,
    pub billing_currency: String,
}

impl DatadogCostConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        check_schedule(wire.cadence.as_deref(), wire.backfill_days, true)?;
        let currency = wire
            .billing_currency
            .unwrap_or_else(|| DEFAULT_CURRENCY.to_owned());
        if currency.len() != 3 || !currency.bytes().all(|b| b.is_ascii_uppercase()) {
            return Err(invalid("billing_currency"));
        }
        Ok(DatadogCostConfig {
            endpoint: clean_endpoint(&wire.endpoint, scope)?,
            billing_currency: currency,
        })
    }
}

pub struct DatadogCostDriver;

impl DatadogCostDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

type Key = (String, String, String, String, String);

fn aggregate(rows: &[FocusRow]) -> BTreeMap<Key, Decimal> {
    rows.iter().fold(BTreeMap::new(), |mut totals, row| {
        let key = (
            row.billing_account_id.clone(),
            row.sub_account_id.clone(),
            row.provider_name.clone(),
            row.resource_type.clone(),
            row.charge_period_start.strftime("%Y-%m-%d").to_string(),
        );
        let total = totals.entry(key).or_insert(Decimal::ZERO);
        *total += row.billed_cost;
        totals
    })
}

fn text(value: &str) -> Result<String, DeliveryError> {
    serde_json::to_string(value).map_err(|_| permanent("unencodable_batch"))
}

fn entry(key: &Key, cost: Decimal, currency: &str) -> Result<String, DeliveryError> {
    let (org, team, provider, kind, day) = key;
    let mut tags = json!({ "org_id": org, "provider": provider, "resource_kind": kind });
    if let (false, Some(object)) = (team.is_empty(), tags.as_object_mut()) {
        object.insert("team_id".to_owned(), json!(team));
    }
    Ok(format!(
        "{{\"ProviderName\":{},\"ChargeDescription\":{},\"ChargePeriodStart\":{day},\"ChargePeriodEnd\":{day},\"BilledCost\":{cost},\"BillingCurrency\":{},\"Tags\":{tags}}}",
        text(provider)?,
        text(&format!("LLM Usage for {kind}"))?,
        text(currency)?,
        day = text(day)?,
    ))
}

impl DatadogCostDriver {
    async fn run(
        &self,
        cx: &DeliveryCx<'_>,
        _window: ExportWindow,
        rows: &[ExportRow],
    ) -> Result<ExportReceipt, DeliveryError> {
        let config = DatadogCostConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let api = secret(cx, API_KEY)?;
        let app = secret(cx, APP_KEY)?;
        let focus =
            rows_of(rows, &config.billing_currency).map_err(|_| permanent("malformed_rows"))?;
        if focus.is_empty() {
            return Ok(ExportReceipt {
                rows: 0,
                remote_ref: None,
            });
        }
        let entries = aggregate(&focus)
            .iter()
            .map(|(key, cost)| entry(key, *cost, &config.billing_currency))
            .collect::<Result<Vec<_>, _>>()?;
        let body = format!("[{}]", entries.join(","));
        let request = request_with(
            Method::PUT,
            &format!(
                "{}/api/v2/cost/custom_costs",
                config.endpoint.as_str().trim_end_matches('/')
            ),
            vec![
                (
                    HeaderName::from_static("dd-api-key"),
                    sensitive(api.expose())?,
                ),
                (
                    HeaderName::from_static("dd-application-key"),
                    sensitive(app.expose())?,
                ),
            ],
            "application/json",
            body.into_bytes(),
        )?;
        outcome(&call(cx, request).await?, cx.now)?;
        Ok(ExportReceipt {
            rows: u64::try_from(focus.len()).unwrap_or(u64::MAX),
            remote_ref: None,
        })
    }
}

impl ExportDriver for DatadogCostDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::DatadogCostManagement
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
