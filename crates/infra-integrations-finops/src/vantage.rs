//! The `vantage` export driver (§8.19.2 D): the FOCUS rows of one UTC day as CSV without the
//! columns Vantage does not read, uploaded as a multipart form to the cost import of the
//! integration the tenant names. A file holds at most 10 000 rows and 2 MB, a bigger day goes
//! up as numbered parts. The integration token is part of the url, so it is a secret and has to
//! be a plain token.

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
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;

use crate::focus::{COLUMNS, csv_text, fields, rows_of};
use crate::usage::{
    API_KEY, bearer, call, check_schedule, day_of, invalid, is_token, outcome, permanent,
    request_with, secret,
};

const INTEGRATION_TOKEN: &str = "integration_token";
const MAX_ROWS_PER_FILE: usize = 10_000;
const MAX_BYTES_PER_FILE: usize = 2 * 1024 * 1024;
const CURRENCY: &str = "USD";

const SUPPORTED: [&str; 15] = [
    "ChargeCategory",
    "ChargePeriodStart",
    "ChargePeriodEnd",
    "BilledCost",
    "EffectiveCost",
    "ContractedCost",
    "ListCost",
    "ServiceName",
    "ServiceCategory",
    "BillingCurrency",
    "BillingAccountId",
    "SubAccountId",
    "ChargeDescription",
    "ResourceId",
    "ResourceType",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    cadence: Option<String>,
    backfill_days: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct VantageConfig {
    pub endpoint: Url,
}

impl VantageConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        check_schedule(wire.cadence.as_deref(), wire.backfill_days, true)?;
        Ok(VantageConfig {
            endpoint: clean_endpoint(&wire.endpoint, scope)?,
        })
    }
}

fn kept() -> Vec<usize> {
    COLUMNS
        .iter()
        .enumerate()
        .filter(|(_, name)| SUPPORTED.contains(name))
        .map(|(index, _)| index)
        .collect()
}

/// The data lines of the day grouped into files that stay within both limits, in order.
fn files(header_len: usize, lines: Vec<String>) -> Vec<Vec<String>> {
    let mut parts: Vec<(Vec<String>, usize)> = Vec::new();
    for line in lines {
        let size = line.len() + 2;
        match parts.last_mut() {
            Some((last, bytes))
                if last.len() < MAX_ROWS_PER_FILE
                    && header_len + *bytes + size <= MAX_BYTES_PER_FILE =>
            {
                last.push(line);
                *bytes += size;
            }
            _ => parts.push((vec![line], size)),
        }
    }
    parts.into_iter().map(|(part, _)| part).collect()
}

pub struct VantageDriver;

impl VantageDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

fn boundary(content: &[u8]) -> String {
    let digest = Sha256::digest(content);
    format!(
        "litellm{}",
        hex::encode(digest.iter().take(8).copied().collect::<Vec<u8>>())
    )
}

fn multipart(file_name: &str, csv: &[u8]) -> (String, Vec<u8>) {
    let boundary = boundary(csv);
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"csv\"; filename=\"{file_name}\"\r\nContent-Type: text/csv\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(csv);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

impl VantageDriver {
    async fn run(
        &self,
        cx: &DeliveryCx<'_>,
        window: ExportWindow,
        rows: &[ExportRow],
    ) -> Result<ExportReceipt, DeliveryError> {
        let config = VantageConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let key = secret(cx, API_KEY)?;
        let token = secret(cx, INTEGRATION_TOKEN)?;
        if !is_token(token.expose(), 128) {
            return Err(permanent("integration_token_invalid"));
        }
        let focus = rows_of(rows, CURRENCY).map_err(|_| permanent("malformed_rows"))?;
        let keep = kept();
        let header: Vec<&str> = keep
            .iter()
            .filter_map(|&i| COLUMNS.get(i).copied())
            .collect();
        let header_line = header.join(",");
        let lines: Vec<String> = focus
            .iter()
            .map(|row| {
                let all = fields(row);
                keep.iter()
                    .filter_map(|&i| all.get(i).cloned())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect();
        let day = day_of(&window);
        let parts = files(header_line.len() + 2, lines);
        let url = format!(
            "{}/v2/integrations/{}/costs.csv",
            config.endpoint.as_str().trim_end_matches('/'),
            token.expose()
        );
        let single = parts.len() == 1;
        for (number, part) in parts.iter().enumerate() {
            let csv = csv_text(&header, part.iter().map(|line| vec![line.clone()]));
            let name = if single {
                format!("focus-{day}.csv")
            } else {
                format!("focus-{day}.csv.part{number}")
            };
            let (content_type, body) = multipart(&name, &csv);
            let request = request_with(
                Method::POST,
                &url,
                vec![(AUTHORIZATION, bearer(key)?)],
                &content_type,
                body,
            )?;
            outcome(&call(cx, request).await?, cx.now)?;
        }
        Ok(ExportReceipt {
            rows: u64::try_from(focus.len()).unwrap_or(u64::MAX),
            remote_ref: None,
        })
    }
}

impl ExportDriver for VantageDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Vantage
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
