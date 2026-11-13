//! The `ternary` export driver (§8.19.2 D): the FOCUS CSV of one UTC day, with the token counts
//! of each row merged into a `Tags` column, uploaded in two steps. Ternary is asked for the
//! upload url of the day and answers with a signed Google Cloud Storage url, the file goes there
//! with the headers the answer names. Only headers the signature of a storage upload can need
//! are passed on, so the answer cannot make the upload carry anything else.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::{HeaderName, HeaderValue, Method};
use litellm_domain::integrations::{DeliveryError, IntegrationKind, IntegrationScope};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{clean_endpoint, config_failure};
use litellm_ports::egress::EgressProvider;
use litellm_ports::integration::{
    ConfigError, DeliveryCx, ExportDriver, ExportReceipt, ExportRow, ExportWindow,
};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::focus::{COLUMNS, FocusRow, csv_text, fields, quoted, rows_of};
use crate::usage::{
    API_KEY, answer_json, bearer, call, check_schedule, day_of, invalid, is_token, json_body,
    outcome, permanent, put_signed, request_with, secret, signed_target,
};

const CURRENCY: &str = "USD";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    connection_id: String,
    backfill_days: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct TernaryConfig {
    pub endpoint: Url,
    pub connection_id: String,
}

impl TernaryConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        check_schedule(None, wire.backfill_days, false)?;
        if !is_token(&wire.connection_id, 128) {
            return Err(invalid("connection_id"));
        }
        Ok(TernaryConfig {
            endpoint: clean_endpoint(&wire.endpoint, scope)?,
            connection_id: wire.connection_id,
        })
    }
}

pub struct TernaryDriver {
    egress: Option<Arc<dyn EgressProvider>>,
}

impl TernaryDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            egress: deps.egress.clone(),
        }
    }
}

fn tags(row: &FocusRow) -> String {
    json!({
        "prompt_tokens": row.input_tokens.to_string(),
        "completion_tokens": row.output_tokens.to_string(),
        "cache_read_input_tokens": row.cache_read_tokens.to_string(),
        "cache_creation_input_tokens": row.cache_write_tokens.to_string(),
    })
    .to_string()
}

fn csv(rows: &[FocusRow]) -> Vec<u8> {
    let mut header: Vec<&str> = COLUMNS.to_vec();
    header.push("Tags");
    csv_text(
        &header,
        rows.iter().map(|row| {
            let mut record = fields(row).to_vec();
            record.push(quoted(&tags(row)));
            record
        }),
    )
}

fn allowed(name: &str) -> bool {
    matches!(name, "content-type" | "content-md5") || name.starts_with("x-goog-")
}

fn upload_headers(answer: &Value) -> Result<Vec<(HeaderName, HeaderValue)>, DeliveryError> {
    let Some(map) = answer.get("headers").and_then(Value::as_object) else {
        return Err(permanent("answer_unreadable"));
    };
    map.iter()
        .map(|(name, value)| {
            let name = HeaderName::from_bytes(name.to_ascii_lowercase().as_bytes())
                .ok()
                .filter(|name| allowed(name.as_str()))
                .ok_or_else(|| permanent("upload_header_refused"))?;
            let value = value
                .as_str()
                .and_then(|text| HeaderValue::from_str(text).ok())
                .ok_or_else(|| permanent("upload_header_refused"))?;
            Ok((name, value))
        })
        .collect()
}

impl TernaryDriver {
    async fn run(
        &self,
        cx: &DeliveryCx<'_>,
        window: ExportWindow,
        rows: &[ExportRow],
    ) -> Result<ExportReceipt, DeliveryError> {
        let config = TernaryConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let key = secret(cx, API_KEY)?;
        let focus = rows_of(rows, CURRENCY).map_err(|_| permanent("malformed_rows"))?;
        if focus.is_empty() {
            return Ok(ExportReceipt {
                rows: 0,
                remote_ref: None,
            });
        }
        let day = day_of(&window);
        let ask = request_with(
            Method::POST,
            &format!(
                "{}/external-cost-sources/v1/{}/upload-url",
                config.endpoint.as_str().trim_end_matches('/'),
                config.connection_id
            ),
            vec![(http::header::AUTHORIZATION, bearer(key)?)],
            "application/json",
            json_body(&json!({ "day": day }))?,
        )?;
        let answer = call(cx, ask).await?;
        outcome(&answer, cx.now)?;
        let upload = answer_json(&answer)?;
        if upload.get("method").and_then(Value::as_str) != Some("PUT") {
            return Err(permanent("upload_method_refused"));
        }
        let text = upload
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| permanent("answer_unreadable"))?;
        let target = signed_target(text, &cx.cfg.scope)?;
        let (signed, headers): (Vec<_>, Vec<_>) = upload_headers(&upload)?
            .into_iter()
            .partition(|(name, _)| name == http::header::CONTENT_TYPE);
        let content_type = signed
            .first()
            .and_then(|(_, value)| value.to_str().ok())
            .unwrap_or("text/csv")
            .to_owned();
        put_signed(
            self.egress.as_ref(),
            cx,
            &target,
            headers,
            &content_type,
            csv(&focus),
        )
        .await?;
        Ok(ExportReceipt {
            rows: u64::try_from(focus.len()).unwrap_or(u64::MAX),
            remote_ref: Some(day),
        })
    }
}

impl ExportDriver for TernaryDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Ternary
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
