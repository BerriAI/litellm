//! The `mavvrik` export driver (§8.19.2 D): the FOCUS CSV of one UTC day, gzipped, uploaded
//! through a signed Google Cloud Storage url Mavvrik hands out. Register the connector, ask for
//! the upload url of the day, PUT the file, then move the connector's marker to that day. The
//! destination keeps one file per calendar date, so the cadence is daily and a window written
//! again replaces its file. A tenant's endpoint must be https on a Mavvrik domain.

use std::io::Write;
use std::sync::Arc;

use flate2::Compression;
use flate2::write::GzEncoder;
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

use crate::focus::{rows_of, to_csv};
use crate::usage::{
    API_KEY, answer_json, call, check_schedule, day_of, invalid, is_token, json_body, outcome,
    permanent, put_signed, request_with, secret, sensitive, signed_target,
};

const DOMAINS: [&str; 3] = [".mavvrik.dev", ".mavvrik.ai", ".mavvrik.app"];
const CURRENCY: &str = "USD";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    connection_id: String,
    backfill_days: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct MavvrikConfig {
    pub endpoint: Url,
    pub connection_id: String,
}

impl MavvrikConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        check_schedule(None, wire.backfill_days, false)?;
        if !is_token(&wire.connection_id, 128) {
            return Err(invalid("connection_id"));
        }
        let endpoint = clean_endpoint(&wire.endpoint, scope)?;
        let on_domain = endpoint.host_str().is_some_and(|host| {
            let host = host.to_ascii_lowercase();
            DOMAINS.iter().any(|suffix| host.ends_with(suffix))
        });
        if !matches!(scope, IntegrationScope::Global) && !on_domain {
            return Err(ConfigError::UrlRefused);
        }
        Ok(MavvrikConfig {
            endpoint,
            connection_id: wire.connection_id,
        })
    }

    fn agent_url(&self) -> String {
        format!(
            "{}/metrics/agent/ai/{}",
            self.endpoint.as_str().trim_end_matches('/'),
            self.connection_id
        )
    }
}

pub struct MavvrikDriver {
    egress: Option<Arc<dyn EgressProvider>>,
}

impl MavvrikDriver {
    pub fn new(deps: &DriverDeps) -> Self {
        Self {
            egress: deps.egress.clone(),
        }
    }
}

fn gzip(content: &[u8]) -> Result<Vec<u8>, DeliveryError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(content)
        .and_then(|()| encoder.finish())
        .map_err(|_| permanent("encoding_failed"))
}

fn headers(
    key: &litellm_util::secret::SecretValue,
) -> Result<Vec<(HeaderName, HeaderValue)>, DeliveryError> {
    Ok(vec![(
        HeaderName::from_static("x-api-key"),
        sensitive(key.expose())?,
    )])
}

fn checked(
    answer: &litellm_ports::egress::EgressResponse,
    now: jiff::Timestamp,
) -> Result<(), DeliveryError> {
    if answer.status == 410 {
        return Err(permanent("connector_disconnected"));
    }
    outcome(answer, now)
}

impl MavvrikDriver {
    async fn marker(
        cx: &DeliveryCx<'_>,
        config: &MavvrikConfig,
        epoch: i64,
    ) -> Result<(), DeliveryError> {
        let key = secret(cx, API_KEY)?;
        let request = request_with(
            Method::PATCH,
            &config.agent_url(),
            headers(key)?,
            "application/json",
            json_body(&json!({ "metricsMarker": epoch }))?,
        )?;
        checked(&call(cx, request).await?, cx.now)
    }

    async fn run(
        &self,
        cx: &DeliveryCx<'_>,
        window: ExportWindow,
        rows: &[ExportRow],
    ) -> Result<ExportReceipt, DeliveryError> {
        let config = MavvrikConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let key = secret(cx, API_KEY)?;
        let focus = rows_of(rows, CURRENCY).map_err(|_| permanent("malformed_rows"))?;
        let count = u64::try_from(focus.len()).unwrap_or(u64::MAX);
        let day = day_of(&window);
        let register = request_with(
            Method::POST,
            &config.agent_url(),
            headers(key)?,
            "application/json",
            json_body(&json!({ "name": config.connection_id }))?,
        )?;
        checked(&call(cx, register).await?, cx.now)?;
        let epoch = window.from.as_second();
        if focus.is_empty() {
            Self::marker(cx, &config, epoch).await?;
            return Ok(ExportReceipt {
                rows: 0,
                remote_ref: None,
            });
        }
        let ask = request_with(
            Method::GET,
            &format!(
                "{}/upload-url?name={day}&type=metrics&datetime={day}",
                config.agent_url()
            ),
            headers(key)?,
            "application/json",
            Vec::new(),
        )?;
        let answer = call(cx, ask).await?;
        checked(&answer, cx.now)?;
        let text = answer_json(&answer)?
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| permanent("answer_unreadable"))?;
        let target = signed_target(&text, &cx.cfg.scope)?;
        put_signed(
            self.egress.as_ref(),
            cx,
            &target,
            Vec::new(),
            "application/gzip",
            gzip(&to_csv(&focus))?,
        )
        .await?;
        Self::marker(cx, &config, epoch).await?;
        Ok(ExportReceipt {
            rows: count,
            remote_ref: Some(day),
        })
    }
}

impl ExportDriver for MavvrikDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Mavvrik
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
