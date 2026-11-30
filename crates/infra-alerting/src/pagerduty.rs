//! PagerDuty Events v2: a `trigger` per alert and a `resolve` with the same `dedup_key` when the
//! alert closes.

use futures_util::future::BoxFuture;
use litellm_domain::alerting::Level;
use litellm_domain::integrations::DeliveryError;
use litellm_ports::alerting::{AlertChannel, ChannelCx, ChannelKind, RenderedAlert};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::templates::count_suffix;
use crate::{permanent, post_json};

pub const ROUTING_KEY_SECRET: &str = "routing_key";
const SUMMARY_LIMIT: usize = 1024;
const DEFAULT_SOURCE: &str = "litellm-gateway";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PagerDutyConfig {
    pub endpoint: String,
    pub source: Option<String>,
}

pub struct PagerDutyChannel;

fn severity(level: Level) -> &'static str {
    match level {
        Level::Low => "info",
        Level::Medium => "warning",
        Level::High => "error",
    }
}

pub fn payload(config: &PagerDutyConfig, routing_key: &str, msg: &RenderedAlert) -> Value {
    let summary: String = format!("{}{}", msg.title, count_suffix(msg))
        .chars()
        .take(SUMMARY_LIMIT)
        .collect();
    json!({
        "routing_key": routing_key,
        "event_action": if msg.resolved { "resolve" } else { "trigger" },
        "dedup_key": msg.dedup_key,
        "payload": {
            "summary": summary,
            "source": config.source.as_deref().unwrap_or(DEFAULT_SOURCE),
            "severity": severity(msg.level),
            "custom_details": {
                "alert_type": msg.alert_type.name(),
                "count": msg.count,
                "message": msg.body,
            },
        },
    })
}

async fn deliver(cx: &ChannelCx<'_>, msg: &RenderedAlert) -> Result<(), DeliveryError> {
    let config =
        PagerDutyConfig::deserialize(cx.config).map_err(|_| permanent("config_invalid"))?;
    let key = cx
        .secrets
        .get(ROUTING_KEY_SECRET)
        .ok_or(permanent("missing_secret"))?;
    let body = serde_json::to_vec(&payload(&config, key.expose(), msg))
        .map_err(|_| permanent("unencodable_alert"))?;
    post_json(cx, body, Vec::new()).await
}

impl AlertChannel for PagerDutyChannel {
    fn kind(&self) -> ChannelKind {
        ChannelKind::PagerDuty
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, msg))
    }
}
