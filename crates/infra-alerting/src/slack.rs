//! Slack incoming webhook with Block Kit. A message that stands for several identical alerts
//! carries its count in the header.

use futures_util::future::BoxFuture;
use litellm_domain::integrations::DeliveryError;
use litellm_ports::alerting::{AlertChannel, ChannelCx, ChannelKind, RenderedAlert};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::templates::{count_suffix, level_name};
use crate::{permanent, post_json};

const HEADER_LIMIT: usize = 150;
const SECTION_LIMIT: usize = 3000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointConfig {
    pub endpoint: String,
}

pub struct SlackChannel;

fn truncate(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub fn payload(msg: &RenderedAlert) -> Value {
    let title = format!("{}{}", msg.title, count_suffix(msg));
    json!({
        "text": truncate(&title, HEADER_LIMIT),
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": truncate(&title, HEADER_LIMIT)}},
            {"type": "section", "text": {"type": "mrkdwn", "text": truncate(&escape(&msg.body), SECTION_LIMIT)}},
            {"type": "context", "elements": [
                {"type": "mrkdwn", "text": format!("level: {} | count: {}", level_name(msg.level), msg.count)}
            ]},
        ],
    })
}

async fn deliver(cx: &ChannelCx<'_>, msg: &RenderedAlert) -> Result<(), DeliveryError> {
    EndpointConfig::deserialize(cx.config).map_err(|_| permanent("config_invalid"))?;
    let body = serde_json::to_vec(&payload(msg)).map_err(|_| permanent("unencodable_alert"))?;
    post_json(cx, body, Vec::new()).await
}

impl AlertChannel for SlackChannel {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Slack
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, msg))
    }
}
