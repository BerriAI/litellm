//! MS Teams Workflows webhook: one Adaptive Card per alert.

use futures_util::future::BoxFuture;
use litellm_domain::alerting::Level;
use litellm_domain::integrations::DeliveryError;
use litellm_ports::alerting::{AlertChannel, ChannelCx, ChannelKind, RenderedAlert};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::slack::EndpointConfig;
use crate::templates::{count_suffix, level_name};
use crate::{permanent, post_json};

const CARD_VERSION: &str = "1.4";

pub struct TeamsChannel;

fn color(level: Level) -> &'static str {
    match level {
        Level::Low => "Default",
        Level::Medium => "Warning",
        Level::High => "Attention",
    }
}

pub fn payload(msg: &RenderedAlert) -> Value {
    json!({
        "type": "message",
        "attachments": [{
            "contentType": "application/vnd.microsoft.card.adaptive",
            "contentUrl": null,
            "content": {
                "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                "type": "AdaptiveCard",
                "version": CARD_VERSION,
                "body": [
                    {"type": "TextBlock", "text": format!("{}{}", msg.title, count_suffix(msg)),
                     "weight": "Bolder", "size": "Medium", "wrap": true, "color": color(msg.level)},
                    {"type": "TextBlock", "text": msg.body, "wrap": true},
                    {"type": "FactSet", "facts": [
                        {"title": "Level", "value": level_name(msg.level)},
                        {"title": "Count", "value": msg.count.to_string()},
                    ]},
                ],
            },
        }],
    })
}

async fn deliver(cx: &ChannelCx<'_>, msg: &RenderedAlert) -> Result<(), DeliveryError> {
    EndpointConfig::deserialize(cx.config).map_err(|_| permanent("config_invalid"))?;
    let body = serde_json::to_vec(&payload(msg)).map_err(|_| permanent("unencodable_alert"))?;
    post_json(cx, body, Vec::new()).await
}

impl AlertChannel for TeamsChannel {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Teams
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, msg))
    }
}
