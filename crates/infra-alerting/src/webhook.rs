//! The signed webhook: every alert type, as the `AlertEvent` JSON document that keeps the
//! fields of the legacy `WebhookEvent` (`event`, `event_group`, `event_message`).

use futures_util::future::BoxFuture;
use http::HeaderValue;
use litellm_domain::integrations::DeliveryError;
use litellm_infra_integrations_core::sink;
use litellm_ports::alerting::{AlertChannel, ChannelCx, ChannelKind, RenderedAlert};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::templates::{event_group, level_name};
use crate::{permanent, post_json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signing {
    pub secret_ref: String,
    pub secret_next_ref: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebhookConfig {
    pub endpoint: String,
    pub signing: Option<Signing>,
}

pub struct WebhookChannel;

pub fn payload(msg: &RenderedAlert) -> Value {
    json!({
        "event": msg.alert_type.name(),
        "event_group": event_group(msg.alert_type),
        "event_message": msg.body,
        "alert_type": msg.alert_type.name(),
        "level": level_name(msg.level),
        "title": msg.title,
        "dedup_key": msg.dedup_key,
        "count": msg.count,
        "resolved": msg.resolved,
        "budget_scope": msg.budget_scope.as_ref().map(|scope| json!({"kind": scope.kind, "id": scope.id})),
    })
}

fn signature_headers(
    config: &WebhookConfig,
    cx: &ChannelCx<'_>,
    body: &[u8],
) -> Result<Vec<(http::HeaderName, HeaderValue)>, DeliveryError> {
    let Some(signing) = &config.signing else {
        return Ok(Vec::new());
    };
    let secret = cx
        .secrets
        .get(&signing.secret_ref)
        .ok_or(permanent("missing_secret"))?;
    let next = signing
        .secret_next_ref
        .as_ref()
        .map(|name| cx.secrets.get(name).ok_or(permanent("missing_secret")))
        .transpose()?;
    sink::sign(secret, next, cx.now.as_second(), body)
        .map_err(|_| permanent("signing_failed"))?
        .into_iter()
        .map(|(name, value)| {
            HeaderValue::from_str(&value)
                .map(|value| (name, value))
                .map_err(|_| permanent("signing_failed"))
        })
        .collect()
}

async fn deliver(cx: &ChannelCx<'_>, msg: &RenderedAlert) -> Result<(), DeliveryError> {
    let config = WebhookConfig::deserialize(cx.config).map_err(|_| permanent("config_invalid"))?;
    let body = serde_json::to_vec(&payload(msg)).map_err(|_| permanent("unencodable_alert"))?;
    let headers = signature_headers(&config, cx, &body)?;
    post_json(cx, body, headers).await
}

impl AlertChannel for WebhookChannel {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Webhook
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, msg))
    }
}
