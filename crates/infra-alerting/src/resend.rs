//! Resend email API (`POST /emails`) as an alert channel.

use futures_util::future::BoxFuture;
use litellm_domain::integrations::DeliveryError;
use litellm_ports::alerting::{AlertChannel, ChannelCx, ChannelKind, RenderedAlert};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::sendgrid::{API_KEY_SECRET, MailApiConfig};
use crate::templates::alert_mail;
use crate::{permanent, post_authorized};

pub struct ResendChannel;

pub fn payload(config: &MailApiConfig, msg: &RenderedAlert) -> Value {
    let (subject, body) = alert_mail(msg);
    json!({
        "from": config.from,
        "to": config.to,
        "subject": subject,
        "text": body,
    })
}

async fn deliver(cx: &ChannelCx<'_>, msg: &RenderedAlert) -> Result<(), DeliveryError> {
    let config = MailApiConfig::deserialize(cx.config).map_err(|_| permanent("config_invalid"))?;
    if config.to.is_empty() {
        return Err(permanent("no_recipients"));
    }
    let key = cx
        .secrets
        .get(API_KEY_SECRET)
        .ok_or(permanent("missing_secret"))?;
    let body =
        serde_json::to_vec(&payload(&config, msg)).map_err(|_| permanent("unencodable_alert"))?;
    post_authorized(cx, body, key).await
}

impl AlertChannel for ResendChannel {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Resend
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, msg))
    }
}
