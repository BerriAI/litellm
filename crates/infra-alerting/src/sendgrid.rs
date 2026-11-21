//! SendGrid mail send API (`POST /v3/mail/send`) as an alert channel.

use futures_util::future::BoxFuture;
use litellm_domain::integrations::DeliveryError;
use litellm_ports::alerting::{AlertChannel, ChannelCx, ChannelKind, RenderedAlert};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::templates::alert_mail;
use crate::{permanent, post_authorized};

pub const API_KEY_SECRET: &str = "api_key";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MailApiConfig {
    pub endpoint: String,
    pub from: String,
    pub to: Vec<String>,
}

pub struct SendGridChannel;

pub fn payload(config: &MailApiConfig, msg: &RenderedAlert) -> Value {
    let (subject, body) = alert_mail(msg);
    json!({
        "personalizations": config.to.iter().map(|to| json!({"to": [{"email": to}]})).collect::<Vec<_>>(),
        "from": {"email": config.from},
        "subject": subject,
        "content": [{"type": "text/plain", "value": body}],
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

impl AlertChannel for SendGridChannel {
    fn kind(&self) -> ChannelKind {
        ChannelKind::SendGrid
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, msg))
    }
}
