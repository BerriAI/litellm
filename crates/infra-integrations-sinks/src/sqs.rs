//! The `aws_sqs` driver (§8.19.2): one SigV4 `SendMessage` per event, never the batch API. The
//! body can be sealed with AES-256-GCM before it leaves, bound to the event id and to the
//! configured `aad`. On a FIFO queue the event id is the deduplication id.

use aes_gcm::aead::{Aead, KeyInit, OsRng, Payload};
use aes_gcm::{AeadCore, Aes256Gcm, Key};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Request;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, IntegrationEvent, IntegrationKind, IntegrationScope, is_secret_name,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use url::Url;
use zeroize::Zeroizing;

use crate::aws::{
    Signing, endpoint, ensure_scope, invalid, json_call, missing_credentials, permanent, region_of,
    send_each, signer,
};

const SERVICE: &str = "sqs";
const TARGET: &str = "AmazonSQS.SendMessage";
const MAX_MESSAGE_BYTES: usize = 256 * 1024;
const MAX_AAD_BYTES: usize = 256;
const KEY_BYTES: usize = 32;
const ENVELOPE_VERSION: u8 = 1;
const ALGORITHM: &str = "AES-256-GCM";
const MAX_EVENTS: usize = 64;
const MAX_BYTES: usize = 2 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    region: String,
    encryption_key_ref: Option<String>,
    aad: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct SendMessage<'a> {
    queue_url: &'a str,
    message_body: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    message_deduplication_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message_group_id: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct SqsConfig {
    pub queue_url: Url,
    pub region: String,
    pub fifo: bool,
    pub encryption_key_ref: Option<String>,
    pub aad: Option<String>,
}

/// `/<12 digit account id>/<queue name>`, the name 1 to 80 letters, digits, `-` and `_`,
/// optionally ending in `.fifo`.
fn queue_is_fifo(path: &str) -> Option<bool> {
    let (account, name) = path.strip_prefix('/')?.split_once('/')?;
    let (stem, fifo) = match name.strip_suffix(".fifo") {
        Some(stem) => (stem, true),
        None => (name, false),
    };
    let valid = account.len() == 12
        && account.bytes().all(|b| b.is_ascii_digit())
        && (1..=80).contains(&stem.len())
        && stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    valid.then_some(fifo)
}

impl SqsConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let queue_url = endpoint(&wire.endpoint, scope)?;
        let fifo = queue_is_fifo(queue_url.path()).ok_or_else(|| invalid("endpoint"))?;
        match (&wire.encryption_key_ref, &wire.aad) {
            (Some(name), _) if !is_secret_name(name) => {
                return Err(invalid("encryption_key_ref"));
            }
            (None, Some(_)) => return Err(invalid("aad")),
            (_, Some(aad)) if aad.len() > MAX_AAD_BYTES => return Err(invalid("aad")),
            _ => {}
        }
        Ok(SqsConfig {
            queue_url,
            region: region_of(&wire.region)?,
            fifo,
            encryption_key_ref: wire.encryption_key_ref,
            aad: wire.aad,
        })
    }

    fn missing_secret(
        &self,
        secrets: &std::collections::BTreeMap<String, SecretValue>,
    ) -> Option<String> {
        missing_credentials(secrets).or_else(|| {
            self.encryption_key_ref
                .iter()
                .find(|name| !secrets.contains_key(*name))
                .cloned()
        })
    }
}

fn cipher_of(secret: &SecretValue) -> Result<Aes256Gcm, DeliveryError> {
    let key = Zeroizing::new(
        STANDARD
            .decode(secret.expose().trim())
            .map_err(|_| permanent("encryption_key_invalid"))?,
    );
    if key.len() != KEY_BYTES {
        return Err(permanent("encryption_key_invalid"));
    }
    Ok(Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key)))
}

fn associated_data(event: &IntegrationEvent, aad: Option<&str>) -> Vec<u8> {
    format!("{}\n{}", event.event_id, aad.unwrap_or_default()).into_bytes()
}

fn seal(
    cipher: &Aes256Gcm,
    event: &IntegrationEvent,
    aad: Option<&str>,
    plaintext: &[u8],
) -> Result<String, DeliveryError> {
    let nonce = Aes256Gcm::generate_nonce(&mut OsRng);
    let data = associated_data(event, aad);
    let sealed = cipher
        .encrypt(
            &nonce,
            Payload {
                msg: plaintext,
                aad: &data,
            },
        )
        .map_err(|_| permanent("encryption_failed"))?;
    serde_json::to_string(&json!({
        "v": ENVELOPE_VERSION,
        "alg": ALGORITHM,
        "event_id": event.event_id.to_string(),
        "nonce": STANDARD.encode(nonce),
        "ciphertext": STANDARD.encode(sealed),
    }))
    .map_err(|_| permanent("unencodable_batch"))
}

fn message_body(
    config: &SqsConfig,
    cipher: Option<&Aes256Gcm>,
    event: &IntegrationEvent,
) -> Result<String, DeliveryError> {
    let plain = serde_json::to_vec(event).map_err(|_| permanent("unencodable_batch"))?;
    let body = match cipher {
        Some(cipher) => seal(cipher, event, config.aad.as_deref(), &plain)?,
        None => String::from_utf8(plain).map_err(|_| permanent("unencodable_batch"))?,
    };
    if body.len() > MAX_MESSAGE_BYTES {
        return Err(DeliveryError::PermanentEvent { index: None });
    }
    Ok(body)
}

fn request(
    config: &SqsConfig,
    group: &str,
    cipher: Option<&Aes256Gcm>,
    event: &IntegrationEvent,
) -> Result<Request<Bytes>, DeliveryError> {
    let fifo = config.fifo;
    let message = SendMessage {
        queue_url: config.queue_url.as_str(),
        message_body: message_body(config, cipher, event)?,
        message_deduplication_id: fifo.then(|| event.event_id.to_string()),
        message_group_id: fifo.then_some(group),
    };
    let body = serde_json::to_vec(&message).map_err(|_| permanent("unencodable_batch"))?;
    json_call(&config.queue_url, TARGET, body)
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config =
        SqsConfig::parse(&cx.cfg.config, &cx.cfg.scope).map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let cipher = config
        .encryption_key_ref
        .as_ref()
        .map(|name| {
            cx.cfg
                .secrets
                .get(name)
                .ok_or(permanent("missing_secret"))
                .and_then(cipher_of)
        })
        .transpose()?;
    let auth = signer(&config.region, &cx.cfg.secrets)?;
    let signing = Signing {
        auth: &auth,
        region: &config.region,
        service: SERVICE,
    };
    let group = cx.cfg.id.to_string();
    send_each(cx, &signing, batch, |event| {
        request(&config, &group, cipher.as_ref(), event)
    })
    .await
}

pub struct SqsDriver;

impl SqsDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

impl IntegrationDriver for SqsDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::AwsSqs
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: MAX_EVENTS,
            max_bytes: MAX_BYTES,
            max_linger: MAX_LINGER,
        }
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move {
            let config = SqsConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            if let Some(name) = config.missing_secret(&cx.cfg.secrets) {
                return Err(ConfigError::MissingSecret { name });
            }
            if let Some(secret) = config
                .encryption_key_ref
                .as_ref()
                .and_then(|name| cx.cfg.secrets.get(name))
            {
                cipher_of(secret).map_err(|_| invalid("encryption_key_ref"))?;
            }
            Ok(())
        })
    }
}
