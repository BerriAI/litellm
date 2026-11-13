//! The `s3_v2` driver (§8.19.2): one JSON object per event or one NDJSON object per group of
//! events, written with a SigV4 `PutObject`. The object name carries the event id, so a
//! redelivery overwrites the object it wrote before.

use std::collections::BTreeMap;
use std::net::Ipv4Addr;

use bytes::Bytes;
use futures_util::future::{BoxFuture, join_all};
use http::header::{CONTENT_TYPE, HeaderName};
use http::{Method, Request};
use jiff::Timestamp;
use jiff::tz::TimeZone;
use litellm_domain::ids::EventId;
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_cloud_auth::aws::encode_s3_key;
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;

use crate::aws::{
    Signing, decisive, ensure_scope, invalid, missing_credentials, permanent, region_of,
    service_endpoint, signed_send, signer,
};

const JSON: &str = "application/json";
const NDJSON: &str = "application/x-ndjson";
const SERVICE: &str = "s3";
const CONTENT_SHA256: HeaderName = HeaderName::from_static("x-amz-content-sha256");
const SSE: HeaderName = HeaderName::from_static("x-amz-server-side-encryption");
const SSE_KMS_KEY: HeaderName =
    HeaderName::from_static("x-amz-server-side-encryption-aws-kms-key-id");
const DEFAULT_CONCURRENCY: usize = 16;
const MAX_CONCURRENCY: usize = 200;
const MAX_PREFIX_BYTES: usize = 512;
const MAX_SEGMENT_BYTES: usize = 128;
const MAX_KMS_KEY_BYTES: usize = 2048;
const MAX_EVENTS: usize = 512;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectFormat {
    Json,
    Ndjson,
}

impl ObjectFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ObjectFormat::Json => "json",
            ObjectFormat::Ndjson => "ndjson",
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            ObjectFormat::Json => JSON,
            ObjectFormat::Ndjson => NDJSON,
        }
    }

    fn extension(self) -> &'static str {
        match self {
            ObjectFormat::Json => "json",
            ObjectFormat::Ndjson => "ndjson",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerSideEncryption {
    Aes256,
    AwsKms,
}

impl ServerSideEncryption {
    pub fn as_str(self) -> &'static str {
        match self {
            ServerSideEncryption::Aes256 => "aes256",
            ServerSideEncryption::AwsKms => "aws_kms",
        }
    }

    fn header_value(self) -> &'static str {
        match self {
            ServerSideEncryption::Aes256 => "AES256",
            ServerSideEncryption::AwsKms => "aws:kms",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    region: String,
    bucket: String,
    path: Option<String>,
    object_format: Option<ObjectFormat>,
    team_partition: Option<bool>,
    key_partition: Option<bool>,
    hour_partition: Option<bool>,
    put_concurrency: Option<usize>,
    sse: Option<ServerSideEncryption>,
    kms_key_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct S3Config {
    pub endpoint: Url,
    pub region: String,
    pub bucket: String,
    pub prefix: Vec<String>,
    pub object_format: ObjectFormat,
    pub team_partition: bool,
    pub key_partition: bool,
    pub hour_partition: bool,
    pub put_concurrency: usize,
    pub sse: Option<ServerSideEncryption>,
    pub kms_key_id: Option<String>,
}

fn safe_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= MAX_SEGMENT_BYTES
        && segment != "."
        && segment != ".."
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn prefix_of(path: Option<&str>) -> Result<Vec<String>, ConfigError> {
    let Some(path) = path.map(|path| path.trim_matches('/')) else {
        return Ok(Vec::new());
    };
    if path.is_empty() {
        return Ok(Vec::new());
    }
    if path.len() > MAX_PREFIX_BYTES || !path.split('/').all(safe_segment) {
        return Err(invalid("path"));
    }
    Ok(path.split('/').map(str::to_owned).collect())
}

fn valid_bucket(bucket: &str) -> bool {
    let bytes = bucket.as_bytes();
    let edge = |b: Option<&u8>| b.is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    (3..=63).contains(&bucket.len())
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-'))
        && edge(bytes.first())
        && edge(bytes.last())
        && !bucket.contains("..")
        && !bucket.contains(".-")
        && !bucket.contains("-.")
        && bucket.parse::<Ipv4Addr>().is_err()
}

fn valid_kms_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_KMS_KEY_BYTES
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_:/+=,.@".contains(&b))
}

impl S3Config {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if !valid_bucket(&wire.bucket) {
            return Err(invalid("bucket"));
        }
        let put_concurrency = wire.put_concurrency.unwrap_or(DEFAULT_CONCURRENCY);
        if !(1..=MAX_CONCURRENCY).contains(&put_concurrency) {
            return Err(invalid("put_concurrency"));
        }
        match (wire.sse, wire.kms_key_id.as_deref()) {
            (Some(ServerSideEncryption::AwsKms), Some(key)) if valid_kms_key(key) => {}
            (_, None) => {}
            _ => return Err(invalid("kms_key_id")),
        }
        Ok(S3Config {
            endpoint: service_endpoint(&wire.endpoint, scope)?,
            region: region_of(&wire.region)?,
            bucket: wire.bucket,
            prefix: prefix_of(wire.path.as_deref())?,
            object_format: wire.object_format.unwrap_or(ObjectFormat::Json),
            team_partition: wire.team_partition.unwrap_or(false),
            key_partition: wire.key_partition.unwrap_or(false),
            hour_partition: wire.hour_partition.unwrap_or(false),
            put_concurrency,
            sse: wire.sse,
            kms_key_id: wire.kms_key_id,
        })
    }

    fn directory(&self, event: &IntegrationEvent) -> Result<String, DeliveryError> {
        let millis = i64::try_from(event.event_id.ulid().timestamp_ms())
            .map_err(|_| permanent("event_time_invalid"))?;
        let at = Timestamp::from_millisecond(millis)
            .map_err(|_| permanent("event_time_invalid"))?
            .to_zoned(TimeZone::UTC);
        let owner = |enabled: bool, id: Option<String>| {
            enabled.then(|| id.unwrap_or_else(|| "none".to_owned()))
        };
        let segments: Vec<String> = self
            .prefix
            .iter()
            .cloned()
            .chain(owner(
                self.team_partition,
                event.team.map(|team| team.to_string()),
            ))
            .chain(owner(
                self.key_partition,
                event.key.map(|key| key.to_string()),
            ))
            .chain([format!(
                "{:04}-{:02}-{:02}",
                at.year(),
                at.month(),
                at.day()
            )])
            .chain(self.hour_partition.then(|| format!("{:02}", at.hour())))
            .collect();
        Ok(segments.join("/"))
    }
}

struct Object {
    key: String,
    content_type: &'static str,
    body: Vec<u8>,
    events: Vec<usize>,
}

fn unencodable<T>(_: T) -> DeliveryError {
    permanent("unencodable_batch")
}

fn file_name(first: EventId, config: &S3Config) -> String {
    format!("{first}.{}", config.object_format.extension())
}

fn objects(config: &S3Config, batch: &[IntegrationEvent]) -> Result<Vec<Object>, DeliveryError> {
    match config.object_format {
        ObjectFormat::Json => batch
            .iter()
            .enumerate()
            .map(|(index, event)| {
                let directory = config.directory(event)?;
                Ok(Object {
                    key: format!("{directory}/{}", file_name(event.event_id, config)),
                    content_type: JSON,
                    body: serde_json::to_vec(event).map_err(unencodable)?,
                    events: vec![index],
                })
            })
            .collect(),
        ObjectFormat::Ndjson => {
            let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for (index, event) in batch.iter().enumerate() {
                groups
                    .entry(config.directory(event)?)
                    .or_default()
                    .push(index);
            }
            groups
                .into_iter()
                .map(|(directory, events)| {
                    let mut body = Vec::new();
                    for index in &events {
                        let event = batch.get(*index).ok_or(permanent("unencodable_batch"))?;
                        serde_json::to_writer(&mut body, event).map_err(unencodable)?;
                        body.push(b'\n');
                    }
                    let first = events
                        .first()
                        .and_then(|index| batch.get(*index))
                        .ok_or(permanent("unencodable_batch"))?;
                    Ok(Object {
                        key: format!("{directory}/{}", file_name(first.event_id, config)),
                        content_type: config.object_format.content_type(),
                        body,
                        events,
                    })
                })
                .collect()
        }
    }
}

fn request(config: &S3Config, object: &Object) -> Result<Request<Bytes>, DeliveryError> {
    let uri = format!(
        "{}/{}/{}",
        config.endpoint.origin().ascii_serialization(),
        config.bucket,
        encode_s3_key(&object.key)
    );
    let mut builder = Request::builder()
        .method(Method::PUT)
        .uri(uri)
        .header(CONTENT_TYPE, object.content_type)
        .header(CONTENT_SHA256, hex::encode(Sha256::digest(&object.body)));
    if let Some(sse) = config.sse {
        builder = builder.header(SSE, sse.header_value());
    }
    if let Some(key) = &config.kms_key_id {
        builder = builder.header(SSE_KMS_KEY, key.as_str());
    }
    builder
        .body(Bytes::from(object.body.clone()))
        .map_err(|_| permanent("request_invalid"))
}

async fn put(
    cx: &DeliveryCx<'_>,
    signing: &Signing<'_>,
    config: &S3Config,
    object: &Object,
) -> Result<(), DeliveryError> {
    let sent = signed_send(cx, signing, request(config, object)?).await;
    sent.map_err(|error| match (error, object.events.as_slice()) {
        (DeliveryError::PermanentEvent { index: None }, [only]) => {
            DeliveryError::PermanentEvent { index: Some(*only) }
        }
        (other, _) => other,
    })
}

async fn deliver(cx: &DeliveryCx<'_>, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
    let config =
        S3Config::parse(&cx.cfg.config, &cx.cfg.scope).map_err(|error| config_failure(&error))?;
    ensure_scope(&cx.cfg.scope, batch)?;
    let auth = signer(&config.region, &cx.cfg.secrets)?;
    let signing = Signing {
        auth: &auth,
        region: &config.region,
        service: SERVICE,
    };
    let objects = objects(&config, batch)?;
    let mut failures: Vec<DeliveryError> = Vec::new();
    for wave in objects.chunks(config.put_concurrency) {
        let results = join_all(wave.iter().map(|object| put(cx, &signing, &config, object))).await;
        failures.extend(results.into_iter().filter_map(Result::err));
        if !failures.is_empty() {
            break;
        }
    }
    decisive(failures)
}

pub struct S3Driver;

impl S3Driver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self
    }
}

impl IntegrationDriver for S3Driver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::S3V2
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
            S3Config::parse(&cx.cfg.config, &cx.cfg.scope)?;
            match missing_credentials(&cx.cfg.secrets) {
                Some(name) => Err(ConfigError::MissingSecret { name }),
                None => Ok(()),
            }
        })
    }
}
