//! The AWS-family sinks `s3_v2`, `aws_sqs` and `dynamodb` (design §8.19.2, plan Task 26): object
//! names, SigV4 signing checked by the fake destination, message sealing, idempotent redelivery
//! and the rules that keep a tenant's keys, names and endpoint inside what it may reach.
//!
//! Live AWS is not available. Signatures are verified by the independent verifier of the fake
//! destination, and the published S3 example below is the only vendor vector.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use jiff::Timestamp;
use litellm_domain::ids::{ApiKeyId, EventId, IntegrationId, OrgId, TeamId};
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::{DriverDeps, EgressConfig, EgressFactory};
use litellm_infra_integrations_sinks::dynamodb::{DynamoDbConfig, DynamoDbDriver};
use litellm_infra_integrations_sinks::s3::{
    ObjectFormat, S3Config, S3Driver, ServerSideEncryption,
};
use litellm_infra_integrations_sinks::sqs::{SqsConfig, SqsDriver};
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver, ResolvedConfig};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received, SignatureRule};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_test_suite::sigv4::{SigV4Credentials, SignedRequest, authorization, verify};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

const ACCESS: &str = "AKIDEXAMPLE";
const SECRET: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";
const REGION: &str = "us-east-1";
const ACCOUNT_QUEUE: &str = "/123456789012/events";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Service {
    S3,
    Sqs,
    DynamoDb,
}

impl Service {
    const ALL: [Service; 3] = [Service::S3, Service::Sqs, Service::DynamoDb];

    fn sigv4_name(self) -> &'static str {
        match self {
            Service::S3 => "s3",
            Service::Sqs => "sqs",
            Service::DynamoDb => "dynamodb",
        }
    }

    fn kind(self) -> IntegrationKind {
        match self {
            Service::S3 => IntegrationKind::S3V2,
            Service::Sqs => IntegrationKind::AwsSqs,
            Service::DynamoDb => IntegrationKind::Dynamodb,
        }
    }

    fn driver(self) -> Box<dyn IntegrationDriver> {
        let deps = DriverDeps::default();
        match self {
            Service::S3 => Box::new(S3Driver::new(&deps)),
            Service::Sqs => Box::new(SqsDriver::new(&deps)),
            Service::DynamoDb => Box::new(DynamoDbDriver::new(&deps)),
        }
    }

    fn config(self, origin: &str) -> Value {
        match self {
            Service::S3 => json!({ "endpoint": origin, "region": REGION, "bucket": "test-bucket" }),
            Service::Sqs => {
                json!({ "endpoint": format!("{origin}{ACCOUNT_QUEUE}"), "region": REGION })
            }
            Service::DynamoDb => {
                json!({ "endpoint": origin, "region": REGION, "table_name": "usage_events" })
            }
        }
    }
}

fn credentials(service: &str) -> SigV4Credentials {
    SigV4Credentials {
        access_key: ACCESS.to_owned(),
        secret_key: SECRET.to_owned(),
        region: REGION.to_owned(),
        service: service.to_owned(),
    }
}

type Case<'a> = (&'a str, Vec<(&'a str, &'a str)>, &'a str);

fn keys() -> Vec<(&'static str, &'static str)> {
    vec![("access_key_id", ACCESS), ("secret_access_key", SECRET)]
}

fn factory(resolver: StaticResolver) -> EgressFactory {
    EgressFactory::new(
        Arc::new(HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver)).unwrap()),
        EgressConfig {
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            request_timeout: Duration::from_secs(10),
        },
    )
}

fn secrets_of(pairs: &[(&str, &str)]) -> BTreeMap<String, SecretValue> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
        .collect()
}

fn event_at(
    ms: u64,
    org: Option<OrgId>,
    team: Option<TeamId>,
    key: Option<ApiKeyId>,
) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq: ms % 1000,
        event_id: EventId::new(Ulid::from_parts(ms, Ulid::new().random())),
        kind: EventKind::Usage,
        org,
        team,
        key,
        body: EventBody::Other(json!({ "marker": "plain-text-marker" })),
        content: None,
    }
}

fn millis(text: &str) -> u64 {
    u64::try_from(text.parse::<Timestamp>().unwrap().as_millisecond()).unwrap()
}

fn batch_at(text: &str, count: usize) -> Vec<IntegrationEvent> {
    (0..count)
        .map(|n| event_at(millis(text) + u64::try_from(n).unwrap(), None, None, None))
        .collect()
}

fn id_of(event: &IntegrationEvent) -> String {
    event.event_id.to_string()
}

struct Setup {
    cfg: ResolvedConfig,
    egress: Arc<dyn Egress>,
    driver: Box<dyn IntegrationDriver>,
}

impl Setup {
    fn new(
        service: Service,
        config: &Value,
        scope: IntegrationScope,
        secrets: &[(&str, &str)],
    ) -> Self {
        let endpoint = Url::parse(config["endpoint"].as_str().unwrap()).unwrap();
        Self {
            cfg: ResolvedConfig {
                id: IntegrationId::new(Ulid::new()),
                kind: service.kind(),
                scope,
                config: config.clone(),
                secrets: secrets_of(secrets),
            },
            egress: factory(StaticResolver::default())
                .egress_for(&IntegrationScope::Global, &endpoint, None)
                .unwrap(),
            driver: service.driver(),
        }
    }

    fn cx(&self) -> DeliveryCx<'_> {
        DeliveryCx {
            cfg: &self.cfg,
            egress: self.egress.as_ref(),
            now: Timestamp::now(),
        }
    }
}

async fn deliver(
    service: Service,
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
    batch: &[IntegrationEvent],
) -> Result<(), DeliveryError> {
    let setup = Setup::new(service, config, scope, secrets);
    let cx = setup.cx();
    bounded(setup.driver.send(&cx, batch)).await
}

async fn validate(
    service: Service,
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
) -> Result<(), ConfigError> {
    let setup = Setup::new(service, config, scope, secrets);
    let cx = setup.cx();
    bounded(setup.driver.validate(&cx)).await
}

fn with(config: &Value, extra: Value) -> Value {
    let mut merged = config.clone();
    if let (Some(target), Some(added)) = (merged.as_object_mut(), extra.as_object()) {
        target.extend(added.clone());
    }
    merged
}

fn header<'a>(request: &'a Received, name: &str) -> Option<&'a str> {
    request.headers.get(name).and_then(|v| v.to_str().ok())
}

fn body_json(request: &Received) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

fn s3_base(dest: &FakeDestination) -> Value {
    Service::S3.config(&dest.url(""))
}

fn object_path(request: &Received) -> &str {
    request.uri.as_str()
}

#[tokio::test]
async fn s3_key_template_variants_and_hour_partition() {
    let team = TeamId::new(Ulid::new());
    let key = ApiKeyId::new(Ulid::new());
    let org = OrgId::new(Ulid::new());
    let event = event_at(
        millis("2026-03-05T14:30:00Z"),
        Some(org),
        Some(team),
        Some(key),
    );
    let id = id_of(&event);
    let anonymous = event_at(millis("2026-03-05T23:59:59Z"), Some(org), None, None);
    let anonymous_id = id_of(&anonymous);
    let cases: Vec<(Value, String)> = vec![
        (json!({}), format!("/test-bucket/2026-03-05/{id}.json")),
        (
            json!({ "path": "logs/prod" }),
            format!("/test-bucket/logs/prod/2026-03-05/{id}.json"),
        ),
        (
            json!({ "path": "/logs/prod/" }),
            format!("/test-bucket/logs/prod/2026-03-05/{id}.json"),
        ),
        (
            json!({ "path": "logs", "team_partition": true, "key_partition": true }),
            format!("/test-bucket/logs/{team}/{key}/2026-03-05/{id}.json"),
        ),
        (
            json!({ "path": "logs", "team_partition": true }),
            format!("/test-bucket/logs/{team}/2026-03-05/{id}.json"),
        ),
        (
            json!({ "path": "logs", "hour_partition": true }),
            format!("/test-bucket/logs/2026-03-05/14/{id}.json"),
        ),
        (
            json!({ "team_partition": true, "key_partition": true, "hour_partition": true }),
            format!("/test-bucket/{team}/{key}/2026-03-05/14/{id}.json"),
        ),
    ];
    for (extra, expected) in cases {
        let dest = FakeDestination::start().await.unwrap();
        let config = with(&s3_base(&dest), extra.clone());
        deliver(
            Service::S3,
            &config,
            IntegrationScope::Global,
            &keys(),
            std::slice::from_ref(&event),
        )
        .await
        .unwrap();
        let received = dest.received();
        assert_eq!(received.len(), 1, "{extra}");
        assert_eq!(received[0].method, http::Method::PUT, "{extra}");
        assert_eq!(object_path(&received[0]), expected, "{extra}");
        assert_eq!(
            header(&received[0], "content-type"),
            Some("application/json")
        );
        assert_eq!(body_json(&received[0])["event_id"], json!(id));
    }

    let dest = FakeDestination::start().await.unwrap();
    let config = with(
        &s3_base(&dest),
        json!({ "team_partition": true, "key_partition": true, "hour_partition": true }),
    );
    deliver(
        Service::S3,
        &config,
        IntegrationScope::Global,
        &keys(),
        std::slice::from_ref(&anonymous),
    )
    .await
    .unwrap();
    assert_eq!(
        object_path(&dest.received()[0]),
        format!("/test-bucket/none/none/2026-03-05/23/{anonymous_id}.json")
    );
}

#[tokio::test]
async fn s3_redelivery_overwrites_the_same_object_name() {
    for format in ["json", "ndjson"] {
        let dest = FakeDestination::start().await.unwrap();
        let config = with(&s3_base(&dest), json!({ "object_format": format }));
        let batch = batch_at("2026-03-05T10:00:00Z", 3);
        for _ in 0..2 {
            deliver(
                Service::S3,
                &config,
                IntegrationScope::Global,
                &keys(),
                &batch,
            )
            .await
            .unwrap();
        }
        let received = dest.received();
        let mut by_name: BTreeMap<&str, Vec<&Bytes>> = BTreeMap::new();
        for request in &received {
            by_name
                .entry(object_path(request))
                .or_default()
                .push(&request.body);
        }
        let expected_objects = if format == "json" { 3 } else { 1 };
        assert_eq!(by_name.len(), expected_objects, "{format}");
        for (name, bodies) in by_name {
            assert_eq!(bodies.len(), 2, "{format} {name}");
            assert_eq!(bodies[0], bodies[1], "{format} {name}");
        }
    }
}

#[tokio::test]
async fn s3_batch_ndjson_object_contains_every_event_once() {
    let dest = FakeDestination::start().await.unwrap();
    let config = with(
        &s3_base(&dest),
        json!({ "object_format": "ndjson", "path": "batches" }),
    );
    let mut batch = batch_at("2026-03-05T10:00:00Z", 3);
    batch.extend(batch_at("2026-03-06T10:00:00Z", 2));
    deliver(
        Service::S3,
        &config,
        IntegrationScope::Global,
        &keys(),
        &batch,
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 2);
    let mut seen: Vec<String> = Vec::new();
    for request in &received {
        assert_eq!(
            header(request, "content-type"),
            Some("application/x-ndjson")
        );
        let text = String::from_utf8(request.body.to_vec()).unwrap();
        assert!(text.ends_with('\n'));
        let ids: Vec<String> = text
            .lines()
            .map(|line| {
                serde_json::from_str::<Value>(line).unwrap()["event_id"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
        assert!(
            object_path(request).ends_with(&format!("/{}.ndjson", ids[0])),
            "{}",
            object_path(request)
        );
        seen.extend(ids);
    }
    let mut expected: Vec<String> = batch.iter().map(id_of).collect();
    expected.sort();
    seen.sort();
    assert_eq!(seen, expected);
    let days: Vec<&str> = received
        .iter()
        .map(|r| object_path(r).split('/').nth(3).unwrap())
        .collect();
    assert!(
        days.contains(&"2026-03-05") && days.contains(&"2026-03-06"),
        "{days:?}"
    );
}

#[tokio::test]
async fn s3_server_side_encryption_headers_and_put_concurrency_bound() {
    let dest = FakeDestination::start().await.unwrap();
    let config = with(
        &s3_base(&dest),
        json!({ "sse": "aws_kms", "kms_key_id": "arn:aws:kms:us-east-1:123456789012:key/abc-1" }),
    );
    deliver(
        Service::S3,
        &config,
        IntegrationScope::Global,
        &keys(),
        &batch_at("2026-03-05T10:00:00Z", 1),
    )
    .await
    .unwrap();
    let request = &dest.received()[0];
    assert_eq!(
        header(request, "x-amz-server-side-encryption"),
        Some("aws:kms")
    );
    assert_eq!(
        header(request, "x-amz-server-side-encryption-aws-kms-key-id"),
        Some("arn:aws:kms:us-east-1:123456789012:key/abc-1")
    );
    assert_eq!(request.sigv4(&credentials("s3")), Ok(()));

    let aes = FakeDestination::start().await.unwrap();
    deliver(
        Service::S3,
        &with(&s3_base(&aes), json!({ "sse": "aes256" })),
        IntegrationScope::Global,
        &keys(),
        &batch_at("2026-03-05T10:00:00Z", 1),
    )
    .await
    .unwrap();
    let request = &aes.received()[0];
    assert_eq!(
        header(request, "x-amz-server-side-encryption"),
        Some("AES256")
    );
    assert_eq!(
        header(request, "x-amz-server-side-encryption-aws-kms-key-id"),
        None
    );

    let slow = FakeDestination::start().await.unwrap();
    slow.set(Behavior::Delay(Duration::from_millis(150)));
    deliver(
        Service::S3,
        &with(&s3_base(&slow), json!({ "put_concurrency": 4 })),
        IntegrationScope::Global,
        &keys(),
        &batch_at("2026-03-05T10:00:00Z", 24),
    )
    .await
    .unwrap();
    assert_eq!(slow.received().len(), 24);
    let peak = slow.max_concurrent_requests();
    assert!((2..=4).contains(&peak), "peak {peak}");
}

/// AWS documentation, "Authenticating Requests: Using the Authorization Header (AWS Signature
/// Version 4)", example "GET Object" (https://docs.aws.amazon.com/AmazonS3/latest/API/sig-v4-header-based-auth.html).
/// Values are from the documentation as recalled on 2026-11-08, the page itself could not be
/// retrieved that day, so they are not re-checked against the live page. The signature is
/// independently recomputed by the fake destination's verifier in the same test.
#[tokio::test]
async fn sigv4_matches_the_published_s3_get_object_example() {
    const DOC_SECRET: &str = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
    const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const DOC_SIGNATURE: &str = "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41";
    let auth = AwsAuth::new(AwsAuthConfig {
        region: "us-east-1".to_owned(),
        static_keys: Some((
            "AKIAIOSFODNN7EXAMPLE".to_owned(),
            SecretValue::new(DOC_SECRET),
            None,
        )),
        role_arn: None,
        external_id: None,
    })
    .unwrap();
    let mut request = http::Request::get("https://examplebucket.s3.amazonaws.com/test.txt")
        .header("range", "bytes=0-9")
        .header("x-amz-content-sha256", EMPTY_SHA256)
        .body(Bytes::new())
        .unwrap();
    let at = SystemTime::from("2013-05-24T00:00:00Z".parse::<Timestamp>().unwrap());
    auth.sign(&mut request, "s3", "us-east-1", at)
        .await
        .unwrap();
    let authorization_header = request.headers()["authorization"]
        .to_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        authorization_header,
        format!(
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, \
             SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature={DOC_SIGNATURE}"
        )
    );
    let mut headers = request.headers().clone();
    headers.insert("host", "examplebucket.s3.amazonaws.com".parse().unwrap());
    let doc = SigV4Credentials {
        access_key: "AKIAIOSFODNN7EXAMPLE".to_owned(),
        secret_key: DOC_SECRET.to_owned(),
        region: "us-east-1".to_owned(),
        service: "s3".to_owned(),
    };
    let signed = SignedRequest {
        method: "GET",
        uri: "/test.txt",
        headers: &headers,
        body: b"",
    };
    assert_eq!(verify(&doc, &signed), Ok(()));
    assert_eq!(
        authorization(
            &doc,
            &signed,
            &["host", "range", "x-amz-content-sha256", "x-amz-date"]
        )
        .unwrap()
        .split("Signature=")
        .nth(1),
        Some(DOC_SIGNATURE)
    );
}

#[tokio::test]
async fn sigv4_signature_validates_in_the_fake_destination() {
    for service in Service::ALL {
        let dest = FakeDestination::start().await.unwrap();
        dest.set(Behavior::RequireSignature(SignatureRule::SigV4(
            credentials(service.sigv4_name()),
        )));
        let config = service.config(&dest.url(""));
        let batch = batch_at("2026-03-05T10:00:00Z", 2);
        deliver(service, &config, IntegrationScope::Global, &keys(), &batch)
            .await
            .unwrap();
        let received = dest.received();
        assert!(!received.is_empty());
        for request in &received {
            assert_eq!(request.status, 200);
            assert_eq!(request.sigv4(&credentials(service.sigv4_name())), Ok(()));
            assert!(header(request, "authorization").is_some());
            assert!(header(request, "x-amz-date").is_some());
        }
        if service == Service::S3 {
            for request in &received {
                assert_eq!(
                    header(request, "x-amz-content-sha256"),
                    Some(hex::encode(Sha256::digest(&request.body)).as_str())
                );
            }
        }

        let wrong = FakeDestination::start().await.unwrap();
        wrong.set(Behavior::RequireSignature(SignatureRule::SigV4(
            credentials(service.sigv4_name()),
        )));
        let result = deliver(
            service,
            &service.config(&wrong.url("")),
            IntegrationScope::Global,
            &[
                ("access_key_id", ACCESS),
                ("secret_access_key", "another-secret-value"),
            ],
            &batch,
        )
        .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "destination_unauthorized"
            })
        );
        assert!(!format!("{result:?}").contains("another-secret-value"));
    }

    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::RequireSignature(SignatureRule::SigV4(
        credentials("s3"),
    )));
    deliver(
        Service::S3,
        &s3_base(&dest),
        IntegrationScope::Global,
        &[
            ("access_key_id", ACCESS),
            ("secret_access_key", SECRET),
            ("session_token", "SESSION-TOKEN-EXAMPLE"),
        ],
        &batch_at("2026-03-05T10:00:00Z", 1),
    )
    .await
    .unwrap();
    let request = &dest.received()[0];
    assert_eq!(
        header(request, "x-amz-security-token"),
        Some("SESSION-TOKEN-EXAMPLE")
    );
    assert_eq!(request.sigv4(&credentials("s3")), Ok(()));
}

#[tokio::test]
async fn a_request_is_never_sent_unsigned_or_with_the_host_identity() {
    let cases: [Case; 5] = [
        ("no secrets", vec![], "missing_secret"),
        (
            "no secret key",
            vec![("access_key_id", ACCESS)],
            "missing_secret",
        ),
        (
            "no access key",
            vec![("secret_access_key", SECRET)],
            "missing_secret",
        ),
        (
            "empty secret key",
            vec![("access_key_id", ACCESS), ("secret_access_key", "")],
            "signing_failed",
        ),
        (
            "empty access key",
            vec![("access_key_id", ""), ("secret_access_key", SECRET)],
            "signing_failed",
        ),
    ];
    for service in Service::ALL {
        for (label, secrets, reason) in &cases {
            let dest = FakeDestination::start().await.unwrap();
            let config = service.config(&dest.url(""));
            let batch = batch_at("2026-03-05T10:00:00Z", 1);
            let result = deliver(service, &config, IntegrationScope::Global, secrets, &batch).await;
            assert_eq!(
                result,
                Err(DeliveryError::PermanentBatch { reason }),
                "{label}"
            );
            assert!(dest.received().is_empty(), "{label}");
            let checked = validate(service, &config, IntegrationScope::Global, secrets).await;
            if *reason == "missing_secret" {
                assert!(
                    matches!(checked, Err(ConfigError::MissingSecret { .. })),
                    "{label}"
                );
            }
        }
    }
}

fn queue_key() -> String {
    STANDARD.encode([7u8; 32])
}

fn open_envelope(message: &str, key: &[u8], aad: &str, event_id: &str) -> Option<Vec<u8>> {
    let envelope: Value = serde_json::from_str(message).ok()?;
    let nonce = STANDARD.decode(envelope["nonce"].as_str()?).ok()?;
    let sealed = STANDARD.decode(envelope["ciphertext"].as_str()?).ok()?;
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let data = format!("{event_id}\n{aad}");
    cipher
        .decrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: &sealed,
                aad: data.as_bytes(),
            },
        )
        .ok()
}

#[tokio::test]
async fn sqs_encryption_roundtrip_and_aad_binding() {
    let dest = FakeDestination::start().await.unwrap();
    let config = with(
        &Service::Sqs.config(&dest.url("")),
        json!({ "encryption_key_ref": "queue_key", "aad": "tenant-a" }),
    );
    let mut secrets = keys();
    let key_text = queue_key();
    secrets.push(("queue_key", key_text.as_str()));
    let batch = batch_at("2026-03-05T10:00:00Z", 2);
    deliver(
        Service::Sqs,
        &config,
        IntegrationScope::Global,
        &secrets,
        &batch,
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 2);
    for (request, event) in received.iter().zip(&batch) {
        let message = body_json(request)["MessageBody"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(!message.contains("plain-text-marker"));
        assert!(!message.contains("usage"));
        let id = id_of(event);
        let envelope: Value = serde_json::from_str(&message).unwrap();
        assert_eq!(envelope["event_id"], json!(id));
        assert_eq!(envelope["alg"], json!("AES-256-GCM"));
        let opened = open_envelope(&message, &[7u8; 32], "tenant-a", &id).unwrap();
        assert_eq!(opened, serde_json::to_vec(event).unwrap());
        assert!(open_envelope(&message, &[7u8; 32], "tenant-b", &id).is_none());
        assert!(open_envelope(&message, &[7u8; 32], "", &id).is_none());
        assert!(open_envelope(&message, &[8u8; 32], "tenant-a", &id).is_none());
        let other = id_of(&batch[1 - batch.iter().position(|e| id_of(e) == id).unwrap()]);
        assert!(open_envelope(&message, &[7u8; 32], "tenant-a", &other).is_none());
    }
    let nonces: Vec<String> = received
        .iter()
        .map(|r| {
            let message = body_json(r)["MessageBody"].as_str().unwrap().to_owned();
            serde_json::from_str::<Value>(&message).unwrap()["nonce"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_ne!(nonces[0], nonces[1]);

    for (label, value, reason) in [
        (
            "not base64",
            "!!!not-base64!!!".to_owned(),
            "encryption_key_invalid",
        ),
        (
            "short key",
            STANDARD.encode([1u8; 16]),
            "encryption_key_invalid",
        ),
    ] {
        let guarded = FakeDestination::start().await.unwrap();
        let config = with(
            &Service::Sqs.config(&guarded.url("")),
            json!({ "encryption_key_ref": "queue_key" }),
        );
        let mut secrets = keys();
        secrets.push(("queue_key", value.as_str()));
        let result = deliver(
            Service::Sqs,
            &config,
            IntegrationScope::Global,
            &secrets,
            &batch,
        )
        .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch { reason }),
            "{label}"
        );
        assert!(guarded.received().is_empty(), "{label}");
        assert_eq!(
            validate(Service::Sqs, &config, IntegrationScope::Global, &secrets).await,
            Err(ConfigError::InvalidField {
                path: "encryption_key_ref".to_owned()
            }),
            "{label}"
        );
    }

    let missing = FakeDestination::start().await.unwrap();
    let config = with(
        &Service::Sqs.config(&missing.url("")),
        json!({ "encryption_key_ref": "queue_key" }),
    );
    assert_eq!(
        deliver(
            Service::Sqs,
            &config,
            IntegrationScope::Global,
            &keys(),
            &batch
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "missing_secret"
        })
    );
    assert!(missing.received().is_empty());
}

#[tokio::test]
async fn sqs_sends_one_message_per_event() {
    let dest = FakeDestination::start().await.unwrap();
    let config = Service::Sqs.config(&dest.url(""));
    let batch = batch_at("2026-03-05T10:00:00Z", 3);
    deliver(
        Service::Sqs,
        &config,
        IntegrationScope::Global,
        &keys(),
        &batch,
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 3);
    for (request, event) in received.iter().zip(&batch) {
        assert_eq!(request.method, http::Method::POST);
        assert_eq!(request.uri, "/");
        assert_eq!(
            header(request, "x-amz-target"),
            Some("AmazonSQS.SendMessage")
        );
        assert_eq!(
            header(request, "content-type"),
            Some("application/x-amz-json-1.0")
        );
        let body = body_json(request);
        assert_eq!(body["QueueUrl"], json!(dest.url(ACCOUNT_QUEUE)));
        let message: Value = serde_json::from_str(body["MessageBody"].as_str().unwrap()).unwrap();
        assert_eq!(message["event_id"], json!(id_of(event)));
        assert!(body.get("MessageDeduplicationId").is_none());
        assert!(body.get("MessageGroupId").is_none());
        assert!(!request.body.windows(9).any(|w| w == b"\"Entries\""));
    }

    let fifo = FakeDestination::start().await.unwrap();
    let config = json!({ "endpoint": fifo.url("/123456789012/events.fifo"), "region": REGION });
    let setup = Setup::new(Service::Sqs, &config, IntegrationScope::Global, &keys());
    let cx = setup.cx();
    bounded(setup.driver.send(&cx, &batch)).await.unwrap();
    let received = fifo.received();
    assert_eq!(received.len(), 3);
    for (request, event) in received.iter().zip(&batch) {
        let body = body_json(request);
        assert_eq!(body["MessageDeduplicationId"], json!(id_of(event)));
        assert_eq!(body["MessageGroupId"], json!(setup.cfg.id.to_string()));
    }

    let stops = FakeDestination::start().await.unwrap();
    stops.set(Behavior::Script(vec![Behavior::Ok, Behavior::Status(400)]));
    let result = deliver(
        Service::Sqs,
        &Service::Sqs.config(&stops.url("")),
        IntegrationScope::Global,
        &keys(),
        &batch,
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    assert_eq!(stops.received().len(), 2);

    let big = FakeDestination::start().await.unwrap();
    let mut oversized = batch_at("2026-03-05T10:00:00Z", 2);
    oversized[1].body = EventBody::Other(json!({ "blob": "x".repeat(300 * 1024) }));
    let result = deliver(
        Service::Sqs,
        &Service::Sqs.config(&big.url("")),
        IntegrationScope::Global,
        &keys(),
        &oversized,
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    assert_eq!(big.received().len(), 1);
}

#[tokio::test]
async fn dynamodb_put_is_idempotent_by_event_id() {
    let dest = FakeDestination::start().await.unwrap();
    let config = Service::DynamoDb.config(&dest.url(""));
    let batch = batch_at("2026-03-05T10:00:00Z", 3);
    for _ in 0..2 {
        deliver(
            Service::DynamoDb,
            &config,
            IntegrationScope::Global,
            &keys(),
            &batch,
        )
        .await
        .unwrap();
    }
    let received = dest.received();
    assert_eq!(received.len(), 6);
    for (n, request) in received.iter().enumerate() {
        let event = &batch[n % 3];
        assert_eq!(
            header(request, "x-amz-target"),
            Some("DynamoDB_20120810.PutItem")
        );
        let body = body_json(request);
        assert_eq!(body["TableName"], json!("usage_events"));
        assert_eq!(body["Item"]["event_id"], json!({ "S": id_of(event) }));
        assert_eq!(body["Item"]["kind"], json!({ "S": "usage" }));
        assert_eq!(body["Item"]["seq"], json!({ "N": event.seq.to_string() }));
        let stored: Value =
            serde_json::from_str(body["Item"]["event"]["S"].as_str().unwrap()).unwrap();
        assert_eq!(stored["event_id"], json!(id_of(event)));
        assert!(body.get("ConditionExpression").is_none());
    }
    for n in 0..3 {
        assert_eq!(received[n].body, received[n + 3].body);
    }

    let big = FakeDestination::start().await.unwrap();
    let mut oversized = batch_at("2026-03-05T10:00:00Z", 2);
    oversized[0].body = EventBody::Other(json!({ "blob": "x".repeat(401 * 1024) }));
    let result = deliver(
        Service::DynamoDb,
        &Service::DynamoDb.config(&big.url("")),
        IntegrationScope::Global,
        &keys(),
        &oversized,
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentEvent { index: Some(0) })
    );
    assert!(big.received().is_empty());
}

#[tokio::test]
async fn aws_error_types_decide_retry_misconfiguration_and_rejection() {
    let batch = batch_at("2026-03-05T10:00:00Z", 1);
    let retry = DeliveryError::Retryable { retry_after: None };
    let unauthorized = DeliveryError::PermanentBatch {
        reason: "destination_unauthorized",
    };
    let rejected = DeliveryError::PermanentEvent { index: Some(0) };
    let cases = [
        (400, "ThrottlingException", retry),
        (
            400,
            "ProvisionedThroughputExceededException:http://internal.amazon.com/coral/",
            retry,
        ),
        (
            400,
            "com.amazon.coral.availability#ThrottlingException",
            retry,
        ),
        (400, "RequestThrottled", retry),
        (400, "ExpiredTokenException", unauthorized),
        (403, "AccessDeniedException", unauthorized),
        (400, "ValidationException", rejected),
        (400, "Throttling Exception", rejected),
        (500, "InternalServerError", retry),
        (403, "SomethingElse", unauthorized),
    ];
    for service in [Service::Sqs, Service::DynamoDb] {
        for (status, kind, expected) in &cases {
            let dest = FakeDestination::start().await.unwrap();
            dest.set(Behavior::AwsError(*status, (*kind).to_owned()));
            let result = deliver(
                service,
                &service.config(&dest.url("")),
                IntegrationScope::Global,
                &keys(),
                &batch,
            )
            .await;
            assert_eq!(result, Err(*expected), "{status} {kind}");
        }
    }
}

#[tokio::test]
async fn s3_failures_are_decided_by_the_worst_object() {
    let batch = batch_at("2026-03-05T10:00:00Z", 3);
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Status(503));
    let config = with(&s3_base(&dest), json!({ "put_concurrency": 1 }));
    assert_eq!(
        deliver(
            Service::S3,
            &config,
            IntegrationScope::Global,
            &keys(),
            &batch
        )
        .await,
        Err(DeliveryError::Retryable { retry_after: None })
    );
    let rejects = FakeDestination::start().await.unwrap();
    rejects.set(Behavior::Script(vec![
        Behavior::Ok,
        Behavior::Status(400),
        Behavior::Ok,
    ]));
    let config = with(&s3_base(&rejects), json!({ "put_concurrency": 1 }));
    assert_eq!(
        deliver(
            Service::S3,
            &config,
            IntegrationScope::Global,
            &keys(),
            &batch
        )
        .await,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    let denied = FakeDestination::start().await.unwrap();
    denied.set(Behavior::Status(403));
    assert_eq!(
        deliver(
            Service::S3,
            &s3_base(&denied),
            IntegrationScope::Global,
            &keys(),
            &batch
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_unauthorized"
        })
    );
}

#[test]
fn bucket_queue_table_region_and_path_names_are_allow_listed() {
    let global = IntegrationScope::Global;
    let s3 = |extra: Value| {
        S3Config::parse(
            &with(
                &json!({ "endpoint": "https://s3.us-east-1.amazonaws.com", "region": REGION, "bucket": "ok-bucket" }),
                extra,
            ),
            &global,
        )
    };
    assert!(s3(json!({})).is_ok());
    assert!(s3(json!({ "bucket": "my.bucket-1" })).is_ok());
    for bucket in [
        "ab",
        "UPPER",
        "has_underscore",
        "a/b",
        "a b",
        "-lead",
        "trail-",
        ".lead",
        "double..dot",
        "dot.-dash",
        "dash-.dot",
        "192.168.0.1",
        "bucket%2f",
        "../x",
        "",
    ] {
        assert!(s3(json!({ "bucket": bucket })).is_err(), "{bucket}");
    }
    assert!(s3(json!({ "bucket": "a".repeat(64) })).is_err());
    assert!(s3(json!({ "bucket": "a".repeat(63) })).is_ok());
    for path in [
        "../x",
        "a/../b",
        "a//b",
        "a/./b",
        "..",
        "a b",
        "a/%2e%2e",
        "a?x=1",
        "caf\u{e9}",
        "a\\b",
        "a;b",
    ] {
        assert_eq!(
            s3(json!({ "path": path })).map(|_| ()),
            Err(ConfigError::InvalidField {
                path: "path".to_owned()
            }),
            "{path}"
        );
    }
    assert!(s3(json!({ "path": "a".repeat(600) })).is_err());
    for region in [
        "US-EAST-1",
        "us_east_1",
        "us east",
        "",
        "a/b",
        "us-east-1.evil",
    ] {
        assert!(s3(json!({ "region": region })).is_err(), "{region}");
    }
    assert!(s3(json!({ "put_concurrency": 0 })).is_err());
    assert!(s3(json!({ "put_concurrency": 201 })).is_err());
    assert_eq!(
        s3(json!({ "put_concurrency": 200 }))
            .unwrap()
            .put_concurrency,
        200
    );
    assert_eq!(s3(json!({})).unwrap().put_concurrency, 16);
    assert!(s3(json!({ "kms_key_id": "abc" })).is_err());
    assert!(s3(json!({ "sse": "aes256", "kms_key_id": "abc" })).is_err());
    assert!(s3(json!({ "sse": "aws_kms", "kms_key_id": "bad key\n" })).is_err());
    assert!(s3(json!({ "sse": "aws_kms", "kms_key_id": "alias/my-key" })).is_ok());
    assert!(s3(json!({ "sse": "none" })).is_err());
    assert!(s3(json!({ "acl": "public-read" })).is_err());

    let sqs = |endpoint: &str| {
        SqsConfig::parse(&json!({ "endpoint": endpoint, "region": REGION }), &global)
    };
    assert!(sqs("https://sqs.us-east-1.amazonaws.com/123456789012/my-queue_1").is_ok());
    assert!(
        sqs("https://sqs.us-east-1.amazonaws.com/123456789012/my-queue.fifo")
            .unwrap()
            .fifo
    );
    for endpoint in [
        "https://sqs.us-east-1.amazonaws.com",
        "https://sqs.us-east-1.amazonaws.com/",
        "https://sqs.us-east-1.amazonaws.com/my-queue",
        "https://sqs.us-east-1.amazonaws.com/12345/my-queue",
        "https://sqs.us-east-1.amazonaws.com/12345678901a/my-queue",
        "https://sqs.us-east-1.amazonaws.com/123456789012/",
        "https://sqs.us-east-1.amazonaws.com/123456789012/a/b",
        "https://sqs.us-east-1.amazonaws.com/123456789012/a%20b",
        "https://sqs.us-east-1.amazonaws.com/123456789012/..",
        "https://sqs.us-east-1.amazonaws.com/123456789012/q.fifo.fifo",
        "https://sqs.us-east-1.amazonaws.com/123456789012/q?x=1",
        "https://sqs.us-east-1.amazonaws.com/123456789012/q#f",
        "https://user:pw@sqs.us-east-1.amazonaws.com/123456789012/q",
    ] {
        assert!(sqs(endpoint).is_err(), "{endpoint}");
    }
    assert!(
        sqs(&format!(
            "https://sqs.us-east-1.amazonaws.com/123456789012/{}",
            "q".repeat(81)
        ))
        .is_err()
    );
    let sealed = |extra: Value| {
        SqsConfig::parse(
            &with(
                &json!({ "endpoint": "https://sqs.us-east-1.amazonaws.com/123456789012/q", "region": REGION }),
                extra,
            ),
            &global,
        )
    };
    assert!(sealed(json!({ "encryption_key_ref": "key_1", "aad": "a" })).is_ok());
    assert!(sealed(json!({ "aad": "a" })).is_err());
    assert!(sealed(json!({ "encryption_key_ref": "not a name" })).is_err());
    assert!(sealed(json!({ "encryption_key_ref": "k", "aad": "x".repeat(257) })).is_err());

    let table = |name: &str| {
        DynamoDbConfig::parse(
            &json!({ "endpoint": "https://dynamodb.us-east-1.amazonaws.com", "region": REGION, "table_name": name }),
            &global,
        )
    };
    assert!(table("usage_events.v1-2").is_ok());
    for name in ["ab", "a/b", "a b", "tab\tle", "", "t%41ble", "../t"] {
        assert!(table(name).is_err(), "{name:?}");
    }
    assert!(table(&"t".repeat(256)).is_err());
    assert!(
        DynamoDbConfig::parse(
            &json!({ "endpoint": "https://dynamodb.us-east-1.amazonaws.com/extra", "region": REGION, "table_name": "usage" }),
            &global
        )
        .is_err()
    );
    assert!(
        DynamoDbConfig::parse(
            &json!({ "endpoint": "https://dynamodb.us-east-1.amazonaws.com", "region": REGION, "table_name": "usage", "TableName": "x" }),
            &global
        )
        .is_err()
    );
    assert_eq!(ObjectFormat::Ndjson.as_str(), "ndjson");
    assert_eq!(ServerSideEncryption::AwsKms.as_str(), "aws_kms");
}

fn endpoint_table(service: Service) -> Vec<(&'static str, String)> {
    let tail = if service == Service::Sqs {
        ACCOUNT_QUEUE
    } else {
        ""
    };
    [
        ("plain http loopback", "http://127.0.0.1:9"),
        ("plain http public name", "http://s3.example.com"),
        ("https loopback", "https://127.0.0.1"),
        ("https loopback v6", "https://[::1]"),
        ("https private ten", "https://10.0.0.5"),
        ("https private 192", "https://192.168.1.10"),
        ("https link local metadata", "https://169.254.169.254"),
        ("https v4 mapped v6", "https://[::ffff:10.0.0.5]"),
        ("https decimal ip", "https://2130706433"),
        ("https hex ip", "https://0x7f000001"),
        (
            "https name resolving private",
            "https://bucket.internal.test",
        ),
        ("https userinfo", "https://user:pw@s3.example.com"),
        ("https query", "https://s3.example.com/?x=1"),
        ("ftp scheme", "ftp://s3.example.com"),
        ("file scheme", "file:///etc/passwd"),
    ]
    .into_iter()
    .map(|(label, origin)| (label, format!("{origin}{tail}")))
    .collect()
}

struct EntryPoints {
    validate_refused: bool,
    egress_refused: bool,
    send: Result<(), DeliveryError>,
}

async fn entry_points(service: Service, scope: IntegrationScope, endpoint: &str) -> EntryPoints {
    let resolver = StaticResolver::new(&[("bucket.internal.test", &["10.0.0.5".parse().unwrap()])]);
    let config = match service {
        Service::Sqs => json!({ "endpoint": endpoint, "region": REGION }),
        Service::S3 => json!({ "endpoint": endpoint, "region": REGION, "bucket": "b-bucket" }),
        Service::DynamoDb => {
            json!({ "endpoint": endpoint, "region": REGION, "table_name": "usage" })
        }
    };
    let cfg = ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind: service.kind(),
        scope,
        config,
        secrets: secrets_of(&keys()),
    };
    let (org, team, key) = match scope {
        IntegrationScope::Global => (None, None, None),
        IntegrationScope::Org(org) => (Some(org), None, None),
        IntegrationScope::Team { org, team } => (Some(org), Some(team), None),
        IntegrationScope::Key { org, team, key } => (Some(org), Some(team), Some(key)),
    };
    let batch = vec![event_at(millis("2026-03-05T10:00:00Z"), org, team, key)];
    let factory = factory(resolver);
    let placeholder = Url::parse("https://placeholder.example.com").unwrap();
    let granted = Url::parse(endpoint)
        .ok()
        .and_then(|url| factory.egress_for(&scope, &url, None).ok());
    let egress_refused = granted.is_none();
    let egress = match granted {
        Some(egress) => egress,
        None => factory.egress_for(&scope, &placeholder, None).unwrap(),
    };
    let cx = DeliveryCx {
        cfg: &cfg,
        egress: egress.as_ref(),
        now: Timestamp::now(),
    };
    let driver = service.driver();
    EntryPoints {
        validate_refused: bounded(driver.validate(&cx)).await.is_err(),
        egress_refused,
        send: bounded(driver.send(&cx, &batch)).await,
    }
}

#[tokio::test]
async fn org_scope_endpoint_override_to_private_host_refused() {
    let org = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let scopes = [
        IntegrationScope::Org(org),
        IntegrationScope::Team { org, team },
        IntegrationScope::Key {
            org,
            team,
            key: ApiKeyId::new(Ulid::new()),
        },
    ];
    let by_configuration = ["plain http", "scheme", "userinfo", "query"];
    for service in Service::ALL {
        for scope in scopes {
            for (label, endpoint) in endpoint_table(service) {
                let reached = entry_points(service, scope, &endpoint).await;
                let reason = match reached.send {
                    Err(DeliveryError::PermanentBatch { reason }) => reason,
                    other => panic!("{label} {endpoint}: send answered {other:?}"),
                };
                if by_configuration.iter().any(|part| label.contains(part)) {
                    assert!(reached.validate_refused, "{label}");
                    assert_eq!(reason, "endpoint_refused", "{label}");
                    continue;
                }
                assert!(!reached.validate_refused, "{label}");
                assert_eq!(reason, "destination_refused", "{label}");
                assert_eq!(
                    reached.egress_refused,
                    label != "https name resolving private",
                    "{label}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_destination_never_receives_another_tenants_events() {
    let org = OrgId::new(Ulid::new());
    let other = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let at = millis("2026-03-05T10:00:00Z");
    let scopes = [
        IntegrationScope::Org(org),
        IntegrationScope::Team { org, team },
        IntegrationScope::Key {
            org,
            team,
            key: ApiKeyId::new(Ulid::new()),
        },
    ];
    for service in Service::ALL {
        for scope in scopes {
            let config = service.config("https://s3.example.com");
            let foreign_org = event_at(at, Some(other), Some(team), None);
            let no_org = event_at(at, None, None, None);
            let foreign_team = event_at(
                at,
                Some(org),
                Some(TeamId::new(Ulid::new())),
                Some(ApiKeyId::new(Ulid::new())),
            );
            let own = match scope {
                IntegrationScope::Key { key, .. } => event_at(at, Some(org), Some(team), Some(key)),
                _ => event_at(at, Some(org), Some(team), None),
            };
            let mut foreign = vec![foreign_org, no_org];
            if !matches!(scope, IntegrationScope::Org(_)) {
                foreign.push(foreign_team);
            }
            for stranger in foreign {
                let batch = vec![own.clone(), stranger];
                let setup = Setup::new(service, &config, scope, &keys());
                let result = bounded(setup.driver.send(&setup.cx(), &batch)).await;
                assert_eq!(
                    result,
                    Err(DeliveryError::PermanentBatch {
                        reason: "scope_mismatch"
                    })
                );
            }
        }
    }
}

#[tokio::test]
async fn secrets_never_reach_debug_output_or_errors() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Status(403));
    let secrets = [
        ("access_key_id", "AKIASECRETACCESSKEYID"),
        ("secret_access_key", "very-secret-access-key-material"),
        ("session_token", "very-secret-session-token"),
    ];
    for service in Service::ALL {
        let config = service.config(&dest.url(""));
        let setup = Setup::new(service, &config, IntegrationScope::Global, &secrets);
        let result = bounded(
            setup
                .driver
                .send(&setup.cx(), &batch_at("2026-03-05T10:00:00Z", 1)),
        )
        .await;
        let shown = format!("{result:?} {:?}", setup.cfg);
        for (_, value) in secrets {
            assert!(!shown.contains(value), "{value}");
        }
    }
    for request in dest.received() {
        let text = format!("{:?}", request.headers);
        assert!(!text.contains("very-secret-access-key-material"));
    }
}

type Expected<'a> = (
    &'a str,
    IntegrationKind,
    Box<dyn IntegrationDriver>,
    &'a [&'a str],
    &'a [&'a str],
);

#[test]
fn the_manifest_and_the_drivers_agree() {
    let manifest = std::fs::read_to_string(
        workspace_root().join("crates/infra-integrations-core/manifest.toml"),
    )
    .unwrap();
    let manifest = ::xtask::gen_integrations::parse_integration_manifest(&manifest).unwrap();
    let schema_of = |id: &str| -> Value {
        serde_json::from_str(
            &std::fs::read_to_string(workspace_root().join(format!(
                "crates/infra-integrations-core/schemas/{id}.schema.json"
            )))
            .unwrap(),
        )
        .unwrap()
    };
    let properties = |id: &str| -> Vec<String> {
        let mut names: Vec<String> = schema_of(id)["properties"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        names.sort();
        names
    };
    let expected: [Expected; 3] = [
        (
            "s3_v2",
            IntegrationKind::S3V2,
            Box::new(S3Driver::new(&DriverDeps::default())),
            &[
                "bucket",
                "endpoint",
                "hour_partition",
                "key_partition",
                "kms_key_id",
                "object_format",
                "path",
                "put_concurrency",
                "region",
                "sse",
                "team_partition",
            ],
            &["s3_v2", "s3"],
        ),
        (
            "aws_sqs",
            IntegrationKind::AwsSqs,
            Box::new(SqsDriver::new(&DriverDeps::default())),
            &["aad", "encryption_key_ref", "endpoint", "region"],
            &["aws_sqs", "sqs"],
        ),
        (
            "dynamodb",
            IntegrationKind::Dynamodb,
            Box::new(DynamoDbDriver::new(&DriverDeps::default())),
            &["endpoint", "region", "table_name"],
            &["dynamodb"],
        ),
    ];
    for (id, kind, driver, fields, legacy) in expected {
        let entry = manifest.integration.iter().find(|e| e.id == id).unwrap();
        assert_eq!(driver.kind(), kind, "{id}");
        assert_eq!(properties(id), fields, "{id}");
        assert_eq!(entry.legacy_names, legacy, "{id}");
        for name in legacy {
            assert_eq!(
                legacy_target(name),
                Some(LegacyTarget::Driver(kind)),
                "{name}"
            );
        }
        let batch = entry.batch.as_ref().unwrap();
        let policy = driver.batch_policy();
        assert_eq!(
            usize::try_from(batch.max_events).unwrap(),
            policy.max_events,
            "{id}"
        );
        assert_eq!(batch.max_linger, "5s", "{id}");
        assert_eq!(policy.max_linger, Duration::from_secs(5), "{id}");
        let max_bytes = match batch.max_bytes.as_str() {
            "4MiB" => 4 * 1024 * 1024,
            "2MiB" => 2 * 1024 * 1024,
            other => panic!("{id}: {other}"),
        };
        assert_eq!(policy.max_bytes, max_bytes, "{id}");
        assert_eq!(entry.consumes, ["usage", "usage_failed"], "{id}");
    }
    let s3 = schema_of("s3_v2");
    let listed = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        listed(&s3["properties"]["object_format"]["enum"]),
        [ObjectFormat::Json, ObjectFormat::Ndjson].map(|f| f.as_str())
    );
    assert_eq!(
        listed(&s3["properties"]["sse"]["enum"]),
        [ServerSideEncryption::Aes256, ServerSideEncryption::AwsKms].map(|f| f.as_str())
    );
}
