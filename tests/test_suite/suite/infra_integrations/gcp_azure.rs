//! The GCP and Azure sinks `gcs_bucket`, `gcs_pubsub`, `azure_blob` and `azure_sentinel` (design
//! §8.19.2, plan Task 27): object and file names that carry the event id, the Pub/Sub message
//! shape, the ADLS create, append and flush sequence, the two Sentinel streams and the rules
//! that keep a tenant's credential, names and endpoint inside what it may reach.
//!
//! The token chains are replaced by a recorded one: no Google or Azure service answered. Request
//! shapes come from the legacy callbacks and the vendor documentation, they were not recorded.

use std::sync::{Arc, Mutex, PoisonError};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{EventId, OrgId};
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_integrations_core::{CloudTokens, DriverDeps, TokenError};
use litellm_infra_integrations_sinks::SdkTokens;
use litellm_infra_integrations_sinks::azure_storage::AzureStorageDriver;
use litellm_infra_integrations_sinks::gcs::GcsDriver;
use litellm_infra_integrations_sinks::pubsub::PubSubDriver;
use litellm_infra_integrations_sinks::sentinel::SentinelDriver;
use litellm_ports::integration::{ConfigError, ConfigSchemas, IntegrationDriver};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::generic_api::registry_gen;
use super::otlp::{usage, wrap};
use super::rest_support::{Site, tenant_scopes};

const GCP_TOKEN: &str = "gcp-token-canary-4410";
const AZURE_TOKEN: &str = "azure-token-canary-7731";
const GCP_KEY: &str = r#"{"type":"service_account","marker":"SA-KEY-CANARY-9921"}"#;
const AZURE_SECRET: &str = "AZ-SECRET-CANARY-5530";
const GCS_SCOPE: &str = "https://www.googleapis.com/auth/devstorage.read_write";
const PUBSUB_SCOPE: &str = "https://www.googleapis.com/auth/pubsub";
const STORAGE_SCOPE: &str = "https://storage.azure.com/.default";
const MONITOR_SCOPE: &str = "https://monitor.azure.com/.default";
const TENANT: &str = "11111111-2222-3333-4444-555555555555";
const CLIENT: &str = "66666666-7777-8888-9999-000000000000";
const DAY: &str = "2026-11-03";

#[derive(Debug, Default)]
struct Tokens {
    asked: Mutex<Vec<String>>,
    failure: Mutex<Option<TokenError>>,
}

impl Tokens {
    fn asked(&self) -> Vec<String> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn fail_with(&self, error: TokenError) {
        *self.failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
    }

    fn answer(&self, scope: &str, token: &str) -> Result<SecretValue, TokenError> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(scope.to_owned());
        match *self.failure.lock().unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None => Ok(SecretValue::new(token)),
        }
    }
}

impl CloudTokens for Tokens {
    fn gcp<'a>(
        &'a self,
        service_account_json: &'a SecretValue,
        scope: &'a str,
    ) -> BoxFuture<'a, Result<SecretValue, TokenError>> {
        assert_eq!(service_account_json.expose(), GCP_KEY);
        Box::pin(async move { self.answer(scope, GCP_TOKEN) })
    }

    fn azure<'a>(
        &'a self,
        tenant: &'a str,
        client_id: &'a str,
        client_secret: &'a SecretValue,
        scope: &'a str,
    ) -> BoxFuture<'a, Result<SecretValue, TokenError>> {
        assert_eq!((tenant, client_id), (TENANT, CLIENT));
        assert_eq!(client_secret.expose(), AZURE_SECRET);
        Box::pin(async move { self.answer(scope, AZURE_TOKEN) })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sink {
    Gcs,
    Pubsub,
    Adls,
    Sentinel,
}

impl Sink {
    const ALL: [Sink; 4] = [Sink::Gcs, Sink::Pubsub, Sink::Adls, Sink::Sentinel];

    fn kind(self) -> IntegrationKind {
        match self {
            Sink::Gcs => IntegrationKind::GcsBucket,
            Sink::Pubsub => IntegrationKind::GcsPubsub,
            Sink::Adls => IntegrationKind::AzureBlob,
            Sink::Sentinel => IntegrationKind::AzureSentinel,
        }
    }

    fn driver(self, tokens: &Arc<Tokens>) -> Box<dyn IntegrationDriver> {
        let mut deps = DriverDeps::default();
        deps.cloud_tokens = Some(Arc::clone(tokens) as Arc<dyn CloudTokens>);
        match self {
            Sink::Gcs => Box::new(GcsDriver::new(&deps)),
            Sink::Pubsub => Box::new(PubSubDriver::new(&deps)),
            Sink::Adls => Box::new(AzureStorageDriver::new(&deps)),
            Sink::Sentinel => Box::new(SentinelDriver::new(&deps)),
        }
    }

    fn config(self, base: &str) -> Value {
        match self {
            Sink::Gcs => json!({ "endpoint": base, "bucket": "usage-logs" }),
            Sink::Pubsub => json!({ "endpoint": base, "project": "my-project", "topic": "usage" }),
            Sink::Adls => json!({
                "endpoint": base, "file_system": "logs",
                "tenant_id": TENANT, "client_id": CLIENT,
            }),
            Sink::Sentinel => json!({
                "endpoint": base, "dcr_immutable_id": "dcr-0123abcd", "stream": "Custom-Litellm_CL",
                "audit_stream": "Custom-LitellmAudit_CL", "tenant_id": TENANT, "client_id": CLIENT,
            }),
        }
    }

    fn secrets(self) -> Vec<(&'static str, &'static str)> {
        match self {
            Sink::Gcs | Sink::Pubsub => vec![("service_account", GCP_KEY)],
            Sink::Adls | Sink::Sentinel => vec![("client_secret", AZURE_SECRET)],
        }
    }

    fn secret_name(self) -> &'static str {
        self.secrets()[0].0
    }

    fn token(self) -> &'static str {
        match self {
            Sink::Gcs | Sink::Pubsub => GCP_TOKEN,
            Sink::Adls | Sink::Sentinel => AZURE_TOKEN,
        }
    }

    fn scope(self) -> &'static str {
        match self {
            Sink::Gcs => GCS_SCOPE,
            Sink::Pubsub => PUBSUB_SCOPE,
            Sink::Adls => STORAGE_SCOPE,
            Sink::Sentinel => MONITOR_SCOPE,
        }
    }
}

struct Rig {
    sink: Sink,
    site: Site,
    tokens: Arc<Tokens>,
    dest: FakeDestination,
    config: Value,
}

impl Rig {
    async fn open(sink: Sink) -> Rig {
        Rig::with(sink, |config| config).await
    }

    async fn with(sink: Sink, edit: impl FnOnce(Value) -> Value) -> Rig {
        let dest = FakeDestination::start().await.unwrap();
        let config = edit(sink.config(&dest.url("")));
        let tokens = Arc::new(Tokens::default());
        let site = Site::new(sink.kind(), sink.driver(&tokens), &config);
        Rig {
            sink,
            site,
            tokens,
            dest,
            config,
        }
    }

    async fn send(&self, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
        self.site
            .deliver(
                &self.config,
                IntegrationScope::Global,
                &self.sink.secrets(),
                batch,
            )
            .await
    }

    fn received(&self) -> Vec<Received> {
        self.dest.received()
    }
}

pub(super) fn dated(text: &str, n: u64) -> IntegrationEvent {
    let ms = u64::try_from(text.parse::<jiff::Timestamp>().unwrap().as_millisecond()).unwrap();
    let mut record = usage(n);
    record.event_id = EventId::new(Ulid::from_parts(ms + n, u128::from(n)));
    wrap(EventKind::Usage, record, n)
}

pub(super) fn day_batch(count: u64) -> Vec<IntegrationEvent> {
    (1..=count)
        .map(|n| dated("2026-11-03T10:00:00Z", n))
        .collect()
}

pub(super) fn audit(n: u64) -> IntegrationEvent {
    let ms = u64::try_from(
        "2026-11-03T11:00:00Z"
            .parse::<jiff::Timestamp>()
            .unwrap()
            .as_millisecond(),
    )
    .unwrap();
    IntegrationEvent {
        schema_version: 1,
        seq: n,
        event_id: EventId::new(Ulid::from_parts(ms + n, u128::from(n))),
        kind: EventKind::AdminAudit,
        org: None,
        team: None,
        key: None,
        body: EventBody::Other(json!({ "action": "key.create", "n": n })),
        content: None,
    }
}

pub(super) fn header<'a>(request: &'a Received, name: &str) -> Option<&'a str> {
    request
        .headers
        .get(name)
        .and_then(|value| value.to_str().ok())
}

pub(super) fn query_of(request: &Received) -> Vec<(String, String)> {
    url::Url::parse(&format!("http://h{}", request.uri))
        .unwrap()
        .query_pairs()
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect()
}

pub(super) fn path_of(request: &Received) -> &str {
    request.uri.split('?').next().unwrap_or_default()
}

pub(super) fn body(request: &Received) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

#[tokio::test]
async fn gcs_object_name_contains_event_id_for_idempotency() {
    let rig = Rig::with(Sink::Gcs, |mut config| {
        config["prefix"] = json!("team-a/logs");
        config
    })
    .await;
    let batch = day_batch(2);
    rig.send(&batch).await.unwrap();
    rig.send(&batch).await.unwrap();
    let received = rig.received();
    assert_eq!(received.len(), 4);
    for (request, event) in received.iter().zip(batch.iter().chain(batch.iter())) {
        assert_eq!(request.method, http::Method::POST);
        assert_eq!(path_of(request), "/upload/storage/v1/b/usage-logs/o");
        let query = query_of(request);
        assert_eq!(query[0], ("uploadType".to_owned(), "media".to_owned()));
        assert_eq!(
            query[1],
            (
                "name".to_owned(),
                format!("team-a/logs/{DAY}/{}.json", event.event_id)
            )
        );
        assert_eq!(header(request, "content-type"), Some("application/json"));
        let sent = body(request);
        assert_eq!(sent["event_id"], event.event_id.to_string());
    }
    assert_eq!(
        (received[0].uri.clone(), received[0].body.clone()),
        (received[2].uri.clone(), received[2].body.clone()),
        "a redelivery is the same object"
    );
    assert_ne!(received[0].uri, received[1].uri);
}

#[tokio::test]
async fn pubsub_payload_is_base64_of_the_mapped_record() {
    let batch = day_batch(3);
    let rig = Rig::open(Sink::Pubsub).await;
    rig.send(&batch).await.unwrap();
    let received = rig.received();
    assert_eq!(received.len(), 1, "a batch is one publish");
    assert_eq!(
        path_of(&received[0]),
        "/v1/projects/my-project/topics/usage:publish"
    );
    let messages = body(&received[0])["messages"].as_array().cloned().unwrap();
    assert_eq!(messages.len(), 3);
    for (message, event) in messages.iter().zip(&batch) {
        let decoded = STANDARD.decode(message["data"].as_str().unwrap()).unwrap();
        let record: Value = serde_json::from_slice(&decoded).unwrap();
        assert_eq!(record, serde_json::to_value(&event.body).unwrap());
        assert!(
            record.get("kind").is_none(),
            "the default is the usage record"
        );
        assert_eq!(
            message["attributes"]["event_id"],
            event.event_id.to_string()
        );
    }

    let full = Rig::with(Sink::Pubsub, |mut config| {
        config["full_event"] = json!(true);
        config
    })
    .await;
    full.send(&batch).await.unwrap();
    let messages = body(&full.received()[0])["messages"]
        .as_array()
        .cloned()
        .unwrap();
    let decoded = STANDARD
        .decode(messages[0]["data"].as_str().unwrap())
        .unwrap();
    let whole: Value = serde_json::from_slice(&decoded).unwrap();
    assert_eq!(whole, serde_json::to_value(&batch[0]).unwrap());
    assert_eq!(whole["kind"], "usage");
}

#[tokio::test]
async fn adls_create_append_flush_sequence_and_offsets() {
    let rig = Rig::open(Sink::Adls).await;
    let batch = [dated("2026-11-03T10:00:00Z", 1), audit(2)];
    rig.send(&batch).await.unwrap();
    let received = rig.received();
    assert_eq!(received.len(), 6, "three calls per event");
    for (index, event) in batch.iter().enumerate() {
        let steps = &received[index * 3..index * 3 + 3];
        let expected = serde_json::to_vec(event).unwrap();
        let file = if event.kind == EventKind::AdminAudit {
            format!("/logs/audit_logs/{DAY}/{}.json", event.event_id)
        } else {
            format!("/logs/{DAY}/{}.json", event.event_id)
        };
        for step in steps {
            assert_eq!(path_of(step), file);
            assert_eq!(header(step, "x-ms-version"), Some("2023-11-03"));
        }
        assert_eq!(steps[0].method, http::Method::PUT);
        assert_eq!(
            query_of(&steps[0]),
            [("resource".to_owned(), "file".to_owned())]
        );
        assert!(steps[0].body.is_empty());
        assert_eq!(steps[1].method, http::Method::PATCH);
        assert_eq!(
            query_of(&steps[1]),
            [
                ("action".to_owned(), "append".to_owned()),
                ("position".to_owned(), "0".to_owned())
            ]
        );
        assert_eq!(steps[1].body.as_ref(), expected.as_slice());
        assert_eq!(steps[2].method, http::Method::PATCH);
        assert_eq!(
            query_of(&steps[2]),
            [
                ("action".to_owned(), "flush".to_owned()),
                ("position".to_owned(), expected.len().to_string())
            ]
        );
        assert!(steps[2].body.is_empty());
    }
}

#[tokio::test]
async fn adls_failure_midway_names_the_event_and_a_retry_rewrites_from_create() {
    let rig = Rig::open(Sink::Adls).await;
    rig.dest.set(Behavior::Script(vec![
        Behavior::Ok,
        Behavior::Ok,
        Behavior::Ok,
        Behavior::Ok,
        Behavior::Status(400),
    ]));
    let batch = day_batch(2);
    assert_eq!(
        rig.send(&batch).await,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    assert_eq!(rig.received().len(), 5);

    let retry = Rig::open(Sink::Adls).await;
    retry.dest.set(Behavior::Script(vec![
        Behavior::Ok,
        Behavior::Status(503),
        Behavior::Ok,
    ]));
    assert_eq!(
        retry.send(&batch[..1]).await,
        Err(DeliveryError::Retryable { retry_after: None })
    );
    retry.send(&batch[..1]).await.unwrap();
    let received = retry.received();
    assert_eq!(
        received[2].method,
        http::Method::PUT,
        "the retry starts at create"
    );
    assert_eq!(received[0].uri, received[2].uri);
}

#[tokio::test]
async fn sentinel_routes_usage_and_audit_to_their_own_streams() {
    let rig = Rig::open(Sink::Sentinel).await;
    let batch = vec![
        dated("2026-11-03T10:00:00Z", 1),
        audit(2),
        dated("2026-11-03T10:00:00Z", 3),
    ];
    rig.send(&batch).await.unwrap();
    let received = rig.received();
    assert_eq!(received.len(), 2);
    assert_eq!(
        path_of(&received[0]),
        "/dataCollectionRules/dcr-0123abcd/streams/Custom-Litellm_CL"
    );
    assert_eq!(
        path_of(&received[1]),
        "/dataCollectionRules/dcr-0123abcd/streams/Custom-LitellmAudit_CL"
    );
    for request in &received {
        assert_eq!(
            query_of(request),
            [("api-version".to_owned(), "2023-01-01".to_owned())]
        );
    }
    let usage_records = body(&received[0]);
    assert_eq!(usage_records.as_array().unwrap().len(), 2);
    assert_eq!(usage_records[0]["EventId"], batch[0].event_id.to_string());
    assert_eq!(usage_records[0]["Kind"], "usage");
    assert!(
        usage_records[0]["TimeGenerated"]
            .as_str()
            .unwrap()
            .starts_with(DAY)
    );
    let audit_records = body(&received[1]);
    assert_eq!(audit_records.as_array().unwrap().len(), 1);
    assert_eq!(audit_records[0]["EventId"], batch[1].event_id.to_string());
    assert_eq!(audit_records[0]["Payload"]["action"], "key.create");

    let no_audit = Rig::with(Sink::Sentinel, |mut config| {
        config.as_object_mut().unwrap().remove("audit_stream");
        config
    })
    .await;
    no_audit.send(&[audit(5)]).await.unwrap();
    assert!(
        no_audit.received().is_empty(),
        "no audit stream, no audit event leaves"
    );
    no_audit.send(&batch).await.unwrap();
    assert_eq!(no_audit.received().len(), 1);
}

#[tokio::test]
async fn sentinel_413_is_split_by_the_framework_down_to_the_bad_event() {
    let rig = Rig::open(Sink::Sentinel).await;
    rig.dest.set(Behavior::Status(413));
    let result = rig.send(&day_batch(4)).await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentEvent { index: None }),
        "the driver hands a too-large body back unnamed for the framework to halve"
    );
    assert_eq!(
        rig.received().len(),
        1,
        "the driver neither splits nor retries by itself"
    );
    let all = body(&rig.received()[0]);
    assert_eq!(
        all.as_array().unwrap().len(),
        4,
        "nothing was dropped before the answer"
    );
}

#[test]
fn unlicensed_callback_features_defer_instead_of_failing() {
    let expected = [
        (
            IntegrationKind::GcsBucket,
            Some(FeatureId::CallbackGcsBucket),
        ),
        (
            IntegrationKind::GcsPubsub,
            Some(FeatureId::CallbackGcsPubsub),
        ),
        (
            IntegrationKind::AzureBlob,
            Some(FeatureId::CallbackAzureBlob),
        ),
        (IntegrationKind::AzureSentinel, None),
    ];
    let manifest = super::rest_support::manifest();
    for (kind, feature) in expected {
        assert_eq!(kind.feature(), feature, "{kind:?}");
        let entry = manifest
            .integration
            .iter()
            .find(|entry| entry.id == kind.id())
            .unwrap();
        assert_eq!(
            entry.feature.as_str(),
            feature.map_or("core", |feature| feature.id()),
            "{kind:?}"
        );
    }
}

#[tokio::test]
async fn tokens_come_from_cloud_auth_and_never_logged() {
    for sink in Sink::ALL {
        let rig = Rig::open(sink).await;
        let batch = vec![dated("2026-11-03T10:00:00Z", 1)];
        rig.send(&batch).await.unwrap();
        assert_eq!(
            rig.tokens.asked(),
            [sink.scope()],
            "{sink:?} asks for its scope once"
        );
        for request in rig.received() {
            assert_eq!(
                header(&request, "authorization"),
                Some(format!("Bearer {}", sink.token()).as_str()),
                "{sink:?}"
            );
            let text = format!("{}{}", request.uri, String::from_utf8_lossy(&request.body));
            for canary in [
                sink.token(),
                GCP_KEY,
                AZURE_SECRET,
                "SA-KEY-CANARY",
                "AZ-SECRET",
            ] {
                assert!(!text.contains(canary), "{sink:?} leaks {canary}");
            }
        }

        let refused = Rig::open(sink).await;
        refused.tokens.fail_with(TokenError::Refused);
        let result = refused.send(&batch).await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "token_credentials_refused"
            }),
            "{sink:?}"
        );
        assert!(refused.received().is_empty(), "no request without a token");

        let down = Rig::open(sink).await;
        down.tokens.fail_with(TokenError::Unavailable);
        assert_eq!(
            down.send(&batch).await,
            Err(DeliveryError::Retryable { retry_after: None }),
            "{sink:?}"
        );
        let shown = format!("{result:?}{:?}", down.tokens);
        for canary in [GCP_KEY, AZURE_SECRET, GCP_TOKEN, AZURE_TOKEN] {
            assert!(!shown.contains(canary), "{sink:?}");
        }
    }
}

#[tokio::test]
async fn the_sdk_chain_refuses_a_bad_service_account_without_any_request() {
    let tokens = SdkTokens::default();
    for bad in [
        "{}",
        "not json",
        r#"{"private_key":"x","client_email":"a@b","token_uri":"https://evil.example.org/token"}"#,
    ] {
        let result = tokens.gcp(&SecretValue::new(bad), GCS_SCOPE).await;
        assert_eq!(result.map(|_| ()), Err(TokenError::Refused), "{bad}");
    }
    assert!(
        format!("{tokens:?}").len() < 32,
        "debug shows no credential"
    );
}

#[tokio::test]
async fn secrets_come_only_from_the_credential() {
    let cases: [&[(&str, &str)]; 3] = [&[], &[("service_account", "")], &[("other", "x")]];
    for sink in Sink::ALL {
        for secrets in cases {
            let rig = Rig::open(sink).await;
            let sent = rig
                .site
                .deliver(
                    &rig.config,
                    IntegrationScope::Global,
                    secrets,
                    &day_batch(1),
                )
                .await;
            let validated = rig
                .site
                .validate(&rig.config, IntegrationScope::Global, secrets)
                .await;
            assert_eq!(
                sent,
                Err(DeliveryError::PermanentBatch {
                    reason: "missing_secret"
                }),
                "{sink:?}"
            );
            assert_eq!(
                validated,
                Err(ConfigError::MissingSecret {
                    name: sink.secret_name().to_owned()
                }),
                "{sink:?}"
            );
            assert!(rig.received().is_empty());
            assert!(
                rig.tokens.asked().is_empty(),
                "no token for a missing secret"
            );
        }
    }
}

#[tokio::test]
async fn tenants_need_https_and_only_the_platform_may_use_plain_http() {
    for sink in Sink::ALL {
        let rig = Rig::open(sink).await;
        for (name, scope) in tenant_scopes() {
            assert_eq!(
                rig.site.validate(&rig.config, scope, &sink.secrets()).await,
                Err(ConfigError::UrlRefused),
                "{sink:?} {name}"
            );
            assert_eq!(
                rig.site
                    .deliver(&rig.config, scope, &sink.secrets(), &day_batch(1))
                    .await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{sink:?} {name}"
            );
        }
        assert!(rig.received().is_empty());
        assert_eq!(
            rig.site
                .validate(&rig.config, IntegrationScope::Global, &sink.secrets())
                .await,
            Ok(())
        );
        for refused in [
            "ftp://collector.example.org/",
            "https://user:pw@collector.example.org/",
            "https://collector.example.org/?token=1",
            "https://collector.example.org/some/path",
        ] {
            let mut config = rig.config.clone();
            config["endpoint"] = json!(refused);
            assert_eq!(
                rig.site
                    .validate(&config, IntegrationScope::Global, &sink.secrets())
                    .await,
                Err(ConfigError::UrlRefused),
                "{sink:?} {refused}"
            );
        }
    }
}

#[tokio::test]
async fn another_tenants_events_are_refused_whole_before_anything_is_sent() {
    let elsewhere = IntegrationScope::Org(OrgId::new(Ulid::from_parts(77, 77)));
    for sink in Sink::ALL {
        let config = sink.config("https://tenant.example.org");
        let tokens = Arc::new(Tokens::default());
        let site = Site::new(sink.kind(), sink.driver(&tokens), &config);
        let result = site
            .deliver(&config, elsewhere, &sink.secrets(), &day_batch(2))
            .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "scope_mismatch"
            }),
            "{sink:?}"
        );
        assert!(tokens.asked().is_empty(), "{sink:?}");
    }
}

#[tokio::test]
async fn only_consumed_kinds_leave_and_a_poisoned_event_is_named() {
    for sink in Sink::ALL {
        let rig = Rig::open(sink).await;
        let mut alert = audit(1);
        alert.kind = EventKind::BudgetAlert;
        rig.send(std::slice::from_ref(&alert)).await.unwrap();
        assert!(rig.received().is_empty(), "{sink:?} sends no other kind");

        let mut poisoned = audit(9);
        poisoned.kind = EventKind::Usage;
        let mixed = [alert, day_batch(1).remove(0), poisoned];
        assert_eq!(
            rig.send(&mixed).await,
            Err(DeliveryError::PermanentEvent { index: Some(2) }),
            "{sink:?}"
        );
        assert!(
            rig.received().is_empty(),
            "{sink:?} sends nothing from a poisoned batch"
        );
    }
}

#[tokio::test]
async fn answers_are_classified_by_status_and_the_body_never_steers() {
    for sink in Sink::ALL {
        let cases = [
            (
                Behavior::StatusRetryAfter(429, "7".to_owned()),
                DeliveryError::Retryable {
                    retry_after: Some(std::time::Duration::from_secs(7)),
                },
            ),
            (
                Behavior::Status(503),
                DeliveryError::Retryable { retry_after: None },
            ),
            (
                Behavior::Status(401),
                DeliveryError::PermanentBatch {
                    reason: "destination_unauthorized",
                },
            ),
            (
                Behavior::Status(404),
                DeliveryError::PermanentBatch {
                    reason: "destination_not_found",
                },
            ),
            (
                Behavior::Reply(400, br#"{"index":1}"#.to_vec()),
                DeliveryError::PermanentEvent { index: None },
            ),
            (
                Behavior::Redirect(302, "http://127.0.0.1:9/elsewhere".to_owned()),
                DeliveryError::PermanentBatch {
                    reason: "redirect_refused",
                },
            ),
        ];
        for (behavior, expected) in cases {
            let rig = Rig::open(sink).await;
            rig.dest.set(behavior.clone());
            let result = rig.send(&day_batch(1)).await;
            let expected = match (sink, &expected) {
                (Sink::Gcs | Sink::Adls, DeliveryError::PermanentEvent { index: None }) => {
                    DeliveryError::PermanentEvent { index: Some(0) }
                }
                _ => expected,
            };
            assert_eq!(result, Err(expected), "{sink:?} {behavior:?}");
        }
    }
}

#[tokio::test]
async fn invalid_configuration_is_refused_with_the_field_path() {
    let long = "x".repeat(300);
    let cases: Vec<(Sink, Value, &str)> = vec![
        (Sink::Gcs, json!({ "surprise": 1 }), "surprise"),
        (Sink::Gcs, json!({ "bucket": "A" }), "bucket"),
        (Sink::Gcs, json!({ "bucket": "has space" }), "bucket"),
        (Sink::Gcs, json!({ "prefix": "../up" }), "prefix"),
        (Sink::Gcs, json!({ "prefix": "/lead" }), "prefix"),
        (Sink::Gcs, json!({ "prefix": "a//b" }), "prefix"),
        (Sink::Gcs, json!({ "prefix": long }), "prefix"),
        (Sink::Pubsub, json!({ "project": "ab" }), "project"),
        (Sink::Pubsub, json!({ "topic": "a/b" }), "topic"),
        (Sink::Pubsub, json!({ "full_event": "yes" }), "full_event"),
        (Sink::Adls, json!({ "file_system": "A_B" }), "file_system"),
        (Sink::Adls, json!({ "tenant_id": "a b" }), "tenant_id"),
        (Sink::Adls, json!({ "client_id": "" }), "client_id"),
        (
            Sink::Sentinel,
            json!({ "dcr_immutable_id": "0123" }),
            "dcr_immutable_id",
        ),
        (Sink::Sentinel, json!({ "stream": "Litellm_CL" }), "stream"),
        (
            Sink::Sentinel,
            json!({ "audit_stream": "Custom-a/b" }),
            "audit_stream",
        ),
    ];
    for (sink, patch, path) in cases {
        let rig = Rig::open(sink).await;
        let mut config = sink.config("https://collector.example.org");
        for (key, value) in patch.as_object().unwrap() {
            config[key] = value.clone();
        }
        let result = rig
            .site
            .validate(&config, IntegrationScope::Global, &sink.secrets())
            .await;
        assert_eq!(
            result,
            Err(ConfigError::InvalidField {
                path: path.to_owned()
            }),
            "{sink:?} {patch}"
        );
    }
}

#[test]
fn the_manifest_schema_the_registry_and_the_driver_agree() {
    let deps = DriverDeps::default();
    let schemas = litellm_infra_integrations_core::schema::ManifestSchemas::load().unwrap();
    let manifest = super::rest_support::manifest();
    for sink in Sink::ALL {
        let id = sink.kind().id();
        let documented = sink.config("https://collector.example.org");
        assert_eq!(schemas.check(sink.kind(), &documented), Ok(()), "{id}");
        let mut surprise = documented.clone();
        surprise["surprise"] = json!(1);
        assert!(schemas.check(sink.kind(), &surprise).is_err(), "{id}");
        assert_eq!(
            legacy_target(id),
            Some(LegacyTarget::Driver(sink.kind())),
            "{id}"
        );
        let driver = registry_gen::build_driver(sink.kind(), &deps).unwrap();
        assert_eq!(driver.kind(), sink.kind());
        let entry = manifest
            .integration
            .iter()
            .find(|entry| entry.id == id)
            .unwrap();
        let batch = entry.batch.as_ref().unwrap();
        let policy = driver.batch_policy();
        assert_eq!(policy.max_events, batch.max_events as usize, "{id}");
        // azure_blob signs with the AD client secret or, alternatively, the storage account key.
        let secrets: &[&str] = match sink {
            Sink::Adls => &["client_secret", "account_key"],
            _ => &[sink.secret_name()],
        };
        assert_eq!(entry.secrets, secrets, "{id}");
        let consumes: &[&str] = match sink {
            Sink::Gcs | Sink::Pubsub => &["usage", "usage_failed"],
            Sink::Adls | Sink::Sentinel => &["usage", "usage_failed", "admin_audit"],
        };
        assert_eq!(entry.consumes, consumes, "{id}");
    }
    assert_eq!(
        legacy_target("azure_storage"),
        Some(LegacyTarget::Driver(IntegrationKind::AzureBlob))
    );
}

mod shared_key {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use hmac::{Hmac, Mac};
    use litellm_infra_integrations_sinks::azure_storage::{
        AzureBlobConfig, SharedKeyRequest, shared_key_authorization, shared_key_string_to_sign,
    };
    use sha2::Sha256;

    use super::*;

    const ACCOUNT: &str = "myaccount";

    fn account_key() -> String {
        STANDARD.encode(b"0123456789abcdef0123456789abcdef")
    }

    fn url(text: &str) -> url::Url {
        url::Url::parse(text).unwrap()
    }

    /// The signature strings of Microsoft's "Authorize with Shared Key" page, character for
    /// character. The page publishes no account key for its example signatures, so the
    /// signature itself is not a vector here.
    #[test]
    fn string_to_sign_matches_the_documented_examples() {
        let get = url(
            "https://myaccount.blob.core.windows.net/mycontainer?restype=container&comp=metadata&timeout=20",
        );
        assert_eq!(
            shared_key_string_to_sign(
                ACCOUNT,
                &SharedKeyRequest {
                    method: &http::Method::GET,
                    url: &get,
                    content_length: 0,
                    content_type: None,
                    ms_headers: &[
                        ("x-ms-version", "2015-02-21"),
                        ("x-ms-date", "Fri, 26 Jun 2015 23:39:12 GMT"),
                    ],
                }
            ),
            "GET\n\n\n\n\n\n\n\n\n\n\n\nx-ms-date:Fri, 26 Jun 2015 23:39:12 GMT\nx-ms-version:2015-02-21\n/myaccount/mycontainer\ncomp:metadata\nrestype:container\ntimeout:20",
            "headers are lowercased and sorted, an empty Content-Length stays empty"
        );
        let put =
            url("https://myaccount.blob.core.windows.net/mycontainer?restype=container&timeout=30");
        assert_eq!(
            shared_key_string_to_sign(
                ACCOUNT,
                &SharedKeyRequest {
                    method: &http::Method::PUT,
                    url: &put,
                    content_length: 0,
                    content_type: None,
                    ms_headers: &[
                        ("x-ms-date", "Fri, 26 Jun 2015 23:39:12 GMT"),
                        ("x-ms-version", "2015-02-21"),
                    ],
                }
            ),
            "PUT\n\n\n\n\n\n\n\n\n\n\n\nx-ms-date:Fri, 26 Jun 2015 23:39:12 GMT\nx-ms-version:2015-02-21\n/myaccount/mycontainer\nrestype:container\ntimeout:30"
        );
    }

    #[test]
    fn canonicalized_resource_follows_the_documented_rules() {
        let list = url(
            "https://myaccount.blob.core.windows.net/mycontainer?restype=container&comp=list&include=snapshots&include=metadata&include=uncommittedblobs",
        );
        let signed = shared_key_string_to_sign(
            ACCOUNT,
            &SharedKeyRequest {
                method: &http::Method::GET,
                url: &list,
                content_length: 0,
                content_type: None,
                ms_headers: &[],
            },
        );
        assert!(
            signed.ends_with(
                "/myaccount/mycontainer\ncomp:list\ninclude:metadata,snapshots,uncommittedblobs\nrestype:container"
            ),
            "repeated values are sorted and joined by commas: {signed:?}"
        );
        let body = shared_key_string_to_sign(
            ACCOUNT,
            &SharedKeyRequest {
                method: &http::Method::PATCH,
                url: &url(
                    "https://myaccount.dfs.core.windows.net/fs/a%20b.json?Action=append&position=0",
                ),
                content_length: 12,
                content_type: Some("application/json"),
                ms_headers: &[("X-MS-Date", "d  e\t f")],
            },
        );
        assert_eq!(
            body,
            "PATCH\n\n\n12\n\napplication/json\n\n\n\n\n\n\nx-ms-date:d e f\n/myaccount/fs/a%20b.json\naction:append\nposition:0",
            "a non-zero length is signed, names are lowercased, header whitespace collapses, the path stays encoded"
        );
    }

    #[test]
    fn the_signature_is_the_base64_hmac_of_the_string_with_the_decoded_key() {
        let target = url(
            "https://myaccount.blob.core.windows.net/mycontainer?restype=container&comp=metadata&timeout=20",
        );
        let request = SharedKeyRequest {
            method: &http::Method::GET,
            url: &target,
            content_length: 0,
            content_type: None,
            ms_headers: &[
                ("x-ms-date", "Fri, 26 Jun 2015 23:39:12 GMT"),
                ("x-ms-version", "2015-02-21"),
            ],
        };
        let mut mac = Hmac::<Sha256>::new_from_slice(b"0123456789abcdef0123456789abcdef").unwrap();
        mac.update(shared_key_string_to_sign(ACCOUNT, &request).as_bytes());
        assert_eq!(
            shared_key_authorization(ACCOUNT, &account_key(), &request),
            Some(format!(
                "SharedKey myaccount:{}",
                STANDARD.encode(mac.finalize().into_bytes())
            ))
        );
        assert_eq!(
            shared_key_authorization(ACCOUNT, "not base64 !", &request),
            None
        );
    }

    fn shared_key_config(mut config: Value) -> Value {
        let object = config.as_object_mut().unwrap();
        object.remove("tenant_id");
        object.remove("client_id");
        object.insert("account_name".to_owned(), json!(ACCOUNT));
        config
    }

    #[tokio::test]
    async fn an_account_key_destination_signs_every_call_and_mints_no_token() {
        let rig = Rig::with(Sink::Adls, shared_key_config).await;
        let key = account_key();
        let batch = [dated("2026-11-03T10:00:00Z", 1)];
        rig.site
            .deliver(
                &rig.config,
                IntegrationScope::Global,
                &[("account_key", key.as_str())],
                &batch,
            )
            .await
            .unwrap();
        let received = rig.received();
        assert_eq!(received.len(), 3);
        for request in &received {
            let target = url(&format!("http://h{}", request.uri));
            let ms_date = header(request, "x-ms-date").expect("a signed time");
            assert_eq!(header(request, "x-ms-version"), Some("2023-11-03"));
            let expected = shared_key_authorization(
                ACCOUNT,
                &key,
                &SharedKeyRequest {
                    method: &request.method,
                    url: &target,
                    content_length: request.body.len(),
                    content_type: Some("application/json"),
                    ms_headers: &[("x-ms-date", ms_date), ("x-ms-version", "2023-11-03")],
                },
            )
            .unwrap();
            assert_eq!(header(request, "authorization"), Some(expected.as_str()));
        }
        assert!(
            rig.tokens.asked().is_empty(),
            "no Azure AD token is asked for"
        );
    }

    #[tokio::test]
    async fn the_account_key_destination_needs_its_key_and_exactly_one_auth_mode() {
        let rig = Rig::with(Sink::Adls, shared_key_config).await;
        let keyless = rig
            .site
            .deliver(&rig.config, IntegrationScope::Global, &[], &day_batch(1))
            .await;
        assert!(keyless.is_err(), "a missing account key is refused");
        let mut both = rig.config.clone();
        both["tenant_id"] = json!(TENANT);
        both["client_id"] = json!(CLIENT);
        let neither = json!({"endpoint": "https://x.example", "file_system": "logs"});
        for (config, path) in [(both, "account_name"), (neither, "tenant_id")] {
            assert_eq!(
                AzureBlobConfig::parse(&config, &IntegrationScope::Global).unwrap_err(),
                ConfigError::InvalidField {
                    path: path.to_owned()
                }
            );
        }
    }
}
