//! Fixtures shared by the REST tracing driver tests (plan Tasks 23 and 24): usage events with a
//! timeline, the scopes a destination can have, and a site that delivers to the fake destination
//! through the platform's own egress whatever scope the configuration claims, so the driver's
//! own rules are what the tests observe.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EndUserId, EventId, IntegrationId, ModelGroupId,
    OperationId, OrgId, RequestId, TeamId,
};
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventContent, EventKind, IntegrationEvent, IntegrationKind,
    IntegrationScope, LegacyTarget, legacy_target,
};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, Timeline, UsageEvent, UsageEventStatus};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{EgressConfig, EgressFactory};
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{
    ConfigError, ConfigSchemas, DeliveryCx, IntegrationDriver, ResolvedConfig,
};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

pub(super) fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

pub(super) fn at(text: &str) -> Timestamp {
    text.parse().unwrap()
}

pub(super) fn usage(n: u64) -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(u(n)),
        operation_id: OperationId::new(u(n + 1000)),
        request_id: RequestId::from_ulid(u(n + 2000)),
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin: UsageOrigin::User,
        parent_operation_id: None,
        parent_request_id: None,
        org: OrgId::new(u(4)),
        team: TeamId::new(u(5)),
        project: None,
        key: Some(ApiKeyId::new(u(9))),
        user: None,
        end_user: None,
        tags: vec!["tag-a".to_owned()],
        resource: ResourceRef::ModelGroup(ModelGroupId::new(u(6))),
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::Authoritative),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(u(7)),
            overrides: OverridesRevision(3),
        },
        cost: Money::new(Decimal::new(12, 2)),
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Llm {
            requested_group: ModelGroupId::new(u(6)),
            served_group: ModelGroupId::new(u(6)),
            deployment: DeploymentId::new(u(8)),
            provider: "openai".to_owned(),
            captured_model: Some("gpt-4o-mini".to_owned()),
            usage: Usage {
                input_uncached: 100,
                cache_read: 20,
                output_text: 40,
                output_reasoning: 5,
                ..Usage::default()
            },
            cache_hit: false,
        },
        session_id: Some("session-1".to_owned()),
        credential_source: Some(CredentialSource::Deployment),
        event_at: at("2026-11-01T00:00:02Z"),
        trace: None,
        timeline: Some(Timeline {
            received: at("2026-11-01T00:00:00Z"),
            admitted: at("2026-11-01T00:00:00.100Z"),
            dispatched: at("2026-11-01T00:00:00.200Z"),
            first_token: Some(at("2026-11-01T00:00:00.700Z")),
            completed: at("2026-11-01T00:00:02Z"),
        }),
        error: None,
        adjusts_event_id: None,
        controls: None,
        imported: false,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
    }
}

pub(super) fn wrap(kind: EventKind, usage: UsageEvent, seq: u64) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: usage.event_id,
        kind,
        org: Some(usage.org),
        team: Some(usage.team),
        key: usage.key,
        body: EventBody::Usage(Box::new(usage)),
        content: None,
    }
}

pub(super) fn usage_event(n: u64) -> IntegrationEvent {
    wrap(EventKind::Usage, usage(n), n)
}

pub(super) fn usage_batch(count: u64) -> Vec<IntegrationEvent> {
    (1..=count).map(usage_event).collect()
}

pub(super) fn failed_event(n: u64) -> IntegrationEvent {
    let mut failed = usage(n);
    failed.error = Some(ErrorClass::Upstream(UpstreamErrorClass::RateLimited));
    wrap(EventKind::UsageFailed, failed, n)
}

pub(super) const PROMPT: &str = "PROMPT-CANARY-3391";
pub(super) const ANSWER: &str = "ANSWER-CANARY-5527";

pub(super) fn with_content(mut event: IntegrationEvent) -> IntegrationEvent {
    event.content = Some(EventContent {
        messages: json!([{ "role": "user", "content": PROMPT }]),
        response: json!({ "choices": [{ "message": { "role": "assistant", "content": ANSWER } }] }),
        redaction_version: 1,
    });
    event
}

pub(super) fn with_end_user(mut event: IntegrationEvent, n: u64) -> IntegrationEvent {
    if let EventBody::Usage(usage) = &mut event.body {
        usage.end_user = Some(EndUserId::new(u(n)));
    }
    event
}

pub(super) fn other_event(kind: EventKind, seq: u64) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: EventId::new(Ulid::new()),
        kind,
        org: None,
        team: None,
        key: None,
        body: EventBody::Other(json!({ "n": seq })),
        content: None,
    }
}

pub(super) fn tenant_scopes() -> [(&'static str, IntegrationScope); 3] {
    let org = OrgId::new(u(4));
    let team = TeamId::new(u(5));
    [
        ("org", IntegrationScope::Org(org)),
        ("team", IntegrationScope::Team { org, team }),
        (
            "key",
            IntegrationScope::Key {
                org,
                team,
                key: ApiKeyId::new(u(9)),
            },
        ),
    ]
}

pub(super) fn factory() -> EgressFactory {
    EgressFactory::new(
        Arc::new(
            HttpClients::with_resolver(HttpConfig::default(), Arc::new(StaticResolver::default()))
                .unwrap(),
        ),
        EgressConfig {
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            request_timeout: Duration::from_secs(10),
        },
    )
}

pub(super) fn secrets_of(pairs: &[(&str, &str)]) -> BTreeMap<String, SecretValue> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
        .collect()
}

pub(super) struct Site {
    pub kind: IntegrationKind,
    pub driver: Box<dyn IntegrationDriver>,
    egress: Arc<dyn Egress>,
}

impl Site {
    pub fn new(kind: IntegrationKind, driver: Box<dyn IntegrationDriver>, config: &Value) -> Self {
        let fallback = Url::parse("http://127.0.0.1:9/").unwrap();
        let endpoint = config["endpoint"]
            .as_str()
            .and_then(|text| Url::parse(text).ok())
            .unwrap_or_else(|| fallback.clone());
        let egress = factory()
            .egress_for(&IntegrationScope::Global, &endpoint, None)
            .or_else(|_| factory().egress_for(&IntegrationScope::Global, &fallback, None))
            .unwrap();
        Self {
            kind,
            driver,
            egress,
        }
    }

    fn resolved(
        &self,
        scope: IntegrationScope,
        config: &Value,
        secrets: &[(&str, &str)],
    ) -> ResolvedConfig {
        ResolvedConfig {
            id: IntegrationId::new(Ulid::new()),
            kind: self.kind,
            scope,
            config: config.clone(),
            secrets: secrets_of(secrets),
        }
    }

    pub async fn deliver(
        &self,
        config: &Value,
        scope: IntegrationScope,
        secrets: &[(&str, &str)],
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let cfg = self.resolved(scope, config, secrets);
        let cx = DeliveryCx {
            cfg: &cfg,
            egress: self.egress.as_ref(),
            now: Timestamp::now(),
        };
        bounded(self.driver.send(&cx, batch)).await
    }

    pub async fn validate(
        &self,
        config: &Value,
        scope: IntegrationScope,
        secrets: &[(&str, &str)],
    ) -> Result<(), ConfigError> {
        let cfg = self.resolved(scope, config, secrets);
        let cx = DeliveryCx {
            cfg: &cfg,
            egress: self.egress.as_ref(),
            now: Timestamp::now(),
        };
        bounded(self.driver.validate(&cx)).await
    }
}

pub(super) fn header<'a>(request: &'a Received, name: &str) -> Option<&'a str> {
    request
        .headers
        .get(name)
        .and_then(|value| value.to_str().ok())
}

pub(super) fn json_body(request: &Received) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

pub(super) fn path_of(request: &Received) -> &str {
    request.uri.split('?').next().unwrap_or_default()
}

pub(super) const KEY: &str = "rest-secret-canary-8842";
pub(super) const SECRETS: [(&str, &str); 1] = [("api_key", KEY)];

/// One REST tracing driver as the shared checks see it.
pub(super) struct Spec {
    pub kind: IntegrationKind,
    pub driver: fn() -> Box<dyn IntegrationDriver>,
    pub config: fn(&str) -> Value,
    /// The configuration for the content check, where the default one maps no content.
    pub content_config: fn(&str) -> Value,
    /// The method and path of each request a batch of three events makes, in order.
    pub requests: &'static [(&'static str, &'static str)],
    /// How the destination answers a request it accepts.
    pub accepting: fn() -> Behavior,
    /// The identifier each event carries in the requests, in order.
    pub ids: fn(&[Received]) -> Vec<String>,
    /// Whether the credential is where the vendor reads it.
    pub credential: fn(&Received) -> bool,
    pub key_in_body: bool,
    pub key_optional: bool,
    pub sends_nothing_without_content: bool,
    /// Whether a rejection is named by the position of the event whose request it answered.
    pub names_the_rejected_event: bool,
    pub consumes: &'static [&'static str],
    pub batch_events: usize,
    pub secrets: &'static [&'static str],
}

pub(super) fn site(spec: &Spec, config: &Value) -> Site {
    Site::new(spec.kind, (spec.driver)(), config)
}

pub(super) async fn send(
    spec: &Spec,
    config: &dyn Fn(&str) -> Value,
    secrets: &[(&str, &str)],
    batch: &[IntegrationEvent],
    behavior: Option<Behavior>,
) -> (Result<(), DeliveryError>, Vec<Received>) {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(behavior.unwrap_or_else(spec.accepting));
    let config = config(&dest.url(""));
    let result = site(spec, &config)
        .deliver(&config, IntegrationScope::Global, secrets, batch)
        .await;
    (result, dest.received())
}

fn text_of(received: &[Received]) -> String {
    received
        .iter()
        .map(|request| String::from_utf8_lossy(&request.body).into_owned())
        .collect()
}

pub(super) async fn documented_requests(specs: &[Spec]) {
    for spec in specs {
        let (result, received) = send(spec, &spec.config, &SECRETS, &usage_batch(3), None).await;
        assert_eq!(result, Ok(()), "{:?}", spec.kind);
        assert_eq!(received.len(), spec.requests.len(), "{:?}", spec.kind);
        for (request, (method, path)) in received.iter().zip(spec.requests) {
            assert_eq!(request.method.as_str(), *method, "{:?}", spec.kind);
            assert_eq!(path_of(request), *path, "{:?}", spec.kind);
            assert!(
                (spec.credential)(request),
                "{:?}: the credential is not where the vendor reads it",
                spec.kind
            );
        }
        let ids: BTreeSet<String> = (spec.ids)(&received).into_iter().collect();
        assert_eq!(ids.len(), 3, "{:?}: one distinct id per event", spec.kind);
    }
}

pub(super) async fn redelivery_is_the_same_body(specs: &[Spec]) {
    for spec in specs {
        let dest = FakeDestination::start().await.unwrap();
        dest.set((spec.accepting)());
        let config = (spec.config)(&dest.url(""));
        let site = site(spec, &config);
        let batch = usage_batch(3);
        for _ in 0..2 {
            site.deliver(&config, IntegrationScope::Global, &SECRETS, &batch)
                .await
                .unwrap();
        }
        let received = dest.received();
        let each = spec.requests.len();
        assert_eq!(received.len(), 2 * each, "{:?}", spec.kind);
        for (first, again) in received.iter().zip(received.iter().skip(each)) {
            assert_eq!(first.body, again.body, "{:?}", spec.kind);
        }
    }
}

pub(super) async fn tenants_need_https(specs: &[Spec]) {
    for spec in specs {
        let dest = FakeDestination::start().await.unwrap();
        let config = (spec.config)(&dest.url(""));
        let site = site(spec, &config);
        for (name, scope) in tenant_scopes() {
            assert_eq!(
                site.validate(&config, scope, &SECRETS).await,
                Err(ConfigError::UrlRefused),
                "{:?} {name}",
                spec.kind
            );
            assert_eq!(
                site.deliver(&config, scope, &SECRETS, &usage_batch(1))
                    .await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{:?} {name}",
                spec.kind
            );
        }
        assert!(dest.received().is_empty(), "{:?}", spec.kind);
        assert_eq!(
            site.validate(&config, IntegrationScope::Global, &SECRETS)
                .await,
            Ok(()),
            "{:?}",
            spec.kind
        );
        for refused in [
            "ftp://collector.example.org/x",
            "https://user:pw@collector.example.org/",
            "https://collector.example.org/?token=1",
            "https://collector.example.org/#frag",
        ] {
            let mut config = config.clone();
            config["endpoint"] = json!(refused);
            assert_eq!(
                site.validate(&config, IntegrationScope::Global, &SECRETS)
                    .await,
                Err(ConfigError::UrlRefused),
                "{:?} {refused}",
                spec.kind
            );
        }
    }
}

pub(super) async fn secrets_come_only_from_the_credential(specs: &[Spec]) {
    let cases: [&[(&str, &str)]; 3] = [&[], &[("api_key", "")], &[("other", KEY)]];
    for spec in specs {
        for secrets in cases {
            let dest = FakeDestination::start().await.unwrap();
            dest.set((spec.accepting)());
            let config = (spec.config)(&dest.url(""));
            let site = site(spec, &config);
            let sent = site
                .deliver(&config, IntegrationScope::Global, secrets, &usage_batch(1))
                .await;
            let validated = site
                .validate(&config, IntegrationScope::Global, secrets)
                .await;
            if spec.key_optional {
                assert_eq!(sent, Ok(()), "{:?}", spec.kind);
                assert_eq!(validated, Ok(()), "{:?}", spec.kind);
                assert!(
                    dest.received()
                        .iter()
                        .all(|request| header(request, "authorization").is_none()),
                    "{:?}",
                    spec.kind
                );
                continue;
            }
            assert_eq!(
                sent,
                Err(DeliveryError::PermanentBatch {
                    reason: "missing_secret"
                }),
                "{:?}",
                spec.kind
            );
            assert_eq!(
                validated,
                Err(ConfigError::MissingSecret {
                    name: "api_key".to_owned()
                }),
                "{:?}",
                spec.kind
            );
            assert!(dest.received().is_empty(), "{:?}", spec.kind);
        }
    }
}

pub(super) async fn the_key_appears_only_where_the_vendor_reads_it(specs: &[Spec]) {
    for spec in specs {
        let (_, received) = send(spec, &spec.config, &SECRETS, &usage_batch(2), None).await;
        for request in &received {
            let in_body = String::from_utf8_lossy(&request.body).contains(KEY);
            assert_eq!(in_body, spec.key_in_body, "{:?}", spec.kind);
            let carriers = request
                .headers
                .iter()
                .filter(|(_, value)| value.to_str().is_ok_and(|v| v.contains(KEY)))
                .count();
            assert_eq!(carriers, usize::from(!spec.key_in_body), "{:?}", spec.kind);
        }
        let (failed, _) = send(
            spec,
            &spec.config,
            &SECRETS,
            &usage_batch(1),
            Some(Behavior::Status(500)),
        )
        .await;
        assert!(!format!("{failed:?}").contains(KEY), "{:?}", spec.kind);
    }
}

pub(super) async fn another_tenants_events_are_refused_whole(specs: &[Spec]) {
    let elsewhere = IntegrationScope::Org(OrgId::new(u(77)));
    for spec in specs {
        let config = (spec.config)("https://tenant.example.org");
        let result = site(spec, &config)
            .deliver(&config, elsewhere, &SECRETS, &usage_batch(2))
            .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "scope_mismatch"
            }),
            "{:?}",
            spec.kind
        );
    }
}

pub(super) async fn answers_are_classified_by_status(specs: &[Spec]) {
    let cases = [
        (
            Behavior::StatusRetryAfter(429, "7".to_owned()),
            DeliveryError::Retryable {
                retry_after: Some(Duration::from_secs(7)),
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
            Behavior::Reply(400, br#"{"index":0}"#.to_vec()),
            DeliveryError::PermanentEvent { index: None },
        ),
        (
            Behavior::Redirect(302, "http://127.0.0.1:9/elsewhere".to_owned()),
            DeliveryError::PermanentBatch {
                reason: "redirect_refused",
            },
        ),
    ];
    for spec in specs {
        for (behavior, expected) in &cases {
            let (result, received) = send(
                spec,
                &spec.config,
                &SECRETS,
                &usage_batch(2),
                Some(behavior.clone()),
            )
            .await;
            let expected = match (spec.names_the_rejected_event, expected) {
                (true, DeliveryError::PermanentEvent { index: None }) => {
                    DeliveryError::PermanentEvent { index: Some(0) }
                }
                (_, expected) => *expected,
            };
            assert_eq!(result, Err(expected), "{:?} {behavior:?}", spec.kind);
            assert_eq!(
                received.len(),
                1,
                "{:?}: a failure stops the batch",
                spec.kind
            );
        }
    }
}

pub(super) async fn content_is_sent_only_when_the_event_carries_it(specs: &[Spec]) {
    for spec in specs {
        let (_, bare) = send(spec, &spec.content_config, &SECRETS, &usage_batch(2), None).await;
        let text = text_of(&bare);
        assert!(
            !text.contains(PROMPT) && !text.contains(ANSWER),
            "{:?}",
            spec.kind
        );
        if spec.sends_nothing_without_content {
            assert!(bare.is_empty(), "{:?}", spec.kind);
        }
        let with: Vec<IntegrationEvent> = (1..=2).map(|n| with_content(usage_event(n))).collect();
        let (result, sent) = send(spec, &spec.content_config, &SECRETS, &with, None).await;
        assert_eq!(result, Ok(()), "{:?}", spec.kind);
        let text = text_of(&sent);
        assert!(
            text.contains(PROMPT) && text.contains(ANSWER),
            "{:?}",
            spec.kind
        );
    }
}

pub(super) async fn only_consumed_kinds_leave_and_a_poisoned_event_is_named(specs: &[Spec]) {
    for spec in specs {
        let ignored = other_event(EventKind::BudgetAlert, 1);
        let (result, received) = send(
            spec,
            &spec.config,
            &SECRETS,
            std::slice::from_ref(&ignored),
            None,
        )
        .await;
        assert_eq!(result, Ok(()), "{:?}", spec.kind);
        assert!(received.is_empty(), "{:?}", spec.kind);

        let mixed = [ignored.clone(), usage_event(2)];
        let (result, received) = send(spec, &spec.config, &SECRETS, &mixed, None).await;
        assert_eq!(result, Ok(()), "{:?}", spec.kind);
        assert_eq!((spec.ids)(&received).len(), 1, "{:?}", spec.kind);

        let poisoned = [ignored, usage_event(2), other_event(EventKind::Usage, 3)];
        let (result, received) = send(spec, &spec.config, &SECRETS, &poisoned, None).await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentEvent { index: Some(2) }),
            "{:?}",
            spec.kind
        );
        assert!(received.is_empty(), "{:?}", spec.kind);
    }
}

pub(super) fn the_manifest_the_registry_and_the_driver_agree(
    specs: &[Spec],
    registry: &dyn Fn(IntegrationKind) -> Option<Box<dyn IntegrationDriver>>,
) {
    let schemas = ManifestSchemas::load().unwrap();
    let manifest = manifest();
    for spec in specs {
        let id = spec.kind.id();
        let documented = (spec.config)("https://collector.example.org");
        assert_eq!(schemas.check(spec.kind, &documented), Ok(()), "{id}");
        assert!(
            schemas
                .check(
                    spec.kind,
                    &json!({ "endpoint": "https://c.example.org", "surprise": 1 })
                )
                .is_err(),
            "{id}"
        );
        assert_eq!(
            legacy_target(id),
            Some(LegacyTarget::Driver(spec.kind)),
            "{id}"
        );

        let driver = registry(spec.kind).unwrap();
        assert_eq!(driver.kind(), spec.kind, "{id}");
        let policy = driver.batch_policy();
        let entry = manifest
            .integration
            .iter()
            .find(|entry| entry.id == id)
            .unwrap();
        let batch = entry.batch.as_ref().unwrap();
        assert_eq!(policy.max_events, batch.max_events as usize, "{id}");
        assert_eq!(policy.max_events, spec.batch_events, "{id}");
        assert_eq!(batch.max_bytes, "4MiB", "{id}");
        assert_eq!(policy.max_bytes, 4 * 1024 * 1024, "{id}");
        assert_eq!(batch.max_linger, "5s", "{id}");
        assert_eq!(policy.max_linger, Duration::from_secs(5), "{id}");
        assert_eq!(entry.secrets, spec.secrets, "{id}");
        assert_eq!(entry.consumes, spec.consumes, "{id}");
    }
}

pub(super) fn manifest() -> ::xtask::gen_integrations::IntegrationManifest {
    let text = std::fs::read_to_string(
        workspace_root().join("crates/infra-integrations-core/manifest.toml"),
    )
    .unwrap();
    ::xtask::gen_integrations::parse_integration_manifest(&text).unwrap()
}
