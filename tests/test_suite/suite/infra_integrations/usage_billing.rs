//! The usage billing drivers `lago` and `openmeter` (design §8.19.2 D, plan Task 29): the event id
//! as the idempotency key, who is billed, decimal costs, adjustment events (OD-4) and the rules
//! that keep a tenant's key and endpoint inside what it may reach.
//!
//! The Lago duplicate answer below is the documented one (`422 value_already_exist`, Lago API
//! reference, read 2026-11-09, doc example, not recorded).

use litellm_domain::ids::{EndUserId, EventId, OrgId, UserId};
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_domain::usage::event::UsageEvent;
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_finops::lago::LagoDriver;
use litellm_infra_integrations_finops::openmeter::OpenMeterDriver;
use litellm_ports::integration::{ConfigError, ConfigSchemas, IntegrationDriver};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use serde_json::{Value, json};
use ulid::Ulid;

use super::gcp_azure::{header, path_of};
use super::generic_api::registry_gen;
use super::rest_support::{
    KEY, SECRETS, Site, failed_event, manifest, other_event, tenant_scopes, u, usage_event,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Meter {
    Lago,
    OpenMeter,
}

impl Meter {
    const ALL: [Meter; 2] = [Meter::Lago, Meter::OpenMeter];

    fn kind(self) -> IntegrationKind {
        match self {
            Meter::Lago => IntegrationKind::Lago,
            Meter::OpenMeter => IntegrationKind::Openmeter,
        }
    }

    fn driver(self) -> Box<dyn IntegrationDriver> {
        let deps = DriverDeps::default();
        match self {
            Meter::Lago => Box::new(LagoDriver::new(&deps)),
            Meter::OpenMeter => Box::new(OpenMeterDriver::new(&deps)),
        }
    }

    fn config(self, base: &str) -> Value {
        match self {
            Meter::Lago => json!({ "endpoint": base, "event_code": "llm_tokens" }),
            Meter::OpenMeter => json!({ "endpoint": base }),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Meter::Lago => "application/json",
            Meter::OpenMeter => "application/cloudevents+json",
        }
    }

    fn id_of(self, request: &Received) -> String {
        let body = body_of(request);
        match self {
            Meter::Lago => body["event"]["transaction_id"].as_str().unwrap().to_owned(),
            Meter::OpenMeter => body["id"].as_str().unwrap().to_owned(),
        }
    }

    fn data_of(self, request: &Received) -> Value {
        let body = body_of(request);
        match self {
            Meter::Lago => body["event"]["properties"].clone(),
            Meter::OpenMeter => body["data"].clone(),
        }
    }

    fn customer_of(self, request: &Received) -> Value {
        let body = body_of(request);
        match self {
            Meter::Lago => body["event"]["external_subscription_id"].clone(),
            Meter::OpenMeter => body["subject"].clone(),
        }
    }
}

struct Rig {
    site: Site,
    dest: FakeDestination,
    config: Value,
}

impl Rig {
    async fn open(meter: Meter) -> Rig {
        Rig::with(meter, |config| config).await
    }

    async fn with(meter: Meter, edit: impl FnOnce(Value) -> Value) -> Rig {
        let dest = FakeDestination::start().await.unwrap();
        let config = edit(meter.config(&dest.url("")));
        let site = Site::new(meter.kind(), meter.driver(), &config);
        Rig { site, dest, config }
    }

    async fn send(&self, batch: &[IntegrationEvent]) -> Result<(), DeliveryError> {
        self.site
            .deliver(&self.config, IntegrationScope::Global, &SECRETS, batch)
            .await
    }
}

fn body_of(request: &Received) -> Value {
    serde_json::from_slice(&request.body).unwrap()
}

fn billed(n: u64) -> IntegrationEvent {
    let mut event = usage_event(n);
    if let EventBody::Usage(usage) = &mut event.body {
        usage.end_user = Some(EndUserId::new(u(500 + n)));
        usage.user = Some(UserId::new(u(600 + n)));
    }
    event
}

fn batch(count: u64) -> Vec<IntegrationEvent> {
    (1..=count).map(billed).collect()
}

fn adjustment(n: u64, adjusts: u64) -> IntegrationEvent {
    let mut event = billed(n);
    if let EventBody::Usage(usage) = &mut event.body {
        usage.adjusts_event_id = Some(EventId::new(u(adjusts)));
        usage.cost = litellm_domain::money::Money::new(rust_decimal::Decimal::new(35, 2));
    }
    event
}

#[tokio::test]
async fn lago_transaction_id_equals_event_id_and_redelivery_is_identical() {
    let rig = Rig::open(Meter::Lago).await;
    let events = batch(3);
    rig.send(&events).await.unwrap();
    rig.send(&events).await.unwrap();
    let received = rig.dest.received();
    assert_eq!(received.len(), 6, "one request per event");
    for (request, event) in received.iter().zip(events.iter().chain(events.iter())) {
        assert_eq!(request.method, http::Method::POST);
        assert_eq!(path_of(request), "/api/v1/events");
        assert_eq!(header(request, "content-type"), Some("application/json"));
        assert_eq!(
            header(request, "authorization"),
            Some(format!("Bearer {KEY}").as_str())
        );
        assert_eq!(Meter::Lago.id_of(request), event.event_id.to_string());
        let sent = body_of(request);
        assert_eq!(sent["event"]["code"], "llm_tokens");
        assert_eq!(
            sent["event"]["timestamp"],
            "2026-11-01T00:00:02Z"
                .parse::<jiff::Timestamp>()
                .unwrap()
                .as_second()
        );
    }
    for index in 0..3 {
        assert_eq!(received[index].body, received[index + 3].body);
    }
}

#[tokio::test]
async fn lago_an_already_held_transaction_is_delivered_not_parked() {
    let rig = Rig::open(Meter::Lago).await;
    let held = br#"{"status":422,"error":"Unprocessable Entity","code":"value_already_exist","error_details":{"transaction_id":["value_already_exist"]}}"#;
    rig.dest.set(Behavior::Reply(422, held.to_vec()));
    assert_eq!(rig.send(&batch(2)).await, Ok(()));
    assert_eq!(
        rig.dest.received().len(),
        2,
        "every event is still asked for"
    );

    let other = Rig::open(Meter::Lago).await;
    other.dest.set(Behavior::Reply(
        422,
        br#"{"code":"invalid_value"}"#.to_vec(),
    ));
    assert_eq!(
        other.send(&batch(2)).await,
        Err(DeliveryError::PermanentEvent { index: Some(0) }),
        "any other 422 is a rejected event"
    );
    assert_eq!(other.dest.received().len(), 1);
}

#[tokio::test]
async fn charge_by_selects_the_right_subscription_field() {
    let event = billed(1);
    let usage = usage_of(&event);
    let cases = [
        ("end_user", usage.end_user.unwrap().to_string()),
        ("team", usage.team.to_string()),
        ("user", usage.user.unwrap().to_string()),
    ];
    for (charge_by, expected) in cases {
        let rig = Rig::with(Meter::Lago, |mut config| {
            config["charge_by"] = json!(charge_by);
            config
        })
        .await;
        rig.send(std::slice::from_ref(&event)).await.unwrap();
        assert_eq!(
            Meter::Lago.customer_of(&rig.dest.received()[0]),
            json!(expected),
            "{charge_by}"
        );
    }
    let default = Rig::open(Meter::Lago).await;
    default.send(std::slice::from_ref(&event)).await.unwrap();
    assert_eq!(
        Meter::Lago.customer_of(&default.dest.received()[0]),
        json!(cases_end_user(&event)),
        "end_user is the default"
    );

    let mut anonymous = usage_event(2);
    if let EventBody::Usage(usage) = &mut anonymous.body {
        usage.end_user = None;
        usage.user = None;
    }
    for charge_by in ["end_user", "user"] {
        let rig = Rig::with(Meter::Lago, |mut config| {
            config["charge_by"] = json!(charge_by);
            config
        })
        .await;
        assert_eq!(
            rig.send(&[billed(1), anonymous.clone()]).await,
            Err(DeliveryError::PermanentEvent { index: Some(1) }),
            "no customer, no billing: {charge_by}"
        );
        assert_eq!(rig.dest.received().len(), 1, "the event before it was sent");
    }
}

fn usage_of(event: &IntegrationEvent) -> &UsageEvent {
    match &event.body {
        EventBody::Usage(usage) => usage,
        EventBody::Other(_) => panic!("a usage event was expected"),
    }
}

fn cases_end_user(event: &IntegrationEvent) -> String {
    usage_of(event).end_user.unwrap().to_string()
}

#[tokio::test]
async fn openmeter_cloudevent_id_equals_event_id() {
    let rig = Rig::open(Meter::OpenMeter).await;
    let events = batch(2);
    rig.send(&events).await.unwrap();
    rig.send(&events).await.unwrap();
    let received = rig.dest.received();
    assert_eq!(received.len(), 4);
    for (request, event) in received.iter().zip(events.iter().chain(events.iter())) {
        assert_eq!(path_of(request), "/api/v1/events");
        assert_eq!(
            header(request, "content-type"),
            Some("application/cloudevents+json")
        );
        let sent = body_of(request);
        assert_eq!(sent["specversion"], "1.0");
        assert_eq!(sent["id"], event.event_id.to_string());
        assert_eq!(sent["type"], "litellm_tokens");
        assert_eq!(sent["source"], "litellm-proxy");
        assert_eq!(sent["time"], "2026-11-01T00:00:02Z");
        assert_eq!(sent["data"]["prompt_tokens"], 120);
        assert_eq!(sent["data"]["completion_tokens"], 45);
        assert_eq!(sent["data"]["total_tokens"], 165);
    }
    assert_eq!(received[0].body, received[2].body);

    let typed = Rig::with(Meter::OpenMeter, |mut config| {
        config["event_type"] = json!("llm_calls");
        config
    })
    .await;
    typed.send(&batch(1)).await.unwrap();
    assert_eq!(body_of(&typed.dest.received()[0])["type"], "llm_calls");
}

#[tokio::test]
async fn adjustment_events_are_sent_with_adjusts_event_id() {
    for meter in Meter::ALL {
        let rig = Rig::open(meter).await;
        let original = billed(1);
        let fix = adjustment(2, 1);
        rig.send(&[original.clone(), fix.clone()]).await.unwrap();
        let received = rig.dest.received();
        assert_eq!(
            received.len(),
            2,
            "{meter:?} sends the adjustment as its own event"
        );
        assert_eq!(meter.id_of(&received[1]), fix.event_id.to_string());
        assert_ne!(meter.id_of(&received[0]), meter.id_of(&received[1]));
        let data = meter.data_of(&received[1]);
        assert_eq!(data["adjustment"], true);
        assert_eq!(data["adjusts_event_id"], original.event_id.to_string());
        let plain = meter.data_of(&received[0]);
        assert!(plain.get("adjustment").is_none() && plain.get("adjusts_event_id").is_none());
    }
}

#[tokio::test]
async fn cost_is_decimal_string_not_float() {
    for meter in Meter::ALL {
        let rig = Rig::open(meter).await;
        let mut precise = billed(1);
        if let EventBody::Usage(usage) = &mut precise.body {
            usage.cost = litellm_domain::money::Money::new(rust_decimal::Decimal::new(
                123_456_789_012_345_678,
                18,
            ));
        }
        rig.send(&[precise, billed(2)]).await.unwrap();
        let received = rig.dest.received();
        let key = match meter {
            Meter::Lago => "response_cost",
            Meter::OpenMeter => "cost",
        };
        let first = meter.data_of(&received[0]);
        assert_eq!(first[key], "0.123456789012345678", "{meter:?}");
        assert!(first[key].is_string());
        assert_eq!(meter.data_of(&received[1])[key], "0.12");
        let text = String::from_utf8_lossy(&received[0].body);
        assert!(
            text.contains("\"0.123456789012345678\""),
            "{meter:?} {text}"
        );
    }
}

#[tokio::test]
async fn request_body_user_is_not_trusted() {
    for meter in Meter::ALL {
        let rig = Rig::open(meter).await;
        let mut event = billed(1);
        let authenticated = cases_end_user(&event);
        if let EventBody::Usage(usage) = &mut event.body {
            usage.tags.push("user:attacker".to_owned());
        }
        event.content = Some(litellm_domain::integrations::EventContent {
            messages: json!([{ "role": "user", "content": "x" }]),
            response: json!({ "user": "attacker-body-user" }),
            redaction_version: 1,
        });
        rig.send(&[event]).await.unwrap();
        let request = &rig.dest.received()[0];
        assert_eq!(
            meter.customer_of(request),
            json!(authenticated),
            "{meter:?}"
        );
        let text = String::from_utf8_lossy(&request.body);
        assert!(
            !text.contains("attacker"),
            "{meter:?} reads nothing of the request"
        );
    }
}

#[tokio::test]
async fn openmeter_falls_back_to_the_authenticated_key_owner_and_otherwise_rejects() {
    let rig = Rig::open(Meter::OpenMeter).await;
    let mut owner_only = billed(1);
    let mut nobody = billed(2);
    if let EventBody::Usage(usage) = &mut owner_only.body {
        usage.end_user = None;
    }
    if let EventBody::Usage(usage) = &mut nobody.body {
        usage.end_user = None;
        usage.user = None;
    }
    let owner = usage_of(&owner_only).user.unwrap().to_string();
    assert_eq!(
        rig.send(&[owner_only, nobody]).await,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    let received = rig.dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(Meter::OpenMeter.customer_of(&received[0]), json!(owner));
}

#[tokio::test]
async fn failed_calls_and_other_kinds_are_not_billed_and_a_poisoned_event_is_named() {
    for meter in Meter::ALL {
        let rig = Rig::open(meter).await;
        let ignored = other_event(EventKind::BudgetAlert, 1);
        rig.send(&[ignored.clone(), failed_event(2)]).await.unwrap();
        assert!(rig.dest.received().is_empty(), "{meter:?}");
        let poisoned = [ignored, billed(3), other_event(EventKind::Usage, 4)];
        assert_eq!(
            rig.send(&poisoned).await,
            Err(DeliveryError::PermanentEvent { index: Some(2) }),
            "{meter:?}"
        );
        assert!(rig.dest.received().is_empty(), "{meter:?}");
    }
}

#[tokio::test]
async fn secrets_come_only_from_the_credential() {
    let cases: [&[(&str, &str)]; 3] = [&[], &[("api_key", "")], &[("other", KEY)]];
    for meter in Meter::ALL {
        for secrets in cases {
            let rig = Rig::open(meter).await;
            let sent = rig
                .site
                .deliver(&rig.config, IntegrationScope::Global, secrets, &batch(1))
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
                "{meter:?}"
            );
            assert_eq!(
                validated,
                Err(ConfigError::MissingSecret {
                    name: "api_key".to_owned()
                }),
                "{meter:?}"
            );
            assert!(rig.dest.received().is_empty());
        }
        let rig = Rig::open(meter).await;
        rig.send(&batch(1)).await.unwrap();
        let request = &rig.dest.received()[0];
        assert!(
            !String::from_utf8_lossy(&request.body).contains(KEY),
            "{meter:?}"
        );
        assert_eq!(header(request, "content-type"), Some(meter.content_type()));
    }
}

#[tokio::test]
async fn tenants_need_https_and_only_the_platform_may_use_plain_http() {
    for meter in Meter::ALL {
        let rig = Rig::open(meter).await;
        for (name, scope) in tenant_scopes() {
            assert_eq!(
                rig.site.validate(&rig.config, scope, &SECRETS).await,
                Err(ConfigError::UrlRefused),
                "{meter:?} {name}"
            );
            assert_eq!(
                rig.site
                    .deliver(&rig.config, scope, &SECRETS, &batch(1))
                    .await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{meter:?} {name}"
            );
        }
        assert!(rig.dest.received().is_empty());
        assert_eq!(
            rig.site
                .validate(&rig.config, IntegrationScope::Global, &SECRETS)
                .await,
            Ok(())
        );
        for refused in [
            "ftp://billing.example.org/",
            "https://user:pw@billing.example.org/",
            "https://billing.example.org/?token=1",
        ] {
            let mut config = rig.config.clone();
            config["endpoint"] = json!(refused);
            assert_eq!(
                rig.site
                    .validate(&config, IntegrationScope::Global, &SECRETS)
                    .await,
                Err(ConfigError::UrlRefused),
                "{meter:?} {refused}"
            );
        }
    }
}

#[tokio::test]
async fn a_base_url_with_a_path_prefix_keeps_it() {
    for meter in Meter::ALL {
        let dest = FakeDestination::start().await.unwrap();
        let base = format!("{}/billing/", dest.url(""));
        let config = meter.config(&base);
        let site = Site::new(meter.kind(), meter.driver(), &config);
        site.deliver(&config, IntegrationScope::Global, &SECRETS, &batch(1))
            .await
            .unwrap();
        assert_eq!(path_of(&dest.received()[0]), "/billing/api/v1/events");
    }
}

#[tokio::test]
async fn another_tenants_events_are_refused_whole_before_anything_is_sent() {
    let elsewhere = IntegrationScope::Org(OrgId::new(Ulid::from_parts(77, 77)));
    for meter in Meter::ALL {
        let config = meter.config("https://billing.example.org");
        let site = Site::new(meter.kind(), meter.driver(), &config);
        assert_eq!(
            site.deliver(&config, elsewhere, &SECRETS, &batch(2)).await,
            Err(DeliveryError::PermanentBatch {
                reason: "scope_mismatch"
            }),
            "{meter:?}"
        );
    }
}

#[tokio::test]
async fn answers_are_classified_by_status_and_the_body_never_steers() {
    for meter in Meter::ALL {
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
                DeliveryError::PermanentEvent { index: Some(0) },
            ),
            (
                Behavior::Redirect(302, "http://127.0.0.1:9/elsewhere".to_owned()),
                DeliveryError::PermanentBatch {
                    reason: "redirect_refused",
                },
            ),
        ];
        for (behavior, expected) in cases {
            let rig = Rig::open(meter).await;
            rig.dest.set(behavior.clone());
            assert_eq!(
                rig.send(&batch(2)).await,
                Err(expected),
                "{meter:?} {behavior:?}"
            );
            assert_eq!(rig.dest.received().len(), 1, "a failure stops the batch");
        }
    }
}

#[tokio::test]
async fn invalid_configuration_is_refused_with_the_field_path() {
    let cases: Vec<(Meter, Value, &str)> = vec![
        (Meter::Lago, json!({ "surprise": 1 }), "surprise"),
        (Meter::Lago, json!({ "event_code": "" }), "event_code"),
        (Meter::Lago, json!({ "event_code": "a b" }), "event_code"),
        (Meter::Lago, json!({ "charge_by": "customer" }), "charge_by"),
        (Meter::OpenMeter, json!({ "surprise": 1 }), "surprise"),
        (
            Meter::OpenMeter,
            json!({ "event_type": "a b" }),
            "event_type",
        ),
    ];
    for (meter, patch, path) in cases {
        let rig = Rig::open(meter).await;
        let mut config = meter.config("https://billing.example.org");
        for (key, value) in patch.as_object().unwrap() {
            config[key] = value.clone();
        }
        assert_eq!(
            rig.site
                .validate(&config, IntegrationScope::Global, &SECRETS)
                .await,
            Err(ConfigError::InvalidField {
                path: path.to_owned()
            }),
            "{meter:?} {patch}"
        );
    }
    let rig = Rig::open(Meter::Lago).await;
    let missing = json!({ "endpoint": "https://billing.example.org" });
    assert!(matches!(
        rig.site
            .validate(&missing, IntegrationScope::Global, &SECRETS)
            .await,
        Err(ConfigError::InvalidField { .. })
    ));
}

#[test]
fn the_manifest_schema_the_registry_and_the_driver_agree() {
    let deps = DriverDeps::default();
    let schemas = ManifestSchemas::load().unwrap();
    let manifest = manifest();
    for meter in Meter::ALL {
        let id = meter.kind().id();
        let documented = meter.config("https://billing.example.org");
        assert_eq!(schemas.check(meter.kind(), &documented), Ok(()), "{id}");
        let mut surprise = documented.clone();
        surprise["surprise"] = json!(1);
        assert!(schemas.check(meter.kind(), &surprise).is_err(), "{id}");
        assert_eq!(
            legacy_target(id),
            Some(LegacyTarget::Driver(meter.kind())),
            "{id}"
        );
        let driver = registry_gen::build_driver(meter.kind(), &deps).unwrap();
        assert_eq!(driver.kind(), meter.kind());
        let entry = manifest
            .integration
            .iter()
            .find(|entry| entry.id == id)
            .unwrap();
        let batch = entry.batch.as_ref().unwrap();
        assert_eq!(driver.batch_policy().max_events, batch.max_events as usize);
        assert_eq!(entry.consumes, ["usage"], "{id}");
        assert_eq!(entry.secrets, ["api_key"], "{id}");
        assert_eq!(entry.feature, "core", "{id}");
    }
}
