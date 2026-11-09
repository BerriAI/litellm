//! The `generic_api` driver and its built-in presets (design §8.19.9, plan Task 20): the three
//! body formats, the kind filter, idempotency and signing headers, the secret-only template
//! variables, the https rule and the rule that an answer's body never steers the outcome.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::identity::webhook::{WebhookSigError, signature_header, verify_signature};
use litellm_domain::ids::{ApiKeyId, EventId, IntegrationId, OrgId, TeamId};
use litellm_domain::integrations::binding::inline_secret_path;
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{DriverDeps, EgressConfig, EgressFactory};
use litellm_infra_integrations_sinks::config::{CONSUMED, GenericApiConfig, LogFormat};
use litellm_infra_integrations_sinks::generic_api::GenericApiDriver;
use litellm_infra_integrations_sinks::presets::{self, PresetError};
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{
    ConfigError, ConfigSchemas, DeliveryCx, IntegrationDriver, ResolvedConfig,
};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received, SignatureRule};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

#[path = "../../../../crates/server/src/registry_gen.rs"]
pub(super) mod registry_gen;

const SIGNATURE: &str = "x-litellm-signature";
const FORMATS: [&str; 3] = ["json_array", "ndjson", "single"];

fn event(kind: EventKind, seq: u64) -> IntegrationEvent {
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

fn usage_batch(count: u64) -> Vec<IntegrationEvent> {
    (1..=count)
        .map(|seq| event(EventKind::Usage, seq))
        .collect()
}

fn id_of(event: &IntegrationEvent) -> String {
    event.event_id.to_string()
}

fn tenant_scopes() -> [(&'static str, IntegrationScope); 3] {
    let org = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    [
        ("org", IntegrationScope::Org(org)),
        ("team", IntegrationScope::Team { org, team }),
        (
            "key",
            IntegrationScope::Key {
                org,
                team,
                key: ApiKeyId::new(Ulid::new()),
            },
        ),
    ]
}

fn factory() -> EgressFactory {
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

fn secrets_of(pairs: &[(&str, &str)]) -> BTreeMap<String, SecretValue> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
        .collect()
}

fn resolved(scope: IntegrationScope, config: &Value, secrets: &[(&str, &str)]) -> ResolvedConfig {
    ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::GenericApi,
        scope,
        config: config.clone(),
        secrets: secrets_of(secrets),
    }
}

/// The egress is the platform's own (loopback allowed) whatever scope the configuration claims,
/// so the driver's own rules are what the tests observe.
struct Setup {
    cfg: ResolvedConfig,
    egress: Arc<dyn Egress>,
    driver: GenericApiDriver,
}

impl Setup {
    fn new(config: &Value, scope: IntegrationScope, secrets: &[(&str, &str)]) -> Self {
        let endpoint = Url::parse(config["endpoint"].as_str().unwrap()).unwrap();
        Self {
            cfg: resolved(scope, config, secrets),
            egress: factory()
                .egress_for(&IntegrationScope::Global, &endpoint, None)
                .unwrap(),
            driver: GenericApiDriver::new(&DriverDeps::default()),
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
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
    batch: &[IntegrationEvent],
) -> Result<(), DeliveryError> {
    let setup = Setup::new(config, scope, secrets);
    let cx = setup.cx();
    bounded(setup.driver.send(&cx, batch)).await
}

async fn validate(
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
) -> Result<(), ConfigError> {
    let setup = Setup::new(config, scope, secrets);
    let cx = setup.cx();
    bounded(setup.driver.validate(&cx)).await
}

fn config_of(dest: &FakeDestination, format: &str) -> Value {
    json!({ "endpoint": dest.endpoint(), "log_format": format })
}

fn header<'a>(request: &'a Received, name: &str) -> Option<&'a str> {
    request
        .headers
        .get(name)
        .and_then(|value| value.to_str().ok())
}

fn lines(request: &Received) -> Vec<Value> {
    String::from_utf8(request.body.to_vec())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn json_array_ndjson_single_formats() {
    let batch = usage_batch(3);
    let ids: Vec<String> = batch.iter().map(id_of).collect();

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &config_of(&dest, "json_array"),
        IntegrationScope::Global,
        &[],
        &batch,
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(
        header(&received[0], "content-type"),
        Some("application/json")
    );
    assert_eq!(received[0].method, http::Method::POST);
    let array: Vec<Value> = serde_json::from_slice(&received[0].body).unwrap();
    let got: Vec<&str> = array
        .iter()
        .map(|e| e["event_id"].as_str().unwrap())
        .collect();
    assert_eq!(got, ids);
    assert!(array.iter().all(|e| e["schema_version"] == 1));

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &config_of(&dest, "ndjson"),
        IntegrationScope::Global,
        &[],
        &batch,
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(
        header(&received[0], "content-type"),
        Some("application/x-ndjson")
    );
    assert!(received[0].body.ends_with(b"\n"));
    let got: Vec<String> = lines(&received[0])
        .iter()
        .map(|e| e["event_id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(got, ids);

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &config_of(&dest, "single"),
        IntegrationScope::Global,
        &[],
        &batch,
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 3);
    for (request, id) in received.iter().zip(&ids) {
        assert_eq!(header(request, "content-type"), Some("application/json"));
        let one: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(one["event_id"], id.as_str());
    }

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &json!({ "endpoint": dest.endpoint() }),
        IntegrationScope::Global,
        &[],
        &batch,
    )
    .await
    .unwrap();
    let array: Vec<Value> = serde_json::from_slice(&dest.received()[0].body).unwrap();
    assert_eq!(array.len(), 3, "json_array is the default format");
}

#[tokio::test]
async fn event_kinds_filter_applies_before_send() {
    let batch = vec![
        event(EventKind::Usage, 1),
        event(EventKind::UsageFailed, 2),
        event(EventKind::Usage, 3),
        event(EventKind::Ops, 4),
        event(EventKind::AdminAudit, 5),
    ];
    let sent = |dest: &FakeDestination| -> Vec<String> {
        dest.received()
            .iter()
            .flat_map(|request| {
                serde_json::from_slice::<Vec<Value>>(&request.body).unwrap_or_default()
            })
            .map(|e| e["event_id"].as_str().unwrap().to_owned())
            .collect()
    };

    let dest = FakeDestination::start().await.unwrap();
    let only_usage = json!({ "endpoint": dest.endpoint(), "event_kinds": ["usage"] });
    deliver(&only_usage, IntegrationScope::Global, &[], &batch)
        .await
        .unwrap();
    assert_eq!(sent(&dest), vec![id_of(&batch[0]), id_of(&batch[2])]);

    let dest = FakeDestination::start().await.unwrap();
    let both = json!({ "endpoint": dest.endpoint(), "event_kinds": ["usage", "usage_failed"] });
    deliver(&both, IntegrationScope::Global, &[], &batch)
        .await
        .unwrap();
    assert_eq!(
        sent(&dest),
        vec![id_of(&batch[0]), id_of(&batch[1]), id_of(&batch[2])]
    );

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &json!({ "endpoint": dest.endpoint() }),
        IntegrationScope::Global,
        &[],
        &batch,
    )
    .await
    .unwrap();
    assert_eq!(
        sent(&dest),
        vec![id_of(&batch[0]), id_of(&batch[1]), id_of(&batch[2])],
        "kinds the driver does not consume never leave, whatever the filter says"
    );

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &only_usage_failed(&dest),
        IntegrationScope::Global,
        &[],
        &[event(EventKind::Usage, 9)],
    )
    .await
    .unwrap();
    assert!(
        dest.received().is_empty(),
        "a batch the filter empties sends nothing"
    );

    for refused in [
        json!([]),
        json!(["ops"]),
        json!(["admin_audit"]),
        json!(["nonsense"]),
        json!(["usage", "ops"]),
        json!("usage"),
    ] {
        let config = json!({ "endpoint": dest.endpoint(), "event_kinds": refused });
        assert!(
            matches!(
                validate(&config, IntegrationScope::Global, &[]).await,
                Err(ConfigError::InvalidField { .. })
            ),
            "{refused}"
        );
    }
}

fn only_usage_failed(dest: &FakeDestination) -> Value {
    json!({ "endpoint": dest.endpoint(), "event_kinds": ["usage_failed"] })
}

#[tokio::test]
async fn idempotency_headers_are_present_on_every_format() {
    let batch = usage_batch(3);
    for format in FORMATS {
        let dest = FakeDestination::start().await.unwrap();
        let config = config_of(&dest, format);
        deliver(&config, IntegrationScope::Global, &[], &batch)
            .await
            .unwrap();
        deliver(&config, IntegrationScope::Global, &[], &batch)
            .await
            .unwrap();
        let received = dest.received();
        let expected: Vec<String> = if format == "single" {
            batch.iter().chain(&batch).map(id_of).collect()
        } else {
            vec![id_of(&batch[0]); 2]
        };
        assert_eq!(received.len(), expected.len(), "{format}");
        for (request, id) in received.iter().zip(&expected) {
            assert_eq!(
                header(request, "idempotency-key"),
                Some(id.as_str()),
                "{format}"
            );
            assert_eq!(
                header(request, "x-litellm-event-id"),
                Some(id.as_str()),
                "{format}"
            );
        }
    }
}

#[tokio::test]
async fn signature_header_verifies_with_the_receivers_function_and_rejects_stale() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::RequireSignature(SignatureRule::Hmac {
        secrets: vec!["current-secret".to_owned(), "next-secret".to_owned()],
        tolerance_s: 300,
    }));
    let config = json!({
        "endpoint": dest.endpoint(),
        "signing": { "secret_ref": "signing_secret", "secret_next_ref": "signing_secret_next" },
    });
    let secrets = [
        ("signing_secret", "current-secret"),
        ("signing_secret_next", "next-secret"),
    ];
    deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(2))
        .await
        .unwrap();
    let received = dest.received();
    assert_eq!((received.len(), received[0].status), (1, 200));
    let request = &received[0];
    let values: Vec<&str> = request
        .headers
        .get_all(SIGNATURE)
        .iter()
        .map(|value| value.to_str().unwrap())
        .collect();
    assert_eq!(values.len(), 2, "one value per live secret");
    let now = Timestamp::now().as_second();
    for secret in ["current-secret", "next-secret"] {
        let matching = values
            .iter()
            .find(|value| {
                verify_signature(secret.as_bytes(), value, &request.body, now, 300).is_ok()
            })
            .unwrap_or_else(|| panic!("no header verifies with {secret}"));
        assert_eq!(
            verify_signature(secret.as_bytes(), matching, &request.body, now + 3_600, 300),
            Err(WebhookSigError::Stale)
        );
        assert_eq!(
            verify_signature(secret.as_bytes(), matching, b"tampered", now, 300),
            Err(WebhookSigError::Mismatch)
        );
    }

    dest.set(Behavior::RequireSignature(SignatureRule::Hmac {
        secrets: vec!["current-secret".to_owned()],
        tolerance_s: 300,
    }));
    let only_current = json!({
        "endpoint": dest.endpoint(),
        "signing": { "secret_ref": "signing_secret" },
    });
    deliver(
        &only_current,
        IntegrationScope::Global,
        &secrets,
        &usage_batch(1),
    )
    .await
    .unwrap();
    let last = dest.received().pop().unwrap();
    assert_eq!(last.headers.get_all(SIGNATURE).iter().count(), 1);

    dest.set(Behavior::RequireSignature(SignatureRule::Hmac {
        secrets: vec!["a-secret-the-sender-does-not-hold".to_owned()],
        tolerance_s: 300,
    }));
    assert_eq!(
        deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_unauthorized"
        })
    );

    let before = dest.received().len();
    assert_eq!(
        deliver(
            &config,
            IntegrationScope::Global,
            &[("signing_secret", "current-secret")],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "missing_secret"
        })
    );
    assert_eq!(
        deliver(
            &config,
            IntegrationScope::Global,
            &[
                ("signing_secret", ""),
                ("signing_secret_next", "next-secret")
            ],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "signing_failed"
        })
    );
    assert_eq!(
        dest.received().len(),
        before,
        "a body is never sent unsigned when signing is configured"
    );

    let unsigned = FakeDestination::start().await.unwrap();
    deliver(
        &json!({ "endpoint": unsigned.endpoint() }),
        IntegrationScope::Global,
        &secrets,
        &usage_batch(1),
    )
    .await
    .unwrap();
    assert!(unsigned.received()[0].headers.get(SIGNATURE).is_none());
}

#[tokio::test]
async fn webhook_signature_header_has_no_space_after_comma() {
    let t = 1_800_000_000_i64;
    let header = signature_header(b"receiver-secret", t, b"{}").unwrap();
    let (stamp, tag) = header.split_once(',').unwrap();
    assert_eq!(stamp, format!("t={t}"));
    assert!(tag.starts_with("v1="));
    assert_eq!(tag.len(), 3 + 64);
    assert!(!header.contains(' '));
    let spaced = header.replace(',', ", ");
    for form in [&header, &spaced] {
        assert_eq!(
            verify_signature(b"receiver-secret", form, b"{}", t, 300),
            Ok(())
        );
    }

    let dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": dest.endpoint(),
        "signing": { "secret_ref": "signing_secret" },
    });
    deliver(
        &config,
        IntegrationScope::Global,
        &[("signing_secret", "receiver-secret")],
        &usage_batch(1),
    )
    .await
    .unwrap();
    let sent = dest.received();
    let value = header_of(&sent[0]);
    assert!(!value.contains(' '), "{value}");
    assert!(value.starts_with("t=") && value.contains(",v1="), "{value}");
}

fn header_of(request: &Received) -> &str {
    header(request, SIGNATURE).unwrap()
}

#[tokio::test]
async fn template_variables_only_from_secrets_never_env() {
    let home = std::env::var("HOME").unwrap();
    assert!(!home.is_empty());
    let dest = FakeDestination::start().await.unwrap();

    for refused in [
        "{{environment_variables.HOME}}",
        "{{env.HOME}}",
        "{{ secrets.api_key }}",
        "{{secrets.}}",
        "{{secrets.api key}}",
        "{{secrets.api_key",
        "{{HOME}}",
        "Bearer {{environment_variables.HOME}}",
    ] {
        for (scope, endpoint) in [
            (IntegrationScope::Global, dest.endpoint()),
            (
                tenant_scopes()[0].1,
                "https://logs.example.org/in".to_owned(),
            ),
        ] {
            let config = json!({ "endpoint": endpoint, "headers": { "X-Token": refused } });
            assert!(
                matches!(
                    GenericApiConfig::parse(&config, &scope),
                    Err(ConfigError::InvalidField { .. })
                ),
                "{refused}"
            );
            assert!(
                matches!(
                    validate(&config, scope, &[("api_key", "k")]).await,
                    Err(ConfigError::InvalidField { .. })
                ),
                "{refused}"
            );
            assert_eq!(
                deliver(&config, scope, &[("api_key", "k")], &usage_batch(1)).await,
                Err(DeliveryError::PermanentBatch {
                    reason: "config_invalid"
                }),
                "{refused}"
            );
        }
    }
    assert!(dest.received().is_empty());

    let by_name =
        json!({ "endpoint": dest.endpoint(), "headers": { "X-Home": "{{secrets.HOME}}" } });
    assert_eq!(
        validate(&by_name, IntegrationScope::Global, &[("api_key", "k")]).await,
        Err(ConfigError::MissingSecret {
            name: "HOME".to_owned()
        }),
        "a secret named like an environment variable is looked up in the credential only"
    );
    assert_eq!(
        deliver(
            &by_name,
            IntegrationScope::Global,
            &[("api_key", "k")],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "missing_secret"
        })
    );
    assert!(dest.received().is_empty());

    let config = json!({
        "endpoint": dest.endpoint(),
        "headers": {
            "Authorization": "Bearer {{secrets.api_key}}",
            "X-Literal": "${HOME}",
            "X-Plain": "static",
        },
    });
    deliver(
        &config,
        IntegrationScope::Global,
        &[("api_key", "sk-live-1234")],
        &usage_batch(1),
    )
    .await
    .unwrap();
    let sent = dest.received();
    let request = &sent[0];
    assert_eq!(
        header(request, "authorization"),
        Some("Bearer sk-live-1234")
    );
    assert_eq!(header(request, "x-literal"), Some("${HOME}"));
    assert_eq!(header(request, "x-plain"), Some("static"));
    let everything = format!("{:?}{:?}", request.headers, request.body);
    assert!(
        !everything.contains(&home),
        "an environment value reached the request"
    );
}

#[tokio::test]
async fn framework_owned_headers_cannot_be_set_by_a_tenant() {
    let dest = FakeDestination::start().await.unwrap();
    for name in [
        "Content-Type",
        "content-length",
        "Host",
        "Transfer-Encoding",
        "Connection",
        "Upgrade",
        "TE",
        "Expect",
        "Idempotency-Key",
        "X-LiteLLM-Signature",
        "x-litellm-event-id",
        "X-LiteLLM-Anything",
        "Proxy-Authorization",
        "not a header",
        "",
    ] {
        let config = json!({ "endpoint": dest.endpoint(), "headers": { name: "v" } });
        assert!(
            matches!(
                GenericApiConfig::parse(&config, &IntegrationScope::Global),
                Err(ConfigError::InvalidField { .. })
            ),
            "{name:?}"
        );
    }
    let twice = json!({
        "endpoint": dest.endpoint(),
        "headers": { "X-Key": "a", "x-key": "b" },
    });
    assert!(matches!(
        GenericApiConfig::parse(&twice, &IntegrationScope::Global),
        Err(ConfigError::InvalidField { .. })
    ));
    let newline = json!({
        "endpoint": dest.endpoint(),
        "headers": { "X-Token": "{{secrets.api_key}}" },
    });
    assert_eq!(
        deliver(
            &newline,
            IntegrationScope::Global,
            &[("api_key", "line\r\nX-Injected: 1")],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "header_value_invalid"
        })
    );
    assert!(dest.received().is_empty());
}

#[test]
fn placeholder_headers_pass_the_inline_secret_check_and_literals_do_not() {
    let placeholders = [
        "{{secrets.api_key}}",
        "Bearer {{secrets.api_key}}",
        "bearer {{secrets.api_key}}",
        "Basic {{secrets.token}}",
    ];
    for value in placeholders {
        let config = json!({ "headers": { "Authorization": value, "X-Api-Key": value } });
        assert_eq!(inline_secret_path(&config), None, "{value}");
    }
    for value in [
        "Bearer sk-live-1234",
        "sk-live-1234",
        "sk-live-1234{{secrets.api_key}}",
        "{{secrets.api_key}} trailing-secret",
        "Bearer {{secrets.a}}:literal",
        "{{environment_variables.KEY}}",
        "{{secrets.api_key",
        "",
    ] {
        let config = json!({ "headers": { "Authorization": value } });
        assert_eq!(
            inline_secret_path(&config),
            Some("headers.Authorization".to_owned()),
            "{value:?}"
        );
    }
}

#[test]
fn preset_import_creates_a_named_template_with_secret_placeholders() {
    let names = presets::names().unwrap();
    assert_eq!(
        names,
        [
            "sample_callback",
            "rubrik",
            "sumologic",
            "qualifire_eval",
            "ramp"
        ]
    );
    let schemas = ManifestSchemas::load().unwrap();
    for name in &names {
        let imported = presets::import(name).unwrap();
        assert_eq!(imported.name.as_str(), *name);
        assert_eq!(imported.config["template"], *name);
        schemas
            .check(IntegrationKind::GenericApi, &imported.config)
            .unwrap();
        assert_eq!(
            inline_secret_path(&imported.config),
            None,
            "{name}: a preset holds placeholders, never a secret"
        );
        let text = imported.config.to_string();
        assert!(!text.contains("environment_variables"), "{name}");
        let placeholders = text.matches("{{secrets.").count();
        assert_eq!(placeholders, imported.required_secrets.len(), "{name}");
        for secret in &imported.required_secrets {
            assert!(
                text.contains(&format!("{{{{secrets.{secret}}}}}")),
                "{name}"
            );
        }
        let mut config = imported.config.clone();
        if config.get("endpoint").is_none() {
            config["endpoint"] = json!("https://logs.example.org/ingest");
        }
        let parsed = GenericApiConfig::parse(&config, &tenant_scopes()[0].1).unwrap();
        assert_eq!(parsed.template.unwrap().as_str(), *name);
    }

    let by = |name: &str| presets::import(name).unwrap().config;
    assert_eq!(by("rubrik")["event_kinds"], json!(["usage"]));
    assert_eq!(by("sumologic")["log_format"], "ndjson");
    assert_eq!(
        by("sample_callback")["event_kinds"],
        json!(["usage", "usage_failed"])
    );
    assert_eq!(
        by("qualifire_eval")["headers"]["X-Qualifire-API-Key"],
        "{{secrets.api_key}}"
    );
    assert_eq!(
        by("ramp")["endpoint"],
        "https://api.ramp.com/developer/v1/ai-usage/litellm"
    );
    assert!(by("rubrik").get("endpoint").is_none());
    assert!(by("sumologic").get("headers").is_none());

    assert_eq!(
        presets::import("no_such_preset").unwrap_err(),
        PresetError::Unknown
    );
    assert_eq!(presets::import("").unwrap_err(), PresetError::Unknown);
    assert_eq!(presets::import("Ramp").unwrap_err(), PresetError::Unknown);
}

#[test]
fn a_stored_template_name_alone_resolves_to_the_presets_values() {
    let scope = tenant_scopes()[0].1;
    let ramp = GenericApiConfig::parse(&json!({ "template": "ramp" }), &scope).unwrap();
    assert_eq!(
        ramp.endpoint.as_str(),
        "https://api.ramp.com/developer/v1/ai-usage/litellm"
    );
    assert_eq!(
        ramp.event_kinds.iter().flatten().collect::<Vec<_>>(),
        [&EventKind::Usage]
    );
    assert_eq!(ramp.headers.len(), 1);
    assert_eq!(ramp.headers[0].0.as_str(), "authorization");

    let sumo = GenericApiConfig::parse(
        &json!({ "template": "sumologic", "endpoint": "https://collectors.example.org/h" }),
        &scope,
    )
    .unwrap();
    assert_eq!(sumo.log_format, LogFormat::Ndjson);

    let own = GenericApiConfig::parse(
        &json!({
            "template": "ramp",
            "endpoint": "https://other.example.org/in",
            "log_format": "single",
            "event_kinds": ["usage_failed"],
            "headers": { "Authorization": "Token {{secrets.mine}}", "X-Extra": "1" },
        }),
        &scope,
    )
    .unwrap();
    assert_eq!(own.endpoint.as_str(), "https://other.example.org/in");
    assert_eq!(own.log_format, LogFormat::Single);
    assert!(own.accepts(EventKind::UsageFailed) && !own.accepts(EventKind::Usage));
    assert_eq!(
        own.headers.len(),
        2,
        "an explicit header replaces the preset's, not adds"
    );

    assert_eq!(
        GenericApiConfig::parse(&json!({ "template": "rubrik" }), &scope).unwrap_err(),
        ConfigError::InvalidField {
            path: "endpoint".to_owned()
        },
        "a preset without a fixed endpoint needs one"
    );
    assert_eq!(
        GenericApiConfig::parse(
            &json!({ "template": "nope", "endpoint": "https://a.example.org/" }),
            &scope
        )
        .unwrap_err(),
        ConfigError::InvalidField {
            path: "template".to_owned()
        }
    );
}

#[tokio::test]
async fn https_required_unless_platform_admin_global() {
    let dest = FakeDestination::start().await.unwrap();
    let batch = usage_batch(2);
    for format in FORMATS {
        let config = config_of(&dest, format);
        for (label, scope) in tenant_scopes() {
            assert_eq!(
                GenericApiConfig::parse(&config, &scope).unwrap_err(),
                ConfigError::UrlRefused,
                "{label} {format}"
            );
            assert_eq!(
                validate(&config, scope, &[]).await,
                Err(ConfigError::UrlRefused),
                "{label} {format}"
            );
            assert_eq!(
                deliver(&config, scope, &[], &batch).await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{label} {format}"
            );
        }
    }
    assert!(
        dest.received().is_empty(),
        "nothing is sent over plain http for a tenant"
    );

    let config = config_of(&dest, "json_array");
    assert_eq!(
        validate(&config, IntegrationScope::Global, &[]).await,
        Ok(())
    );
    deliver(&config, IntegrationScope::Global, &[], &batch)
        .await
        .unwrap();
    assert_eq!(dest.received().len(), 1);

    for scheme in [
        "ftp://logs.example.org/x",
        "file:///etc/passwd",
        "ws://logs.example.org/x",
    ] {
        let config = json!({ "endpoint": scheme });
        for scope in std::iter::once(IntegrationScope::Global).chain(tenant_scopes().map(|s| s.1)) {
            assert_eq!(
                GenericApiConfig::parse(&config, &scope).unwrap_err(),
                ConfigError::UrlRefused,
                "{scheme}"
            );
        }
    }
    for (label, scope) in tenant_scopes() {
        let secure = json!({ "endpoint": "https://logs.example.org/ingest" });
        assert!(GenericApiConfig::parse(&secure, &scope).is_ok(), "{label}");
    }
    for garbage in [json!({ "endpoint": "not a url" }), json!({ "endpoint": 5 })] {
        assert!(GenericApiConfig::parse(&garbage, &IntegrationScope::Global).is_err());
    }
}

#[tokio::test]
async fn response_body_never_affects_request_outcome() {
    let dest = FakeDestination::start().await.unwrap();
    let bodies: Vec<Vec<u8>> = vec![
        Vec::new(),
        br#"{"index":1}"#.to_vec(),
        br#"{"index":0,"status":"accepted"}"#.to_vec(),
        br#"{"retry":true,"error":"nope"}"#.to_vec(),
        vec![b'x'; 200_000],
        vec![0xff, 0xfe, 0x00],
    ];
    let expected = [
        (200, Ok(())),
        (202, Ok(())),
        (
            302,
            Err(DeliveryError::PermanentBatch {
                reason: "redirect_refused",
            }),
        ),
        (400, Err(DeliveryError::PermanentEvent { index: None })),
        (
            401,
            Err(DeliveryError::PermanentBatch {
                reason: "destination_unauthorized",
            }),
        ),
        (
            403,
            Err(DeliveryError::PermanentBatch {
                reason: "destination_unauthorized",
            }),
        ),
        (
            404,
            Err(DeliveryError::PermanentBatch {
                reason: "destination_not_found",
            }),
        ),
        (413, Err(DeliveryError::PermanentEvent { index: None })),
        (422, Err(DeliveryError::PermanentEvent { index: None })),
        (429, Err(DeliveryError::Retryable { retry_after: None })),
        (500, Err(DeliveryError::Retryable { retry_after: None })),
        (503, Err(DeliveryError::Retryable { retry_after: None })),
    ];
    for format in ["json_array", "ndjson"] {
        let config = config_of(&dest, format);
        for (status, want) in &expected {
            for body in &bodies {
                dest.set(Behavior::Reply(*status, body.clone()));
                let got = deliver(&config, IntegrationScope::Global, &[], &usage_batch(3)).await;
                assert_eq!(&got, want, "{format} {status} body of {} bytes", body.len());
            }
        }
    }

    dest.set(Behavior::StatusRetryAfter(429, "7".to_owned()));
    assert_eq!(
        deliver(
            &config_of(&dest, "json_array"),
            IntegrationScope::Global,
            &[],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::Retryable {
            retry_after: Some(Duration::from_secs(7))
        })
    );
}

#[tokio::test]
async fn a_single_request_rejection_names_the_event_by_position_not_by_body() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![
        Behavior::Ok,
        Behavior::Reply(400, br#"{"index":7}"#.to_vec()),
    ]));
    let batch = usage_batch(4);
    assert_eq!(
        deliver(
            &config_of(&dest, "single"),
            IntegrationScope::Global,
            &[],
            &batch
        )
        .await,
        Err(DeliveryError::PermanentEvent { index: Some(1) })
    );
    assert_eq!(
        dest.received().len(),
        2,
        "the batch stops at the rejected event"
    );

    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![Behavior::Ok, Behavior::Status(503)]));
    assert_eq!(
        deliver(
            &config_of(&dest, "single"),
            IntegrationScope::Global,
            &[],
            &batch
        )
        .await,
        Err(DeliveryError::Retryable { retry_after: None })
    );

    let mixed = vec![
        event(EventKind::Ops, 1),
        event(EventKind::Usage, 2),
        event(EventKind::Usage, 3),
    ];
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![Behavior::Ok, Behavior::Status(400)]));
    assert_eq!(
        deliver(
            &config_of(&dest, "single"),
            IntegrationScope::Global,
            &[],
            &mixed
        )
        .await,
        Err(DeliveryError::PermanentEvent { index: Some(2) }),
        "the position counts in the batch the framework sent, not in the filtered one"
    );
}

#[tokio::test]
async fn secrets_never_reach_debug_output_or_errors() {
    let secret = "sk-very-secret-value-0001";
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Status(401));
    let config = json!({
        "endpoint": dest.endpoint(),
        "headers": { "Authorization": "Bearer {{secrets.api_key}}" },
        "signing": { "secret_ref": "signing_secret" },
    });
    let secrets = [("api_key", secret), ("signing_secret", "whsec-very-secret")];
    let error = deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(1))
        .await
        .unwrap_err();
    for text in [format!("{error:?}"), error.to_string()] {
        assert!(!text.contains(secret) && !text.contains("whsec"), "{text}");
    }

    let cfg = resolved(IntegrationScope::Global, &config, &secrets);
    let parsed = GenericApiConfig::parse(&config, &IntegrationScope::Global).unwrap();
    let rendered = parsed.rendered_headers(&cfg.secrets).unwrap();
    for text in [
        format!("{cfg:?}"),
        format!("{parsed:?}"),
        format!("{rendered:?}"),
    ] {
        assert!(!text.contains(secret) && !text.contains("whsec"), "{text}");
    }
}

#[test]
fn unknown_configuration_is_refused_by_name() {
    let scope = IntegrationScope::Global;
    let base = || json!({ "endpoint": "https://logs.example.org/in" });
    let with = |key: &str, value: Value| {
        let mut config = base();
        config[key] = value;
        config
    };
    let refused = [
        ("extra", with("extra", json!(1))),
        ("headers", with("headers", json!({ "X-A": 1 }))),
        ("headers", with("headers", json!(["X-A"]))),
        ("log_format", with("log_format", json!("csv"))),
        ("log_format", with("log_format", json!("JSON_ARRAY"))),
        ("template", with("template", json!("custom"))),
        ("template", with("template", json!(3))),
        (
            "signing.secret_ref",
            with("signing", json!({ "secret_ref": "a b" })),
        ),
        (
            "signing.secret_ref",
            with("signing", json!({ "secret_ref": "" })),
        ),
        (
            "signing.secret_next_ref",
            with(
                "signing",
                json!({ "secret_ref": "a", "secret_next_ref": "a" }),
            ),
        ),
        (
            "signing.secret_next_ref",
            with(
                "signing",
                json!({ "secret_ref": "a", "secret_next_ref": "b-c" }),
            ),
        ),
    ];
    for (label, config) in refused {
        let error = GenericApiConfig::parse(&config, &scope).unwrap_err();
        assert!(
            matches!(error, ConfigError::InvalidField { .. }),
            "{label}: {error:?}"
        );
    }
    assert!(matches!(
        GenericApiConfig::parse(
            &json!({ "endpoint": "https://a.example.org/", "signing": { "secret_ref": "a", "extra": 1 } }),
            &scope
        ),
        Err(ConfigError::InvalidField { .. })
    ));
    assert!(matches!(
        GenericApiConfig::parse(&json!("https://a.example.org/"), &scope),
        Err(ConfigError::InvalidField { .. })
    ));
    assert_eq!(
        GenericApiConfig::parse(&json!({}), &scope).unwrap_err(),
        ConfigError::InvalidField {
            path: "endpoint".to_owned()
        }
    );
}

#[test]
fn the_manifest_schema_and_the_driver_agree() {
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(
            workspace_root().join("crates/infra-integrations-core/schemas/generic_api.schema.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let properties = &schema["properties"];
    let consumed: Vec<&str> = CONSUMED.iter().map(EventKind::as_str).collect();
    let listed = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        listed(&properties["event_kinds"]["items"]["enum"]),
        consumed
    );
    assert_eq!(
        listed(&properties["template"]["enum"]),
        presets::names().unwrap()
    );
    assert_eq!(
        listed(&properties["log_format"]["enum"]),
        [LogFormat::JsonArray, LogFormat::Ndjson, LogFormat::Single].map(LogFormat::as_str)
    );
    let mut declared: Vec<&str> = properties
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    declared.sort_unstable();
    assert_eq!(
        declared,
        [
            "endpoint",
            "event_kinds",
            "headers",
            "log_format",
            "signing",
            "template"
        ]
    );

    let manifest = std::fs::read_to_string(
        workspace_root().join("crates/infra-integrations-core/manifest.toml"),
    )
    .unwrap();
    let manifest = ::xtask::gen_integrations::parse_integration_manifest(&manifest).unwrap();
    let entry = manifest
        .integration
        .iter()
        .find(|entry| entry.id == "generic_api")
        .unwrap();
    let batch = entry.batch.as_ref().unwrap();
    assert_eq!(
        (
            batch.max_events,
            batch.max_bytes.as_str(),
            batch.max_linger.as_str()
        ),
        (512, "4MiB", "5s")
    );
    let policy = GenericApiDriver::new(&DriverDeps::default()).batch_policy();
    assert_eq!(
        (policy.max_events, policy.max_bytes, policy.max_linger),
        (512, 4 * 1024 * 1024, Duration::from_secs(5))
    );
    assert_eq!(entry.consumes, consumed);

    let mut presets_named: Vec<&str> = entry
        .legacy_names
        .iter()
        .map(String::as_str)
        .filter(|name| !["generic_api", "custom_callback_api"].contains(name))
        .collect();
    presets_named.sort_unstable();
    let mut built_in = presets::names().unwrap();
    built_in.sort_unstable();
    assert_eq!(presets_named, built_in);
    for name in entry.legacy_names.iter() {
        assert_eq!(
            legacy_target(name),
            Some(LegacyTarget::Driver(IntegrationKind::GenericApi)),
            "{name}"
        );
    }
}

#[test]
fn the_generated_registry_builds_every_registered_driver() {
    let deps = DriverDeps::default();
    let driver = registry_gen::build_driver(IntegrationKind::GenericApi, &deps).unwrap();
    assert_eq!(driver.kind(), IntegrationKind::GenericApi);
    assert_eq!(
        registry_gen::build_driver(IntegrationKind::Otel, &deps)
            .unwrap()
            .kind(),
        IntegrationKind::Otel
    );
    let manifest = std::fs::read_to_string(
        workspace_root().join("crates/infra-integrations-core/manifest.toml"),
    )
    .unwrap();
    let manifest = ::xtask::gen_integrations::parse_integration_manifest(&manifest).unwrap();
    for kind in IntegrationKind::ALL {
        let built = registry_gen::build_driver(kind, &deps);
        let driven = manifest
            .integration
            .iter()
            .any(|entry| entry.id == kind.id() && entry.driver.is_some());
        let scheduled = manifest.integration.iter().any(|entry| {
            entry.id == kind.id()
                && entry.delivery == ::xtask::gen_integrations::Delivery::Scheduled
        });
        let exporting = registry_gen::build_export_driver(kind, &deps);
        assert_eq!(built.is_some(), driven && !scheduled, "{kind:?}");
        assert_eq!(exporting.is_some(), driven && scheduled, "{kind:?}");
        if let Some(driver) = built {
            assert_eq!(driver.kind(), kind, "{kind:?}");
        }
        if let Some(driver) = exporting {
            assert_eq!(driver.kind(), kind, "{kind:?}");
        }
    }
}
