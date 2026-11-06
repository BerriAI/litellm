use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::ids::{GuardrailId, IntegrationId};
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use litellm_ports::alerting::Mail;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::guardrail::{ModeSet, ResolvedGuardrail};
use litellm_ports::integration::ResolvedConfig;
use litellm_ports::telemetry::{DeliveryOutcome, NoopServiceMetrics, ServiceMetrics};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

const SECRET_PLAINTEXT: &str = "s3cr3t-plaintext-value";

fn secrets() -> BTreeMap<String, SecretValue> {
    BTreeMap::from([("api_token".to_owned(), SecretValue::new(SECRET_PLAINTEXT))])
}

#[test]
fn resolved_config_debug_hides_secret_values() {
    let cfg = ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::GenericApi,
        scope: IntegrationScope::Global,
        config: serde_json::json!({ "endpoint": "https://example.invalid/hook" }),
        secrets: secrets(),
    };
    let rendered = format!("{cfg:?}");
    assert!(!rendered.contains(SECRET_PLAINTEXT), "{rendered}");
    assert!(rendered.contains("api_token"), "{rendered}");
}

#[test]
fn resolved_guardrail_debug_hides_secret_values() {
    let cfg = ResolvedGuardrail {
        id: GuardrailId::new(Ulid::new()),
        driver: "example".to_owned(),
        config: serde_json::Value::Null,
        secrets: secrets(),
    };
    let rendered = format!("{cfg:?}");
    assert!(!rendered.contains(SECRET_PLAINTEXT), "{rendered}");
    assert!(rendered.contains("api_token"), "{rendered}");
}

#[test]
fn egress_error_display_carries_no_url() {
    for error in [
        EgressError::Policy,
        EgressError::Connect,
        EgressError::Timeout,
        EgressError::TooLarge,
        EgressError::Tls,
    ] {
        let shown = error.to_string();
        assert!(!shown.contains("://"), "{shown}");
        assert!(!shown.is_empty());
    }
}

#[test]
fn mail_debug_omits_the_body() {
    let mail = Mail {
        to: vec!["ops@example.invalid".to_owned()],
        subject: "invitation".to_owned(),
        body: "https://example.invalid/accept?token=abc123".to_owned(),
    };
    let rendered = format!("{mail:?}");
    assert!(!rendered.contains("abc123"), "{rendered}");
    assert!(rendered.contains("invitation"), "{rendered}");
}

#[test]
fn mode_set_contains_exactly_the_modes_it_was_built_from() {
    let listed = [
        Mode::PreCall,
        Mode::LoggingOnly,
        Mode::RealtimeInputTranscription,
    ];
    let set = ModeSet::of(&listed);
    for mode in Mode::ALL {
        assert_eq!(set.contains(mode), listed.contains(&mode), "{mode:?}");
    }
    assert!(Mode::ALL.iter().all(|m| !ModeSet::default().contains(*m)));
}

struct RefusingEgress;

impl Egress for RefusingEgress {
    fn send<'a>(
        &'a self,
        _req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async { Err(EgressError::Policy) })
    }
}

#[tokio::test]
async fn egress_is_usable_as_a_trait_object() {
    let egress: Arc<dyn Egress> = Arc::new(RefusingEgress);
    let req = http::Request::new(Bytes::new());
    assert_eq!(egress.send(req).await, Err(EgressError::Policy));
}

#[test]
fn noop_service_metrics_accepts_samples_through_the_trait_object() {
    let metrics: Arc<dyn ServiceMetrics> = Arc::new(NoopServiceMetrics);
    metrics.integration_delivery("generic_api", DeliveryOutcome::Delivered);
    metrics.outbox_depth(7);
}
