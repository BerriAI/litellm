use std::collections::BTreeSet;
use std::time::Duration;

use litellm_domain::ids::OrgId;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::{Metrics, RequestLabels, RequestOutcome, RoutingEvent, StatusClass};
use rust_decimal::Decimal;
use ulid::Ulid;

fn labels(org: Option<OrgId>) -> RequestLabels {
    RequestLabels {
        org,
        model_group: "gpt-4o".to_owned(),
        provider: "openai".to_owned(),
        protocol: Protocol::Chat,
    }
}

fn outcome(status_class: StatusClass) -> RequestOutcome {
    RequestOutcome {
        status_class,
        e2e: Duration::from_millis(5),
        upstream: None,
        ttft: None,
        overhead: Duration::ZERO,
        tokens_in: 1,
        tokens_out: 2,
        cost: Decimal::ZERO,
    }
}

#[test]
fn request_counter_increments() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::Success));
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(
        text.contains(
            r#"litellm_requests_total{model_group="gpt-4o",protocol="chat",provider="openai",status_class="2xx"} 2"#
        ),
        "{text}"
    );
    assert!(!text.contains("litellm_request_failures_total{"), "{text}");
}

#[test]
fn failures_count_only_error_classes() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.request(&labels(None), &outcome(StatusClass::ServerError));
    registry.request(&labels(None), &outcome(StatusClass::ClientError));
    registry.request(&labels(None), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(text.contains(r#"litellm_request_failures_total{model_group="gpt-4o",protocol="chat",provider="openai",status_class="5xx"} 1"#), "{text}");
    assert!(text.contains(r#"litellm_request_failures_total{model_group="gpt-4o",protocol="chat",provider="openai",status_class="4xx"} 1"#), "{text}");
    assert!(!text.contains(r#"litellm_request_failures_total{model_group="gpt-4o",protocol="chat",provider="openai",status_class="2xx"}"#), "{text}");
}

#[test]
fn private_resources_fold_unless_the_org_is_whitelisted() {
    let listed = OrgId::new(Ulid::new());
    let other = OrgId::new(Ulid::new());
    let registry = MetricsRegistry::new(BTreeSet::from([listed])).unwrap();
    registry.request(&labels(Some(listed)), &outcome(StatusClass::Success));
    registry.request(&labels(Some(other)), &outcome(StatusClass::Success));
    let text = registry.render();
    assert!(
        text.contains(
            r#"model_group="gpt-4o",protocol="chat",provider="openai",status_class="2xx"} 1"#
        ),
        "{text}"
    );
    assert!(text.contains(r#"model_group="org_private",protocol="chat",provider="org_private",status_class="2xx"} 1"#), "{text}");
    assert!(!text.contains(&other.to_string()), "{text}");
}

#[test]
fn routing_bridge_control_and_cache_events_are_counted() {
    let registry = MetricsRegistry::new(BTreeSet::new()).unwrap();
    registry.routing(&labels(None), RoutingEvent::Fallback);
    registry.routing(&labels(None), RoutingEvent::ProvenanceInvalid);
    registry.bridge_lossy("b1", "top_k");
    registry.control_rejected("mock");
    registry.cache(&labels(None), true);
    registry.cache(&labels(None), false);
    let text = registry.render();
    assert!(text.contains(r#"litellm_routing_events_total{event="fallback",model_group="gpt-4o",protocol="chat",provider="openai"} 1"#), "{text}");
    assert!(text.contains(r#"event="provenance_invalid""#), "{text}");
    assert!(
        text.contains(r#"litellm_bridge_lossy_total{bridge="b1",field="top_k"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(r#"litellm_request_control_rejected_total{control="mock"} 1"#),
        "{text}"
    );
    assert!(text.contains(r#"litellm_cache_requests_total{model_group="gpt-4o",protocol="chat",provider="openai",result="hit"} 1"#), "{text}");
    assert!(text.contains(r#"result="miss"} 1"#), "{text}");
}
