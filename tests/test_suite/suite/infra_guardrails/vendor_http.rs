use std::sync::Arc;

use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_core::vendor_http::{
    MAX_RESPONSE_BYTES, VendorCall, classify_status, endpoint, secret_header_value,
};
use litellm_infra_guardrails_core::{DuplicateDriverName, StaticGuardrailRegistry};
use litellm_ports::egress::{Egress, EgressError, EgressProvider, GuardrailRegistry};
use litellm_test_suite::fake_guardrail_vendor::{
    Behavior, FakeGuardrailVendor, LoopbackEgressProvider, VendorEnvelopeDriver,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

const KEY: &str = "vk-test-0123456789";

async fn call(vendor: &FakeGuardrailVendor, body: &Value) -> Result<Value, DriverFailure> {
    let base = vendor.base().unwrap();
    let egress: Arc<dyn Egress> = LoopbackEgressProvider::new()
        .egress_for(&IntegrationScope::Global, &base, None)
        .unwrap();
    VendorCall::new(egress.as_ref(), &base)
        .header(
            axum::http::header::HeaderName::from_static("x-api-key"),
            secret_header_value(&SecretValue::new(KEY)).unwrap(),
        )
        .post_json("/check", body)
        .await
}

#[tokio::test]
async fn request_lands_on_base_plus_path_with_the_declared_headers() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({"action": "NONE"})));
    let answer = call(&vendor, &json!({"texts": ["a"]})).await.unwrap();
    assert_eq!(answer, json!({"action": "NONE"}));

    let received = vendor.requests();
    let base = vendor.base().unwrap();
    assert_eq!(
        received[0].path,
        format!("{}/check", base.path().trim_end_matches('/'))
    );
    assert_eq!(received[0].headers["x-api-key"], KEY);
    assert_eq!(received[0].headers["content-type"], "application/json");
    let sent: Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(sent, json!({"texts": ["a"]}));
}

#[test]
fn endpoint_never_leaves_the_base_origin() {
    let base = Url::parse("https://vendor.example/api/v1/").unwrap();
    assert_eq!(
        endpoint(&base, "/check").unwrap().as_str(),
        "https://vendor.example/api/v1/check"
    );
    assert_eq!(
        endpoint(&base, "a/b").unwrap().as_str(),
        "https://vendor.example/api/v1/a/b"
    );
    for hostile in [
        "//evil.example/x",
        "x?y=1",
        "x#frag",
        "../admin",
        "a/../../b",
    ] {
        assert_eq!(
            endpoint(&base, hostile),
            Err(DriverFailure::Error),
            "{hostile}"
        );
    }
}

#[test]
fn statuses_split_into_unreachable_and_error() {
    assert_eq!(classify_status(200), None);
    assert_eq!(classify_status(204), None);
    for status in [502, 503, 504] {
        assert_eq!(
            classify_status(status),
            Some(DriverFailure::Unreachable),
            "{status}"
        );
    }
    for status in [301, 400, 401, 403, 404, 429, 500, 501] {
        assert_eq!(
            classify_status(status),
            Some(DriverFailure::Error),
            "{status}"
        );
    }
}

#[test]
fn transport_trouble_is_unreachable_and_a_refusal_is_an_error() {
    for transport in [EgressError::Connect, EgressError::Timeout, EgressError::Tls] {
        assert_eq!(transport.driver_failure(), DriverFailure::Unreachable);
    }
    for refused in [EgressError::Policy, EgressError::TooLarge] {
        assert_eq!(refused.driver_failure(), DriverFailure::Error);
    }
}

#[tokio::test]
async fn a_dead_vendor_is_unreachable_and_a_policy_refusal_is_an_error() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let base = vendor.base().unwrap();
    drop(vendor);
    let egress = LoopbackEgressProvider::new()
        .egress_for(&IntegrationScope::Global, &base, None)
        .unwrap();
    let gone = VendorCall::new(egress.as_ref(), &base)
        .post_json("/check", &json!({}))
        .await;
    assert_eq!(gone, Err(DriverFailure::Unreachable));

    let public = Url::parse("http://10.0.0.5:1/api").unwrap();
    let refused = VendorCall::new(egress.as_ref(), &public)
        .post_json("/check", &json!({}))
        .await;
    assert_eq!(refused, Err(DriverFailure::Error));
}

#[tokio::test]
async fn bodies_over_one_mebibyte_and_broken_bodies_are_errors() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let oversized = format!(
        "{{\"action\":\"NONE\",\"pad\":\"{}\"}}",
        "x".repeat(MAX_RESPONSE_BYTES)
    );
    for (name, behavior) in [
        ("oversized", Behavior::Raw(oversized.into_bytes())),
        ("not json", Behavior::Raw(b"<html>".to_vec())),
        ("empty", Behavior::Raw(Vec::new())),
        ("truncated", Behavior::Truncated),
    ] {
        vendor.always(behavior);
        let answer = call(&vendor, &json!({})).await;
        assert!(answer.is_err(), "{name} must not be an answer: {answer:?}");
    }
}

#[test]
fn a_secret_header_value_is_sensitive_and_a_bad_one_is_an_error() {
    let value = secret_header_value(&SecretValue::new(KEY)).unwrap();
    assert!(value.is_sensitive());
    assert!(!format!("{value:?}").contains(KEY));
    assert_eq!(
        secret_header_value(&SecretValue::new("line\nbreak")),
        Err(DriverFailure::Error)
    );
}

#[test]
fn the_registry_resolves_every_registered_name_and_refuses_duplicates() {
    let registry = StaticGuardrailRegistry::new()
        .register(&["vendor", "vendor-alias"], Arc::new(VendorEnvelopeDriver))
        .unwrap();
    assert!(registry.driver("vendor").is_some());
    assert!(registry.driver("vendor-alias").is_some());
    assert!(registry.driver("other").is_none());

    let duplicate = registry.register(&["fresh", "vendor"], Arc::new(VendorEnvelopeDriver));
    assert_eq!(
        duplicate.err(),
        Some(DuplicateDriverName("vendor".to_owned()))
    );
}

#[tokio::test]
async fn a_request_body_cut_off_mid_way_is_recorded_as_an_error_not_as_an_empty_body() {
    use tokio::io::AsyncWriteExt;
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let base = vendor.base().unwrap();
    let addr = format!("{}:{}", base.host_str().unwrap(), base.port().unwrap());
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(b"POST /api/check HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"a\":")
        .await
        .unwrap();
    stream.shutdown().await.unwrap();
    drop(stream);
    let cut = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            if let Some(first) = vendor.requests().into_iter().next() {
                return first;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the vendor recorded the request");
    assert!(cut.body_error.is_some(), "{cut:?}");
    assert!(cut.body.is_empty());
    assert!(cut.json().is_err(), "a cut body is never read as JSON");

    vendor.always(Behavior::Json(json!({"action": "NONE"})));
    call(&vendor, &json!({"texts": ["whole"]})).await.unwrap();
    let whole = vendor.requests().into_iter().last().unwrap();
    assert!(whole.body_error.is_none());
    assert_eq!(whole.json().unwrap(), json!({"texts": ["whole"]}));
}
