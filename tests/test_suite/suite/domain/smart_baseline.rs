//! The baseline request capture and comparison scope (§8.24.7), worked from
//! `auto_router/baseline_request.py` and `autorouter_baseline_cache.py`.

use litellm_domain::smart_routing::baseline::{
    baseline_request, capture_parameters, digest, native_body_digest, scope, within_budget,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn nested(levels: usize) -> Value {
    (0..levels).fold(Value::Null, |inner, _| Value::Array(vec![inner]))
}

#[test]
fn capture_caps_4mib_32768_nodes_depth_32_are_enforced() {
    assert!(within_budget(&json!({"a": "b"})));
    // Bytes: ascii costs 6 per character plus 2, non-ascii 12 plus 2; the cap is 4 MiB.
    assert!(within_budget(&Value::String("x".repeat(699_050))));
    assert!(!within_budget(&Value::String("x".repeat(699_051))));
    assert!(within_budget(&Value::String("é".repeat(349_525))));
    assert!(!within_budget(&Value::String("é".repeat(349_526))));
    // Nodes: an array is one, and each item is two (the item and its separator): 1 + 2 * 16383
    // is 32767, 1 + 2 * 16384 is 32769.
    assert!(within_budget(&Value::Array(vec![Value::Null; 16_383])));
    assert!(!within_budget(&Value::Array(vec![Value::Null; 16_384])));
    // Depth: a leaf at level 32 is allowed, at 33 it is not.
    assert!(within_budget(&nested(32)));
    assert!(!within_budget(&nested(33)));
    // Object keys count as strings one level down.
    assert!(!within_budget(&json!({"k": nested(32)})));
    assert!(within_budget(&json!({"k": nested(31)})));
}

#[test]
fn capture_keeps_only_baseline_parameters_and_never_message_content() {
    let kwargs = object(json!({
        "model": "m", "messages": [{"role": "user", "content": "secret"}], "api_key": "k",
        "tools": [1], "temperature": 0.2, "service_tier": "auto",
        "extra_body": {"messages": [{"role": "user", "content": "x"}], "system": "s", "foo": 1}
    }));
    let captured = capture_parameters(&kwargs, true).unwrap();
    let mut keys: Vec<&str> = captured.keys().map(String::as_str).collect();
    keys.sort();
    assert_eq!(keys, ["extra_body", "service_tier", "temperature", "tools"]);
    // Inside extra_body the envelope keeps its messages, the baseline parameters, nothing else.
    let extra = captured["extra_body"].as_object().unwrap();
    let mut extra_keys: Vec<&str> = extra.keys().map(String::as_str).collect();
    extra_keys.sort();
    assert_eq!(extra_keys, ["messages", "system"]);
    assert!(
        capture_parameters(&kwargs, false)
            .unwrap()
            .get("extra_body")
            .is_none()
    );
    // Over budget: nothing is captured.
    let huge = object(json!({"system": "x".repeat(700_000)}));
    assert_eq!(capture_parameters(&huge, true), None);
}

#[test]
fn baseline_request_layers_the_call_the_deployment_and_the_caller() {
    let kwargs = object(json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": true,
        "temperature": 0.5, "extra_body": {"system": "dropped"}
    }));
    let deployment =
        object(json!({"temperature": 0.1, "top_k": 4, "tools": [{"n": "d"}], "model": "x"}));
    let caller = object(json!({"temperature": 0.9, "tools": [{"n": "c"}]}));
    let request = baseline_request(&kwargs, &caller, &deployment, true).unwrap();
    // The call's own non-baseline fields stay, the caller's parameters beat the deployment's, the
    // tool lists join with the deployment's first, and the deployment's `model` is not copied.
    assert_eq!(request["model"], json!("m"));
    assert_eq!(request["stream"], json!(true));
    assert_eq!(request["messages"], kwargs["messages"]);
    assert_eq!(request["temperature"], json!(0.9));
    assert_eq!(request["top_k"], json!(4));
    assert_eq!(request["tools"], json!([{"n": "d"}, {"n": "c"}]));
    assert!(request.get("extra_body").is_none());
    // Tools that are not both lists are not joined; the caller's value wins.
    let odd = object(json!({"tools": "none"}));
    assert_eq!(
        baseline_request(&kwargs, &odd, &deployment, true).unwrap()["tools"],
        json!("none")
    );
    // Without extra_body projection the caller's (else the deployment's) envelope is carried whole.
    let enveloped = object(json!({"extra_body": {"a": 1}}));
    assert_eq!(
        baseline_request(&kwargs, &enveloped, &deployment, false).unwrap()["extra_body"],
        json!({"a": 1})
    );
    // A deployment over budget has no baseline.
    let huge = object(json!({"system": "x".repeat(700_000)}));
    assert_eq!(baseline_request(&kwargs, &caller, &huge, true), None);
}

#[test]
fn observations_store_digests_and_counts_never_message_content() {
    let sha = |text: &str| hex::encode(Sha256::digest(text.as_bytes()));
    // Compact JSON with sorted keys, non-ASCII escaped.
    assert_eq!(
        digest(&json!({"b": [true, null], "a": 1})),
        sha(r#"{"a":1,"b":[true,null]}"#)
    );
    // Python `json.dumps` default (`ensure_ascii`): `\u00e9`, and a surrogate pair above the BMP.
    assert_eq!(digest(&json!("é")), sha(r#""\u00e9""#));
    assert_eq!(digest(&json!("😀")), sha(r#""\ud83d\ude00""#));
    assert_eq!(digest(&json!("a\"b\\c\n")), sha(r#""a\"b\\c\n""#));
    assert_eq!(digest(&json!("\u{8}\u{c}\u{1}")), sha(r#""\b\f\u0001""#));
    let body = object(json!({"model": "m", "messages": [1], "metadata": {"u": 1}, "stream": true}));
    let without = object(json!({"model": "m", "messages": [1]}));
    assert_eq!(native_body_digest(&body), native_body_digest(&without));
    assert_eq!(
        native_body_digest(&without),
        digest(&Value::Object(without.clone()))
    );
    // The digest does not contain the content it covers.
    assert!(!native_body_digest(&object(json!({"messages": ["secret"]}))).contains("secret"));
}

#[test]
fn comparison_scope_binds_key_session_router_deployment_params_and_prices() {
    let params = json!({"model": "claude"});
    let prices = json!({"input": 1});
    let base = scope("key", "s1", "router", "dep", &params, &prices).unwrap();
    assert!(base.starts_with("autorouter-baseline:v3:"));
    assert_eq!(base.len(), "autorouter-baseline:v3:".len() + 64);
    assert_eq!(
        scope("key", "s1", "router", "dep", &params, &prices).unwrap(),
        base
    );
    for other in [
        scope("key2", "s1", "router", "dep", &params, &prices),
        scope("key", "s2", "router", "dep", &params, &prices),
        scope("key", "s1", "router2", "dep", &params, &prices),
        scope("key", "s1", "router", "dep2", &params, &prices),
        scope(
            "key",
            "s1",
            "router",
            "dep",
            &json!({"model": "other"}),
            &prices,
        ),
        scope("key", "s1", "router", "dep", &params, &json!({"input": 2})),
    ] {
        assert_ne!(other.unwrap(), base);
    }
    assert_eq!(scope("key", "", "router", "dep", &params, &prices), None);
    assert!(scope("key", &"s".repeat(256), "router", "dep", &params, &prices).is_some());
    assert_eq!(
        scope("key", &"s".repeat(257), "router", "dep", &params, &prices),
        None
    );
}
