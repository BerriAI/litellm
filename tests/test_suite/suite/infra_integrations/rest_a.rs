//! The REST tracing drivers of batch A (design §8.19.2 A, plan Task 23): langsmith, opik,
//! braintrust, posthog and argilla. The checks every destination driver must pass run from
//! `rest_support`. What is here is what is specific to each: the request it sends, the
//! identifiers a redelivery repeats, the sampling, the project and dataset rules and the identity
//! rule.

use std::collections::BTreeSet;

use litellm_domain::integrations::{
    DeliveryError, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_tracing::rest::argilla::ArgillaDriver;
use litellm_infra_integrations_tracing::rest::braintrust::BraintrustDriver;
use litellm_infra_integrations_tracing::rest::langsmith::LangsmithDriver;
use litellm_infra_integrations_tracing::rest::opik::OpikDriver;
use litellm_infra_integrations_tracing::rest::posthog::{self, PosthogDriver};
use litellm_infra_integrations_tracing::rest::run::{Run, compact_micros};
use litellm_ports::integration::{ConfigError, IntegrationDriver};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use serde_json::{Value, json};

use super::generic_api::registry_gen;
use super::rest_support::{
    self as support, ANSWER, KEY, PROMPT, SECRETS, Spec, at, failed_event, header, json_body,
    manifest, path_of, send, site, tenant_scopes, u, usage_batch, usage_event, with_content,
    with_end_user,
};

fn langsmith_config(base: &str) -> Value {
    json!({ "endpoint": base, "project": "proj-a", "tenant_id": "tenant-1" })
}

fn opik_config(base: &str) -> Value {
    json!({ "endpoint": base, "project": "proj-o", "workspace": "ws-1" })
}

fn braintrust_config(base: &str) -> Value {
    json!({ "endpoint": base, "project_id": "bt-proj-1" })
}

fn posthog_config(base: &str) -> Value {
    json!({ "endpoint": base })
}

fn argilla_config(base: &str) -> Value {
    json!({
        "endpoint": base,
        "dataset": "ds-1",
        "fields": { "model": "model", "tokens": "total_tokens" },
    })
}

fn argilla_content_config(base: &str) -> Value {
    json!({
        "endpoint": base,
        "dataset": "ds-1",
        "fields": { "prompt": "messages", "answer": "response" },
    })
}

fn rows(body: &Value) -> Vec<Value> {
    ["post", "traces", "spans", "events", "batch", "items"]
        .iter()
        .find_map(|key| body.get(*key).and_then(Value::as_array))
        .cloned()
        .unwrap_or_default()
}

fn ids_under(key: &'static str) -> impl Fn(&[Received]) -> Vec<String> {
    move |received| {
        received
            .iter()
            .flat_map(|request| rows(&json_body(request)))
            .filter_map(|row| row.get(key)?.as_str().map(str::to_owned))
            .collect()
    }
}

fn ok() -> Behavior {
    Behavior::Ok
}

fn specs() -> [Spec; 5] {
    [
        Spec {
            kind: IntegrationKind::Langsmith,
            driver: || Box::new(LangsmithDriver::new(&DriverDeps::default())),
            config: langsmith_config,
            content_config: langsmith_config,
            requests: &[("POST", "/api/v1/runs/batch")],
            accepting: ok,
            ids: |received| ids_under("id")(received),
            credential: |request| {
                header(request, "x-api-key") == Some(KEY)
                    && header(request, "x-tenant-id") == Some("tenant-1")
            },
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: false,
            consumes: &["usage", "usage_failed"],
            batch_events: 512,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Opik,
            driver: || Box::new(OpikDriver::new(&DriverDeps::default())),
            config: opik_config,
            content_config: opik_config,
            requests: &[
                ("POST", "/v1/private/traces/batch"),
                ("POST", "/v1/private/spans/batch"),
            ],
            accepting: ok,
            ids: |received| {
                received
                    .iter()
                    .take(1)
                    .flat_map(|request| rows(&json_body(request)))
                    .filter_map(|row| row.get("id")?.as_str().map(str::to_owned))
                    .collect()
            },
            credential: |request| {
                header(request, "authorization") == Some(KEY)
                    && header(request, "comet-workspace") == Some("ws-1")
            },
            key_in_body: false,
            key_optional: true,
            sends_nothing_without_content: false,
            names_the_rejected_event: false,
            consumes: &["usage", "usage_failed"],
            batch_events: 512,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Braintrust,
            driver: || Box::new(BraintrustDriver::new(&DriverDeps::default())),
            config: braintrust_config,
            content_config: braintrust_config,
            requests: &[("POST", "/project_logs/bt-proj-1/insert")],
            accepting: ok,
            ids: |received| ids_under("id")(received),
            credential: |request| {
                header(request, "authorization") == Some(&*format!("Bearer {KEY}"))
            },
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: false,
            consumes: &["usage"],
            batch_events: 512,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Posthog,
            driver: || Box::new(PosthogDriver::new(&DriverDeps::default())),
            config: posthog_config,
            content_config: posthog_config,
            requests: &[("POST", "/batch/")],
            accepting: ok,
            ids: |received| ids_under("uuid")(received),
            credential: |request| {
                json_body(request)["api_key"] == KEY && header(request, "authorization").is_none()
            },
            key_in_body: true,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: false,
            consumes: &["usage", "usage_failed"],
            batch_events: 512,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Argilla,
            driver: || Box::new(ArgillaDriver::new(&DriverDeps::default())),
            config: argilla_config,
            content_config: argilla_content_config,
            requests: &[("PUT", "/api/v1/datasets/ds-1/records/bulk")],
            accepting: ok,
            ids: |received| ids_under("external_id")(received),
            credential: |request| header(request, "x-argilla-api-key") == Some(KEY),
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: true,
            names_the_rejected_event: false,
            consumes: &["usage", "usage_failed"],
            batch_events: 512,
            secrets: &["api_key"],
        },
    ]
}

fn spec_of(kind: IntegrationKind) -> Spec {
    specs().into_iter().find(|s| s.kind == kind).unwrap()
}

#[tokio::test]
async fn every_driver_sends_the_documented_requests() {
    support::documented_requests(&specs()).await;
}

#[tokio::test]
async fn a_redelivered_batch_is_the_same_request_body() {
    support::redelivery_is_the_same_body(&specs()).await;
}

#[tokio::test]
async fn tenants_need_https_and_only_the_platform_may_use_plain_http() {
    support::tenants_need_https(&specs()).await;
}

#[tokio::test]
async fn secrets_come_only_from_the_credential() {
    support::secrets_come_only_from_the_credential(&specs()).await;
}

#[tokio::test]
async fn the_key_appears_only_where_the_vendor_reads_it() {
    support::the_key_appears_only_where_the_vendor_reads_it(&specs()).await;
}

#[tokio::test]
async fn another_tenants_events_are_refused_whole_before_anything_is_sent() {
    support::another_tenants_events_are_refused_whole(&specs()).await;
}

#[tokio::test]
async fn answers_are_classified_by_status_and_the_body_never_steers() {
    support::answers_are_classified_by_status(&specs()).await;
}

#[tokio::test]
async fn content_is_sent_only_when_the_event_carries_it() {
    support::content_is_sent_only_when_the_event_carries_it(&specs()).await;
}

#[tokio::test]
async fn only_consumed_kinds_leave_and_a_poisoned_event_is_named() {
    support::only_consumed_kinds_leave_and_a_poisoned_event_is_named(&specs()).await;
}

#[test]
fn the_manifest_schema_the_registry_and_the_driver_agree() {
    let deps = DriverDeps::default();
    support::the_manifest_the_registry_and_the_driver_agree(&specs(), &|kind| {
        registry_gen::build_driver(kind, &deps)
            .map(|driver| -> Box<dyn IntegrationDriver> { Box::new(Forward(driver)) })
    });
}

struct Forward(std::sync::Arc<dyn IntegrationDriver>);

impl IntegrationDriver for Forward {
    fn kind(&self) -> IntegrationKind {
        self.0.kind()
    }

    fn batch_policy(&self) -> litellm_domain::integrations::BatchPolicy {
        self.0.batch_policy()
    }

    fn send<'a>(
        &'a self,
        cx: &'a litellm_ports::integration::DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> futures_util::future::BoxFuture<'a, Result<(), DeliveryError>> {
        self.0.send(cx, batch)
    }

    fn validate<'a>(
        &'a self,
        cx: &'a litellm_ports::integration::DeliveryCx<'a>,
    ) -> futures_util::future::BoxFuture<'a, Result<(), ConfigError>> {
        self.0.validate(cx)
    }
}

#[tokio::test]
async fn invalid_configuration_is_refused_with_the_field_path() {
    let long = "x".repeat(129);
    let cases: Vec<(IntegrationKind, Value, &str)> = vec![
        (
            IntegrationKind::Langsmith,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::Langsmith,
            json!({ "sampling_rate": 1.5 }),
            "sampling_rate",
        ),
        (
            IntegrationKind::Langsmith,
            json!({ "sampling_rate": -0.1 }),
            "sampling_rate",
        ),
        (
            IntegrationKind::Langsmith,
            json!({ "project": "a\nb" }),
            "project",
        ),
        (
            IntegrationKind::Langsmith,
            json!({ "tenant_id": "a b" }),
            "tenant_id",
        ),
        (IntegrationKind::Opik, json!({ "surprise": 1 }), "surprise"),
        (IntegrationKind::Opik, json!({ "project": "" }), "project"),
        (
            IntegrationKind::Opik,
            json!({ "workspace": "w\u{7}" }),
            "workspace",
        ),
        (
            IntegrationKind::Braintrust,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::Braintrust,
            json!({ "project": "n" }),
            "project",
        ),
        (
            IntegrationKind::Braintrust,
            json!({ "project_id": "a/b" }),
            "project_id",
        ),
        (
            IntegrationKind::Braintrust,
            json!({ "project_id": long }),
            "project_id",
        ),
        (
            IntegrationKind::Posthog,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::Posthog,
            json!({ "identify_end_users": "yes" }),
            "identify_end_users",
        ),
        (
            IntegrationKind::Posthog,
            json!({ "identify_end_users": true }),
            "identify_end_users",
        ),
        (
            IntegrationKind::Argilla,
            json!({ "dataset": "a/b" }),
            "dataset",
        ),
        (
            IntegrationKind::Argilla,
            json!({ "dataset": ".." }),
            "dataset",
        ),
        (IntegrationKind::Argilla, json!({ "fields": {} }), "fields"),
        (
            IntegrationKind::Argilla,
            json!({ "fields": { "x": "nope" } }),
            "fields.x",
        ),
        (
            IntegrationKind::Argilla,
            json!({ "fields": { "bad name": "model" } }),
            "fields.bad name",
        ),
        (
            IntegrationKind::Argilla,
            json!({ "sampling_rate": 2 }),
            "sampling_rate",
        ),
    ];
    for (kind, patch, path) in cases {
        let spec = spec_of(kind);
        let mut config = (spec.config)("https://collector.example.org");
        for (key, value) in patch.as_object().unwrap() {
            config[key] = value.clone();
        }
        let result = site(&spec, &config)
            .validate(&config, IntegrationScope::Global, &SECRETS)
            .await;
        assert_eq!(
            result,
            Err(ConfigError::InvalidField {
                path: path.to_owned()
            }),
            "{kind:?} {patch}"
        );
    }
}

#[tokio::test]
async fn braintrust_never_receives_failure_events() {
    let spec = spec_of(IntegrationKind::Braintrust);
    let batch = [usage_event(1), failed_event(2), usage_event(3)];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let sent: BTreeSet<String> = rows(&json_body(received.first().unwrap()))
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    let expected: BTreeSet<String> = [&batch[0], &batch[2]]
        .iter()
        .map(|event| event.event_id.to_string())
        .collect();
    assert_eq!(sent, expected);

    let (result, received) = send(&spec, &spec.config, &SECRETS, &[failed_event(4)], None).await;
    assert_eq!(result, Ok(()));
    assert!(received.is_empty(), "a failure alone sends nothing");

    let manifest = manifest();
    let entry = manifest
        .integration
        .iter()
        .find(|entry| entry.id == "braintrust")
        .unwrap();
    assert_eq!(
        entry.consumes,
        ["usage"],
        "the framework filters failures out before the driver"
    );
}

#[tokio::test]
async fn braintrust_project_comes_from_the_destination_and_the_lookup_answer_is_validated() {
    let by_name = |base: &str| json!({ "endpoint": base, "project": "my project" });
    let spec = spec_of(IntegrationKind::Braintrust);
    let mut event = usage_event(1);
    if let litellm_domain::integrations::EventBody::Usage(usage) = &mut event.body {
        usage.tags = vec!["project_id:request-chosen".to_owned()];
    }

    let (result, received) = send(
        &spec,
        &by_name,
        &SECRETS,
        &[event.clone()],
        Some(Behavior::Script(vec![
            Behavior::Reply(200, br#"{"id":"proj-9"}"#.to_vec()),
            Behavior::Ok,
        ])),
    )
    .await;
    assert_eq!(result, Ok(()));
    assert_eq!(received.len(), 2);
    let lookup = received.first().unwrap();
    assert_eq!(path_of(lookup), "/project");
    assert_eq!(json_body(lookup), json!({ "name": "my project" }));
    assert_eq!(
        header(lookup, "authorization"),
        Some(&*format!("Bearer {KEY}"))
    );
    assert_eq!(
        path_of(received.get(1).unwrap()),
        "/project_logs/proj-9/insert"
    );

    for hostile in [
        r#"{"id":"../../admin"}"#,
        r#"{"id":"a/b"}"#,
        r#"{"id":""}"#,
        r#"{"id":7}"#,
        r#"{"name":"no id"}"#,
        "not json",
    ] {
        let (result, received) = send(
            &spec,
            &by_name,
            &SECRETS,
            &[event.clone()],
            Some(Behavior::Reply(200, hostile.as_bytes().to_vec())),
        )
        .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "project_unresolved"
            }),
            "{hostile}"
        );
        assert_eq!(received.len(), 1, "{hostile}: no insert after a bad lookup");
    }

    let (result, received) = send(
        &spec,
        &by_name,
        &SECRETS,
        &[event],
        Some(Behavior::Status(401)),
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_unauthorized"
        })
    );
    assert_eq!(received.len(), 1);
}

fn sampled_ids(kind: IntegrationKind, received: &[Received]) -> BTreeSet<String> {
    received
        .iter()
        .flat_map(|request| rows(&json_body(request)))
        .map(|row| match kind {
            IntegrationKind::Langsmith => row["extra"]["metadata"]["event_id"]
                .as_str()
                .unwrap()
                .to_owned(),
            _ => row["external_id"].as_str().unwrap().to_owned(),
        })
        .collect()
}

#[tokio::test]
async fn langsmith_and_argilla_sampling_is_deterministic_per_event_id() {
    let batch = usage_batch(200);
    for kind in [IntegrationKind::Langsmith, IntegrationKind::Argilla] {
        let spec = spec_of(kind);
        let at_rate = |rate: f64| {
            move |base: &str| {
                let mut config = (spec_of(kind).config)(base);
                config["sampling_rate"] = json!(rate);
                config
            }
        };
        let (_, all) = send(&spec, &at_rate(1.0), &SECRETS, &batch, None).await;
        assert_eq!(sampled_ids(kind, &all).len(), 200, "{kind:?}");

        let (result, none) = send(&spec, &at_rate(0.0), &SECRETS, &batch, None).await;
        assert_eq!(result, Ok(()));
        assert!(none.is_empty(), "{kind:?}: rate 0 sends nothing");

        let (_, low) = send(&spec, &at_rate(0.3), &SECRETS, &batch, None).await;
        let (_, low_again) = send(&spec, &at_rate(0.3), &SECRETS, &batch, None).await;
        let (_, high) = send(&spec, &at_rate(0.6), &SECRETS, &batch, None).await;
        let (low, low_again, high) = (
            sampled_ids(kind, &low),
            sampled_ids(kind, &low_again),
            sampled_ids(kind, &high),
        );
        assert_eq!(
            low, low_again,
            "{kind:?}: the same events are sampled again"
        );
        assert!(
            low.is_subset(&high),
            "{kind:?}: a higher rate keeps every sampled event"
        );
        assert!((30..=90).contains(&low.len()), "{kind:?}: {}", low.len());
        assert!((90..=150).contains(&high.len()), "{kind:?}: {}", high.len());
    }
}

#[tokio::test]
async fn langsmith_run_is_a_root_run_whose_dotted_order_starts_with_its_start_time() {
    let spec = spec_of(IntegrationKind::Langsmith);
    let batch = [usage_event(1), failed_event(2)];
    let (_, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    let posts = rows(&json_body(received.first().unwrap()));
    let ok = &posts[0];
    let id = ok["id"].as_str().unwrap();
    assert_eq!(id.len(), 36);
    assert_eq!(id.as_bytes()[14], b'7', "a version 7 uuid");
    assert_eq!(ok["trace_id"], ok["id"], "a root run is its own trace");
    assert_eq!(
        ok["dotted_order"].as_str().unwrap(),
        format!("{}{id}", compact_micros(at("2026-11-01T00:00:00.200Z")))
    );
    assert_eq!(
        ok["dotted_order"].as_str().unwrap(),
        format!("20261101T000000200000Z{id}")
    );
    assert_eq!(ok["name"], "gpt-4o-mini");
    assert_eq!(ok["run_type"], "llm");
    assert_eq!(ok["session_name"], "proj-a");
    assert_eq!(
        ok["start_time"]
            .as_str()
            .unwrap()
            .parse::<jiff::Timestamp>()
            .unwrap(),
        at("2026-11-01T00:00:00.200Z")
    );
    assert_eq!(ok["end_time"], "2026-11-01T00:00:02Z");
    assert_eq!(ok["tags"], json!(["tag-a"]));
    assert!(ok.get("error").is_none());
    let usage = &ok["outputs"]["usage_metadata"];
    assert_eq!(usage["input_tokens"], 120);
    assert_eq!(usage["output_tokens"], 45);
    assert_eq!(usage["total_tokens"], 165);
    assert!((usage["total_cost"].as_f64().unwrap() - 0.12).abs() < 1e-9);
    assert_eq!(posts[1]["error"], "rate_limited");
    assert_ne!(posts[0]["id"], posts[1]["id"]);
}

#[tokio::test]
async fn langsmith_endpoint_with_the_api_version_is_not_versioned_twice() {
    let spec = spec_of(IntegrationKind::Langsmith);
    let versioned = |base: &str| json!({ "endpoint": format!("{base}/api/v1/") });
    let (result, received) = send(&spec, &versioned, &SECRETS, &usage_batch(1), None).await;
    assert_eq!(result, Ok(()));
    assert_eq!(path_of(received.first().unwrap()), "/api/v1/runs/batch");
    let nested = |base: &str| json!({ "endpoint": format!("{base}/smith") });
    let (_, received) = send(&spec, &nested, &SECRETS, &usage_batch(1), None).await;
    assert_eq!(
        path_of(received.first().unwrap()),
        "/smith/api/v1/runs/batch"
    );
}

#[tokio::test]
async fn posthog_event_has_distinct_id_from_end_user_only_when_policy_allows_identity() {
    let spec = spec_of(IntegrationKind::Posthog);
    let batch = [with_end_user(usage_event(1), 55), usage_event(2)];
    let end_user = u(55);
    let end_user = litellm_domain::ids::EndUserId::new(end_user).to_string();

    let (_, off) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    let off = rows(&json_body(off.first().unwrap()));
    for event in &off {
        assert_ne!(event["distinct_id"], end_user.as_str());
        assert_eq!(event["properties"]["$process_person_profile"], false);
    }
    assert!(!serde_json::to_string(&off).unwrap().contains(&end_user));

    let run = Run::of(batch.first().unwrap()).unwrap();
    let identified = posthog::event(&run, true);
    assert_eq!(identified["distinct_id"], end_user.as_str());
    assert!(
        identified["properties"]
            .get("$process_person_profile")
            .is_none()
    );
    let anonymous = posthog::event(&run, false);
    assert_ne!(anonymous["distinct_id"], end_user.as_str());
    let no_end_user = Run::of(batch.get(1).unwrap()).unwrap();
    assert_ne!(
        posthog::event(&no_end_user, true)["distinct_id"],
        Value::Null
    );
    assert_eq!(
        posthog::event(&no_end_user, true)["properties"]["$process_person_profile"],
        false
    );

    let dest = FakeDestination::start().await.unwrap();
    let config = json!({ "endpoint": dest.url(""), "identify_end_users": true });
    assert_eq!(
        site(&spec, &config)
            .validate(&config, IntegrationScope::Global, &SECRETS)
            .await,
        Err(ConfigError::InvalidField {
            path: "identify_end_users".to_owned()
        }),
        "the platform's own destinations never identify end users"
    );
    let tenant = json!({ "endpoint": "https://tenant.example.org", "identify_end_users": true });
    for (name, scope) in tenant_scopes() {
        assert_eq!(
            site(&spec, &tenant)
                .validate(&tenant, scope, &SECRETS)
                .await,
            Ok(()),
            "{name}"
        );
    }
}

#[tokio::test]
async fn opik_posts_traces_then_spans_in_order() {
    let spec = spec_of(IntegrationKind::Opik);
    let (result, received) = send(&spec, &spec.config, &SECRETS, &usage_batch(2), None).await;
    assert_eq!(result, Ok(()));
    let paths: Vec<&str> = received.iter().map(path_of).collect();
    assert_eq!(
        paths,
        ["/v1/private/traces/batch", "/v1/private/spans/batch"]
    );
    let traces = rows(&json_body(&received[0]));
    let spans = rows(&json_body(&received[1]));
    for (trace, span) in traces.iter().zip(&spans) {
        assert_eq!(span["trace_id"], trace["id"]);
        assert_ne!(span["id"], trace["id"]);
        assert_eq!(trace["project_name"], "proj-o");
        assert_eq!(trace["thread_id"], "session-1");
        assert_eq!(span["type"], "llm");
        assert_eq!(span["model"], "gpt-4o-mini");
        assert_eq!(span["provider"], "openai");
        assert_eq!(span["usage"]["prompt_tokens"], 120);
        assert_eq!(span["usage"]["completion_tokens"], 45);
        assert_eq!(span["usage"]["total_tokens"], 165);
        assert_eq!(span["id"].as_str().unwrap().as_bytes()[14], b'7');
    }

    let (result, received) = send(
        &spec,
        &spec.config,
        &SECRETS,
        &usage_batch(2),
        Some(Behavior::Status(500)),
    )
    .await;
    assert_eq!(result, Err(DeliveryError::Retryable { retry_after: None }));
    assert_eq!(
        received.len(),
        1,
        "spans are not posted when their traces failed"
    );
}

#[tokio::test]
async fn posthog_event_shape_and_failures() {
    let spec = spec_of(IntegrationKind::Posthog);
    let batch = [usage_event(1), failed_event(2)];
    let (_, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    let events = rows(&json_body(received.first().unwrap()));
    let ok = &events[0];
    assert_eq!(ok["event"], "$ai_generation");
    assert_eq!(ok["timestamp"], "2026-11-01T00:00:02Z");
    let properties = &ok["properties"];
    assert_eq!(properties["$ai_model"], "gpt-4o-mini");
    assert_eq!(properties["$ai_provider"], "openai");
    assert_eq!(properties["$ai_input_tokens"], 120);
    assert_eq!(properties["$ai_output_tokens"], 45);
    assert!((properties["$ai_latency"].as_f64().unwrap() - 1.8).abs() < 1e-9);
    assert!(properties.get("$ai_is_error").is_none());
    assert_eq!(events[1]["properties"]["$ai_is_error"], true);
    assert_eq!(events[1]["properties"]["$ai_error"], "rate_limited");
    assert_ne!(ok["uuid"], events[1]["uuid"]);
}

#[tokio::test]
async fn argilla_maps_fields_and_upserts_by_event_id() {
    let spec = spec_of(IntegrationKind::Argilla);
    let batch: Vec<IntegrationEvent> = (1..=2).map(|n| with_content(usage_event(n))).collect();
    let (result, received) = send(&spec, &argilla_content_config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let items = rows(&json_body(received.first().unwrap()));
    assert_eq!(items.len(), 2);
    for (item, event) in items.iter().zip(&batch) {
        assert_eq!(item["external_id"], event.event_id.to_string());
        assert_eq!(
            item["fields"]["prompt"],
            json!([{ "role": "user", "content": PROMPT }])
        );
        assert_eq!(item["fields"]["answer"], ANSWER);
    }

    let (_, received) = send(&spec, &spec.config, &SECRETS, &usage_batch(1), None).await;
    let item = &rows(&json_body(received.first().unwrap()))[0];
    assert_eq!(
        item["fields"],
        json!({ "model": "gpt-4o-mini", "tokens": 165 })
    );

    for source in ["messages", "response"] {
        let only = |base: &str| json!({ "endpoint": base, "dataset": "ds-1", "fields": { "text": source } });
        let (result, received) = send(&spec, &only, &SECRETS, &usage_batch(2), None).await;
        assert_eq!(result, Ok(()), "{source}");
        assert!(
            received.is_empty(),
            "{source}: a field that has nothing to fill it sends no record"
        );
    }
}
