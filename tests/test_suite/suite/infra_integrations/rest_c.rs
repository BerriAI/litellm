//! The REST tracing drivers of batch C (design §8.19.2 A, plan Task 25): helicone, lunary, athina,
//! promptlayer and greenscale. The checks every destination driver must pass run from
//! `rest_support`. What is here is what is specific to each: Helicone's path per provider family,
//! Lunary's start and closing events, PromptLayer's two calls, Greenscale's required url.
//! Request shapes come from the legacy callbacks, no vendor traffic was recorded.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventBody, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_tracing::rest::athina::AthinaDriver;
use litellm_infra_integrations_tracing::rest::greenscale::GreenscaleDriver;
use litellm_infra_integrations_tracing::rest::helicone::HeliconeDriver;
use litellm_infra_integrations_tracing::rest::lunary::LunaryDriver;
use litellm_infra_integrations_tracing::rest::promptlayer::PromptlayerDriver;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_test_suite::fake_destination::{Behavior, Received};
use serde_json::{Value, json};

use super::generic_api::registry_gen;
use super::rest_support::{
    self as support, ANSWER, KEY, PROMPT, SECRETS, Spec, failed_event, header, json_body, path_of,
    send, site, usage_event, with_content, with_end_user,
};

fn base_config(base: &str) -> Value {
    json!({ "endpoint": base })
}

fn accepted() -> Behavior {
    Behavior::Ok
}

fn promptlayer_accepting() -> Behavior {
    Behavior::Reply(200, br#"{"success":true,"request_id":"pl-1"}"#.to_vec())
}

fn run_ids(received: &[Received]) -> Vec<String> {
    received
        .iter()
        .flat_map(|request| {
            json_body(request)["events"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .filter_map(|event| event["runId"].as_str().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn specs() -> [Spec; 5] {
    [
        Spec {
            kind: IntegrationKind::Helicone,
            driver: || Box::new(HeliconeDriver::new(&DriverDeps::default())),
            config: base_config,
            content_config: base_config,
            requests: &[
                ("POST", "/oai/v1/log"),
                ("POST", "/oai/v1/log"),
                ("POST", "/oai/v1/log"),
            ],
            accepting: accepted,
            ids: |received| {
                received
                    .iter()
                    .filter_map(|request| {
                        json_body(request)["providerRequest"]["meta"]["Helicone-Request-Id"]
                            .as_str()
                            .map(str::to_owned)
                    })
                    .collect()
            },
            credential: |request| {
                header(request, "authorization")
                    .is_some_and(|value| value == format!("Bearer {KEY}"))
            },
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: true,
            consumes: &["usage"],
            batch_events: 1,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Lunary,
            driver: || Box::new(LunaryDriver::new(&DriverDeps::default())),
            config: base_config,
            content_config: base_config,
            requests: &[("POST", "/v1/runs/ingest")],
            accepting: accepted,
            ids: run_ids,
            credential: |request| {
                header(request, "authorization")
                    .is_some_and(|value| value == format!("Bearer {KEY}"))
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
            kind: IntegrationKind::Athina,
            driver: || Box::new(AthinaDriver::new(&DriverDeps::default())),
            config: base_config,
            content_config: base_config,
            requests: &[
                ("POST", "/api/v1/log/inference"),
                ("POST", "/api/v1/log/inference"),
                ("POST", "/api/v1/log/inference"),
            ],
            accepting: accepted,
            ids: |received| {
                received
                    .iter()
                    .filter_map(|request| {
                        json_body(request)["external_reference_id"]
                            .as_str()
                            .map(str::to_owned)
                    })
                    .collect()
            },
            credential: |request| header(request, "athina-api-key") == Some(KEY),
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: true,
            consumes: &["usage"],
            batch_events: 1,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Promptlayer,
            driver: || Box::new(PromptlayerDriver::new(&DriverDeps::default())),
            config: base_config,
            content_config: base_config,
            requests: &[
                ("POST", "/rest/track-request"),
                ("POST", "/rest/track-metadata"),
                ("POST", "/rest/track-request"),
                ("POST", "/rest/track-metadata"),
                ("POST", "/rest/track-request"),
                ("POST", "/rest/track-metadata"),
            ],
            accepting: promptlayer_accepting,
            ids: |received| {
                received
                    .iter()
                    .filter(|request| path_of(request) == "/rest/track-metadata")
                    .filter_map(|request| {
                        json_body(request)["metadata"]["litellm_request_id"]
                            .as_str()
                            .map(str::to_owned)
                    })
                    .collect()
            },
            credential: |request| json_body(request)["api_key"] == KEY,
            key_in_body: true,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: true,
            consumes: &["usage"],
            batch_events: 1,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Greenscale,
            driver: || Box::new(GreenscaleDriver::new(&DriverDeps::default())),
            config: base_config,
            content_config: base_config,
            requests: &[("POST", "/"), ("POST", "/"), ("POST", "/")],
            accepting: accepted,
            ids: |received| {
                received
                    .iter()
                    .filter_map(|request| {
                        json_body(request)["tags"][0]["value"]
                            .as_str()
                            .map(str::to_owned)
                    })
                    .collect()
            },
            credential: |request| header(request, "api-key") == Some(KEY),
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: true,
            consumes: &["usage"],
            batch_events: 1,
            secrets: &["api_key"],
        },
    ]
}

fn content_specs() -> Vec<Spec> {
    specs()
        .into_iter()
        .filter(|spec| spec.kind != IntegrationKind::Greenscale)
        .collect()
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
    support::content_is_sent_only_when_the_event_carries_it(&content_specs()).await;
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

struct Forward(Arc<dyn IntegrationDriver>);

impl IntegrationDriver for Forward {
    fn kind(&self) -> IntegrationKind {
        self.0.kind()
    }

    fn batch_policy(&self) -> BatchPolicy {
        self.0.batch_policy()
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> futures_util::future::BoxFuture<'a, Result<(), DeliveryError>> {
        self.0.send(cx, batch)
    }

    fn validate<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
    ) -> futures_util::future::BoxFuture<'a, Result<(), ConfigError>> {
        self.0.validate(cx)
    }
}

#[tokio::test]
async fn unknown_fields_are_refused_with_the_field_path() {
    for spec in specs() {
        let mut config = (spec.config)("https://collector.example.org");
        config["surprise"] = json!(1);
        let result = site(&spec, &config)
            .validate(&config, IntegrationScope::Global, &SECRETS)
            .await;
        assert_eq!(
            result,
            Err(ConfigError::InvalidField {
                path: "surprise".to_owned()
            }),
            "{:?}",
            spec.kind
        );
    }
}

fn served(n: u64, provider: &str, model: &str) -> IntegrationEvent {
    let mut event = with_content(usage_event(n));
    if let EventBody::Usage(usage) = &mut event.body
        && let UsageDetail::Llm {
            provider: served_provider,
            captured_model,
            ..
        } = &mut usage.detail
    {
        *served_provider = provider.to_owned();
        *captured_model = Some(model.to_owned());
    }
    event
}

#[tokio::test]
async fn helicone_path_selection_follows_the_documented_rule() {
    let spec = spec_of(IntegrationKind::Helicone);
    let cases = [
        ("openai", "gpt-4o", "/oai/v1/log"),
        ("anthropic", "claude-3-5-sonnet", "/anthropic/v1/log"),
        ("bedrock", "anthropic.claude-3-haiku", "/anthropic/v1/log"),
        ("vertex_ai", "gemini-1.5-pro", "/custom/v1/log"),
        (
            "vertex_ai-anthropic_models",
            "claude-3-opus",
            "/custom/v1/log",
        ),
        ("gemini", "gemini-1.5-flash", "/custom/v1/log"),
        ("mistral", "mistral-large", "/oai/v1/log"),
    ];
    for (provider, model, path) in cases {
        let (result, received) = send(
            &spec,
            &spec.config,
            &SECRETS,
            &[served(1, provider, model)],
            None,
        )
        .await;
        assert_eq!(result, Ok(()), "{provider} {model}");
        assert_eq!(path_of(&received[0]), path, "{provider} {model}");
    }
}

#[tokio::test]
async fn helicone_anthropic_record_is_a_messages_answer_and_failures_are_not_logged() {
    let spec = spec_of(IntegrationKind::Helicone);
    let batch = [served(1, "anthropic", "claude-3-5-sonnet"), failed_event(2)];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    assert_eq!(received.len(), 1, "only a successful call is logged");
    let body = json_body(&received[0]);
    let answer = &body["providerResponse"]["json"];
    assert_eq!(answer["type"], "message");
    assert_eq!(answer["role"], "assistant");
    assert_eq!(
        answer["content"][0],
        json!({ "type": "text", "text": ANSWER })
    );
    assert_eq!(
        answer["usage"],
        json!({ "input_tokens": 120, "output_tokens": 45 })
    );
    assert_eq!(
        body["providerRequest"]["json"]["messages"][0]["content"],
        PROMPT
    );
    assert_eq!(
        body["providerRequest"]["url"],
        "https://api.anthropic.com/v1/messages"
    );
    assert_eq!(body["providerResponse"]["status"], 200);
    assert_eq!(
        body["timing"]["startTime"],
        json!({ "seconds": 1_793_491_200, "milliseconds": 200 })
    );
    assert_eq!(
        body["timing"]["endTime"],
        json!({ "seconds": 1_793_491_202, "milliseconds": 0 })
    );
}

#[tokio::test]
async fn lunary_emits_start_end_and_error_events_correctly_for_failures() {
    let spec = spec_of(IntegrationKind::Lunary);
    let batch = [
        with_end_user(with_content(usage_event(1)), 55),
        failed_event(2),
    ];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    assert_eq!(received.len(), 1);
    let events = json_body(&received[0])["events"]
        .as_array()
        .cloned()
        .unwrap();
    assert_eq!(events.len(), 4);
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| event["event"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["start", "end", "start", "error"]);
    assert_eq!(events[0]["runId"], events[1]["runId"]);
    assert_eq!(events[2]["runId"], events[3]["runId"]);
    assert_ne!(events[0]["runId"], events[2]["runId"]);
    assert_eq!(events[0]["type"], "llm");
    assert_eq!(events[0]["name"], "gpt-4o-mini");
    assert_eq!(events[0]["runtime"], "litellm");
    assert_eq!(events[0]["input"][0]["content"], PROMPT);
    assert_eq!(
        events[1]["tokenUsage"],
        json!({ "completion": 45, "prompt": 120 })
    );
    assert_eq!(events[1]["output"][0]["content"], ANSWER);
    assert_eq!(events[3]["error"], json!({ "stack": "rate_limited" }));
    assert!(events[3].get("tokenUsage").is_none());
    let text = String::from_utf8_lossy(&received[0].body);
    assert!(!text.contains("userId"), "no user is named");
    assert!(
        !text.contains(&litellm_domain::ids::EndUserId::new(support::u(55)).to_string()),
        "the end user never leaves"
    );
}

#[tokio::test]
async fn promptlayer_issues_track_request_then_track_metadata() {
    let spec = spec_of(IntegrationKind::Promptlayer);
    let (result, received) = send(&spec, &spec.config, &SECRETS, &[usage_event(1)], None).await;
    assert_eq!(result, Ok(()));
    assert_eq!(received.len(), 2);
    assert_eq!(path_of(&received[0]), "/rest/track-request");
    assert_eq!(path_of(&received[1]), "/rest/track-metadata");
    let request = json_body(&received[0]);
    assert_eq!(request["function_name"], "openai.ChatCompletion.create");
    assert_eq!(request["kwargs"]["model"], "gpt-4o-mini");
    assert_eq!(request["request_start_time"], 1_793_491_200);
    assert_eq!(request["request_end_time"], 1_793_491_202);
    let metadata = json_body(&received[1]);
    assert_eq!(metadata["request_id"], "pl-1");
    assert_eq!(metadata["api_key"], KEY);
}

#[tokio::test]
async fn promptlayer_failures_never_log_a_call_twice() {
    let spec = spec_of(IntegrationKind::Promptlayer);
    let refused = Behavior::Reply(200, br#"{"success":false}"#.to_vec());
    let (result, received) = send(
        &spec,
        &spec.config,
        &SECRETS,
        &[usage_event(1)],
        Some(refused),
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentEvent { index: Some(0) })
    );
    assert_eq!(
        received.len(),
        1,
        "no metadata for a call PromptLayer refused"
    );

    let no_id = Behavior::Reply(200, br#"{"success":true}"#.to_vec());
    let (result, received) = send(
        &spec,
        &spec.config,
        &SECRETS,
        &[usage_event(1)],
        Some(no_id),
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentBatch {
            reason: "track_request_without_id"
        })
    );
    assert_eq!(received.len(), 1);

    let flaky = Behavior::Script(vec![promptlayer_accepting(), Behavior::Status(503)]);
    let (result, received) = send(
        &spec,
        &spec.config,
        &SECRETS,
        &[usage_event(1)],
        Some(flaky),
    )
    .await;
    assert_eq!(
        result,
        Err(DeliveryError::PermanentBatch {
            reason: "track_metadata_failed"
        }),
        "a retry would repeat track-request, so the event is parked"
    );
    assert_eq!(received.len(), 2);
}

#[tokio::test]
async fn greenscale_requires_endpoint_and_refuses_empty() {
    let spec = spec_of(IntegrationKind::Greenscale);
    let missing = json!({});
    assert!(
        site(&spec, &missing)
            .validate(&missing, IntegrationScope::Global, &SECRETS)
            .await
            .is_err()
    );
    let empty = json!({ "endpoint": "" });
    assert_eq!(
        site(&spec, &empty)
            .validate(&empty, IntegrationScope::Global, &SECRETS)
            .await,
        Err(ConfigError::InvalidField {
            path: "endpoint".to_owned()
        })
    );
}

#[tokio::test]
async fn greenscale_record_has_counts_and_latency_and_never_content() {
    let spec = spec_of(IntegrationKind::Greenscale);
    let batch = [with_content(usage_event(1))];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let body = json_body(&received[0]);
    assert_eq!(body["modelId"], "gpt-4o-mini");
    assert_eq!(body["inputTokenCount"], 120);
    assert_eq!(body["outputTokenCount"], 45);
    assert_eq!(body["invocationLatency"], 1800);
    assert_eq!(body["timestamp"], "2026-11-01T00:00:02Z");
    let text = String::from_utf8_lossy(&received[0].body);
    assert!(!text.contains(PROMPT) && !text.contains(ANSWER));
}

#[test]
fn legacy_misspelled_names_are_not_aliases() {
    for name in ["prompt_layer", "weights_biases"] {
        assert!(
            !matches!(legacy_target(name), Some(LegacyTarget::Driver(_))),
            "{name}"
        );
        assert!(legacy_target(name).is_some(), "{name} is explained");
    }
    assert_eq!(
        IntegrationKind::resolve("promptlayer"),
        Some(IntegrationKind::Promptlayer)
    );
    assert_eq!(IntegrationKind::resolve("prompt_layer"), None);
}

#[tokio::test]
async fn athina_log_carries_counts_latency_and_the_event_reference() {
    let spec = spec_of(IntegrationKind::Athina);
    let batch = [with_content(usage_event(1))];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let body = json_body(&received[0]);
    assert_eq!(body["language_model_id"], "gpt-4o-mini");
    assert_eq!(body["prompt_tokens"], 120);
    assert_eq!(body["completion_tokens"], 45);
    assert_eq!(body["total_tokens"], 165);
    assert_eq!(body["response_time"], 1800);
    assert_eq!(body["session_id"], "session-1");
    assert_eq!(body["prompt"][0]["content"], PROMPT);
    assert_eq!(body["response"]["choices"][0]["message"]["content"], ANSWER);
}
