//! The REST tracing drivers of batch B (design §8.19.2 A, plan Task 24): datadog_llm_observability,
//! galileo, literalai and deepeval. The checks every destination driver must pass run from
//! `rest_support`. What is here is what is specific to each: Datadog's agent mode and its single
//! accepted status, Galileo's login and token cache, Literal AI's GraphQL answer and DeepEval's
//! request per event.

use std::sync::Arc;

use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_tracing::rest::datadog_llm_obs::DatadogLlmObsDriver;
use litellm_infra_integrations_tracing::rest::deepeval::DeepevalDriver;
use litellm_infra_integrations_tracing::rest::galileo::GalileoDriver;
use litellm_infra_integrations_tracing::rest::literalai::LiteralAiDriver;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use serde_json::{Value, json};

use super::generic_api::registry_gen;
use super::rest_support::{
    self as support, KEY, SECRETS, Spec, at, failed_event, header, json_body, other_event, path_of,
    secrets_of, send, site, tenant_scopes, usage_batch, usage_event, with_content,
};

fn datadog_config(base: &str) -> Value {
    json!({ "endpoint": base, "ml_app": "app-1" })
}

fn galileo_config(base: &str) -> Value {
    json!({ "endpoint": base, "project_id": "proj-g", "log_stream_id": "ls-1" })
}

fn literalai_config(base: &str) -> Value {
    json!({ "endpoint": base, "environment": "prod" })
}

fn deepeval_config(base: &str) -> Value {
    json!({ "endpoint": base, "environment": "staging" })
}

fn accepted() -> Behavior {
    Behavior::Ok
}

fn datadog_accepting() -> Behavior {
    Behavior::Status(202)
}

fn literalai_accepting() -> Behavior {
    Behavior::Reply(200, br#"{"data":{}}"#.to_vec())
}

fn datadog_spans(request: &Received) -> Vec<Value> {
    json_body(request)["data"]["attributes"]["spans"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

fn specs() -> [Spec; 4] {
    [
        Spec {
            kind: IntegrationKind::DatadogLlmObservability,
            driver: || Box::new(DatadogLlmObsDriver::new(&DriverDeps::default())),
            config: datadog_config,
            content_config: datadog_config,
            requests: &[("POST", "/api/intake/llm-obs/v1/trace/spans")],
            accepting: datadog_accepting,
            ids: |received| {
                received
                    .iter()
                    .flat_map(datadog_spans)
                    .filter_map(|span| span["span_id"].as_str().map(str::to_owned))
                    .collect()
            },
            credential: |request| header(request, "dd-api-key") == Some(KEY),
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: false,
            consumes: &["usage", "usage_failed"],
            batch_events: 512,
            secrets: &["api_key"],
        },
        Spec {
            kind: IntegrationKind::Galileo,
            driver: || Box::new(GalileoDriver::new(&DriverDeps::default())),
            config: galileo_config,
            content_config: galileo_config,
            requests: &[("POST", "/ingest/traces/proj-g")],
            accepting: accepted,
            ids: |received| {
                received
                    .iter()
                    .flat_map(|request| {
                        json_body(request)["traces"]
                            .as_array()
                            .cloned()
                            .unwrap_or_default()
                    })
                    .filter_map(|trace| trace["id"].as_str().map(str::to_owned))
                    .collect()
            },
            credential: |request| header(request, "galileo-api-key") == Some(KEY),
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: false,
            consumes: &["usage", "usage_failed"],
            batch_events: 1,
            secrets: &["api_key", "username", "password"],
        },
        Spec {
            kind: IntegrationKind::Literalai,
            driver: || Box::new(LiteralAiDriver::new(&DriverDeps::default())),
            config: literalai_config,
            content_config: literalai_config,
            requests: &[("POST", "/api/graphql")],
            accepting: literalai_accepting,
            ids: |received| {
                received
                    .iter()
                    .flat_map(|request| {
                        json_body(request)["variables"]
                            .as_object()
                            .cloned()
                            .unwrap_or_default()
                    })
                    .filter(|(name, _)| name.starts_with("id_"))
                    .filter_map(|(_, id)| id.as_str().map(str::to_owned))
                    .collect()
            },
            credential: |request| {
                header(request, "x-api-key") == Some(KEY)
                    && header(request, "x-client-name") == Some("litellm")
                    && header(request, "x-env") == Some("prod")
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
            kind: IntegrationKind::Deepeval,
            driver: || Box::new(DeepevalDriver::new(&DriverDeps::default())),
            config: deepeval_config,
            content_config: deepeval_config,
            requests: &[
                ("POST", "/v1/tracing"),
                ("POST", "/v1/tracing"),
                ("POST", "/v1/tracing"),
            ],
            accepting: accepted,
            ids: |received| {
                received
                    .iter()
                    .filter_map(|request| json_body(request)["uuid"].as_str().map(str::to_owned))
                    .collect()
            },
            credential: |request| header(request, "confident_api_key") == Some(KEY),
            key_in_body: false,
            key_optional: false,
            sends_nothing_without_content: false,
            names_the_rejected_event: true,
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
async fn invalid_configuration_is_refused_with_the_field_path() {
    let long = "x".repeat(129);
    let cases: Vec<(IntegrationKind, Value, &str)> = vec![
        (
            IntegrationKind::DatadogLlmObservability,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::DatadogLlmObservability,
            json!({ "mode": "relay" }),
            "mode",
        ),
        (
            IntegrationKind::DatadogLlmObservability,
            json!({ "ml_app": "a\nb" }),
            "ml_app",
        ),
        (
            IntegrationKind::Galileo,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::Galileo,
            json!({ "project_id": "a/b" }),
            "project_id",
        ),
        (
            IntegrationKind::Galileo,
            json!({ "project_id": long }),
            "project_id",
        ),
        (
            IntegrationKind::Galileo,
            json!({ "log_stream_id": ".." }),
            "log_stream_id",
        ),
        (
            IntegrationKind::Literalai,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::Literalai,
            json!({ "environment": "a b" }),
            "environment",
        ),
        (
            IntegrationKind::Deepeval,
            json!({ "surprise": 1 }),
            "surprise",
        ),
        (
            IntegrationKind::Deepeval,
            json!({ "environment": "qa" }),
            "environment",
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

fn agent_config(endpoint: &str) -> Value {
    json!({ "endpoint": endpoint, "mode": "agent" })
}

#[tokio::test]
async fn datadog_agent_mode_to_private_host_refused_for_org_scope() {
    let spec = spec_of(IntegrationKind::DatadogLlmObservability);
    for endpoint in ["http://10.0.0.5:8126", "https://agent.example.org"] {
        let config = agent_config(endpoint);
        let site = site(&spec, &config);
        for (name, scope) in tenant_scopes() {
            assert_eq!(
                site.validate(&config, scope, &[]).await,
                Err(ConfigError::UrlRefused),
                "{name} {endpoint}"
            );
            assert_eq!(
                site.deliver(&config, scope, &[], &usage_batch(1)).await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{name} {endpoint}"
            );
        }
    }

    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Status(202));
    let config = agent_config(&dest.url(""));
    let site = site(&spec, &config);
    assert_eq!(
        site.validate(&config, IntegrationScope::Global, &[]).await,
        Ok(()),
        "an agent needs no key"
    );
    site.deliver(&config, IntegrationScope::Global, &SECRETS, &usage_batch(2))
        .await
        .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(path_of(&received[0]), "/api/intake/llm-obs/v1/trace/spans");
    assert!(
        !received[0].headers.contains_key("dd-api-key"),
        "the key never travels to an agent"
    );
    assert!(!String::from_utf8_lossy(&received[0].body).contains(KEY));
}

#[tokio::test]
async fn datadog_counts_only_202_as_accepted() {
    let spec = spec_of(IntegrationKind::DatadogLlmObservability);
    for status in [200, 201, 204] {
        let (result, received) = send(
            &spec,
            &spec.config,
            &SECRETS,
            &usage_batch(1),
            Some(Behavior::Status(status)),
        )
        .await;
        assert_eq!(
            result,
            Err(DeliveryError::PermanentBatch {
                reason: "destination_unexpected_status"
            }),
            "{status}"
        );
        assert_eq!(received.len(), 1);
    }
    let (result, _) = send(&spec, &spec.config, &SECRETS, &usage_batch(1), None).await;
    assert_eq!(result, Ok(()));
    let (result, _) = send(
        &spec,
        &spec.config,
        &SECRETS,
        &usage_batch(1),
        Some(Behavior::Status(500)),
    )
    .await;
    assert_eq!(result, Err(DeliveryError::Retryable { retry_after: None }));
}

#[tokio::test]
async fn datadog_span_carries_the_event_and_its_failure() {
    let spec = spec_of(IntegrationKind::DatadogLlmObservability);
    let batch = [with_content(usage_event(1)), failed_event(2)];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let body = json_body(&received[0]);
    let attributes = &body["data"]["attributes"];
    assert_eq!(body["data"]["type"], "span");
    assert_eq!(attributes["ml_app"], "app-1");
    let spans = datadog_spans(&received[0]);
    let ok = &spans[0];
    assert_eq!(ok["parent_id"], "undefined");
    assert_eq!(ok["trace_id"].as_str().unwrap().len(), 32);
    assert!(ok["span_id"].as_str().unwrap().parse::<u64>().is_ok());
    assert_eq!(ok["status"], "ok");
    assert_eq!(ok["meta"]["kind"], "llm");
    assert_eq!(ok["meta"]["input"]["messages"][0]["role"], "user");
    assert_eq!(ok["meta"]["output"]["messages"][0]["role"], "assistant");
    assert!(ok["meta"].get("error").is_none());
    assert_eq!(ok["metrics"]["input_tokens"], 120);
    assert_eq!(ok["metrics"]["output_tokens"], 45);
    assert_eq!(ok["metrics"]["total_tokens"], 165);
    assert!((ok["metrics"]["time_to_first_token"].as_f64().unwrap() - 0.5).abs() < 1e-9);
    let start = at("2026-11-01T00:00:00.200Z").as_nanosecond();
    assert_eq!(i128::from(ok["start_ns"].as_i64().unwrap()), start);
    assert_eq!(ok["duration"], 1_800_000_000_i64);
    let tags: Vec<&str> = ok["tags"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(tags.contains(&"provider:openai") && tags.contains(&"model:gpt-4o-mini"));
    assert!(tags.contains(&"tag-a"));

    let failed = &spans[1];
    assert_eq!(failed["status"], "error");
    assert_eq!(failed["meta"]["error"]["type"], "rate_limited");
    assert!(
        failed["meta"].get("input").is_none(),
        "no content, no input"
    );
    assert_ne!(ok["span_id"], failed["span_id"]);
}

fn login_reply(token: &str) -> Behavior {
    Behavior::Reply(
        200,
        json!({ "access_token": token }).to_string().into_bytes(),
    )
}

fn login_secrets(user: &'static str) -> [(&'static str, &'static str); 2] {
    [("username", user), ("password", "p&ss w/rd")]
}

#[tokio::test]
async fn galileo_login_token_is_cached_and_refreshed_on_401() {
    let spec = spec_of(IntegrationKind::Galileo);
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![
        login_reply("tok-1"),
        Behavior::Ok,
        Behavior::Ok,
        Behavior::Status(401),
        login_reply("tok-2"),
        Behavior::Ok,
    ]));
    let config = galileo_config(&dest.url(""));
    let site = site(&spec, &config);
    let secrets = login_secrets("alice");
    for _ in 0..3 {
        site.deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(1))
            .await
            .unwrap();
    }
    let received = dest.received();
    let steps: Vec<(&str, Option<&str>)> = received
        .iter()
        .map(|r| (path_of(r), header(r, "authorization")))
        .collect();
    assert_eq!(
        steps,
        [
            ("/login", None),
            ("/v2/projects/proj-g/traces", Some("Bearer tok-1")),
            ("/v2/projects/proj-g/traces", Some("Bearer tok-1")),
            ("/v2/projects/proj-g/traces", Some("Bearer tok-1")),
            ("/login", None),
            ("/v2/projects/proj-g/traces", Some("Bearer tok-2")),
        ]
    );
    let form: Vec<(String, String)> = url::form_urlencoded::parse(&received[0].body)
        .into_owned()
        .collect();
    assert_eq!(
        form,
        [
            ("username".to_owned(), "alice".to_owned()),
            ("password".to_owned(), "p&ss w/rd".to_owned()),
        ]
    );
    assert_eq!(
        header(&received[0], "content-type"),
        Some("application/x-www-form-urlencoded")
    );
}

#[tokio::test]
async fn galileo_does_not_retry_forever_and_forgets_a_token_that_was_refused_fresh() {
    let spec = spec_of(IntegrationKind::Galileo);
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![
        login_reply("tok-1"),
        Behavior::Status(401),
        login_reply("tok-2"),
        Behavior::Ok,
    ]));
    let config = galileo_config(&dest.url(""));
    let site = site(&spec, &config);
    let secrets = login_secrets("alice");
    let first = site
        .deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(1))
        .await;
    assert_eq!(
        first,
        Err(DeliveryError::PermanentBatch {
            reason: "destination_unauthorized"
        })
    );
    assert_eq!(dest.received().len(), 2, "one login and one refused send");
    site.deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(1))
        .await
        .unwrap();
    let received = dest.received();
    assert_eq!(
        path_of(&received[2]),
        "/login",
        "the refused token was dropped"
    );
    assert_eq!(header(&received[3], "authorization"), Some("Bearer tok-2"));
}

#[tokio::test]
async fn galileo_tokens_are_never_shared_between_credentials() {
    let spec = spec_of(IntegrationKind::Galileo);
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![
        login_reply("tok-alice"),
        Behavior::Ok,
        login_reply("tok-bob"),
        Behavior::Ok,
        Behavior::Ok,
        Behavior::Ok,
    ]));
    let config = galileo_config(&dest.url(""));
    let site = site(&spec, &config);
    for user in ["alice", "bob", "alice"] {
        site.deliver(
            &config,
            IntegrationScope::Global,
            &login_secrets(user),
            &usage_batch(1),
        )
        .await
        .unwrap();
    }
    let received = dest.received();
    let bearers: Vec<Option<&str>> = received
        .iter()
        .filter(|r| path_of(r).ends_with("/traces"))
        .map(|r| header(r, "authorization"))
        .collect();
    assert_eq!(
        bearers,
        [
            Some("Bearer tok-alice"),
            Some("Bearer tok-bob"),
            Some("Bearer tok-alice")
        ]
    );
    assert_eq!(
        received.iter().filter(|r| path_of(r) == "/login").count(),
        2,
        "alice's second delivery reuses her own token"
    );
}

#[tokio::test]
async fn galileo_tokens_are_keyed_by_the_password_as_well_as_the_username() {
    let spec = spec_of(IntegrationKind::Galileo);
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![
        login_reply("tok-first"),
        Behavior::Ok,
        login_reply("tok-second"),
        Behavior::Ok,
    ]));
    let config = galileo_config(&dest.url(""));
    let site = site(&spec, &config);
    for password in ["first-password", "second-password"] {
        site.deliver(
            &config,
            IntegrationScope::Global,
            &[("username", "alice"), ("password", password)],
            &usage_batch(1),
        )
        .await
        .unwrap();
    }
    let received = dest.received();
    let bearers: Vec<Option<&str>> = received
        .iter()
        .filter(|r| path_of(r).ends_with("/traces"))
        .map(|r| header(r, "authorization"))
        .collect();
    assert_eq!(
        bearers,
        [Some("Bearer tok-first"), Some("Bearer tok-second")]
    );
}

#[tokio::test]
async fn galileo_login_failures_stop_before_any_trace_is_sent() {
    let spec = spec_of(IntegrationKind::Galileo);
    let cases = [
        (
            Behavior::Status(401),
            DeliveryError::PermanentBatch {
                reason: "destination_unauthorized",
            },
        ),
        (
            Behavior::Reply(200, br#"{"other":1}"#.to_vec()),
            DeliveryError::PermanentBatch {
                reason: "login_failed",
            },
        ),
        (
            Behavior::Reply(200, br#"{"access_token":""}"#.to_vec()),
            DeliveryError::PermanentBatch {
                reason: "login_failed",
            },
        ),
        (
            Behavior::Reply(200, b"{\"access_token\":\"a\\nb\"}".to_vec()),
            DeliveryError::PermanentBatch {
                reason: "login_failed",
            },
        ),
        (
            Behavior::Reply(200, b"not json".to_vec()),
            DeliveryError::PermanentBatch {
                reason: "login_failed",
            },
        ),
        (
            Behavior::Status(503),
            DeliveryError::Retryable { retry_after: None },
        ),
    ];
    for (behavior, expected) in cases {
        let dest = FakeDestination::start().await.unwrap();
        dest.set(behavior.clone());
        let config = galileo_config(&dest.url(""));
        let result = site(&spec, &config)
            .deliver(
                &config,
                IntegrationScope::Global,
                &login_secrets("alice"),
                &usage_batch(1),
            )
            .await;
        assert_eq!(result, Err(expected), "{behavior:?}");
        assert_eq!(dest.received().len(), 1, "{behavior:?}: only the login");
    }
}

#[tokio::test]
async fn galileo_needs_a_key_or_both_login_halves() {
    let spec = spec_of(IntegrationKind::Galileo);
    let config = galileo_config("https://collector.example.org");
    let site = site(&spec, &config);
    for (secrets, name) in [
        (secrets_of(&[("username", "alice")]), "password"),
        (secrets_of(&[("password", "pw")]), "username"),
        (secrets_of(&[]), "api_key"),
    ] {
        let pairs: Vec<(&str, &str)> = secrets
            .iter()
            .map(|(name, value)| (name.as_str(), value.expose()))
            .collect();
        assert_eq!(
            site.validate(&config, IntegrationScope::Global, &pairs)
                .await,
            Err(ConfigError::MissingSecret {
                name: name.to_owned()
            })
        );
    }
    assert_eq!(
        site.validate(&config, IntegrationScope::Global, &login_secrets("alice"))
            .await,
        Ok(())
    );
}

#[tokio::test]
async fn galileo_trace_has_one_llm_span_and_the_stream() {
    let spec = spec_of(IntegrationKind::Galileo);
    let batch = [with_content(usage_event(1)), failed_event(2)];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let body = json_body(&received[0]);
    assert_eq!(body["log_stream_id"], "ls-1");
    assert_eq!(body["logging_method"], "api_direct");
    let traces = body["traces"].as_array().unwrap();
    assert_eq!(traces.len(), 2);
    let ok = &traces[0];
    let span = &ok["spans"][0];
    assert_eq!(span["trace_id"], ok["id"]);
    assert_eq!(span["parent_id"], ok["id"]);
    assert_eq!(span["type"], "llm");
    assert_eq!(span["model"], "gpt-4o-mini");
    assert_eq!(ok["status_code"], 200);
    assert_eq!(ok["metrics"]["num_input_tokens"], 120);
    assert_eq!(ok["metrics"]["num_output_tokens"], 45);
    assert_eq!(ok["metrics"]["num_total_tokens"], 165);
    assert_eq!(ok["metrics"]["duration_ns"], 1_800_000_000_i64);
    assert_eq!(traces[1]["status_code"], 500);
    assert_ne!(ok["id"], traces[1]["id"]);
}

#[tokio::test]
async fn literalai_graphql_errors_array_is_classified_not_ignored() {
    let spec = spec_of(IntegrationKind::Literalai);
    let three = [usage_event(1), usage_event(2), usage_event(3)];
    let shifted = [
        other_event(EventKind::BudgetAlert, 9),
        usage_event(1),
        usage_event(2),
    ];
    let cases: Vec<(&[IntegrationEvent], &str, Result<(), DeliveryError>)> = vec![
        (
            &three,
            r#"{"data":{"step0":{"ok":true},"step1":{"ok":true}}}"#,
            Ok(()),
        ),
        (
            &three,
            r#"{"errors":[{"message":"x"}]}"#,
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            &three,
            r#"{"errors":[{"message":"x","path":["step1"]}]}"#,
            Err(DeliveryError::PermanentEvent { index: Some(1) }),
        ),
        (
            &three,
            r#"{"errors":[{"path":["step9"]}]}"#,
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            &three,
            r#"{"errors":[{"path":["nope"]}]}"#,
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            &three,
            r#"{"data":{"step0":{"ok":true},"step2":{"ok":false,"message":"bad"}}}"#,
            Err(DeliveryError::PermanentEvent { index: Some(2) }),
        ),
        (
            &three,
            r#"{"data":{"step2":{"ok":false},"step1":{"ok":false},"step0":{"ok":true}}}"#,
            Err(DeliveryError::PermanentEvent { index: Some(1) }),
        ),
        (
            &shifted,
            r#"{"errors":[{"path":["step1"]}]}"#,
            Err(DeliveryError::PermanentEvent { index: Some(2) }),
        ),
        (
            &three,
            "<html>proxy</html>",
            Err(DeliveryError::Retryable { retry_after: None }),
        ),
    ];
    for (batch, answer, expected) in cases {
        let (result, received) = send(
            &spec,
            &spec.config,
            &SECRETS,
            batch,
            Some(Behavior::Reply(200, answer.as_bytes().to_vec())),
        )
        .await;
        assert_eq!(result, expected, "{answer}");
        assert_eq!(received.len(), 1, "{answer}");
    }
}

#[tokio::test]
async fn literalai_sends_one_mutation_with_a_step_per_event() {
    let spec = spec_of(IntegrationKind::Literalai);
    let batch = [
        with_content(usage_event(1)),
        failed_event(2),
        usage_event(3),
    ];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    assert_eq!(received.len(), 1);
    let body = json_body(&received[0]);
    let query = body["query"].as_str().unwrap();
    assert!(query.starts_with("mutation AddStep("));
    for index in 0..3 {
        assert!(
            query.contains(&format!("step{index}: ingestStep(")),
            "{index}"
        );
        assert!(query.contains(&format!("$id_{index}: String!")), "{index}");
        assert!(
            query.contains(&format!("generation: $generation_{index}")),
            "{index}"
        );
    }
    assert!(!query.contains("step3"));
    let variables = body["variables"].as_object().unwrap();
    assert!(variables.values().all(|value| !value.is_null()));
    assert_eq!(variables["type_0"], "llm");
    assert_eq!(variables["name_0"], "gpt-4o-mini");
    assert_eq!(variables["threadId_0"], "session-1");
    assert_eq!(variables["generation_0"]["inputTokenCount"], 120);
    assert_eq!(variables["generation_0"]["outputTokenCount"], 45);
    assert_eq!(variables["generation_0"]["tokenCount"], 165);
    assert_eq!(variables["generation_0"]["provider"], "openai");
    assert!(variables.get("error_0").is_none());
    assert_eq!(variables["error_1"], "rate_limited");
    assert!(
        variables["generation_1"].get("messages").is_none(),
        "no content, no messages"
    );
    assert!(variables["generation_0"].get("messages").is_some());
}

#[tokio::test]
async fn deepeval_sends_one_request_per_event_and_still_idempotent() {
    let spec = spec_of(IntegrationKind::Deepeval);
    let batch = usage_batch(3);
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    assert_eq!(received.len(), 3);
    let ids: std::collections::BTreeSet<String> = (spec.ids)(&received).into_iter().collect();
    assert_eq!(ids.len(), 3);

    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Script(vec![
        Behavior::Ok,
        Behavior::Status(400),
        Behavior::Ok,
    ]));
    let config = deepeval_config(&dest.url(""));
    let site = site(&spec, &config);
    let first = site
        .deliver(&config, IntegrationScope::Global, &SECRETS, &batch)
        .await;
    assert_eq!(
        first,
        Err(DeliveryError::PermanentEvent { index: Some(1) }),
        "the rejected request names its event"
    );
    assert_eq!(
        dest.received().len(),
        2,
        "events after the rejected one wait"
    );
    site.deliver(&config, IntegrationScope::Global, &SECRETS, &batch)
        .await
        .unwrap();
    let received = dest.received();
    assert_eq!(
        received[0].body, received[2].body,
        "a resent event is the same trace"
    );
    assert_eq!(received[1].body, received[3].body);
}

#[tokio::test]
async fn deepeval_trace_body_matches_the_confident_api_shape() {
    let spec = spec_of(IntegrationKind::Deepeval);
    let batch = [with_content(usage_event(1)), failed_event(2)];
    let (result, received) = send(&spec, &spec.config, &SECRETS, &batch, None).await;
    assert_eq!(result, Ok(()));
    let ok = json_body(&received[0]);
    assert_eq!(ok["environment"], "staging");
    for empty in ["baseSpans", "agentSpans", "retrieverSpans", "toolSpans"] {
        assert_eq!(ok[empty], json!([]), "{empty}");
    }
    assert_eq!(ok["startTime"], "2026-11-01T00:00:00.200Z");
    assert_eq!(ok["endTime"], "2026-11-01T00:00:02.000Z");
    let span = &ok["llmSpans"][0];
    assert_eq!(span["traceUuid"], ok["uuid"]);
    assert_eq!(span["name"], "litellm_success_callback");
    assert_eq!(span["status"], "SUCCESS");
    assert_eq!(span["type"], "llm");
    assert_eq!(span["model"], "gpt-4o-mini");
    assert_eq!(span["inputTokenCount"], 120);
    assert_eq!(span["outputTokenCount"], 45);

    let failed = json_body(&received[1]);
    let span = &failed["llmSpans"][0];
    assert_eq!(span["name"], "litellm_failure_callback");
    assert_eq!(span["status"], "ERRORED");
    assert_eq!(span["error"], "rate_limited");
    assert!(span.get("inputTokenCount").is_none());
    assert_ne!(ok["uuid"], failed["uuid"]);
}
