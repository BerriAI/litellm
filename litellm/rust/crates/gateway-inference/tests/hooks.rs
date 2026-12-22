//! When a route tells the host's callback hooks about a call, and what they change of it.

mod support;

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::Request,
    response::Response,
};
use futures_util::future::BoxFuture;
use litellm_callbacks::{
    Abort, Callback, CallbackError, ErasedCallback, Field, FieldSet, Hook, HookInput, HookOutput,
    Manifest, Patch, Selection, Subscription, Verdict,
};
use litellm_gateway_inference::{RateLimited, refused_before_body};
use parking_lot::Mutex;
use rstest::rstest;
use serde_json::{Map, Value, json};
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_partial_json, method},
};

const STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

type HookBehavior = fn(Hook) -> HookOutput;

/// A callback on every hook the route tells, which records each one with what it read and
/// answers as `behavior` says.
struct Recording {
    manifest: Manifest,
    seen: Mutex<Vec<(Hook, Value)>>,
    behavior: HookBehavior,
}

const ENDED: [Field; 4] = [
    Field::Outcome,
    Field::Usage,
    Field::LoggedModelGroup,
    Field::Cost,
];

impl Recording {
    fn with_behavior(behavior: HookBehavior) -> Arc<Self> {
        Arc::new(Self {
            manifest: Manifest {
                selection: Selection::with_name("recording"),
                subscriptions: vec![
                    Subscription {
                        writes: FieldSet::of(&[Field::OptionalParams]),
                        may_abort: true,
                        ..Subscription::on(Hook::PreCall)
                    },
                    Subscription::on(Hook::PostCallSuccess),
                    Subscription {
                        writes: FieldSet::of(&[Field::ResponseHeaders]),
                        ..Subscription::on(Hook::ResponseHeaders)
                    },
                    Subscription {
                        reads: FieldSet::of(&[Field::Outcome]),
                        ..Subscription::on(Hook::PostCallFailure)
                    },
                    Subscription {
                        reads: FieldSet::of(&ENDED),
                        ..Subscription::on(Hook::AttemptEnded)
                    },
                ],
                has_request_state: false,
            },
            seen: Mutex::default(),
            behavior,
        })
    }

    fn silent() -> Arc<Self> {
        Self::with_behavior(|_| Ok(None))
    }

    /// The hooks seen once `count` of them were, since the success log runs after the answer.
    async fn seen(&self, count: usize) -> Vec<(Hook, Value)> {
        for _ in 0..200 {
            if self.seen.lock().len() >= count {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        self.seen.lock().clone()
    }
}

impl Callback for Recording {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        _state: Option<&'a ()>,
    ) -> BoxFuture<'a, HookOutput> {
        let read: Map<String, Value> = ENDED
            .into_iter()
            .filter_map(|field| {
                let value = input.fields.raw(field).ok()??.clone();
                Some((format!("{field:?}"), value))
            })
            .collect();
        let mut read = read;
        let failed_with = litellm_gateway_inference::record::read(|entries| {
            let failure = entries.failure.as_ref()?;
            failure.error_information(str::to_owned).error_class
        });
        if let Some(Some(class)) = failed_with {
            read.insert("FailedWith".to_owned(), Value::from(class));
        }
        self.seen.lock().push((input.hook, Value::Object(read)));
        Box::pin(async move { (self.behavior)(input.hook) })
    }
}

fn app(upstream: &MockServer, recording: &Arc<Recording>) -> Router {
    app_of("anthropic/test-model", upstream, recording)
}

/// The app whose one deployment, `public/model`, is `model` at `upstream`.
fn app_of(model: &str, upstream: &MockServer, recording: &Arc<Recording>) -> Router {
    let callback: Arc<dyn ErasedCallback> = recording.clone();
    support::app_with_callbacks(model, &upstream.uri(), vec![callback])
}

async fn send_message(app: Router, stream: bool) -> Response {
    let body = json!({"model": "public/model", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16, "stream": stream});
    app.oneshot(
        Request::post("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
    .unwrap()
}

async fn upstream_returning(template: ResponseTemplate) -> MockServer {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(template)
        .mount(&upstream)
        .await;
    upstream
}

fn message() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({"id": "msg_1", "type": "message",
        "role": "assistant", "model": "test-model", "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 8, "output_tokens": 14, "cache_read_input_tokens": 100}}))
}

fn hooks(seen: &[(Hook, Value)]) -> Vec<Hook> {
    seen.iter().map(|(hook, _)| *hook).collect()
}

fn ended(outcome: &str, prompt: u64, completion: u64, cached: u64) -> Value {
    json!({
        "Outcome": outcome,
        "Usage": {"rejected": null, "streamed": null, "combined": null, "upstream": null,
            "socket_session": null, "logged": null,
            "response": {"rejected": null, "prompt_tokens": prompt,
                "completion_tokens": completion, "total_tokens": prompt + completion,
                "cached_tokens": cached, "prompt_audio_tokens": null, "cache_write_tokens": null,
                "cache_creation_tokens": null, "reasoning_tokens": null,
                "completion_audio_tokens": null, "cache_read_input_tokens": null,
                "cache_creation_input_tokens": null, "duration_seconds": null,
                "output_image_count": null}},
        "LoggedModelGroup": {"rejected": null, "value": "public/model", "error_type": null,
            "error_text": null},
    })
}

#[rstest]
#[tokio::test]
async fn a_complete_answer_runs_the_hooks_in_the_proxys_order_and_logs_what_it_used() {
    let upstream = upstream_returning(message()).await;
    let recording = Recording::silent();

    let response = send_message(app(&upstream, &recording), false).await;

    assert_eq!(response.status(), 200);
    let seen = recording.seen(4).await;
    assert_eq!(
        (hooks(&seen), seen.last().map(|(_, read)| read.clone())),
        (
            vec![
                Hook::PreCall,
                Hook::PostCallSuccess,
                Hook::ResponseHeaders,
                Hook::AttemptEnded
            ],
            Some(ended("success", 108, 14, 100))
        )
    );
}

#[rstest]
#[tokio::test]
async fn a_stream_is_logged_when_its_body_ends_and_never_reaches_post_call_success() {
    let upstream =
        upstream_returning(ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream"))
            .await;
    let recording = Recording::silent();

    let response = send_message(app(&upstream, &recording), true).await;
    let before_the_body = hooks(&recording.seen.lock());
    to_bytes(response.into_body(), 4096).await.unwrap();

    let seen = recording.seen(3).await;
    assert_eq!(
        (
            before_the_body,
            hooks(&seen),
            seen.last().map(|(_, read)| read.clone())
        ),
        (
            vec![Hook::PreCall, Hook::ResponseHeaders],
            vec![Hook::PreCall, Hook::ResponseHeaders, Hook::AttemptEnded],
            Some(ended("success", 3, 5, 0))
        )
    );
}

/// `test-model` at rates this test sets, so the price follows from the counts the answer reports.
fn pricing_test_model() -> Value {
    json!({"test-model": {"litellm_provider": "anthropic", "mode": "chat",
        "input_cost_per_token": 0.001, "output_cost_per_token": 0.01,
        "cache_read_input_token_cost": 0.0001}})
}

#[rstest]
#[case::a_complete_answer(false, pricing_test_model(), Some(8.0 * 0.001 + 100.0 * 0.0001 + 14.0 * 0.01))]
#[case::a_stream_read_to_its_end(true, pricing_test_model(), Some(3.0 * 0.001 + 5.0 * 0.01))]
#[case::a_model_the_cost_map_does_not_price(
    false,
    json!({"other-model": {"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 0.001, "output_cost_per_token": 0.01}}),
    None
)]
#[tokio::test]
async fn the_success_log_reads_the_price_of_what_the_call_used(
    #[case] stream: bool,
    #[case] rows: Value,
    #[case] expected: Option<f64>,
) {
    let upstream = upstream_returning(match stream {
        true => ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream"),
        false => message(),
    })
    .await;
    let recording = Recording::silent();
    let callback: Arc<dyn ErasedCallback> = recording.clone();
    let (app, gateway) = support::app_and_gateway_with_callbacks(
        "anthropic/test-model",
        &upstream.uri(),
        vec![callback],
    );
    gateway.install(support::cost_map(rows));

    let response = send_message(app, stream).await;
    to_bytes(response.into_body(), 4096).await.unwrap();

    let seen = recording.seen(if stream { 3 } else { 4 }).await;
    let (hook, read) = seen.last().unwrap();
    let nanodollars = |cost: f64| (cost * 1e9).round();
    let cost = read
        .get("Cost")
        .and_then(|cost| cost["response_cost"].as_f64());
    assert_eq!(
        (*hook, cost.map(nanodollars)),
        (Hook::AttemptEnded, expected.map(nanodollars))
    );
}

#[rstest]
#[tokio::test]
async fn a_stream_the_client_drops_after_its_first_event_is_logged_once_with_what_it_counted() {
    let upstream =
        upstream_returning(ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream"))
            .await;
    let recording = Recording::silent();

    let mut body = send_message(app(&upstream, &recording), true)
        .await
        .into_body()
        .into_data_stream();
    futures_util::StreamExt::next(&mut body)
        .await
        .unwrap()
        .unwrap();
    drop(body);

    let seen = recording.seen(4).await;
    let mut disconnected = ended("success", 3, 1, 0);
    disconnected["FailedWith"] = Value::from("ClientDisconnected");
    assert_eq!(
        (hooks(&seen), seen.last().map(|(_, read)| read.clone())),
        (
            vec![Hook::PreCall, Hook::ResponseHeaders, Hook::AttemptEnded],
            Some(disconnected)
        )
    );
}

#[rstest]
#[tokio::test]
async fn a_stream_the_client_drops_before_its_first_event_tells_neither_log() {
    let upstream =
        upstream_returning(ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream"))
            .await;
    let recording = Recording::silent();

    drop(send_message(app(&upstream, &recording), true).await);

    assert_eq!(
        hooks(&recording.seen(3).await),
        vec![Hook::PreCall, Hook::ResponseHeaders]
    );
}

#[tokio::test]
async fn what_the_hooks_change_reaches_the_provider_and_the_client() {
    let upstream = MockServer::start().await;
    Mock::given(body_partial_json(json!({"max_tokens": 5})))
        .respond_with(message())
        .expect(1)
        .mount(&upstream)
        .await;
    let recording = Recording::with_behavior(|hook| {
        Ok(match hook {
            Hook::PreCall => Some(Verdict::Patch(Patch::default().merge(
                Field::OptionalParams,
                Map::from_iter([("max_tokens".to_owned(), json!(5))]),
            ))),
            Hook::ResponseHeaders => Some(Verdict::Patch(Patch::default().merge(
                Field::ResponseHeaders,
                Map::from_iter([("x-litellm-test-hook".to_owned(), json!("seen"))]),
            ))),
            _ => None,
        })
    });

    let response = send_message(app(&upstream, &recording), false).await;

    assert_eq!(
        (
            response.status().as_u16(),
            response.headers().get("x-litellm-test-hook")
        ),
        (200, Some(&"seen".parse().unwrap()))
    );
}

fn refuses(hook: Hook) -> HookOutput {
    Ok((hook == Hook::PreCall).then(|| Verdict::Abort(Abort::new(429, "slow down"))))
}

fn fails(hook: Hook) -> HookOutput {
    match hook {
        Hook::PreCall => Err(CallbackError::Failed(
            "the counter store is down".to_owned(),
        )),
        _ => Ok(None),
    }
}

#[rstest]
#[case::refuses_in_its_status_and_words(refuses, 429, "rate_limit_error", "slow down")]
#[case::fails_with_what_failed_and_why(
    fails,
    500,
    "api_error",
    "the recording callback failed on PreCall: the counter store is down"
)]
#[tokio::test]
async fn a_call_a_pre_call_hook_ends_is_answered_for_it_and_never_reaches_the_provider(
    #[case] behavior: HookBehavior,
    #[case] expected_status: u16,
    #[case] kind: &str,
    #[case] message: &str,
) {
    let upstream = upstream_returning(self::message()).await;
    let recording = Recording::with_behavior(behavior);

    let response = send_message(app(&upstream, &recording), false).await;

    let status = response.status().as_u16();
    let body = support::json(response).await;
    let seen = recording.seen(3).await;
    assert_eq!(
        (
            status,
            body,
            upstream.received_requests().await.unwrap().len(),
            hooks(&seen),
            seen.last().map(|(_, read)| read["Outcome"].clone())
        ),
        (
            expected_status,
            json!({"type": "error", "error": {"type": kind, "message": message}}),
            0,
            vec![Hook::PreCall, Hook::PostCallFailure, Hook::AttemptEnded],
            Some(json!("failure"))
        )
    );
}

/// How the provider fails a call in [`a_call_that_fails_tells_the_failure_hooks_how_it_failed`].
#[derive(Clone, Copy, Debug)]
enum Fails {
    Refusing,
    BreakingItsStream,
    SendingAnErrorEvent,
}

const ERROR_EVENT_STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
    "event: error\n",
    "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
);

#[rstest]
#[case::the_provider_refuses_it(Fails::Refusing, 3, "BadRequestError")]
#[case::its_stream_breaks(Fails::BreakingItsStream, 4, "APIConnectionError")]
#[case::its_stream_sends_an_error_event(Fails::SendingAnErrorEvent, 4, "InternalServerError")]
#[tokio::test]
async fn a_call_that_fails_tells_the_failure_hooks_how_it_failed(
    #[case] fails: Fails,
    #[case] told: usize,
    #[case] class: &str,
) {
    let recording = Recording::silent();
    let response = match fails {
        Fails::Refusing => {
            let upstream = upstream_returning(ResponseTemplate::new(400).set_body_json(
                json!({"type": "error", "error": {"type": "invalid_request_error", "message": "no"}}),
            ))
            .await;
            send_message(app(&upstream, &recording), false).await
        }
        Fails::BreakingItsStream => {
            let base = support::truncating_upstream("event: message_start\ndata: {}\n\n").await;
            let callback: Arc<dyn ErasedCallback> = recording.clone();
            let app = support::app_with_callbacks("anthropic/test-model", &base, vec![callback]);
            send_message(app, true).await
        }
        Fails::SendingAnErrorEvent => {
            let upstream = upstream_returning(
                ResponseTemplate::new(200).set_body_raw(ERROR_EVENT_STREAM, "text/event-stream"),
            )
            .await;
            send_message(app(&upstream, &recording), true).await
        }
    };
    let _ = to_bytes(response.into_body(), 4096).await;

    let seen = recording.seen(told).await;
    let after_the_call: Vec<(Hook, Value, Value)> = seen
        .into_iter()
        .filter(|(hook, _)| !matches!(hook, Hook::PreCall | Hook::ResponseHeaders))
        .map(|(hook, read)| (hook, read["Outcome"].clone(), read["FailedWith"].clone()))
        .collect();
    assert_eq!(
        after_the_call,
        vec![
            (Hook::PostCallFailure, json!("failure"), json!(class)),
            (Hook::AttemptEnded, json!("failure"), json!(class))
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_body_that_cannot_be_read_tells_the_failure_hooks() {
    let upstream = upstream_returning(message()).await;
    let recording = Recording::silent();

    let response = app(&upstream, &recording)
        .oneshot(
            Request::post("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from("{not json"))
                .unwrap(),
        )
        .await
        .unwrap();

    let seen = recording.seen(2).await;
    assert_eq!(
        (
            response.status().is_client_error(),
            hooks(&seen),
            seen.iter()
                .map(|(_, read)| read["Outcome"].clone())
                .collect::<Vec<_>>(),
            upstream.received_requests().await.unwrap().len()
        ),
        (
            true,
            vec![Hook::PostCallFailure, Hook::AttemptEnded],
            vec![json!("failure"), json!("failure")],
            0
        )
    );
}

#[rstest]
#[tokio::test]
async fn a_call_a_limit_refuses_before_its_body_tells_the_failure_hooks_of_the_refusal() {
    let recording = Recording::silent();
    let callback: Arc<dyn ErasedCallback> = recording.clone();
    let (_, gateway) = support::app_and_gateway_with_callbacks(
        "anthropic/test-model",
        "http://127.0.0.1:9",
        vec![callback],
    );
    let limited = RateLimited {
        message: "over".to_owned(),
        headers: Vec::new(),
    };

    refused_before_body(
        &gateway,
        &support::master_key(),
        "/v1/messages",
        limited.into(),
    )
    .await;

    let told: Vec<(Hook, Value, Value)> = recording
        .seen(2)
        .await
        .into_iter()
        .map(|(hook, read)| (hook, read["Outcome"].clone(), read["FailedWith"].clone()))
        .collect();
    assert_eq!(
        told,
        vec![
            (
                Hook::PostCallFailure,
                json!("failure"),
                json!("ProxyRateLimitError")
            ),
            (
                Hook::AttemptEnded,
                json!("failure"),
                json!("ProxyRateLimitError")
            )
        ]
    );
}

#[rstest]
#[case::messages("/v1/messages")]
#[case::ocr("/v1/ocr")]
#[tokio::test]
async fn every_route_asks_the_pre_call_hook_before_it_reaches_a_provider(#[case] path: &str) {
    let upstream = upstream_returning(message()).await;
    let recording = Recording::with_behavior(refuses);

    let response = support::post(
        app(&upstream, &recording),
        path,
        json!({"model": "public/model"}),
    )
    .await;

    assert_eq!(
        (
            response.status().as_u16(),
            upstream.received_requests().await.unwrap().len(),
            hooks(&recording.seen(3).await)
        ),
        (
            429,
            0,
            vec![Hook::PreCall, Hook::PostCallFailure, Hook::AttemptEnded]
        )
    );
}

const FACTS: [Field; 6] = [
    Field::KeyIdentity,
    Field::LoggedKeyIdentity,
    Field::Deployment,
    Field::AttemptTiming,
    Field::SpendLogId,
    Field::SpendLogInput,
];

/// A callback that keeps what the success log hands it of the call: the facts of `FACTS` and the
/// call's own facts.
#[derive(Default)]
struct Facts {
    seen: Mutex<Option<(Map<String, Value>, Value)>>,
}

impl Callback for Facts {
    type State = ();

    fn manifest(&self) -> &Manifest {
        static MANIFEST: std::sync::OnceLock<Manifest> = std::sync::OnceLock::new();
        MANIFEST.get_or_init(|| Manifest {
            selection: Selection::with_name("facts"),
            subscriptions: vec![Subscription {
                reads: FieldSet::of(&FACTS),
                ..Subscription::on(Hook::AttemptEnded)
            }],
            has_request_state: false,
        })
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        _state: Option<&'a ()>,
    ) -> BoxFuture<'a, HookOutput> {
        let read = FACTS
            .into_iter()
            .filter_map(|field| {
                let value = input.fields.raw(field).ok()??.clone();
                Some((format!("{field:?}"), value))
            })
            .collect();
        let call = serde_json::to_value(&input.call).unwrap();
        *self.seen.lock() = Some((read, call));
        Box::pin(async { Ok(None) })
    }
}

impl Facts {
    async fn seen(&self) -> (Map<String, Value>, Value) {
        for _ in 0..200 {
            if let Some(seen) = self.seen.lock().clone() {
                return seen;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("the success log never ran")
    }
}

/// A logged UTC `Moment`'s fields, most significant first, which order as the moments do.
fn in_order(moment: &Value) -> [i64; 7] {
    [
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "second",
        "microsecond",
    ]
    .map(|field| moment[field].as_i64().unwrap())
}

#[rstest]
#[case::a_complete_answer(false)]
#[case::a_stream(true)]
#[tokio::test]
async fn the_success_log_is_told_who_called_which_deployment_answered_when_and_under_what_id(
    #[case] stream: bool,
) {
    let template = if stream {
        ResponseTemplate::new(200).set_body_raw(STREAM, "text/event-stream")
    } else {
        message()
    };
    let upstream = upstream_returning(template).await;
    let facts = Arc::new(Facts::default());
    let callback: Arc<dyn ErasedCallback> = facts.clone();
    let app = support::app_with_callbacks("anthropic/test-model", &upstream.uri(), vec![callback]);

    let response = send_message(app, stream).await;
    to_bytes(response.into_body(), 4096).await.unwrap();
    let (read, call) = facts.seen().await;

    let timing = &read["AttemptTiming"];
    let order = ["start", "api_call_start", "completion_start", "end"]
        .map(|moment| in_order(&timing[moment]));
    let deployment_id = read["Deployment"]["model_info"]["id"].clone();
    assert_eq!(
        (
            read["KeyIdentity"]["key_hash"].clone(),
            read["KeyIdentity"]["user_id"].clone(),
            read["LoggedKeyIdentity"]["key_hash"].clone(),
            read["LoggedKeyIdentity"]["request_route"].clone(),
            read["Deployment"]["provider"].clone(),
            deployment_id.is_string(),
            call["target"]["deployment_id"] == deployment_id,
            call["target"]["provider"].clone(),
            read["SpendLogId"]["id"].clone(),
            order.is_sorted(),
        ),
        (
            json!("litellm_proxy_master_key"),
            json!("default_user_id"),
            json!("litellm_proxy_master_key"),
            json!("/v1/messages"),
            json!("anthropic"),
            true,
            true,
            json!("anthropic"),
            json!("msg_1"),
            true,
        )
    );
}

/// Python tags a call's spend log row with the client its `user-agent` names and then the header
/// whole, read as Starlette decodes a header, so bytes that are UTF-8 on the wire are logged as
/// the Latin-1 characters they decode to.
#[rstest]
#[tokio::test]
async fn a_served_calls_spend_log_is_tagged_with_the_requests_user_agent() {
    let upstream = upstream_returning(ResponseTemplate::new(200).set_body_json(
        json!({"type": "message",
        "role": "assistant", "model": "test-model", "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 8, "output_tokens": 14}}),
    ))
    .await;
    let facts = Arc::new(Facts::default());
    let callback: Arc<dyn ErasedCallback> = facts.clone();
    let app = support::app_with_callbacks("anthropic/test-model", &upstream.uri(), vec![callback]);
    let body = json!({"model": "public/model", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16});
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header(
            "user-agent",
            axum::http::HeaderValue::from_bytes("probe/1.0 (café)".as_bytes()).unwrap(),
        )
        .body(Body::from(body.to_string()))
        .unwrap();

    let response = app.oneshot(request).await.unwrap();
    to_bytes(response.into_body(), 4096).await.unwrap();
    let (read, _) = facts.seen().await;

    assert_eq!(
        read["SpendLogInput"]["row"]["row"]["metadata"]["tags"],
        json!([
            "User-Agent: probe",
            "User-Agent: probe/1.0 (caf\u{c3}\u{a9})"
        ])
    );
}

/// A spend log row for an answer that names no id of its own is written under the call id the
/// gateway's call id layer resolved, which the call's facts carry too.
#[rstest]
#[tokio::test]
async fn an_answer_without_an_id_is_logged_under_the_call_id() {
    let upstream = upstream_returning(ResponseTemplate::new(200).set_body_json(
        json!({"type": "message",
        "role": "assistant", "model": "test-model", "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 8, "output_tokens": 14}}),
    ))
    .await;
    let facts = Arc::new(Facts::default());
    let callback: Arc<dyn ErasedCallback> = facts.clone();
    let app = support::app_with_callbacks("anthropic/test-model", &upstream.uri(), vec![callback]);
    let body = json!({"model": "public/model", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16});
    let mut request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("x-request-id", "not-the-call-id")
        .body(Body::from(body.to_string()))
        .unwrap();
    request
        .extensions_mut()
        .insert(tower_http::request_id::RequestId::new(
            axum::http::HeaderValue::from_static("call-7"),
        ));

    let response = app.oneshot(request).await.unwrap();
    to_bytes(response.into_body(), 4096).await.unwrap();
    let (read, call) = facts.seen().await;

    assert_eq!(
        (
            read["SpendLogId"]["id"].clone(),
            call["ids"]["call_id"].clone()
        ),
        (json!("call-7"), json!("call-7"))
    );
}

/// A callback that keeps the spend log input the failure hook hands it.
struct FailureLog {
    manifest: Manifest,
    logged: Mutex<Vec<Value>>,
}

impl FailureLog {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            manifest: Manifest {
                selection: Selection::with_name("failure-log"),
                subscriptions: vec![Subscription {
                    reads: FieldSet::of(&[Field::SpendLogInput]),
                    ..Subscription::on(Hook::PostCallFailure)
                }],
                has_request_state: false,
            },
            logged: Mutex::default(),
        })
    }

    /// The row the one failure logged, once it was.
    async fn row(&self) -> Value {
        for _ in 0..200 {
            if let Some(input) = self.logged.lock().first() {
                return input["rows"][0]["row"].clone();
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("no failure was logged")
    }
}

impl Callback for FailureLog {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        _state: Option<&'a ()>,
    ) -> BoxFuture<'a, HookOutput> {
        if let Ok(Some(logged)) = input.fields.raw(Field::SpendLogInput) {
            self.logged.lock().push(logged.clone());
        }
        Box::pin(async { Ok(None) })
    }
}

/// What a failure's row names of where it failed and why.
fn named(row: &Value) -> Value {
    let error = &row["metadata"]["error_information"];
    json!({
        "names_a_deployment": row["metadata"]["model_info"]["id"].as_str().is_some_and(|id| !id.is_empty()),
        "api_base": row["litellm_params"]["api_base"],
        "status": row["metadata"]["status"],
        "error_code": error["error_code"],
        "error_class": error["error_class"],
        "llm_provider": error["llm_provider"],
    })
}

#[rstest]
#[case::the_provider_fails_it(None)]
#[case::its_stream_breaks_before_any_content(Some("event: message_start\ndata: {}\n\n"))]
#[case::its_stream_breaks_after_some_content(Some(
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n"
))]
#[tokio::test]
async fn a_failed_calls_spend_log_names_the_deployment_and_the_error(
    #[case] sent_before_it_breaks: Option<&'static str>,
) {
    let log = FailureLog::new();
    let callback: Arc<dyn ErasedCallback> = log.clone();
    let upstream = upstream_returning(ResponseTemplate::new(500).set_body_json(
        json!({"type": "error", "error": {"type": "api_error", "message": "down"}}),
    ))
    .await;
    let stream = sent_before_it_breaks.is_some();
    let base = match sent_before_it_breaks {
        None => upstream.uri(),
        Some(events) => support::truncating_upstream(events).await,
    };
    let app = support::app_with_callbacks("anthropic/test-model", &base, vec![callback]);
    let _ = to_bytes(send_message(app, stream).await.into_body(), 4096).await;

    let row = log.row().await;
    let error_class = match stream {
        false => "InternalServerError",
        true => "APIConnectionError",
    };
    assert_eq!(
        (named(&row), row["metadata"]["model_group"].clone()),
        (
            json!({"names_a_deployment": true, "api_base": base, "status": "failure",
                "error_code": "500", "error_class": error_class,
                "llm_provider": "anthropic"}),
            json!("public/model")
        )
    );
}

#[rstest]
#[tokio::test]
async fn a_call_refused_before_routing_logs_a_failure_on_no_deployment() {
    let upstream = upstream_returning(message()).await;
    let log = FailureLog::new();
    let callbacks: Vec<Arc<dyn ErasedCallback>> =
        vec![Recording::with_behavior(refuses), log.clone()];
    let app = support::app_with_callbacks("anthropic/test-model", &upstream.uri(), callbacks);
    let _ = to_bytes(send_message(app, false).await.into_body(), 4096).await;

    assert_eq!(
        named(&log.row().await),
        json!({"names_a_deployment": false, "api_base": null, "status": "failure", "error_code": "429",
            "error_class": "HTTPException", "llm_provider": ""})
    );
}

/// A provider that answers 500 and notes the base it was called at, in the order the
/// deployments were called.
struct Failing {
    base: String,
    called: Arc<Mutex<Vec<String>>>,
}

impl wiremock::Respond for Failing {
    fn respond(&self, _: &wiremock::Request) -> ResponseTemplate {
        self.called.lock().push(self.base.clone());
        ResponseTemplate::new(500).set_body_json(
            json!({"type": "error", "error": {"type": "api_error", "message": "down"}}),
        )
    }
}

#[rstest]
#[tokio::test]
async fn a_retried_calls_failure_names_the_deployment_its_last_attempt_ran_on() {
    let called = Arc::new(Mutex::new(Vec::new()));
    let mut deployments = Vec::new();
    for _ in 0..2 {
        let upstream = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(Failing {
                base: upstream.uri(),
                called: called.clone(),
            })
            .mount(&upstream)
            .await;
        deployments.push((
            support::test_params("anthropic/test-model", &upstream.uri()),
            upstream,
        ));
    }
    let log = FailureLog::new();
    let callback: Arc<dyn ErasedCallback> = log.clone();
    let app = support::app_over_with_callbacks(
        deployments
            .iter()
            .map(|(params, _)| params.clone())
            .collect(),
        json!({"num_retries": 1, "allowed_fails": 0, "retry_after": 0}),
        vec![callback],
    );
    let _ = to_bytes(send_message(app, false).await.into_body(), 4096).await;

    let row = log.row().await;
    let called = called.lock().clone();
    let bases: std::collections::HashSet<&String> = called.iter().collect();
    assert_eq!(
        (bases.len(), row["litellm_params"]["api_base"].clone()),
        (2, json!(called.last()))
    );
}
