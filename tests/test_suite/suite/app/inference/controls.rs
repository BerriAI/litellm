//! The request controls in the pipeline (plan Task 21; design §8.4.1, A.3.13): mock responses,
//! fault injection, BYOK, retry narrowing and deployment pins, over the same world as
//! `pipeline.rs`.

use litellm_app::error::AppError;
use litellm_app::inference::ResponseBody;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::controls::ControlError;
use litellm_domain::controls::rules::Capability;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{
    ClientCredentials, ClientCredentialsMode, DeploymentParams, RoutingPolicy,
};
use litellm_test_suite::fake_ollama::{Behavior, FakeOllama, Step};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, base_of, chat, closed_port};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

async fn recorder() -> FaultProxy {
    FaultProxy::start(
        format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
        Fault::CaptureThenReset,
    )
    .await
    .unwrap()
}

fn quick(edit: impl FnOnce(&mut RoutingPolicy)) -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    edit(&mut routing);
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

fn with(model: &str, litellm: Value) -> Value {
    json!({"model": model, "max_tokens": 5,
           "messages": [{"role": "user", "content": "hi"}], "litellm": litellm})
}

#[tokio::test]
async fn mock_response_settles_zero_without_upstream() {
    bounded(async {
        let mut rig = Rig::open("inf_mock", Setup::default()).await;
        rig.caps.0.lock().unwrap().insert(Capability::Mock);
        let group = rig.group("mocked", ModelGroupKind::Exact, quick(|_| {})).await;
        let proxy = recorder().await;
        rig.deployment(group, "mistral", base_of(proxy.addr()), "mistral-small-latest")
            .await;
        rig.publish().await;
        let response = rig
            .call(with("mocked", json!({"mock": {"response": "canned"}})), &[])
            .await
            .unwrap();
        let ResponseBody::Complete(body) = response.body else {
            panic!("a complete response was expected");
        };
        assert_eq!(
            serde_json::to_value(&body).unwrap()["choices"][0]["message"]["content"],
            "canned"
        );
        assert_eq!(response.headers.response_cost, Some(litellm_domain::money::Money::ZERO));
        assert!(proxy.captured_requests().is_empty(), "no outbound connection");
        assert_eq!(rig.stack.in_state("settled").await, 1);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        assert!(rig.cache_seen.lock().unwrap().is_empty(), "a mock never reads the cache");
        let events = rig.events().await;
        assert_eq!(events.len(), 1);
        assert!(events[0].mock, "the usage event is marked as a mock");
        assert_eq!(events[0].controls_used, json!(["mock"]));
        assert_eq!(events[0].credential_source, None);
        let refused = rig.call(with("mocked", json!({"mock": {"timeout": true}})), &[]).await;
        assert!(
            matches!(&refused, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Timeout),
            "{refused:?}"
        );
        assert!(proxy.captured_requests().is_empty());
        rig.caps.0.lock().unwrap().clear();
        let denied = rig.call(with("mocked", json!({"mock": {}})), &[]).await;
        assert!(
            matches!(denied, Err(AppError::Control(ControlError::NotPermitted { .. }))),
            "a mock needs the capability"
        );
        assert!(rig.metrics.render().contains(r#"litellm_request_control_rejected_total{control="mock"} 1"#));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn fault_injection_rate_limit_triggers_fallback() {
    bounded(async {
        let mut rig = Rig::open_with("inf_fault", Setup::default(), true).await;
        rig.caps.0.lock().unwrap().insert(Capability::Mock);
        let (first_proxy, second_proxy) = (recorder().await, recorder().await);
        let second = rig.group("backup", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment(second, "mistral", base_of(second_proxy.addr()), "mistral-small-latest")
            .await;
        let first = rig
            .group("primary", ModelGroupKind::Exact, quick(|r| r.fallbacks.generic = vec![second]))
            .await;
        rig.deployment(first, "mistral", base_of(first_proxy.addr()), "mistral-small-latest")
            .await;
        rig.publish().await;
        let outcome = rig
            .call(
                with("primary", json!({"fault_injection": {"kind": "rate_limit", "attempts": 1}})),
                &[],
            )
            .await;
        assert!(
            matches!(&outcome, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Connection),
            "{outcome:?}"
        );
        assert!(first_proxy.captured_requests().is_empty(), "the fault replaced the upstream call");
        assert_eq!(second_proxy.captured_requests().len(), 1, "the fallback group was called");
        assert!(rig.cache_seen.lock().unwrap()[0].bypass.fault_injection);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn fault_injection_needs_the_platform_switch() {
    bounded(async {
        let mut rig = Rig::open("inf_fault_off", Setup::default()).await;
        rig.caps.0.lock().unwrap().insert(Capability::Mock);
        let group = rig.group("any", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment(
            group,
            "mistral",
            base_of(recorder().await.addr()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let outcome = rig
            .call(
                with(
                    "any",
                    json!({"fault_injection": {"kind": "server_error", "attempts": 1}}),
                ),
                &[],
            )
            .await;
        assert!(
            matches!(
                outcome,
                Err(AppError::Control(ControlError::Rejected { .. }))
            ),
            "{outcome:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn byok_requires_capability_and_deployment_opt_in() {
    bounded(async {
        let mut rig = Rig::open("inf_byok", Setup::default()).await;
        let plain = rig
            .group("plain", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        let plain_proxy = recorder().await;
        rig.deployment(
            plain,
            "mistral",
            base_of(plain_proxy.addr()),
            "mistral-small-latest",
        )
        .await;
        let open = rig
            .group("open", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        let open_proxy = recorder().await;
        rig.deployment_with(
            open,
            "mistral",
            base_of(open_proxy.addr()),
            "mistral-small-latest",
            &DeploymentParams {
                clientside_credentials: Some(ClientCredentials {
                    mode: ClientCredentialsMode::ApiKey,
                    allowed_origins: Vec::new(),
                }),
                ..DeploymentParams::default()
            },
        )
        .await;
        rig.publish().await;
        let credentials = json!({"credentials": {"api_key": "caller-own-key"}, "num_retries": 0});
        let denied = rig.call(with("open", credentials.clone()), &[]).await;
        assert!(
            matches!(
                denied,
                Err(AppError::Control(ControlError::NotPermitted { .. }))
            ),
            "{denied:?}"
        );
        rig.caps.0.lock().unwrap().insert(Capability::ByokRequest);
        let not_opted_in = rig.call(with("plain", credentials.clone()), &[]).await;
        assert!(
            matches!(not_opted_in, Err(AppError::InvalidRequest { .. })),
            "{not_opted_in:?}"
        );
        assert!(plain_proxy.captured_requests().is_empty());
        let sent = rig.call(with("open", credentials), &[]).await;
        assert!(matches!(sent, Err(AppError::Upstream(_))), "{sent:?}");
        let captured = String::from_utf8_lossy(&open_proxy.captured_requests()[0]).to_lowercase();
        assert!(captured.contains("bearer caller-own-key"), "{captured}");
        assert!(
            !captured.contains("upstream-test-key"),
            "the platform credential is not used"
        );
        assert!(
            rig.cache_seen
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .bypass
                .credentials
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn byok_api_base_without_key_400() {
    bounded(async {
        let mut rig = Rig::open("inf_byok_base", Setup::default()).await;
        rig.caps.0.lock().unwrap().insert(Capability::ByokRequest);
        let group = rig
            .group("based", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            group,
            "mistral",
            base_of(recorder().await.addr()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let outcome = rig
            .call(
                with(
                    "based",
                    json!({"credentials": {"api_base": "https://elsewhere.example"}}),
                ),
                &[],
            )
            .await;
        assert!(
            matches!(
                outcome,
                Err(AppError::Control(ControlError::Invalid { .. }))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn num_retries_narrowed() {
    bounded(async {
        let mut rig = Rig::open("inf_retries", Setup::default()).await;
        let group = rig
            .group("three", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        let proxies = [recorder().await, recorder().await, recorder().await];
        for proxy in &proxies {
            rig.deployment(
                group,
                "mistral",
                base_of(proxy.addr()),
                "mistral-small-latest",
            )
            .await;
        }
        rig.publish().await;
        let attempts = |rig: &Rig| rig.plans.lock().unwrap().len();
        let all = rig
            .call(with("three", json!({"disable_fallbacks": true})), &[])
            .await;
        assert!(matches!(all, Err(AppError::Upstream(_))));
        assert_eq!(attempts(&rig), 3, "the group's two retries");
        let one = rig
            .call(
                with(
                    "three",
                    json!({"num_retries": 1, "disable_fallbacks": true}),
                ),
                &[],
            )
            .await;
        assert!(matches!(one, Err(AppError::Upstream(_))));
        assert_eq!(attempts(&rig), 5, "one retry");
        let none = rig
            .call(
                with(
                    "three",
                    json!({"num_retries": 0, "disable_fallbacks": true}),
                ),
                &[],
            )
            .await;
        assert!(matches!(none, Err(AppError::Upstream(_))));
        assert_eq!(attempts(&rig), 6, "no retry");
        let wider = rig
            .call(with("three", json!({"num_retries": 3})), &[])
            .await;
        assert!(
            matches!(wider, Err(AppError::Control(ControlError::Widening { .. }))),
            "{wider:?}"
        );
        assert_eq!(attempts(&rig), 6);
        rig.close().await;
    })
    .await;
}

/// A.3.13.1 `disable_fallbacks` (only narrows): a failure that would reach the group's fallback
/// group stops at the original group when the request turns fallbacks off, and reaches it when not.
#[tokio::test]
async fn disable_fallbacks_keeps_a_failed_call_off_the_fallback_group_that_it_would_otherwise_reach()
{
    bounded(async {
        let mut rig = Rig::open("inf_disable_fallbacks", Setup::default()).await;
        let (first_proxy, second_proxy) = (recorder().await, recorder().await);
        let second = rig.group("backup", ModelGroupKind::Exact, quick(|_| {})).await;
        rig.deployment(second, "mistral", base_of(second_proxy.addr()), "mistral-small-latest")
            .await;
        let first = rig
            .group("primary", ModelGroupKind::Exact, quick(|r| r.fallbacks.generic = vec![second]))
            .await;
        rig.deployment(first, "mistral", base_of(first_proxy.addr()), "mistral-small-latest")
            .await;
        rig.publish().await;
        let off = rig
            .call(
                with("primary", json!({"num_retries": 0, "disable_fallbacks": true})),
                &[],
            )
            .await;
        assert!(matches!(off, Err(AppError::Upstream(_))), "{off:?}");
        assert_eq!(first_proxy.captured_requests().len(), 1, "the original group was called");
        assert!(
            second_proxy.captured_requests().is_empty(),
            "fallbacks turned off never reach the fallback group"
        );
        let on = rig
            .call(with("primary", json!({"num_retries": 0})), &[])
            .await;
        assert!(matches!(on, Err(AppError::Upstream(_))), "{on:?}");
        assert_eq!(
            second_proxy.captured_requests().len(),
            1,
            "without the control the same failure reaches the fallback group"
        );
        rig.close().await;
    })
    .await;
}

/// How long the slow upstream of the timeout cases holds its answer back.
const SLOW_ANSWER: std::time::Duration = std::time::Duration::from_millis(1_500);

fn ollama_answer() -> Value {
    json!({ "model": "llama3", "created_at": "2026-11-05T10:00:00Z",
            "message": { "role": "assistant", "content": "hello" }, "done": true,
            "done_reason": "stop", "prompt_eval_count": 11, "eval_count": 3 })
}

async fn ollama_group(rig: &mut Rig, name: &str, upstream: &FakeOllama) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(
        group,
        "ollama",
        url::Url::parse(&upstream.base_url()).unwrap(),
        "llama3",
    )
    .await;
    rig.publish().await;
}

/// A.3.13.1 `timeout`, `request_timeout` and `x-litellm-timeout` (`Narrow`, mapped to
/// `total_non_stream`): each, shorter than a slow upstream, ends the call with a timeout before the
/// upstream answers, and the failure is the request's (§8.3), so the one deployment is not cooled
/// and the next call without the control is served.
#[tokio::test]
async fn a_request_timeout_shorter_than_a_slow_upstream_ends_the_call_as_a_timeout_and_never_cools_the_deployment()
 {
    bounded(async {
        let mut rig = Rig::open("inf_request_timeout", Setup::default()).await;
        let upstream = FakeOllama::start(Behavior::After(
            SLOW_ANSWER,
            Box::new(Behavior::Json(ollama_answer())),
        ))
        .await
        .unwrap();
        ollama_group(&mut rig, "slow", &upstream).await;
        let narrow = json!({"num_retries": 0, "disable_fallbacks": true});
        let cases: [(&str, Value, Vec<(&str, &str)>); 3] = [
            (
                "timeout",
                json!({"timeout": 0.3, "num_retries": 0, "disable_fallbacks": true}),
                Vec::new(),
            ),
            (
                "request_timeout",
                json!({"request_timeout": 0.3, "num_retries": 0, "disable_fallbacks": true}),
                Vec::new(),
            ),
            ("x-litellm-timeout", narrow.clone(), vec![("x-litellm-timeout", "0.3")]),
        ];
        for (control, litellm, headers) in cases {
            let started = std::time::Instant::now();
            let outcome = rig.call(with("slow", litellm), &headers).await;
            assert!(
                matches!(&outcome, Err(AppError::Upstream(e)) if e.class == UpstreamErrorClass::Timeout),
                "{control}: {outcome:?}"
            );
            assert!(
                started.elapsed() < SLOW_ANSWER,
                "{control}: the call ended at the request's timeout, not the upstream's answer: {:?}",
                started.elapsed()
            );
        }
        assert_eq!(upstream.requests_to("/api/chat").len(), 3);
        let served = rig.call(with("slow", narrow), &[]).await;
        assert!(
            matches!(&served, Ok(response) if response.status == 200),
            "a timeout the caller chose does not cool the deployment: {served:?}"
        );
        assert_eq!(upstream.requests_to("/api/chat").len(), 4);
        rig.close().await;
    })
    .await;
}

/// A.3.13.1 `stream_timeout` and `x-litellm-stream-timeout` (`Narrow`, mapped to `ttft` and
/// `idle`): a stream whose upstream goes silent after its first frame ends at the request's idle
/// timeout with an error and without the terminator.
#[tokio::test]
async fn a_stream_timeout_shorter_than_a_silent_upstream_ends_the_stream_with_an_error_and_no_done()
{
    bounded(async {
        let mut rig = Rig::open("inf_stream_timeout", Setup::default()).await;
        let frame = Step::Line(
            json!({ "model": "llama3", "created_at": "2026-11-05T10:00:00Z",
                    "message": { "role": "assistant", "content": "hel" }, "done": false })
            .to_string(),
        );
        let upstream = FakeOllama::start(Behavior::Stream(vec![frame, Step::Hang]))
            .await
            .unwrap();
        ollama_group(&mut rig, "silent", &upstream).await;
        let streamed = |litellm: Value| {
            json!({"model": "silent", "stream": true, "max_tokens": 5,
                   "messages": [{"role": "user", "content": "hi"}], "litellm": litellm})
        };
        let cases: [(&str, Value, Vec<(&str, &str)>); 2] = [
            (
                "stream_timeout",
                json!({"stream_timeout": 0.3, "num_retries": 0, "disable_fallbacks": true}),
                Vec::new(),
            ),
            (
                "x-litellm-stream-timeout",
                json!({"num_retries": 0, "disable_fallbacks": true}),
                vec![("x-litellm-stream-timeout", "0.3")],
            ),
        ];
        for (control, litellm, headers) in cases {
            let started = std::time::Instant::now();
            let response = rig.call(streamed(litellm), &headers).await.unwrap();
            let frames = super::stream::all_frames(super::stream::body_of(response)).await;
            let body = frames.concat();
            assert!(body.contains("hel"), "{control}: {body}");
            assert!(body.contains("\"error\""), "{control}: the stream ends with an error: {body}");
            assert!(!body.contains("[DONE]"), "{control}: {body}");
            assert!(
                started.elapsed() < std::time::Duration::from_secs(10),
                "{control}: the silent stream ended at the request's idle timeout: {:?}",
                started.elapsed()
            );
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn deployment_pin_still_authorized() {
    bounded(async {
        let mut rig = Rig::open("inf_pin", Setup::default()).await;
        let group = rig.group("pinned", ModelGroupKind::Exact, quick(|_| {})).await;
        let (own, other) = (recorder().await, recorder().await);
        let own_id = rig
            .deployment(group, "mistral", base_of(own.addr()), "mistral-small-latest")
            .await;
        rig.deployment(group, "mistral", base_of(other.addr()), "mistral-small-latest")
            .await;
        let elsewhere = rig.group("elsewhere", ModelGroupKind::Exact, quick(|_| {})).await;
        let foreign = rig
            .deployment(elsewhere, "mistral", base_of(recorder().await.addr()), "mistral-small-latest")
            .await;
        rig.publish().await;
        let pin = |id: litellm_domain::ids::DeploymentId| {
            with("pinned", json!({"deployment_id": id.to_string(), "num_retries": 0, "disable_fallbacks": true}))
        };
        let denied = rig.call(pin(own_id), &[]).await;
        assert!(
            matches!(denied, Err(AppError::Control(ControlError::NotPermitted { .. }))),
            "{denied:?}"
        );
        rig.caps.0.lock().unwrap().insert(Capability::DeploymentPin);
        let reached = rig.call(pin(own_id), &[]).await;
        assert!(matches!(reached, Err(AppError::Upstream(_))), "{reached:?}");
        assert_eq!((own.captured_requests().len(), other.captured_requests().len()), (1, 0));
        let strayed = rig.call(pin(foreign), &[]).await;
        assert!(
            matches!(strayed, Err(AppError::Routing(litellm_app::router::RouterError::NoAuthorizedCandidate))),
            "a pin outside the resolved group is not routable: {strayed:?}"
        );
        assert_eq!(
            rig.cache_seen.lock().unwrap().last().unwrap().controls.deployment_id,
            Some(foreign),
            "the pin is part of the cache key"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn legacy_root_fields_are_refused_with_their_replacement() {
    bounded(async {
        let mut rig = Rig::open("inf_legacy", Setup::default()).await;
        let group = rig
            .group("legacy", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            group,
            "mistral",
            base_of(recorder().await.addr()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let mut body = chat("legacy");
        body["num_retries"] = json!(1);
        let outcome = rig.call(body, &[]).await;
        assert!(
            matches!(
                &outcome,
                Err(AppError::Control(ControlError::Unknown { name, replacement: Some("litellm.num_retries") }))
                    if name == "num_retries"
            ),
            "{outcome:?}"
        );
        let mut rejected = chat("legacy");
        rejected["max_retries"] = json!(1);
        let outcome = rig.call(rejected, &[]).await;
        assert!(
            matches!(&outcome, Err(AppError::Control(ControlError::Rejected { name })) if name == "max_retries"),
            "{outcome:?}"
        );
        let conflict = rig
            .call(
                with("legacy", json!({"num_retries": 1})),
                &[("x-litellm-num-retries", "2")],
            )
            .await;
        assert!(
            matches!(
                conflict,
                Err(AppError::Control(ControlError::Conflict { .. }))
            ),
            "{conflict:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn mock_responses_have_each_endpoints_shape() {
    bounded(async {
        use litellm_app::inference::{CompletionsEndpoint, MessagesEndpoint};
        let mut rig = Rig::open("inf_mock_shapes", Setup::default()).await;
        rig.caps.0.lock().unwrap().insert(Capability::Mock);
        let msgs = rig
            .group("msgs", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            msgs,
            "deepseek",
            base_of(recorder().await.addr()),
            "deepseek-chat",
        )
        .await;
        let text = rig
            .group("text", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            text,
            "fireworks_ai",
            base_of(recorder().await.addr()),
            "accounts/fireworks/models/llama-v3p1-8b-instruct",
        )
        .await;
        rig.publish().await;
        let mock = json!({"mock": {"response": "canned"}});
        let message = rig
            .pipeline::<MessagesEndpoint>()
            .run(rig.inbound(
                json!({"model": "msgs", "max_tokens": 5, "litellm": mock,
                       "messages": [{"role": "user", "content": "hi"}]}),
                &[],
            ))
            .await
            .unwrap();
        let ResponseBody::Complete(body) = &message.body else {
            panic!("a complete response was expected");
        };
        assert_eq!(
            serde_json::to_value(body).unwrap()["content"][0]["text"],
            "canned"
        );
        let completion = rig
            .pipeline::<CompletionsEndpoint>()
            .run(rig.inbound(
                json!({"model": "text", "prompt": "hi", "max_tokens": 5, "litellm": mock}),
                &[],
            ))
            .await
            .unwrap();
        let ResponseBody::Complete(body) = &completion.body else {
            panic!("a complete response was expected");
        };
        assert_eq!(
            serde_json::to_value(body).unwrap()["choices"][0]["text"],
            "canned"
        );
        let shown = format!("{completion:?}");
        assert!(
            shown.contains("CallResponse") && !shown.contains("canned"),
            "{shown}"
        );
        assert_eq!(rig.stack.in_state("settled").await, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn rbac_capabilities_replace_the_platform_table() {
    use litellm_app::identity::api_auth::ApiAuthentication;
    use litellm_app::inference::{CapabilitySource, RbacCapabilities};
    bounded(async {
        let mut rig = Rig::open("inf_rbac_caps", Setup::default()).await;
        rig.publish().await;
        let inbound = rig.inbound(json!({}), &[]);
        let principal = rig
            .services()
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await
            .unwrap();
        let none = RbacCapabilities::default();
        assert!(
            none.capabilities(&principal).is_empty(),
            "the empty table refuses every capability"
        );
        let table = RbacCapabilities::new(std::collections::BTreeSet::from([
            Capability::DeploymentPin,
            Capability::Mock,
        ]));
        let granted = table.capabilities(&principal);
        assert_eq!(
            granted,
            std::collections::BTreeSet::from([Capability::DeploymentPin, Capability::Mock])
        );
        assert!(
            !granted.contains(&Capability::ByokRequest),
            "a capability the table lacks is refused"
        );
        let mut other = (*principal).clone();
        other.team = litellm_domain::ids::TeamId::new(ulid::Ulid::new());
        assert_eq!(
            table.capabilities(&other),
            granted,
            "the platform table is the base of every principal"
        );
        rig.close().await;
    })
    .await;
}
