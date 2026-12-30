use futures_util::TryStreamExt;
use litellm_host::{
    interceptors::{RecoveredProviderError, RetriedRequest, RetryReason},
    lifecycle::{CallEvent, ExecutionEvent},
};
use litellm_inference_messages::MessagesCallResponse;
use litellm_inference_testing::RecordingSecrets;
use litellm_llms::anthropic::common_utils::MISTRAL_THINKING_SIGNATURE;
use litellm_llms::base_llm::messages::context::MessagesModelCapabilities;
use rstest::rstest;

use super::*;

const INVALID_SIGNATURE: &str = "messages.1.content.0: Invalid `signature` in `thinking` block";
const BOUND_ELSEWHERE: &str = "messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.";

fn rejection(status: u16, message: &str) -> ResponseTemplate {
    status_response(
        status,
        json!({"type": "error", "error": {"type": "invalid_request_error", "message": message}}),
    )
}

fn sse_response() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        "text/event-stream",
    )
}

fn replay(call: MessagesCall, api_base: String, stream: bool, thinking: Value) -> MessagesCall {
    MessagesCall {
        api_key: Some("sk-ant".into()),
        api_base: Some(api_base),
        ..with_fields(
            call,
            json!({
                "max_tokens": 4096,
                "stream": stream,
                "thinking": thinking,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "plan", "signature": "sig"},
                        {"type": "text", "text": "hello"}
                    ]},
                    {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque"}]},
                    {"role": "user", "content": "again"}
                ]
            }),
        )
    }
}

fn enabled() -> Value {
    json!({"type": "enabled", "budget_tokens": 2048})
}

async fn execute(
    host: &RecordingCall<Messages>,
) -> Result<(MessagesCallResponse, Vec<bytes::Bytes>), Error> {
    let route = messages_route(Arc::new(RecordingSecrets::empty()));
    let response = route
        .execute(host.request()?, host, Some(host.events.0.sender.clone()))
        .await?;
    match response {
        MessagesCallResponse::Stream { head, chunks } => Ok((
            MessagesCallResponse::Stream {
                head,
                chunks: Box::pin(futures_util::stream::empty()),
            },
            chunks.try_collect().await?,
        )),
        complete => Ok((complete, Vec::new())),
    }
}

fn observed_retries(host: &RecordingCall<Messages>) -> Vec<RetriedRequest> {
    host.events
        .0
        .lock()
        .unwrap()
        .iter()
        .filter_map(|event| match event {
            CallEvent::Execution(ExecutionEvent::ProviderRequestRetried { retry }) => {
                Some(retry.clone())
            }
            _ => None,
        })
        .collect()
}

#[rstest]
#[case::invalid_signature(INVALID_SIGNATURE)]
#[case::missing_signature(
    "messages.1.content.0.thinking.signature.str: Input should be a valid string"
)]
#[case::empty_thinking("messages.1.content.0.thinking: each thinking block must contain thinking")]
#[tokio::test]
async fn a_rejected_thinking_block_is_sent_once_more_keeping_the_blocks_after_it(
    call: MessagesCall,
    #[case] message: &str,
    #[values(false, true)] stream: bool,
    #[values("anthropic", "azure_ai", "deepseek", "minimax")] provider: &str,
) {
    let success = if stream {
        sse_response()
    } else {
        message_response()
    };
    let upstream = upstream([rejection(400, message), success]).await;
    let host = RecordingCall::<Messages>::new(replay(
        MessagesCall {
            custom_llm_provider: Some(provider.into()),
            ..call
        },
        upstream.uri(),
        stream,
        enabled(),
    ));

    let (response, chunks) = execute(&host).await.expect("the retry succeeds");

    let [first, second] = <[_; 2]>::try_from(received(&upstream).await).unwrap();
    assert_eq!(first.json()["thinking"], enabled());
    assert_eq!(
        second.json()["messages"],
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque"}]},
            {"role": "user", "content": "again"}
        ])
    );
    let mut expected = first.json();
    expected["messages"] = second.json()["messages"].clone();
    assert_eq!(second.json(), expected);
    assert_eq!(first.header("x-hook"), second.header("x-hook"));
    let expected_retry = RetriedRequest {
        reasons: vec![RetryReason::ThinkingSignature],
        body: second.json(),
        recovered_error: Some(RecoveredProviderError {
            attempt: 1,
            status_code: 400,
            trigger: "thinking_strip".to_owned(),
            error_type: Some("invalid_request_error".to_owned()),
            error_message: message.to_owned(),
        }),
    };
    assert_eq!(*host.retried.lock().unwrap(), vec![expected_retry.clone()]);
    assert_eq!(observed_retries(&host), vec![expected_retry]);
    assert_eq!(
        matches!(response, MessagesCallResponse::Stream { .. }),
        stream
    );
    assert_eq!(chunks.is_empty(), !stream);
}

#[rstest]
#[tokio::test]
async fn the_raw_head_of_a_retried_call_carries_the_retried_bytes(
    call: MessagesCall,
    #[values(false, true)] stream: bool,
) {
    let success = if stream {
        sse_response()
    } else {
        message_response()
    };
    let upstream = upstream([rejection(400, INVALID_SIGNATURE), success]).await;
    let host = RecordingCall::<Messages>::new(replay(call, upstream.uri(), stream, enabled()));

    execute(&host).await.expect("the retry succeeds");

    let [_, retried] = <[_; 2]>::try_from(received(&upstream).await).unwrap();
    let [raw] = <[_; 1]>::try_from(host.events.0.raw_heads()).unwrap();
    assert_eq!(
        raw.head.expect("the head is forwarded").sent_body,
        retried.body
    );
}

#[rstest]
#[tokio::test]
async fn a_rejection_once_no_thinking_block_is_left_is_the_error_the_caller_sees(
    call: MessagesCall,
    #[values(false, true)] stream: bool,
) {
    let upstream = upstream([
        rejection(400, INVALID_SIGNATURE),
        rejection(
            400,
            "messages.0.content.0: Invalid `signature` in `thinking` block, again",
        ),
        rejection(
            400,
            "messages.0.content.0: Invalid `signature` in `thinking` block, a third time",
        ),
        message_response(),
    ])
    .await;
    let host = RecordingCall::<Messages>::new(replay(call, upstream.uri(), stream, enabled()));

    let error = execute(&host).await.err().expect("the retries stop");

    let [_, _, third] = <[_; 3]>::try_from(received(&upstream).await).unwrap();
    assert_eq!(third.json()["thinking"], enabled());
    assert_eq!(
        third.json()["messages"],
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
            {"role": "user", "content": "again"}
        ])
    );
    let (status, body) = error.upstream_response().unwrap();
    assert_eq!(status, 400);
    assert!(body.contains("a third time"), "{body}");
    assert_eq!(host.retried.lock().unwrap().len(), 2);
}

#[rstest]
#[case::not_a_400(429, INVALID_SIGNATURE, json!({"type": "adaptive"}))]
#[case::unrelated_400(400, "max_tokens: 4096 > 64000", json!({"type": "adaptive"}))]
#[case::signature_without_thinking(400, "Invalid `signature` in `tool_use` block", json!({"type": "adaptive"}))]
#[case::unpinned_binding_mismatch(400, BOUND_ELSEWHERE, json!({"type": "adaptive"}))]
#[case::caller_pinned_binding(
    400,
    BOUND_ELSEWHERE,
    json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}})
)]
#[tokio::test]
async fn other_failures_reach_the_caller_without_a_retry(
    call: MessagesCall,
    #[case] status: u16,
    #[case] message: &str,
    #[case] thinking: Value,
) {
    let upstream = upstream([rejection(status, message), message_response()]).await;
    let adaptive = MessagesShaping {
        capabilities: MessagesModelCapabilities {
            supports_adaptive_thinking: true,
            ..MessagesModelCapabilities::default()
        },
        ..MessagesShaping::default()
    };
    let host = RecordingCall::<Messages>::new(replay(
        MessagesCall {
            shaping: adaptive,
            ..call
        },
        upstream.uri(),
        false,
        thinking.clone(),
    ));

    let error = execute(&host).await.err().expect("the call fails");

    let sent = only_request(&upstream).await;
    assert_eq!(sent.json()["thinking"], thinking);
    assert_eq!(error.upstream_response().unwrap().0, status);
    assert!(host.retried.lock().unwrap().is_empty());
    assert!(observed_retries(&host).is_empty());
}

const MUST_START_WITH_THINKING: &str = "messages.1.content.0.type: Expected `thinking` or `redacted_thinking`, but found `tool_use`. When `thinking` is enabled, a final `assistant` message must start with a thinking block (preceeding the lastmost set of `tool_use` and `tool_result` blocks). We recommend you include thinking blocks from previous turns. To avoid this requirement, disable `thinking`.";

fn weather_round(thinking: Option<Value>) -> Value {
    let tool_use = json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}});
    json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": thinking.into_iter().chain([tool_use]).collect::<Vec<_>>()},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C and sunny"}]}
    ])
}

fn thinking_on(call: MessagesCall, api_base: String, messages: Value) -> MessagesCall {
    MessagesCall {
        api_key: Some("<API_KEY>".into()),
        api_base: Some(api_base),
        ..with_fields(
            call,
            json!({"max_tokens": 4096, "thinking": enabled(), "messages": messages}),
        )
    }
}

const BEDROCK_OPUS_4_1: &str =
    "bedrock/invoke/us-east-1/us.anthropic.claude-opus-4-1-20250805-v1:0";

fn on_anthropic(call: MessagesCall) -> MessagesCall {
    call
}

fn on_bedrock_invoke(call: MessagesCall) -> MessagesCall {
    MessagesCall {
        api_key: None,
        custom_llm_provider: None,
        litellm_params: serde_json::from_value(json!({
            "model": BEDROCK_OPUS_4_1,
            "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
            "aws_secret_access_key": "retry-test-secret",
        }))
        .unwrap(),
        ..with_model(call, BEDROCK_OPUS_4_1)
    }
}

fn on_openrouter(call: MessagesCall) -> MessagesCall {
    MessagesCall {
        custom_llm_provider: Some("openrouter".into()),
        ..call
    }
}

fn on_edenai(call: MessagesCall) -> MessagesCall {
    MessagesCall {
        custom_llm_provider: Some("edenai".into()),
        ..call
    }
}

fn ends_on_the_tool_result(round: Value) -> Value {
    round
}

fn prefilled(round: Value) -> Value {
    let prefill = json!({"role": "assistant", "content": "Paris is"});
    Value::Array([round.as_array().unwrap().as_slice(), &[prefill]].concat())
}

#[rstest]
#[case::empty_signature(json!({"type": "thinking", "thinking": "Look up Paris.", "signature": ""}))]
#[case::no_signature(json!({"type": "thinking", "thinking": "Look up Paris."}))]
#[tokio::test]
async fn a_tool_turn_left_without_thinking_by_the_claude_target_strip_is_sent_once_more_without_thinking(
    call: MessagesCall,
    #[case] unsigned: Value,
    #[values(ends_on_the_tool_result, prefilled)] ending: fn(Value) -> Value,
    #[values(on_anthropic, on_bedrock_invoke, on_openrouter, on_edenai)] route: fn(
        MessagesCall,
    )
        -> MessagesCall,
) {
    a_stripped_tool_turn_is_sent_once_more_without_thinking(call, unsigned, ending, route).await;
}

#[rstest]
#[case::minimax_hex_digest(json!({"type": "thinking", "thinking": "Look up Paris.", "signature": "c5".repeat(32)}))]
#[case::deepseek_uuid(json!({
    "type": "thinking",
    "thinking": "Look up Paris.",
    "signature": (["74784af0", "baa0", "4a5e", "9d0c", "3f1e2d3c4b5a"].join("-"))
}))]
#[case::mistral_placeholder(
    json!({"type": "thinking", "thinking": "Look up Paris.", "signature": MISTRAL_THINKING_SIGNATURE})
)]
#[tokio::test]
async fn a_tool_turn_left_without_another_provider_s_signed_thinking_is_sent_once_more_without_thinking(
    call: MessagesCall,
    #[case] foreign: Value,
    #[values(ends_on_the_tool_result, prefilled)] ending: fn(Value) -> Value,
    #[values(on_bedrock_invoke, on_openrouter, on_edenai)] route: fn(MessagesCall) -> MessagesCall,
) {
    a_stripped_tool_turn_is_sent_once_more_without_thinking(call, foreign, ending, route).await;
}

async fn a_stripped_tool_turn_is_sent_once_more_without_thinking(
    call: MessagesCall,
    stripped: Value,
    ending: fn(Value) -> Value,
    route: fn(MessagesCall) -> MessagesCall,
) {
    let upstream = upstream([rejection(400, MUST_START_WITH_THINKING), message_response()]).await;
    let host = RecordingCall::<Messages>::new(route(thinking_on(
        call,
        upstream.uri(),
        ending(weather_round(Some(stripped))),
    )));

    execute(&host).await.expect("the retry succeeds");

    let [first, second] = <[_; 2]>::try_from(received(&upstream).await).unwrap();
    assert_eq!(first.json()["messages"], ending(weather_round(None)));
    assert_eq!(first.json()["thinking"], enabled());
    let mut expected = first.json();
    expected.as_object_mut().unwrap().shift_remove("thinking");
    assert_eq!(second.json(), expected);
    assert_eq!(
        observed_retries(&host),
        vec![RetriedRequest {
            reasons: vec![RetryReason::ThinkingSignature],
            body: second.json(),
            recovered_error: Some(RecoveredProviderError {
                attempt: 1,
                status_code: 400,
                trigger: "thinking_strip".to_owned(),
                error_type: Some("invalid_request_error".to_owned()),
                error_message: MUST_START_WITH_THINKING.to_owned(),
            }),
        }]
    );
}

#[rstest]
#[tokio::test]
async fn a_rejected_signed_block_that_opened_the_tool_turn_falls_back_to_thinking_off_when_thinking_must_lead(
    call: MessagesCall,
    #[values(on_anthropic, on_bedrock_invoke)] route: fn(MessagesCall) -> MessagesCall,
) {
    let signed = json!({"type": "thinking", "thinking": "Look up Paris.", "signature": "forged"});
    let upstream = upstream([
        rejection(
            400,
            "messages.1.content.0: Invalid `signature` in `thinking` block",
        ),
        rejection(400, MUST_START_WITH_THINKING),
        message_response(),
    ])
    .await;
    let host = RecordingCall::<Messages>::new(route(thinking_on(
        call,
        upstream.uri(),
        weather_round(Some(signed.clone())),
    )));

    execute(&host).await.expect("the fallback succeeds");

    let sent: Vec<(Value, Option<Value>)> = received(&upstream)
        .await
        .iter()
        .map(|request| {
            let body = request.json();
            (body["messages"].clone(), body.get("thinking").cloned())
        })
        .collect();
    assert_eq!(
        sent,
        vec![
            (weather_round(Some(signed)), Some(enabled())),
            (weather_round(None), Some(enabled())),
            (weather_round(None), None),
        ]
    );
}

#[rstest]
#[case::tool_turn_that_never_had_thinking(weather_round(None), weather_round(None))]
#[case::tool_turn_that_opened_with_another_providers_reasoning(
    weather_round(Some(json!({"type": "thinking", "thinking": "", "signature": "litellm_encrypted_reasoning:abc"}))),
    weather_round(None)
)]
#[case::prefill(
    json!([{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "The color is"}]),
    json!([{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "The color is"}])
)]
#[case::prefill_after_an_earlier_turn_lost_unsigned_thinking(
    json!([
        {"role": "user", "content": "Say hi."},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "The user wants a greeting.", "signature": ""},
            {"type": "text", "text": "Hi!"}
        ]},
        {"role": "user", "content": "What color is the sky?"},
        {"role": "assistant", "content": "The color is"}
    ]),
    json!([
        {"role": "user", "content": "Say hi."},
        {"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]},
        {"role": "user", "content": "What color is the sky?"},
        {"role": "assistant", "content": "The color is"}
    ])
)]
#[case::text_before_the_unsigned_thinking(
    json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Let me check."},
            {"type": "thinking", "thinking": "Look up Paris.", "signature": ""},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C and sunny"}]}
    ]),
    json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C and sunny"}]}
    ])
)]
#[case::unsigned_thinking_only_on_a_later_tool_step(
    json!([
        {"role": "user", "content": "What is the weather in Paris and Rome?"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C and sunny"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Now Rome.", "signature": ""},
            {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Rome"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "22 C and clear"}]}
    ]),
    json!([
        {"role": "user", "content": "What is the weather in Paris and Rome?"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18 C and sunny"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Rome"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "22 C and clear"}]}
    ])
)]
#[tokio::test]
async fn a_final_turn_that_did_not_open_with_unsigned_thinking_reaches_the_caller_without_a_retry(
    call: MessagesCall,
    #[case] messages: Value,
    #[case] sent_messages: Value,
    #[values(on_anthropic, on_bedrock_invoke)] route: fn(MessagesCall) -> MessagesCall,
) {
    let upstream = upstream([rejection(400, MUST_START_WITH_THINKING), message_response()]).await;
    let host = RecordingCall::<Messages>::new(route(thinking_on(call, upstream.uri(), messages)));

    let error = execute(&host).await.err().expect("the call fails");

    let sent = only_request(&upstream).await.json();
    assert_eq!(sent["messages"], sent_messages);
    assert_eq!(sent["thinking"], enabled());
    assert_eq!(error.upstream_response().unwrap().0, 400);
    assert!(observed_retries(&host).is_empty());
}

const STRICT_REJECTION: &str = "Too many strict tools (21). The maximum is 20.";

fn strict_tools(
    call: MessagesCall,
    api_base: String,
    stream: bool,
    drop_params: bool,
) -> MessagesCall {
    MessagesCall {
        api_key: Some("sk-ant".into()),
        api_base: Some(api_base),
        shaping: MessagesShaping {
            settings: MessagesSettings {
                drop_params,
                drops_unsupported_params: drop_params,
                ..MessagesSettings::default()
            },
            ..MessagesShaping::default()
        },
        ..with_fields(
            call,
            json!({
                "max_tokens": 64,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {"name": "a", "input_schema": {"type": "object"}, "strict": true},
                    {"name": "b", "input_schema": {"type": "object"}, "strict": false},
                    {"name": "c", "input_schema": {"type": "object"}}
                ]
            }),
        )
    }
}

#[rstest]
#[tokio::test]
async fn a_rejected_strict_tool_is_sent_once_more_without_strict_under_drop_params(
    call: MessagesCall,
    #[values(false, true)] stream: bool,
) {
    let success = if stream {
        sse_response()
    } else {
        message_response()
    };
    let upstream = upstream([rejection(400, STRICT_REJECTION), success]).await;
    let host = RecordingCall::<Messages>::new(strict_tools(call, upstream.uri(), stream, true));

    let (response, _) = execute(&host).await.expect("the retry succeeds");

    let [first, second] = <[_; 2]>::try_from(received(&upstream).await).unwrap();
    assert_eq!(first.json()["tools"][0]["strict"], json!(true));
    let mut expected = first.json();
    expected["tools"] = json!([
        {"name": "a", "input_schema": {"type": "object"}},
        {"name": "b", "input_schema": {"type": "object"}},
        {"name": "c", "input_schema": {"type": "object"}}
    ]);
    assert_eq!(second.json(), expected);
    let expected_retry = RetriedRequest {
        reasons: vec![RetryReason::StrictTools { dropped: 1 }],
        body: second.json(),
        recovered_error: Some(RecoveredProviderError {
            attempt: 1,
            status_code: 400,
            trigger: "strict_tools_drop".to_owned(),
            error_type: Some("invalid_request_error".to_owned()),
            error_message: STRICT_REJECTION.to_owned(),
        }),
    };
    assert_eq!(*host.retried.lock().unwrap(), vec![expected_retry.clone()]);
    assert_eq!(observed_retries(&host), vec![expected_retry]);
    assert_eq!(
        matches!(response, MessagesCallResponse::Stream { .. }),
        stream
    );
}

#[rstest]
#[tokio::test]
async fn a_rejected_strict_tool_reaches_the_caller_without_drop_params(call: MessagesCall) {
    let upstream = upstream([rejection(400, STRICT_REJECTION), message_response()]).await;
    let host = RecordingCall::<Messages>::new(strict_tools(call, upstream.uri(), false, false));

    let error = execute(&host).await.err().expect("the call fails");

    assert_eq!(
        only_request(&upstream).await.json()["tools"][0]["strict"],
        json!(true)
    );
    assert_eq!(error.upstream_response().unwrap().0, 400);
    assert!(observed_retries(&host).is_empty());
}

#[rstest]
#[tokio::test]
async fn strict_tools_stay_dropped_while_every_thinking_block_is_stripped(call: MessagesCall) {
    let upstream = upstream([
        rejection(400, STRICT_REJECTION),
        rejection(400, INVALID_SIGNATURE),
        rejection(400, INVALID_SIGNATURE),
        rejection(400, INVALID_SIGNATURE),
        message_response(),
    ])
    .await;
    let host = RecordingCall::<Messages>::new(replay(
        strict_tools(call, upstream.uri(), false, true),
        upstream.uri(),
        false,
        enabled(),
    ));

    let error = execute(&host)
        .await
        .err()
        .expect("the fourth rejection is raised");

    let [first, second, third, fourth] = <[_; 4]>::try_from(received(&upstream).await).unwrap();
    assert_eq!(first.json()["thinking"], enabled());
    assert_eq!(second.json()["thinking"], enabled());
    assert_eq!(
        second.json()["tools"][0],
        json!({"name": "a", "input_schema": {"type": "object"}})
    );
    assert_eq!(third.json()["thinking"], enabled());
    assert_eq!(
        third.json()["messages"][1],
        json!({"role": "assistant", "content": [{"type": "text", "text": "hello"}]})
    );
    assert_eq!(
        fourth.json()["messages"],
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
            {"role": "user", "content": "again"}
        ])
    );
    assert_eq!(third.json()["tools"], second.json()["tools"]);
    assert_eq!(fourth.json()["tools"], second.json()["tools"]);
    assert!(error.upstream_response().unwrap().1.contains("signature"));
}

fn signed_turns(signed: &[bool]) -> impl Iterator<Item = Value> + '_ {
    signed.iter().enumerate().flat_map(|(turn, &signed)| {
        let thinking = signed.then(|| {
            json!({"type": "thinking", "thinking": format!("plan {turn}"), "signature": "forged"})
        });
        let answer = json!({"type": "text", "text": format!("answer {turn}")});
        [
            json!({"role": "user", "content": format!("question {turn}")}),
            json!({"role": "assistant", "content": thinking.into_iter().chain([answer]).collect::<Vec<_>>()}),
        ]
    })
}

fn signed_history(signed: [bool; 4]) -> Value {
    signed_turns(&signed)
        .chain([json!({"role": "user", "content": "one more question"})])
        .collect()
}

fn tool_turn_after_signed_turns(signed: [bool; 3], opener: Option<Value>) -> Value {
    signed_turns(&signed)
        .chain(weather_round(opener).as_array().unwrap().iter().cloned())
        .collect()
}

#[rstest]
#[case::a_middle_block(&[3], &[[true; 4], [false, false, true, true]])]
#[case::a_second_rejection_removes_every_block(
    &[1, 3],
    &[[true; 4], [false, true, true, true], [false; 4]]
)]
#[tokio::test]
async fn a_rejected_block_goes_with_the_blocks_before_it_and_a_second_rejection_clears_them_all(
    call: MessagesCall,
    #[case] rejected_messages: &[usize],
    #[case] sent_histories: &[[bool; 4]],
) {
    let upstream = upstream(
        rejected_messages
            .iter()
            .map(|index| {
                rejection(
                    400,
                    &format!("messages.{index}.content.0: Invalid `signature` in `thinking` block"),
                )
            })
            .chain([message_response()]),
    )
    .await;
    let host = RecordingCall::<Messages>::new(MessagesCall {
        api_key: Some("<API_KEY>".into()),
        api_base: Some(upstream.uri()),
        ..with_fields(
            call,
            json!({"max_tokens": 4096, "thinking": enabled(), "messages": signed_history([true; 4])}),
        )
    });

    execute(&host).await.expect("the last retry succeeds");

    let sent: Vec<(Value, Value)> = received(&upstream)
        .await
        .iter()
        .map(|request| {
            let body = request.json();
            (body["messages"].clone(), body["thinking"].clone())
        })
        .collect();
    let expected: Vec<(Value, Value)> = sent_histories
        .iter()
        .map(|&signed| (signed_history(signed), enabled()))
        .collect();
    assert_eq!(sent, expected);
}

#[rstest]
#[tokio::test]
async fn a_binding_mismatch_after_a_removed_block_removes_every_thinking_block_and_keeps_thinking(
    call: MessagesCall,
    #[values(on_anthropic, on_bedrock_invoke)] route: fn(MessagesCall) -> MessagesCall,
) {
    let upstream = upstream([
        rejection(
            400,
            "messages.1.content.0: Invalid `signature` in `thinking` block",
        ),
        rejection(
            400,
            "messages.3.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.",
        ),
        message_response(),
    ])
    .await;
    let host = RecordingCall::<Messages>::new(route(thinking_on(
        call,
        upstream.uri(),
        signed_history([true; 4]),
    )));

    execute(&host).await.expect("the retry succeeds");

    let sent: Vec<(Value, Option<Value>)> = received(&upstream)
        .await
        .iter()
        .map(|request| {
            let body = request.json();
            (body["messages"].clone(), body.get("thinking").cloned())
        })
        .collect();
    assert_eq!(
        sent,
        vec![
            (signed_history([true; 4]), Some(enabled())),
            (signed_history([false, true, true, true]), Some(enabled())),
            (signed_history([false; 4]), Some(enabled())),
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_tool_turn_that_loses_its_opening_thinking_to_a_second_rejection_falls_back_to_thinking_off(
    call: MessagesCall,
    #[values(on_anthropic, on_bedrock_invoke)] route: fn(MessagesCall) -> MessagesCall,
) {
    let opener = json!({"type": "thinking", "thinking": "Look up Paris.", "signature": "good"});
    let upstream = upstream(
        [1, 3]
            .iter()
            .map(|index| {
                rejection(
                    400,
                    &format!("messages.{index}.content.0: Invalid `signature` in `thinking` block"),
                )
            })
            .chain([rejection(400, MUST_START_WITH_THINKING), message_response()]),
    )
    .await;
    let host = RecordingCall::<Messages>::new(route(thinking_on(
        call,
        upstream.uri(),
        tool_turn_after_signed_turns([true; 3], Some(opener.clone())),
    )));

    execute(&host).await.expect("the last retry succeeds");

    let sent: Vec<(Value, Option<Value>)> = received(&upstream)
        .await
        .iter()
        .map(|request| {
            let body = request.json();
            (body["messages"].clone(), body.get("thinking").cloned())
        })
        .collect();
    assert_eq!(
        sent,
        vec![
            (
                tool_turn_after_signed_turns([true; 3], Some(opener.clone())),
                Some(enabled())
            ),
            (
                tool_turn_after_signed_turns([false, true, true], Some(opener)),
                Some(enabled())
            ),
            (
                tool_turn_after_signed_turns([false; 3], None),
                Some(enabled())
            ),
            (tool_turn_after_signed_turns([false; 3], None), None),
        ]
    );
}

#[rstest]
#[tokio::test]
async fn rejected_thinking_blocks_leave_the_strict_tools_retry_its_attempt(call: MessagesCall) {
    let upstream = upstream([
        rejection(
            400,
            "messages.1.content.0: Invalid `signature` in `thinking` block",
        ),
        rejection(
            400,
            "messages.3.content.0: Invalid `signature` in `thinking` block",
        ),
        rejection(400, STRICT_REJECTION),
        message_response(),
    ])
    .await;
    let strict_tool = json!({"name": "a", "input_schema": {"type": "object"}, "strict": true});
    let host = RecordingCall::<Messages>::new(with_fields(
        strict_tools(call, upstream.uri(), false, true),
        json!({
            "max_tokens": 4096,
            "thinking": enabled(),
            "messages": signed_history([true; 4]),
            "tools": [strict_tool],
        }),
    ));

    execute(&host)
        .await
        .expect("the strict tools retry still has its attempt");

    let sent: Vec<(Value, Value)> = received(&upstream)
        .await
        .iter()
        .map(|request| {
            let body = request.json();
            (body["messages"].clone(), body["tools"].clone())
        })
        .collect();
    let without_strict = json!([{"name": "a", "input_schema": {"type": "object"}}]);
    assert_eq!(
        sent,
        vec![
            (signed_history([true; 4]), json!([strict_tool])),
            (
                signed_history([false, true, true, true]),
                json!([strict_tool])
            ),
            (signed_history([false; 4]), json!([strict_tool])),
            (signed_history([false; 4]), without_strict),
        ]
    );
}

#[rstest]
#[tokio::test]
async fn a_truthy_global_drop_params_that_is_not_true_does_not_drop_strict(call: MessagesCall) {
    let upstream = upstream([rejection(400, STRICT_REJECTION), message_response()]).await;
    let strict = strict_tools(call, upstream.uri(), false, true);
    let host = RecordingCall::<Messages>::new(MessagesCall {
        shaping: MessagesShaping {
            settings: MessagesSettings {
                drops_unsupported_params: false,
                ..strict.shaping.settings.clone()
            },
            ..strict.shaping.clone()
        },
        ..strict
    });

    let error = execute(&host).await.err().expect("the call fails");

    assert_eq!(
        only_request(&upstream).await.json()["tools"][0]["strict"],
        json!(true)
    );
    assert_eq!(error.upstream_response().unwrap().0, 400);
    assert!(observed_retries(&host).is_empty());
}

const TOOL_USE_ID_PATTERN: &str =
    "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'";

fn kimi_tool_round(id: &str, thinking: bool) -> Value {
    let signed =
        thinking.then(|| json!({"type": "thinking", "thinking": "plan", "signature": "sig"}));
    let tool_use = json!({"type": "tool_use", "id": id, "name": "Bash", "input": {}});
    json!([
        {"role": "user", "content": "run ls"},
        {"role": "assistant", "content": signed.into_iter().chain([tool_use]).collect::<Vec<_>>()},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": "ok"}]}
    ])
}

fn gateway_replay(
    call: MessagesCall,
    api_base: String,
    stream: bool,
    thinking: bool,
) -> MessagesCall {
    MessagesCall {
        api_key: Some("sk-ant".into()),
        api_base: Some(api_base),
        ..with_fields(
            call,
            json!({
                "model": "sonnet-prod",
                "max_tokens": 4096,
                "stream": stream,
                "messages": kimi_tool_round("functions.Bash:0", thinking)
            }),
        )
    }
}

#[rstest]
#[tokio::test]
async fn a_rejected_tool_use_id_is_sent_once_more_renamed(
    call: MessagesCall,
    #[values(false, true)] stream: bool,
) {
    let success = if stream {
        sse_response()
    } else {
        message_response()
    };
    let upstream = upstream([rejection(400, TOOL_USE_ID_PATTERN), success]).await;
    let host = RecordingCall::<Messages>::new(gateway_replay(call, upstream.uri(), stream, false));

    execute(&host).await.expect("the retry succeeds");

    let [first, second] = <[_; 2]>::try_from(received(&upstream).await).unwrap();
    assert_eq!(
        first.json()["messages"],
        kimi_tool_round("functions.Bash:0", false)
    );
    let mut expected = first.json();
    expected["messages"] = kimi_tool_round("functions_Bash_0", false);
    assert_eq!(second.json(), expected);
    let expected_retry = RetriedRequest {
        reasons: vec![RetryReason::ToolUseIdRename],
        body: expected,
        recovered_error: Some(RecoveredProviderError {
            attempt: 1,
            status_code: 400,
            trigger: "tool_use_id_rename".to_owned(),
            error_type: Some("invalid_request_error".to_owned()),
            error_message: TOOL_USE_ID_PATTERN.to_owned(),
        }),
    };
    assert_eq!(*host.retried.lock().unwrap(), vec![expected_retry.clone()]);
    assert_eq!(observed_retries(&host), vec![expected_retry]);
}

#[rstest]
#[tokio::test]
async fn a_rejected_tool_use_id_and_then_a_rejected_thinking_replay_are_both_recovered(
    call: MessagesCall,
) {
    let upstream = upstream([
        rejection(400, TOOL_USE_ID_PATTERN),
        rejection(400, INVALID_SIGNATURE),
        message_response(),
    ])
    .await;
    let host = RecordingCall::<Messages>::new(gateway_replay(
        with_fields(call, json!({"thinking": enabled()})),
        upstream.uri(),
        false,
        true,
    ));

    execute(&host).await.expect("the second retry succeeds");

    let sent: Vec<Value> = received(&upstream)
        .await
        .iter()
        .map(|request| request.json()["messages"].clone())
        .collect();
    assert_eq!(
        sent,
        vec![
            kimi_tool_round("functions.Bash:0", true),
            kimi_tool_round("functions_Bash_0", true),
            kimi_tool_round("functions_Bash_0", false),
        ]
    );
}

#[rstest]
#[tokio::test]
async fn strict_tools_a_rejected_tool_use_id_and_a_thinking_replay_are_all_recovered(
    call: MessagesCall,
) {
    let upstream = upstream([
        rejection(400, STRICT_REJECTION),
        rejection(400, TOOL_USE_ID_PATTERN),
        rejection(400, INVALID_SIGNATURE),
        message_response(),
    ])
    .await;
    let host = RecordingCall::<Messages>::new(gateway_replay(
        with_fields(
            strict_tools(call, upstream.uri(), false, true),
            json!({"thinking": enabled()}),
        ),
        upstream.uri(),
        false,
        true,
    ));

    execute(&host).await.expect("the third retry succeeds");

    let sent: Vec<(Value, Value)> = received(&upstream)
        .await
        .iter()
        .map(|request| {
            let body = request.json();
            (body["messages"].clone(), body["tools"][0]["strict"].clone())
        })
        .collect();
    assert_eq!(
        sent,
        vec![
            (kimi_tool_round("functions.Bash:0", true), json!(true)),
            (kimi_tool_round("functions.Bash:0", true), Value::Null),
            (kimi_tool_round("functions_Bash_0", true), Value::Null),
            (kimi_tool_round("functions_Bash_0", false), Value::Null),
        ]
    );
}

#[rstest]
#[case::ids_already_match("toolu_01", TOOL_USE_ID_PATTERN)]
#[case::other_field(
    "functions.Bash:0",
    "tools.0.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'"
)]
#[tokio::test]
async fn a_pattern_rejection_that_renaming_cannot_fix_reaches_the_caller(
    call: MessagesCall,
    #[case] id: &str,
    #[case] message: &str,
) {
    let upstream = upstream([rejection(400, message), message_response()]).await;
    let host = RecordingCall::<Messages>::new(MessagesCall {
        api_key: Some("sk-ant".into()),
        api_base: Some(upstream.uri()),
        ..with_fields(
            call,
            json!({"model": "sonnet-prod", "messages": kimi_tool_round(id, false)}),
        )
    });

    let error = execute(&host).await.err().expect("the call fails");

    assert_eq!(
        only_request(&upstream).await.json()["messages"],
        kimi_tool_round(id, false)
    );
    assert_eq!(error.upstream_response().unwrap().0, 400);
    assert!(host.retried.lock().unwrap().is_empty());
}
