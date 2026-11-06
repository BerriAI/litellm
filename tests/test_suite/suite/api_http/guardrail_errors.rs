//! Guardrail refusals at the protocol edge (design §8.20.6, plan P8 Task 42): the OpenAI and
//! Anthropic block bodies, the driver status clamp, the content-filter presentation of each
//! protocol with the settled usage, the 503 of an unavailable fail-closed guardrail, the pipeline
//! body, the in-stream error after the commit point, and the request outcome a block records.

use std::time::Duration;

use axum::body::Bytes;
use axum::http::{HeaderMap, StatusCode};
use litellm_api_http::content_filter::{
    CallIdentity, ContentFilterProtocol, SettledUsage, StreamPosition, response, stream_frames,
};
use litellm_api_http::error::{ErrorProtocol, RESERVED_CODES, render, status_and_code};
use litellm_app::error::AppError;
use litellm_app::guardrails::errors::{PipelineBlocked, PipelineStepResult, StepResult};
use litellm_app::guardrails::view::GuardrailProtocolUnsupported;
use litellm_app::inference::post_commit_error_frames;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::{GuardrailBlocked, GuardrailRef};
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailUnavailable};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount, Score,
};
use litellm_domain::ids::GuardrailId;
use litellm_domain::state::request::{RequestEvent, RequestState, transition};
use litellm_ports::provider::Protocol;
use serde_json::Value;
use ulid::Ulid;

const MATCHED_TEXT: &str = "4111-1111-1111-1111";
const VENDOR_BODY: &str = r#"{"vendor_trace":"vt-9f3a","matched":"4111-1111-1111-1111"}"#;

fn id() -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(1, 7))
}

fn label(text: &str) -> DetectionLabel {
    DetectionLabel::new(text).unwrap()
}

fn blocked_with(mode: Mode, presentation: BlockPresentation, reason: &str) -> GuardrailBlocked {
    let detection = Detection {
        categories: vec![label("pii")],
        score: Score::new(0.93),
        entities: vec![EntityCount {
            entity_type: label("credit_card"),
            count: 2,
        }],
    };
    GuardrailBlocked::new(
        GuardrailRef {
            id: id(),
            name: "pii-guard".to_owned(),
            mode,
        },
        Blocked {
            guardrail: "pii-guard".to_owned(),
            reason: reason.to_owned(),
            categories: vec![label("pii"), label("secrets")],
            detection: Some(detection),
            presentation,
        },
    )
}

fn error_block(status: BlockStatus) -> GuardrailBlocked {
    blocked_with(
        Mode::PreCall,
        BlockPresentation::Error { status },
        "personal data is not allowed",
    )
}

fn json(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn text(bytes: &Bytes) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn data_of(frame: &Bytes) -> (Option<String>, Value) {
    let frame = text(frame);
    let mut event = None;
    let mut data = None;
    for line in frame.lines() {
        if let Some(name) = line.strip_prefix("event: ") {
            event = Some(name.to_owned());
        } else if let Some(body) = line.strip_prefix("data: ") {
            data = Some(body.to_owned());
        }
    }
    let data = data.unwrap();
    let value = serde_json::from_str(&data).unwrap_or(Value::String(data));
    (event, value)
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).map(|v| v.to_str().unwrap())
}

const USAGE: SettledUsage = SettledUsage {
    input_tokens: 21,
    output_tokens: 8,
};

fn call() -> CallIdentity<'static> {
    CallIdentity {
        id: "req_01",
        model: "gpt-fast",
        created: 1_762_000_000,
        usage: USAGE,
    }
}

#[test]
fn openai_block_body_matches_the_documented_shape() {
    let blocked = error_block(BlockStatus::BadRequest);
    let (status, headers, body) = render(
        &AppError::GuardrailBlocked(Box::new(blocked)),
        ErrorProtocol::OpenAi,
    );
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(header(&headers, "content-type"), Some("application/json"));
    assert!(!headers.contains_key("retry-after"));
    let body = json(&body);
    let error = &body["error"];
    assert_eq!(error["type"], "guardrail_blocked");
    assert_eq!(error["code"], "content_policy_violation");
    assert_eq!(error["message"], "personal data is not allowed");
    assert!(error["param"].is_null());
    assert_eq!(error["guardrail"]["name"], "pii-guard");
    assert_eq!(error["guardrail"]["mode"], "pre_call");
    assert_eq!(error["guardrail"]["id"], id().to_string());
    assert_eq!(
        error["details"]["categories"],
        serde_json::json!(["pii", "secrets"])
    );
    assert_eq!(body.as_object().unwrap().len(), 1);
}

#[test]
fn anthropic_block_body_carries_the_guardrail_field() {
    let cases = [
        (BlockStatus::BadRequest, 400, "invalid_request_error"),
        (BlockStatus::Forbidden, 403, "permission_error"),
        (BlockStatus::Unprocessable, 422, "invalid_request_error"),
    ];
    for (block_status, http, kind) in cases {
        let (status, _, body) = render(
            &AppError::GuardrailBlocked(Box::new(error_block(block_status))),
            ErrorProtocol::Anthropic,
        );
        assert_eq!(status.as_u16(), http);
        let body = json(&body);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], kind);
        assert_eq!(body["error"]["message"], "personal data is not allowed");
        assert_eq!(body["error"]["guardrail"]["name"], "pii-guard");
        assert_eq!(body["error"]["guardrail"]["mode"], "pre_call");
        assert_eq!(body["error"]["guardrail"]["id"], id().to_string());
    }
}

#[test]
fn driver_status_outside_400_403_422_is_clamped_to_400() {
    let expected = [
        (200, 400),
        (400, 400),
        (401, 400),
        (403, 403),
        (404, 400),
        (422, 422),
        (429, 400),
        (500, 400),
        (503, 400),
        (0, 400),
    ];
    for (asked, served) in expected {
        let status = BlockStatus::from_driver(asked);
        assert_eq!(status.code(), served, "driver asked for {asked}");
        let error = AppError::GuardrailBlocked(Box::new(error_block(status)));
        assert_eq!(status_and_code(&error).0.as_u16(), served);
        let (http, _, _) = render(&error, ErrorProtocol::OpenAi);
        assert_eq!(http.as_u16(), served);
    }
}

fn chat_message_is_filtered(body: &Value) {
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["finish_reason"], "content_filter");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "response withheld"
    );
    assert_eq!(body["usage"]["prompt_tokens"], 21);
    assert_eq!(body["usage"]["completion_tokens"], 8);
    assert_eq!(body["usage"]["total_tokens"], 29);
}

fn messages_message_is_filtered(body: &Value) {
    assert_eq!(body["type"], "message");
    assert_eq!(body["stop_reason"], "refusal");
    assert_eq!(body["content"][0]["text"], "response withheld");
    assert_eq!(body["usage"]["input_tokens"], 21);
    assert_eq!(body["usage"]["output_tokens"], 8);
}

fn responses_object_is_filtered(body: &Value) {
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "incomplete");
    assert_eq!(body["incomplete_details"]["reason"], "content_filter");
    assert_eq!(body["usage"]["input_tokens"], 21);
    assert_eq!(body["usage"]["output_tokens"], 8);
    assert_eq!(body["usage"]["total_tokens"], 29);
}

fn filter_block() -> GuardrailBlocked {
    blocked_with(
        Mode::PostCall,
        BlockPresentation::ContentFilter,
        "response withheld",
    )
}

type ProtocolCheck = (ContentFilterProtocol, fn(&Value));

#[test]
fn content_filter_presentation_per_protocol_and_actual_usage() {
    let blocked = filter_block();
    let checks: [ProtocolCheck; 3] = [
        (ContentFilterProtocol::Chat, chat_message_is_filtered),
        (
            ContentFilterProtocol::Messages,
            messages_message_is_filtered,
        ),
        (
            ContentFilterProtocol::Responses,
            responses_object_is_filtered,
        ),
    ];
    for (protocol, check) in checks {
        let (status, headers, body) = response(&blocked, protocol, &call());
        assert_eq!(status, StatusCode::OK, "{protocol:?}");
        assert_eq!(header(&headers, "content-type"), Some("application/json"));
        check(&json(&body));
    }

    let chat = stream_frames(
        &blocked,
        ContentFilterProtocol::Chat,
        &call(),
        StreamPosition::NotStarted,
    )
    .unwrap();
    assert_eq!(chat.len(), 3);
    let (_, opening) = data_of(&chat[0]);
    assert_eq!(
        opening["choices"][0]["delta"]["content"],
        "response withheld"
    );
    assert!(opening["choices"][0]["finish_reason"].is_null());
    let (_, ending) = data_of(&chat[1]);
    assert_eq!(ending["choices"][0]["finish_reason"], "content_filter");
    assert_eq!(ending["usage"]["total_tokens"], 29);
    assert_eq!(text(&chat[2]), "data: [DONE]\n\n");

    let chat_started = stream_frames(
        &blocked,
        ContentFilterProtocol::Chat,
        &call(),
        StreamPosition::Started { open_block: None },
    )
    .unwrap();
    assert_eq!(chat_started.len(), 2);
    assert_eq!(
        data_of(&chat_started[0]).1["choices"][0]["finish_reason"],
        "content_filter"
    );
    assert_eq!(text(&chat_started[1]), "data: [DONE]\n\n");

    let messages = stream_frames(
        &blocked,
        ContentFilterProtocol::Messages,
        &call(),
        StreamPosition::NotStarted,
    )
    .unwrap();
    let names: Vec<String> = messages.iter().map(|f| data_of(f).0.unwrap()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let (_, delta) = data_of(&messages[4]);
    assert_eq!(delta["delta"]["stop_reason"], "refusal");
    assert_eq!(delta["usage"]["output_tokens"], 8);
    assert_eq!(
        data_of(&messages[0]).1["message"]["usage"]["input_tokens"],
        21
    );

    let messages_started = stream_frames(
        &blocked,
        ContentFilterProtocol::Messages,
        &call(),
        StreamPosition::Started {
            open_block: Some(2),
        },
    )
    .unwrap();
    let started: Vec<(String, Value)> = messages_started
        .iter()
        .map(|f| {
            let (name, data) = data_of(f);
            (name.unwrap(), data)
        })
        .collect();
    assert_eq!(started[0].0, "content_block_stop");
    assert_eq!(started[0].1["index"], 2);
    assert_eq!(started[1].0, "message_delta");
    assert_eq!(started[2].0, "message_stop");
    assert_eq!(started.len(), 3);

    let messages_closed = stream_frames(
        &blocked,
        ContentFilterProtocol::Messages,
        &call(),
        StreamPosition::Started { open_block: None },
    )
    .unwrap();
    assert_eq!(messages_closed.len(), 2);

    let responses = stream_frames(
        &blocked,
        ContentFilterProtocol::Responses,
        &call(),
        StreamPosition::NotStarted,
    )
    .unwrap();
    assert_eq!(responses.len(), 2);
    assert_eq!(
        data_of(&responses[0]).0.as_deref(),
        Some("response.created")
    );
    let (name, incomplete) = data_of(&responses[1]);
    assert_eq!(name.as_deref(), Some("response.incomplete"));
    responses_object_is_filtered(&incomplete["response"]);

    let responses_started = stream_frames(
        &blocked,
        ContentFilterProtocol::Responses,
        &call(),
        StreamPosition::Started { open_block: None },
    )
    .unwrap();
    assert_eq!(responses_started.len(), 1);
}

#[test]
fn a_content_filter_block_that_reaches_the_error_mapping_is_a_plain_400() {
    let (status, _, _) = render(
        &AppError::GuardrailBlocked(Box::new(filter_block())),
        ErrorProtocol::OpenAi,
    );
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[test]
fn unavailable_is_503_with_retry_after_from_the_breaker() {
    let unavailable = |retry_after| AppError::GuardrailUnavailable {
        cause: GuardrailUnavailable {
            cause: DriverFailure::Unreachable,
        },
        retry_after,
    };
    let (status, headers, body) = render(
        &unavailable(Some(Duration::from_millis(12_300))),
        ErrorProtocol::OpenAi,
    );
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(header(&headers, "retry-after"), Some("13"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("12300"));
    let body = json(&body);
    assert_eq!(body["error"]["code"], "guardrail_unavailable");
    assert_eq!(body["error"]["type"], "server_error");

    let (_, headers, body) = render(&unavailable(None), ErrorProtocol::Anthropic);
    assert_eq!(header(&headers, "retry-after"), Some("1"));
    assert_eq!(json(&body)["error"]["type"], "api_error");
}

#[test]
fn block_body_never_contains_matched_text_or_vendor_response() {
    let long_reason = format!("{VENDOR_BODY}\n\u{7}{}", "x".repeat(2_000));
    let mut blocked = error_block(BlockStatus::BadRequest);
    blocked.reason = long_reason;
    let display = blocked.to_string();
    assert!(!display.contains("vendor_trace") && !display.contains(MATCHED_TEXT));

    let error = AppError::GuardrailBlocked(Box::new(blocked));
    for protocol in [ErrorProtocol::OpenAi, ErrorProtocol::Anthropic] {
        let (_, _, body) = render(&error, protocol);
        let message = json(&body)["error"]["message"].as_str().unwrap().to_owned();
        assert!(message.chars().count() <= 512, "{protocol:?}");
        assert!(!message.chars().any(char::is_control), "{protocol:?}");
        let raw = text(&body);
        assert!(
            !raw.contains("0.93") && !raw.contains("credit_card"),
            "{raw}"
        );
    }

    let detection_only = error_block(BlockStatus::BadRequest);
    let (_, _, body) = render(
        &AppError::GuardrailBlocked(Box::new(detection_only)),
        ErrorProtocol::OpenAi,
    );
    let raw = text(&body);
    assert!(!raw.contains("0.93") && !raw.contains("credit_card") && !raw.contains(MATCHED_TEXT));

    let unavailable = AppError::GuardrailUnavailable {
        cause: GuardrailUnavailable {
            cause: DriverFailure::Error,
        },
        retry_after: None,
    };
    let (_, _, body) = render(&unavailable, ErrorProtocol::OpenAi);
    let raw = text(&body);
    assert!(
        !raw.contains("Error") && !raw.contains("Unreachable"),
        "{raw}"
    );
}

#[test]
fn a_blank_reason_is_replaced_by_a_fixed_sentence() {
    let mut blocked = error_block(BlockStatus::BadRequest);
    blocked.reason = " \n\t ".to_owned();
    let (_, _, body) = render(
        &AppError::GuardrailBlocked(Box::new(blocked)),
        ErrorProtocol::OpenAi,
    );
    assert_eq!(
        json(&body)["error"]["message"],
        "the request was blocked by a guardrail"
    );
}

fn pipeline() -> PipelineBlocked {
    PipelineBlocked {
        pipeline: "strict-pii".to_owned(),
        policy: "org-default".to_owned(),
        step_results: vec![
            PipelineStepResult {
                step: "mask-cards".to_owned(),
                result: StepResult::Modify,
            },
            PipelineStepResult {
                step: "deny-secrets".to_owned(),
                result: StepResult::Block,
            },
        ],
    }
}

#[test]
fn pipeline_block_keeps_the_legacy_shape_with_step_names_and_results_only() {
    let error = AppError::GuardrailPipelineBlocked(Box::new(pipeline()));
    let (status, _, body) = render(&error, ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body = json(&body);
    assert_eq!(
        body["error"]["message"],
        "Content blocked by guardrail pipeline 'strict-pii'"
    );
    assert_eq!(body["error"]["type"], "guardrail_pipeline_error");
    assert_eq!(body["error"]["pipeline_context"]["policy"], "org-default");
    assert_eq!(
        body["error"]["pipeline_context"]["step_results"],
        serde_json::json!([
            {"step": "mask-cards", "result": "modify"},
            {"step": "deny-secrets", "result": "block"}
        ])
    );

    let (_, _, body) = render(&error, ErrorProtocol::Anthropic);
    let body = json(&body);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["pipeline_context"]["policy"], "org-default");
}

#[test]
fn protocol_without_a_view_and_modification_are_refused_with_their_own_codes() {
    let unsupported = AppError::from(GuardrailProtocolUnsupported(Protocol::Embeddings));
    let (status, _, body) = render(&unsupported, ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        json(&body)["error"]["code"],
        "guardrail_protocol_unsupported"
    );

    let (status, _, body) = render(
        &AppError::GuardrailModificationForbidden,
        ErrorProtocol::OpenAi,
    );
    assert_eq!(status, StatusCode::FORBIDDEN);
    let body = json(&body);
    assert_eq!(body["error"]["code"], "guardrail_modification_forbidden");
    assert_eq!(
        body["error"]["message"],
        "Your team does not have permission to modify guardrails."
    );
}

#[test]
fn guardrail_codes_are_reserved_and_the_client_fault_split_matches_the_status() {
    let errors = [
        AppError::GuardrailBlocked(Box::new(error_block(BlockStatus::Forbidden))),
        AppError::GuardrailPipelineBlocked(Box::new(pipeline())),
        AppError::GuardrailUnavailable {
            cause: GuardrailUnavailable {
                cause: DriverFailure::ForcedClosed,
            },
            retry_after: None,
        },
        AppError::from(GuardrailProtocolUnsupported(Protocol::Embeddings)),
        AppError::GuardrailModificationForbidden,
    ];
    for error in &errors {
        let (status, code) = status_and_code(error);
        assert!(RESERVED_CODES.contains(&code), "{code}");
        assert_eq!(
            error.is_client_fault(),
            status.is_client_error(),
            "{error:?}"
        );
    }
}

#[test]
fn a_block_after_the_commit_point_is_the_protocol_in_stream_error() {
    let error = AppError::GuardrailBlocked(Box::new(blocked_with(
        Mode::DuringCall,
        BlockPresentation::Error {
            status: BlockStatus::BadRequest,
        },
        "personal data is not allowed",
    )));

    let chat = post_commit_error_frames(Protocol::Chat, &error);
    assert_eq!(chat.len(), 1);
    let (name, data) = data_of(&chat[0]);
    assert!(name.is_none());
    assert_eq!(data["error"]["type"], "guardrail_blocked");
    assert_eq!(data["error"]["code"], "content_policy_violation");
    assert_eq!(data["error"]["guardrail"]["name"], "pii-guard");
    assert_eq!(data["error"]["guardrail"]["mode"], "during_call");
    assert!(!text(&chat[0]).contains("[DONE]"));

    let messages = post_commit_error_frames(Protocol::Messages, &error);
    let (name, data) = data_of(&messages[0]);
    assert_eq!(name.as_deref(), Some("error"));
    assert_eq!(data["error"]["type"], "invalid_request_error");
    assert_eq!(data["error"]["guardrail"]["id"], id().to_string());

    let responses = post_commit_error_frames(Protocol::Responses, &error);
    let (name, data) = data_of(&responses[0]);
    assert_eq!(name.as_deref(), Some("response.failed"));
    assert_eq!(
        data["response"]["error"]["code"],
        "content_policy_violation"
    );
    assert_eq!(data["response"]["error"]["guardrail"]["name"], "pii-guard");

    let unavailable = AppError::GuardrailUnavailable {
        cause: GuardrailUnavailable {
            cause: DriverFailure::Unreachable,
        },
        retry_after: None,
    };
    let frames = post_commit_error_frames(Protocol::Chat, &unavailable);
    assert_eq!(
        data_of(&frames[0]).1["error"]["code"],
        "guardrail_unavailable"
    );

    let pipeline = AppError::GuardrailPipelineBlocked(Box::new(pipeline()));
    let frames = post_commit_error_frames(Protocol::Chat, &pipeline);
    assert_eq!(
        data_of(&frames[0]).1["error"]["type"],
        "guardrail_pipeline_error"
    );
}

#[test]
fn usage_event_marks_blocked_by_guardrail_and_aborted_by_plugin() {
    let block = |mode| blocked_with(mode, BlockPresentation::ContentFilter, "no");
    let pre = [
        Mode::PreCall,
        Mode::PreMcpCall,
        Mode::RealtimeInputTranscription,
    ];
    for mode in pre {
        let event = block(mode).request_event();
        assert_eq!(event, RequestEvent::GuardrailBlock, "{mode:?}");
        for from in [RequestState::Accepted, RequestState::Admitted] {
            let state = transition(from, event).unwrap();
            assert_eq!(state, RequestState::BlockedByGuardrail);
            assert_eq!(state.name(), "blocked_by_guardrail");
        }
    }
    let after = [
        Mode::DuringCall,
        Mode::PostCall,
        Mode::DuringMcpCall,
        Mode::PostMcpCall,
    ];
    for mode in after {
        let event = block(mode).request_event();
        assert_eq!(event, RequestEvent::PluginAbort, "{mode:?}");
        for from in [RequestState::Dispatched, RequestState::Streaming] {
            let state = transition(from, event).unwrap();
            assert_eq!(state, RequestState::AbortedByPlugin);
            assert_eq!(state.name(), "aborted_by_plugin");
        }
    }
    assert!(transition(RequestState::Dispatched, RequestEvent::GuardrailBlock).is_err());
    assert!(transition(RequestState::Streaming, RequestEvent::GuardrailBlock).is_err());
}
