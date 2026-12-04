//! Guardrails on a streamed answer through the gateway process (design §8.20.2, §11 rows of P8):
//! the real HTTP stream a client reads. A secret cut across two chunks is masked by the holdback
//! and its bytes never reach the connection, a sampled check stops the stream with the
//! protocol's own error once a violation was seen, and the real `litellm_content_filter` driver
//! refuses a plain answer and a streamed one with the same status while the cost already
//! incurred is still booked.
//!
//! The upstream is a scripted OpenAI-compatible endpoint, the guardrail an instance of the
//! content filter mounted on the organization of the key. The connection bytes are decoded from
//! their transfer framing before any assertion, so a frame boundary cannot hide a leak.

use std::time::Duration;

use serde_json::{Value, json};

use super::p8_exit::{Rule, ScriptedUpstream, chat, guarded_gateway};
use crate::server::p3_wiring::{Gateway, Reply, post_request, send};

const CHAT: &str = "/v1/chat/completions";
const SSN: &str = "123-45-6789";

/// What a client reads from one answer: the status, the text of the deltas, the in-stream error
/// events and whether the stream ended with `[DONE]`.
struct Wire {
    status: u16,
    text: String,
    errors: Vec<Value>,
    done: bool,
    bytes: String,
}

/// The body of `reply` without its chunked transfer framing.
fn unframed(reply: &Reply) -> String {
    let chunked = reply
        .header("transfer-encoding")
        .is_some_and(|value| value.eq_ignore_ascii_case("chunked"));
    if !chunked {
        return reply.body.clone();
    }
    let raw = reply.body.as_bytes();
    let (mut at, mut out) = (0, Vec::new());
    loop {
        let line_end = raw[at..]
            .windows(2)
            .position(|pair| pair == b"\r\n")
            .map(|offset| at + offset)
            .unwrap_or_else(|| panic!("a chunk size line without its end at byte {at}"));
        let size_text = String::from_utf8_lossy(&raw[at..line_end]).into_owned();
        let size = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16)
            .unwrap_or_else(|_| panic!("not a chunk size: {size_text:?}"));
        if size == 0 {
            break;
        }
        let from = line_end + 2;
        out.extend_from_slice(&raw[from..from + size]);
        at = from + size + 2;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn wire_of(reply: &Reply) -> Wire {
    let bytes = unframed(reply);
    let mut wire = Wire {
        status: reply.status,
        text: String::new(),
        errors: Vec::new(),
        done: false,
        bytes: bytes.clone(),
    };
    for data in bytes.lines().filter_map(|line| line.strip_prefix("data: ")) {
        if data.trim() == "[DONE]" {
            wire.done = true;
            continue;
        }
        let Ok(event) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if event.get("error").is_some() {
            wire.errors.push(event);
        } else if let Some(piece) = event["choices"][0]["delta"]["content"].as_str() {
            wire.text.push_str(piece);
        }
    }
    wire
}

async fn stream_chat(gateway: &Gateway) -> Wire {
    let body = json!({
        "model": "chat-main",
        "messages": [{"role": "user", "content": "go on"}],
        "max_tokens": 64,
        "stream": true,
    })
    .to_string();
    let reply = send(
        gateway.port(),
        &post_request(CHAT, Some(gateway.key()), &[], &body),
    )
    .await;
    wire_of(&reply)
}

fn content_filter<'a>(name: &'a str, patterns: &Value, policy: &'a str, extra: Value) -> Rule<'a> {
    let mut params = json!({ "patterns": patterns });
    if let (Some(into), Some(from)) = (params.as_object_mut(), extra.as_object()) {
        into.extend(from.clone());
    }
    Rule {
        stream_policy: Some(policy),
        ..Rule::new(name, "litellm_content_filter", &["post_call"], params)
    }
}

/// A secret that the upstream cuts across two chunks is masked: the holdback keeps its head
/// back until the tail has arrived, so the connection never carries a byte of it, and the rest
/// of the answer arrives whole and in order.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn secret_split_across_chunks_stays_masked_through_the_real_http_stream() {
    let upstream = ScriptedUpstream::start(&[
        "write to bob@exa",
        "mple.com today and the answer goes on for a good while",
        " and on and on until the very end of it",
    ])
    .await;
    let email = json!([{"pattern_type": "prebuilt", "pattern_name": "email", "action": "MASK"}]);
    let rule = content_filter(
        "mask-email",
        &email,
        "holdback",
        json!({"stream_holdback_chars": 40}),
    );
    let gateway = guarded_gateway("e2e_p8_stream_mask", &upstream.base, &[rule], |_| {}).await;

    let wire = stream_chat(&gateway).await;
    assert_eq!(wire.status, 200, "{}", wire.bytes);
    assert!(
        !wire.bytes.contains("bob@") && !wire.bytes.contains("mple.com"),
        "a byte of the secret reached the connection: {}",
        wire.bytes
    );
    assert_eq!(
        wire.text,
        "write to [EMAIL_REDACTED] today and the answer goes on for a good while and on and on until the very end of it"
    );
    assert!(wire.errors.is_empty() && wire.done, "{}", wire.bytes);
}

/// A sampled check runs while the stream is open: once it has seen a violation the stream ends
/// with the protocol's in-stream error and no `[DONE]`, and the chunks the upstream still had to
/// send never reach the client.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn sampled_checks_stop_the_stream_on_a_violation_with_a_protocol_error() {
    let upstream = ScriptedUpstream::with_timing(
        &[
            "one ",
            "two ",
            &format!("key {SSN} "),
            "four ",
            "five ",
            "six ",
            "seven ",
            "eight ",
            "nine-marker-never-sent ",
        ],
        Duration::ZERO,
        Duration::from_millis(150),
    )
    .await;
    let ssn = json!([{"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}]);
    let rule = content_filter("sampled-ssn", &ssn, "sampled", json!({"sampling_rate": 1}));
    let gateway = guarded_gateway("e2e_p8_stream_sampled", &upstream.base, &[rule], |_| {}).await;

    let wire = stream_chat(&gateway).await;
    assert_eq!(wire.status, 200, "{}", wire.bytes);
    assert_eq!(wire.errors.len(), 1, "{}", wire.bytes);
    assert_eq!(wire.errors[0]["error"]["type"], "guardrail_blocked");
    assert_eq!(wire.errors[0]["error"]["code"], "content_policy_violation");
    assert!(!wire.done, "a stream that was stopped is not finished");
    assert!(
        !wire.bytes.contains("nine-marker-never-sent"),
        "the stream went on after the violation: {}",
        wire.bytes
    );
}

/// The answer of the real content filter refuses a plain call and a streamed one alike: the
/// client gets the same status and error and neither the refused body nor the refused chunk, the
/// cost of the upstream call that happened is settled, and the stream that was refused before its
/// first byte has the status of the plain call instead of a 200 with an error inside.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn post_call_rejection_and_stream_chunk_rejection_with_real_drivers() {
    let upstream =
        ScriptedUpstream::start(&[&format!("the number is {SSN} "), "and the tail"]).await;
    let ssn = json!([{"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"}]);
    let rule = content_filter("block-ssn", &ssn, "buffer_until_moderated", json!({}));
    let gateway = guarded_gateway("e2e_p8_stream_reject", &upstream.base, &[rule], |_| {}).await;

    let plain = chat(&gateway, "go on").await;
    assert_eq!(plain.status, 400, "{}", plain.body);
    assert_eq!(plain.json()["error"]["type"], "guardrail_blocked");
    assert!(
        !plain.body.contains(SSN) && !plain.body.contains("the tail"),
        "the refused body reached the client: {}",
        plain.body
    );
    gateway.wait_until_settled(Duration::from_secs(30)).await;
    assert_eq!(
        gateway.operations(&["settled"]).await,
        1,
        "the upstream call of the refused answer is still booked"
    );

    let streamed = stream_chat(&gateway).await;
    assert_eq!(
        streamed.status, plain.status,
        "a stream refused before its first byte has the status of a plain call: {}",
        streamed.bytes
    );
    assert!(
        !streamed.bytes.contains(SSN) && !streamed.bytes.contains("the tail"),
        "the refused chunk reached the client: {}",
        streamed.bytes
    );
    let refusal: Value = serde_json::from_str(&streamed.bytes)
        .unwrap_or_else(|_| panic!("not a JSON refusal: {}", streamed.bytes));
    assert_eq!(refusal["error"]["type"], plain.json()["error"]["type"]);
    assert_eq!(refusal["error"]["code"], plain.json()["error"]["code"]);
}
