//! The id the proxy logs a request's calls under, which the spend log row names as its session: the
//! call chain the caller names (`get_chain_id_from_headers`), else the session its
//! `metadata.user_id` names (`_get_anthropic_session_id_from_metadata`), else the `session.id` of a
//! W3C `baggage` header, else the `session_id` of its `metadata`, else the trace of a W3C
//! `traceparent`, else the `trace_id` of its `metadata`, else a fresh id.

use std::sync::LazyLock;

use axum::http::{HeaderMap, header::USER_AGENT};
use regex::Regex;
use serde_json::{Map, Value};

pub const TRACE_HEADER: &str = "x-litellm-trace-id";
pub const SESSION_HEADER: &str = "x-litellm-session-id";
const EXPLICIT: [&str; 2] = [TRACE_HEADER, SESSION_HEADER];
/// Codex's own session headers, newest first, read only from Codex.
const CODEX: [&str; 4] = ["session-id", "session_id", "thread-id", "conversation_id"];
const BARE: &str = "x-session-id";
const TRACEPARENT: &str = "traceparent";
const BAGGAGE: &str = "baggage";
const BAGGAGE_SESSION: &str = "session.id";
/// What comes before the session in the `user_id` older Claude Code clients send.
const USER_ID_SESSION: &str = "_session_";
/// The longest trace or session id a header may name. Clients send UUIDs (36) and a traceparent
/// trace is 32 hex, so this leaves room for prefixed ids while keeping an oversized header out
/// of the spend log row. A longer value names no session, and the next header is read.
const MAX_TRACE_ID: usize = 256;

static VENDOR_SESSION_HEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^x-.+-session-id$").expect("session header pattern compiles"));
static SESSION_VALUE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-zA-Z0-9_\-]{8,}$").expect("session value pattern compiles"));
static USER_ID_SESSION_VALUE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[a-zA-Z0-9_\-]+$").expect("user id session value pattern compiles")
});
static CODEX_CLIENT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^codex[-_ /]").expect("codex pattern compiles"));
static TRACE_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}$")
        .expect("traceparent pattern compiles")
});

fn text<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)?
        .to_str()
        .ok()
        .filter(|value| !value.is_empty())
}

fn within(value: &str) -> bool {
    value.len() <= MAX_TRACE_ID
}

/// Whether a LiteLLM trace header names an id this module passes over and Python logs: one over
/// [`MAX_TRACE_ID`], one that is not visible ASCII, or one of several.
pub fn holds_unread_trace(headers: &HeaderMap) -> bool {
    EXPLICIT.iter().any(|name| {
        let mut values = headers.get_all(*name).iter();
        values
            .next()
            .is_some_and(|value| !value.to_str().is_ok_and(within))
            || values.next().is_some()
    })
}

fn session(value: &str) -> bool {
    within(value) && SESSION_VALUE.is_match(value)
}

/// The call chain the caller named: an explicit LiteLLM header, any `x-<vendor>-session-id`,
/// Codex's own session header, then a bare `x-session-id`.
fn chain(headers: &HeaderMap) -> Option<&str> {
    let explicit = EXPLICIT
        .iter()
        .find_map(|name| text(headers, name).filter(|value| within(value)));
    let vendor = || {
        headers.iter().find_map(|(name, value)| {
            let name = name.as_str();
            let value = value.to_str().ok()?;
            (!EXPLICIT.contains(&name) && VENDOR_SESSION_HEADER.is_match(name) && session(value))
                .then_some(value)
        })
    };
    let codex = || {
        text(headers, USER_AGENT.as_str())
            .filter(|agent| CODEX_CLIENT.is_match(agent))
            .and_then(|_| {
                CODEX
                    .iter()
                    .find_map(|name| text(headers, name).filter(|value| session(value)))
            })
    };
    let bare = || text(headers, BARE).filter(|value| session(value));
    explicit.or_else(vendor).or_else(codex).or_else(bare)
}

/// The trace a `traceparent` carries, lowercased, unless it is the all-zero trace the spec
/// calls invalid.
fn traceparent(headers: &HeaderMap) -> Option<String> {
    let value = text(headers, TRACEPARENT)?.trim();
    let trace = TRACE_CONTEXT
        .captures(value)?
        .get(1)?
        .as_str()
        .to_lowercase();
    trace.bytes().any(|digit| digit != b'0').then_some(trace)
}

fn baggage(headers: &HeaderMap) -> Option<&str> {
    text(headers, BAGGAGE)?
        .split(',')
        .filter_map(|pair| pair.split_once('='))
        .find_map(|(key, value)| {
            let value = value.trim();
            (key.trim() == BAGGAGE_SESSION && !value.is_empty() && within(value)).then_some(value)
        })
}

/// The session `metadata.user_id` names, in its text or as the `session_id` of an object, unless a
/// header names one first.
pub(super) fn user_id_session<'a>(
    headers: &HeaderMap,
    metadata: &'a Map<String, Value>,
) -> Option<&'a str> {
    let session = match metadata.get("user_id")? {
        Value::String(user_id) => user_id.rsplit_once(USER_ID_SESSION)?.1,
        Value::Object(user_id) => user_id.get("session_id")?.as_str()?,
        _ => return None,
    };
    (chain(headers).is_none() && within(session) && USER_ID_SESSION_VALUE.is_match(session))
        .then_some(session)
}

/// The text `metadata` holds under `name`, when it can name a trace.
fn metadata_id<'a>(metadata: &'a Map<String, Value>, name: &str) -> Option<&'a str> {
    metadata
        .get(name)?
        .as_str()
        .filter(|id| !id.is_empty() && within(id))
}

/// The request's trace as its headers name it, before its body is read.
pub(crate) fn of(headers: &HeaderMap) -> String {
    chain(headers)
        .or_else(|| baggage(headers))
        .map(str::to_owned)
        .or_else(|| traceparent(headers))
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

/// The trace of a request whose body holds `metadata`, `None` when the one [`of`] gave it stands.
/// The body's own `session_id` comes before a `baggage` session and a `traceparent`, and its
/// `trace_id` before a `traceparent`.
pub(super) fn named_by_body(headers: &HeaderMap, metadata: &Map<String, Value>) -> Option<String> {
    if chain(headers).is_some() {
        return None;
    }
    let (session, trace) = (
        metadata_id(metadata, "session_id"),
        metadata_id(metadata, "trace_id"),
    );
    user_id_session(headers, metadata)
        .or_else(|| baggage(headers).filter(|named| session.is_none_or(|sent| sent == *named)))
        .or(session)
        .map(str::to_owned)
        .or_else(|| {
            traceparent(headers).filter(|named| trace.is_none_or(|sent| sent == named.as_str()))
        })
        .or_else(|| trace.map(str::to_owned))
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderName, HeaderValue};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    const SESSION: &str = "e96634a3-fa28-4083-b354-55542e2dca01";
    const TRACE: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
    const TRACEPARENT_HEADER: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    fn headers(sent: &[(&str, &str)]) -> HeaderMap {
        sent.iter()
            .map(|(name, value)| {
                (
                    HeaderName::from_bytes(name.as_bytes()).unwrap(),
                    HeaderValue::from_str(value).unwrap(),
                )
            })
            .collect()
    }

    #[rstest]
    #[case::claude_codes_session(&[("x-claude-code-session-id", SESSION)], SESSION)]
    #[case::the_litellm_trace_over_a_vendor_session(
        &[("x-claude-code-session-id", SESSION), ("x-litellm-trace-id", "trace-1")],
        "trace-1"
    )]
    #[case::the_litellm_session(&[("x-litellm-session-id", "s")], "s")]
    #[case::codexs_session(
        &[("user-agent", "codex_cli_rs/0.40.0"), ("thread-id", SESSION), ("session-id", "session-123")],
        "session-123"
    )]
    #[case::a_bare_session(&[("x-session-id", SESSION)], SESSION)]
    #[case::a_vendor_session_over_a_bare_one(
        &[("x-session-id", "bare-session"), ("x-parent-session-id", SESSION)],
        SESSION
    )]
    #[case::a_traceparent(
        &[("traceparent", "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01")],
        TRACE
    )]
    #[case::a_session_over_a_traceparent(
        &[("traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"), ("x-claude-code-session-id", SESSION)],
        SESSION
    )]
    #[case::a_baggage_session_over_a_traceparent(
        &[("traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"), ("baggage", "user.id=42, session.id = abc.123 ")],
        "abc.123"
    )]
    #[case::a_session_over_baggage(
        &[("baggage", "session.id=abc"), ("x-claude-code-session-id", SESSION)],
        SESSION
    )]
    fn the_trace_is_the_session_or_trace_the_caller_sent(
        #[case] sent: &[(&str, &str)],
        #[case] trace: &str,
    ) {
        assert_eq!(of(&headers(sent)), trace);
    }

    #[rstest]
    #[case::nothing(&[])]
    #[case::a_session_too_short(&[("x-claude-code-session-id", "abc")])]
    #[case::a_session_with_other_characters(&[("x-claude-code-session-id", "abc.def.ghi")])]
    #[case::codexs_header_from_another_client(&[("user-agent", "curl/8"), ("session-id", SESSION)])]
    #[case::an_all_zero_traceparent(
        &[("traceparent", "00-00000000000000000000000000000000-00f067aa0ba902b7-01")]
    )]
    #[case::a_baggage_with_no_session(&[("baggage", "user.id=42,session.id=")])]
    #[case::a_malformed_traceparent(&[("traceparent", "00-4bf92f-00f067aa0ba902b7-01")])]
    fn a_request_that_names_no_trace_gets_a_fresh_one(#[case] sent: &[(&str, &str)]) {
        let headers = headers(sent);
        let (first, second) = (of(&headers), of(&headers));
        assert!(
            first != second && uuid::Uuid::parse_str(&first).is_ok(),
            "{first} {second}"
        );
    }

    #[rstest]
    #[case::the_text_after_the_last_marker(&[], "user_1_session_a_session_s-1", Some("s-1"))]
    #[case::over_a_traceparent(
        &[("traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")],
        "user_1_session_s",
        Some("s")
    )]
    #[case::over_baggage(&[("baggage", "session.id=abc")], "user_1_session_s", Some("s"))]
    #[case::under_a_session_header(&[("x-session-id", SESSION)], "user_1_session_s", None)]
    #[case::no_marker(&[], "user_1", None)]
    #[case::nothing_after_the_marker(&[], "user_1_session_", None)]
    #[case::other_characters_after_the_marker(&[], "user_1_session_a.b", None)]
    fn a_user_id_names_the_session_no_header_does(
        #[case] sent: &[(&str, &str)],
        #[case] user_id: &str,
        #[case] session: Option<&str>,
    ) {
        let metadata = Map::from_iter([("user_id".to_owned(), Value::from(user_id))]);
        assert_eq!(named_by_body(&headers(sent), &metadata).as_deref(), session);
    }

    #[rstest]
    #[case::the_session_of_a_user_id_object(
        &[], json!({"user_id": {"device_id": "d", "session_id": "s-1"}, "session_id": "own"}), Some("s-1")
    )]
    #[case::a_user_id_object_that_names_no_session(&[], json!({"user_id": {"device_id": "d"}}), None)]
    #[case::its_own_session(&[], json!({"session_id": "own", "trace_id": "t"}), Some("own"))]
    #[case::its_own_trace(&[], json!({"trace_id": "t"}), Some("t"))]
    #[case::its_own_session_over_baggage(
        &[("baggage", "session.id=abc")], json!({"session_id": "own"}), Some("own")
    )]
    #[case::its_own_session_over_a_traceparent(
        &[("traceparent", TRACEPARENT_HEADER)], json!({"session_id": "own"}), Some("own")
    )]
    #[case::a_traceparent(&[("traceparent", TRACEPARENT_HEADER)], json!({"job": 1}), Some(TRACE))]
    #[case::its_own_trace_over_a_traceparent(
        &[("traceparent", TRACEPARENT_HEADER)], json!({"trace_id": "t"}), Some("t")
    )]
    #[case::a_session_header_over_its_own(
        &[("x-session-id", SESSION)], json!({"session_id": "own"}), None
    )]
    #[case::ids_that_are_no_text(&[], json!({"session_id": 7, "trace_id": ""}), None)]
    fn metadata_names_the_session_no_header_does(
        #[case] sent: &[(&str, &str)],
        #[case] metadata: Value,
        #[case] trace: Option<&str>,
    ) {
        let named = named_by_body(&headers(sent), metadata.as_object().unwrap());
        assert_eq!(named.as_deref(), trace);
    }

    #[rstest]
    fn a_trace_id_over_the_cap_names_no_session() {
        let (at_cap, over) = ("s".repeat(MAX_TRACE_ID), "s".repeat(MAX_TRACE_ID + 1));
        let cases = [
            (
                vec![("x-claude-code-session-id", at_cap.as_str())],
                Some(at_cap.as_str()),
            ),
            (
                vec![
                    ("x-litellm-trace-id", over.as_str()),
                    ("x-claude-code-session-id", SESSION),
                ],
                Some(SESSION),
            ),
            (
                vec![
                    ("x-claude-code-session-id", over.as_str()),
                    ("x-session-id", SESSION),
                ],
                Some(SESSION),
            ),
            (vec![("x-litellm-trace-id", over.as_str())], None),
        ];
        for (sent, named) in cases {
            let trace = of(&headers(&sent));
            match named {
                Some(named) => assert_eq!(trace, named),
                None => assert!(uuid::Uuid::parse_str(&trace).is_ok(), "{trace}"),
            }
        }
    }
}
