//! How long, how often and where else a caller lets its own call be tried: the timeouts, the
//! retries and the fallback switch a request sets by header or in its body. A header wins over the
//! body, as `add_litellm_data_for_backend_llm_call` lays it over, and a request's own value wins
//! over the deployment's and the router's. The provider is never sent one.

use std::time::Duration;

use axum::http::HeaderMap;
use serde_json::{Map, Value};

pub const TIMEOUT_HEADER: &str = "x-litellm-timeout";
pub const STREAM_TIMEOUT_HEADER: &str = "x-litellm-stream-timeout";
pub const NUM_RETRIES_HEADER: &str = "x-litellm-num-retries";

const TIMEOUT: &str = "timeout";
const REQUEST_TIMEOUT: &str = "request_timeout";
const STREAM_TIMEOUT: &str = "stream_timeout";
const NUM_RETRIES: &str = "num_retries";
const DISABLE_FALLBACKS: &str = "disable_fallbacks";

/// The body keys a call's controls are read from.
pub const BODY_KEYS: [&str; 5] = [
    TIMEOUT,
    REQUEST_TIMEOUT,
    STREAM_TIMEOUT,
    NUM_RETRIES,
    DISABLE_FALLBACKS,
];

/// The timeouts a request names.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RequestTimeouts {
    /// Its `timeout`, else its `request_timeout`.
    pub whole: Option<Duration>,
    /// Its `stream_timeout`, which only a streamed call reads.
    pub stream: Option<Duration>,
}

impl RequestTimeouts {
    /// Whether the caller chose a timeout, so a call it ran out on says nothing about the
    /// deployment (`is_caller_timeout_408`).
    pub(crate) fn is_named(self) -> bool {
        self.whole.or(self.stream).is_some()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CallControls {
    pub timeouts: RequestTimeouts,
    pub num_retries: Option<u32>,
    pub disable_fallbacks: bool,
}

impl CallControls {
    /// What the request sets. A value [`unread_header`] or [`unread_key`] names is left out.
    pub(crate) fn of(headers: &HeaderMap, body: &Map<String, Value>) -> Self {
        let body_seconds = |key: &str| body.get(key).and_then(seconds);
        Self {
            timeouts: RequestTimeouts {
                whole: header(headers, TIMEOUT_HEADER, seconds_text)
                    .or_else(|| body_seconds(TIMEOUT))
                    .or_else(|| body_seconds(REQUEST_TIMEOUT)),
                stream: header(headers, STREAM_TIMEOUT_HEADER, seconds_text)
                    .or_else(|| body_seconds(STREAM_TIMEOUT)),
            },
            num_retries: header(headers, NUM_RETRIES_HEADER, count_text)
                .or_else(|| body.get(NUM_RETRIES).and_then(count)),
            disable_fallbacks: body.get(DISABLE_FALLBACKS) == Some(&Value::Bool(true)),
        }
    }
}

/// The header whose value is no timeout or count this crate reads.
pub fn unread_header(headers: &HeaderMap) -> Option<&'static str> {
    let is_unread = |name: &str, is_read: fn(&str) -> bool| {
        headers.get_all(name).iter().count() > 1
            || headers
                .get(name)
                .is_some_and(|value| !value.to_str().is_ok_and(is_read))
    };
    [
        (
            TIMEOUT_HEADER,
            (|text| seconds_text(text).is_some()) as fn(&str) -> bool,
        ),
        (STREAM_TIMEOUT_HEADER, |text| seconds_text(text).is_some()),
        (NUM_RETRIES_HEADER, |text| count_text(text).is_some()),
    ]
    .into_iter()
    .find(|(name, is_read)| is_unread(name, *is_read))
    .map(|(name, _)| name)
}

/// The body key whose value is no timeout or count this crate reads.
pub fn unread_key(body: &Map<String, Value>) -> Option<&'static str> {
    let sent = |key: &str| body.get(key).filter(|value| !value.is_null());
    [TIMEOUT, REQUEST_TIMEOUT, STREAM_TIMEOUT]
        .into_iter()
        .find(|key| sent(key).is_some_and(|value| seconds(value).is_none()))
        .or_else(|| {
            sent(NUM_RETRIES)
                .is_some_and(|value| count(value).is_none())
                .then_some(NUM_RETRIES)
        })
}

fn header<T>(headers: &HeaderMap, name: &str, read: fn(&str) -> Option<T>) -> Option<T> {
    read(headers.get(name)?.to_str().ok()?)
}

fn duration(seconds: f64) -> Option<Duration> {
    (seconds > 0.0)
        .then(|| Duration::try_from_secs_f64(seconds).ok())
        .flatten()
}

fn seconds_text(text: &str) -> Option<Duration> {
    duration(text.trim().parse().ok()?)
}

fn count_text(text: &str) -> Option<u32> {
    text.trim().parse().ok()
}

fn seconds(value: &Value) -> Option<Duration> {
    duration(value.as_f64()?)
}

fn count(value: &Value) -> Option<u32> {
    u32::try_from(value.as_u64()?).ok()
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderName, HeaderValue};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn headers(sent: &[(&'static str, &'static str)]) -> HeaderMap {
        sent.iter()
            .map(|&(name, value)| {
                (
                    HeaderName::from_static(name),
                    HeaderValue::from_static(value),
                )
            })
            .collect()
    }

    fn fields(body: Value) -> Map<String, Value> {
        body.as_object().unwrap().clone()
    }

    fn controls(whole: Option<f64>, stream: Option<f64>, retries: Option<u32>) -> CallControls {
        CallControls {
            timeouts: RequestTimeouts {
                whole: whole.map(Duration::from_secs_f64),
                stream: stream.map(Duration::from_secs_f64),
            },
            num_retries: retries,
            disable_fallbacks: false,
        }
    }

    #[rstest]
    #[case::nothing(&[], json!({}), controls(None, None, None))]
    #[case::the_headers(
        &[(TIMEOUT_HEADER, "90"), (STREAM_TIMEOUT_HEADER, " 1.5 "), (NUM_RETRIES_HEADER, "0")],
        json!({}),
        controls(Some(90.0), Some(1.5), Some(0))
    )]
    #[case::the_body(
        &[],
        json!({"timeout": 9.5, "request_timeout": 3, "stream_timeout": 2, "num_retries": 1}),
        controls(Some(9.5), Some(2.0), Some(1))
    )]
    #[case::the_request_timeout_alone(&[], json!({"request_timeout": 3}), controls(Some(3.0), None, None))]
    #[case::a_header_over_the_body(
        &[(TIMEOUT_HEADER, "90"), (NUM_RETRIES_HEADER, "2")],
        json!({"timeout": 5, "num_retries": 4}),
        controls(Some(90.0), None, Some(2))
    )]
    #[case::nulls(&[], json!({"timeout": null, "num_retries": null}), controls(None, None, None))]
    fn a_request_sets_its_timeouts_and_retries_by_header_then_body(
        #[case] sent: &[(&'static str, &'static str)],
        #[case] body: Value,
        #[case] read: CallControls,
    ) {
        assert_eq!(CallControls::of(&headers(sent), &fields(body)), read);
    }

    #[rstest]
    #[case::on(json!(true), true)]
    #[case::text(json!("true"), false)]
    #[case::off(json!(false), false)]
    fn only_true_turns_the_fallbacks_off(#[case] value: Value, #[case] off: bool) {
        let body = fields(json!({"disable_fallbacks": value}));
        assert_eq!(
            CallControls::of(&HeaderMap::new(), &body).disable_fallbacks,
            off
        );
    }

    #[rstest]
    #[case::seconds(&[(TIMEOUT_HEADER, "1e2")], None)]
    #[case::a_word(&[(TIMEOUT_HEADER, "soon")], Some(TIMEOUT_HEADER))]
    #[case::no_time(&[(STREAM_TIMEOUT_HEADER, "0")], Some(STREAM_TIMEOUT_HEADER))]
    #[case::forever(&[(TIMEOUT_HEADER, "inf")], Some(TIMEOUT_HEADER))]
    #[case::a_negative_count(&[(NUM_RETRIES_HEADER, "-1")], Some(NUM_RETRIES_HEADER))]
    #[case::sent_twice(&[(TIMEOUT_HEADER, "1"), (TIMEOUT_HEADER, "2")], Some(TIMEOUT_HEADER))]
    fn a_header_that_is_no_timeout_or_count_is_named(
        #[case] sent: &[(&'static str, &'static str)],
        #[case] named: Option<&str>,
    ) {
        assert_eq!(unread_header(&headers(sent)), named);
    }

    #[rstest]
    #[case::numbers(json!({"timeout": 0.5, "num_retries": 3}), None)]
    #[case::timeout_as_text(json!({"timeout": "30"}), Some("timeout"))]
    #[case::no_time(json!({"stream_timeout": 0}), Some("stream_timeout"))]
    #[case::a_flag(json!({"request_timeout": true}), Some("request_timeout"))]
    #[case::a_fraction_of_a_retry(json!({"num_retries": 1.5}), Some("num_retries"))]
    fn a_body_value_that_is_no_timeout_or_count_is_named(
        #[case] body: Value,
        #[case] named: Option<&str>,
    ) {
        assert_eq!(unread_key(&fields(body)), named);
    }
}
