//! The usage parsers of the passthrough against recorded provider bytes (plan P4 Task 25,
//! E-LIVE-1). The unit fixtures are documentation shapes, "doc example, not recorded"; this case
//! reads recordings made against the real providers and requires every one of the fourteen
//! handlers to read its own recording. Without `LITELLM_TEST_PASSTHROUGH_RECORDINGS` the case is
//! skipped and recorded in `skipped.tsv`; the acceptance row stays "implementing" until it runs.
//!
//! Layout: `<dir>/<handler name>/<case>.json`, each file one exchange:
//! `{"method","path","query","request_headers":{},"request_body","status","response_body"}`, or
//! `"stream_frames": [...]` in place of `response_body` for a stream.

use std::path::Path;

use litellm_domain::passthrough::route::HttpMethod;
use litellm_domain::passthrough::usage::{Exchange, Handler, ParseResult, parser};
use litellm_test_suite::live;
use serde_json::Value;

const TEST: &str = "e2e::p4_passthrough_usage_live::recorded_exchanges_parse_for_every_handler";
const VAR: &str = "LITELLM_TEST_PASSTHROUGH_RECORDINGS";

fn text<'a>(recording: &'a Value, key: &str) -> &'a str {
    recording
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
}

fn check(handler: Handler, file: &Path) -> Result<(), String> {
    let raw = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let recording: Value =
        serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", file.display()))?;
    let method: HttpMethod = text(&recording, "method")
        .parse()
        .map_err(|_| format!("{}: method", file.display()))?;
    let headers: Vec<(String, String)> = recording
        .get("request_headers")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_owned())))
        .collect();
    let query = recording.get("query").and_then(Value::as_str);
    let ex = Exchange {
        method,
        path: text(&recording, "path"),
        query,
        request_headers: &headers,
        request_body: text(&recording, "request_body").as_bytes(),
        request_truncated: false,
        status: recording
            .get("status")
            .and_then(Value::as_u64)
            .map_or(200, |s| u16::try_from(s).unwrap_or(200)),
    };
    let parser = parser(handler);
    if !parser.applies(&ex) {
        return Err(format!(
            "{}: the parser does not apply to the recorded exchange",
            file.display()
        ));
    }
    let result = match recording.get("stream_frames").and_then(Value::as_array) {
        Some(frames) => {
            let frames: Vec<&[u8]> = frames
                .iter()
                .filter_map(Value::as_str)
                .map(str::as_bytes)
                .collect();
            parser.aggregate_stream(&ex, &frames)
        }
        None => parser.parse(&ex, text(&recording, "response_body").as_bytes()),
    };
    match result {
        ParseResult::Authoritative(_) | ParseResult::Derived(_) => Ok(()),
        ParseResult::Unparseable(reason) => {
            Err(format!("{}: unparsed ({})", file.display(), reason.name()))
        }
    }
}

#[test]
fn recorded_exchanges_parse_for_every_handler() {
    let Some(env) = live::require(TEST, &[VAR]).unwrap() else {
        return;
    };
    let dir = std::path::PathBuf::from(&env[VAR]);
    let mut failures: Vec<String> = Vec::new();
    for handler in Handler::ALL {
        let files: Vec<_> = std::fs::read_dir(dir.join(handler.name()))
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|e| e == "json"))
            .collect();
        if files.is_empty() {
            failures.push(format!("{}: no recording", handler.name()));
        }
        failures.extend(files.iter().filter_map(|file| check(handler, file).err()));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
