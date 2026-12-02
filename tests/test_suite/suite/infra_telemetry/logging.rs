use std::io::Write;
use std::sync::{Arc, Mutex};

use litellm_infra_telemetry::{LogConfig, LogHandle, TelemetryError, build_subscriber};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use tracing::{debug, info, info_span};

#[derive(Clone, Default)]
struct Buf(Arc<Mutex<Vec<u8>>>);

impl Write for Buf {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buf {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
    fn lines(&self) -> Vec<Value> {
        self.text()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

fn capture(level: &str, run: impl FnOnce(&LogHandle)) -> Buf {
    let buf = Buf::default();
    let writer = buf.clone();
    let (subscriber, handle) = build_subscriber(
        &LogConfig {
            level: level.to_owned(),
        },
        move || writer.clone(),
    )
    .unwrap();
    let guard = litellm_test_suite::spans::set_thread_default(subscriber);
    run(&handle);
    drop(guard);
    buf
}

#[test]
fn json_lines_have_timestamp_level_target_message_and_fields() {
    let buf = capture("info", |_| {
        let _span = info_span!("request", request_id = "r-1").entered();
        info!(model = "gpt-4o", attempt = 2, ok = true, "call finished");
    });
    let lines = buf.lines();
    assert_eq!(lines.len(), 1);
    let line = &lines[0];
    let ts = line["timestamp"].as_str().unwrap();
    assert!(ts.ends_with('Z'), "{ts}");
    ts.parse::<jiff::Timestamp>().unwrap();
    assert_eq!(line["level"], "INFO");
    assert!(line["target"].as_str().unwrap().contains("infra_telemetry"));
    assert_eq!(line["message"], "call finished");
    assert_eq!(line["fields"]["model"], "gpt-4o");
    assert_eq!(line["fields"]["attempt"], 2);
    assert_eq!(line["fields"]["ok"], true);
    assert_eq!(line["span"]["name"], "request");
    assert_eq!(line["span"]["fields"]["request_id"], "r-1");
}

#[test]
fn secret_value_fields_are_redacted() {
    let buf = capture("info", |_| {
        info!(key = ?SecretValue::new("sk-live-abc123def456ghi789"), "loaded");
    });
    let text = buf.text();
    assert!(!text.contains("sk-live"), "{text}");
    assert!(!text.contains("abc123def456"), "{text}");
}

#[test]
fn sensitive_keys_and_bearer_tokens_are_redacted() {
    let buf = capture("info", |_| {
        let _span = info_span!("upstream", api_key = "span-secret-value-1").entered();
        info!(
            authorization = "Bearer sk-abcdefghijklmnopqrstuvwxyz",
            x_api_key = "plain-looking-value",
            password = 123456,
            upstream = "https://user:hunter2pass@host.example/v1",
            "api_key=sk-abcdefghijklmnopqrstuvwxyz failed"
        );
        info!(detail = ?"Authorization: Bearer abcdefghijklmnop", "debug field");
    });
    let text = buf.text();
    for leaked in [
        "sk-abcdefghij",
        "plain-looking-value",
        "123456",
        "hunter2pass",
        "span-secret-value",
        "Bearer abcdefghijklmnop",
    ] {
        assert!(!text.contains(leaked), "{leaked} leaked in {text}");
    }
    let lines = buf.lines();
    assert_eq!(lines[0]["fields"]["authorization"], "REDACTED");
    assert_eq!(lines[0]["fields"]["password"], "REDACTED");
    assert!(lines[0]["message"].as_str().unwrap().contains("REDACTED"));
}

#[test]
fn token_count_fields_are_kept() {
    let buf = capture("info", |_| {
        info!(
            prompt_tokens = 123,
            completion_tokens = 45u64,
            session_tokens = 7,
            "usage"
        );
    });
    let line = &buf.lines()[0];
    assert_eq!(line["fields"]["prompt_tokens"], 123);
    assert_eq!(line["fields"]["completion_tokens"], 45);
    assert_eq!(line["fields"]["session_tokens"], "REDACTED");
}

#[test]
fn level_reload_takes_effect() {
    let buf = capture("info", |handle| {
        debug!("before reload");
        handle.set_level("debug").unwrap();
        debug!("after reload");
    });
    let lines = buf.lines();
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["message"], "after reload");
}

#[test]
fn invalid_directive_is_rejected_without_changing_the_level() {
    let buf = capture("info", |handle| {
        assert!(matches!(
            handle.set_level("info,[bad"),
            Err(TelemetryError::Filter(_))
        ));
        debug!("still filtered");
        info!("kept");
    });
    assert_eq!(buf.lines().len(), 1);
}

#[test]
fn a_session_id_logged_by_the_transport_library_is_never_written_whole() {
    const SID: &str = "0b9d6c2e-6f0a-4f43-9d7e-3c1f8a5e7b21";
    let buf = capture("info", |_| {
        let _span = info_span!(target: "rmcp::transport::streamable_http_server::session::local", "streamable_http_session", id = SID).entered();
        info!(target: "rmcp::transport::streamable_http_server::session::local", session_id = ?SID, "create new session");
        info!(target: "rmcp::transport::streamable_http_server::tower", "Failed to close session {SID}: gone");
        info!(request_id = SID, "a request id of the gateway itself");
    });
    let text = buf.text();
    let lines = buf.lines();
    assert_eq!(lines.len(), 3);
    assert!(
        !lines[..2].iter().any(|line| line.to_string().contains(SID)),
        "{text}"
    );
    assert_eq!(lines[0]["fields"]["session_id"], "\"REDACTED\"");
    assert_eq!(lines[0]["span"]["fields"]["id"], "REDACTED");
    assert_eq!(
        lines[1]["message"],
        "Failed to close session REDACTED: gone"
    );
    assert_eq!(lines[2]["fields"]["request_id"], SID);
}
