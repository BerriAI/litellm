use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ::xtask::replay::{ImportArgs, import};
use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_infra_http::record::{AttemptTag, ExchangeRecorder, RecordConfig};
use litellm_test_suite::dist_dir;
use litellm_test_suite::faults::Fault;
use litellm_test_suite::http_fixture::{CHUNK_COUNT, HttpFixture, chunk};
use litellm_test_suite::replay::{
    Expect, Observed, ObservedError, ObservedSettlement, ReplayUpstream, Sample, StreamEvent,
    compare, loopback_client, record_call,
};
use serde_json::json;
use ulid::Ulid;

const RECORDED_BODY: &str = r#"{"b": 1, "a": [1, 2]}"#;

fn tag() -> AttemptTag {
    AttemptTag {
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        deployment: DeploymentId::new(Ulid::new()),
    }
}

/// Records `req` against the fixture, imports the batch into the sample layout and adds the
/// client request and expectation files.
async fn record_sample(case: &str, req: http::Request<Bytes>) -> Sample {
    let batch = dist_dir(&format!("{case}_batch")).unwrap();
    let out = dist_dir(&format!("{case}_out")).unwrap();
    let tag = tag();
    let request_id = tag.request_id.to_string();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: batch.clone() });
    record_call(&loopback_client().unwrap(), &recorder, tag, req)
        .await
        .unwrap();
    import(&ImportArgs {
        batch,
        provider: "fixture".to_owned(),
        family: "echo".to_owned(),
        mode: "non_stream".to_owned(),
        out: out.clone(),
    })
    .unwrap();
    let dir: PathBuf = out.join("fixture/echo/non_stream").join(request_id);
    std::fs::write(dir.join("request.json"), r#"{"client":"request"}"#).unwrap();
    std::fs::write(dir.join("expect.toml"), "status = 200\n").unwrap();
    Sample::load(&dir).unwrap()
}

fn echo_request(port: u16, body: &'static str) -> http::Request<Bytes> {
    http::Request::post(format!("http://127.0.0.1:{port}/echo"))
        .body(Bytes::from(body))
        .unwrap()
}

async fn send(base_url: &str, body: &'static str) -> (u16, Bytes) {
    let req = http::Request::post(format!("{base_url}/echo"))
        .body(Bytes::from(body))
        .unwrap();
    let response = loopback_client().unwrap().send(req).await.unwrap();
    let status = response.status.as_u16();
    (status, response.bytes_limited(1 << 20).await.unwrap())
}

#[tokio::test]
async fn unmatched_outbound_fails() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample(
        "replay_unmatched",
        echo_request(fixture.port(), RECORDED_BODY),
    )
    .await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    assert_eq!(send(&upstream.base_url, RECORDED_BODY).await.0, 200);
    let (status, _) = send(&upstream.base_url, r#"{"b": 2}"#).await;
    assert_eq!(status, 501);

    let failure = upstream.finish().unwrap_err();
    assert_eq!(failure.unmatched, vec!["POST /echo".to_owned()]);
    assert!(failure.unused.is_empty());
}

#[tokio::test]
async fn unused_exchange_fails() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample("replay_unused", echo_request(fixture.port(), RECORDED_BODY)).await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    let failure = upstream.finish().unwrap_err();
    assert!(failure.unmatched.is_empty());
    assert_eq!(failure.unused, vec!["attempt 0 POST /echo".to_owned()]);
}

#[tokio::test]
async fn matching_ignores_json_key_order_and_whitespace_and_serves_recorded_bytes() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample(
        "replay_canonical",
        echo_request(fixture.port(), RECORDED_BODY),
    )
    .await;
    let recorded: Vec<u8> = sample.exchanges[0]
        .frames
        .iter()
        .flat_map(|f| f.bytes.to_vec())
        .collect();
    assert_eq!(recorded, RECORDED_BODY.as_bytes());
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    let (status, body) = send(&upstream.base_url, r#"{"a":[1,2],"b":1}"#).await;
    assert_eq!(status, 200);
    assert_eq!(body.as_ref(), recorded.as_slice());
    let (again, _) = send(&upstream.base_url, r#"{"a":[1,2],"b":1}"#).await;
    assert_eq!(again, 501, "one recorded exchange serves one request");
    assert_eq!(upstream.finish().unwrap_err().unmatched.len(), 1);
}

#[tokio::test]
async fn recorded_stream_frames_replay_in_order() {
    let fixture = HttpFixture::start(None).await.unwrap();
    fixture.release_chunks(CHUNK_COUNT);
    let req = http::Request::get(format!("http://127.0.0.1:{}/chunks", fixture.port()))
        .body(Bytes::new())
        .unwrap();
    let sample = record_sample("replay_stream", req).await;
    let recorded: Vec<u8> = sample.exchanges[0]
        .frames
        .iter()
        .flat_map(|f| f.bytes.to_vec())
        .collect();
    let expected: Vec<u8> = (0..CHUNK_COUNT).flat_map(|i| chunk(i).to_vec()).collect();
    assert_eq!(recorded, expected);
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    let req = http::Request::get(format!("{}/chunks", upstream.base_url))
        .body(Bytes::new())
        .unwrap();
    let response = loopback_client().unwrap().send(req).await.unwrap();
    let mut got = Vec::new();
    let mut chunks = Box::pin(response.into_stream());
    while let Some(piece) = chunks.next().await {
        got.extend_from_slice(&piece.unwrap());
    }
    let expected: Vec<u8> = (0..CHUNK_COUNT).flat_map(|i| chunk(i).to_vec()).collect();
    assert_eq!(got, expected);
    upstream.finish().unwrap();
}

#[tokio::test]
async fn replay_serves_through_a_fault_proxy() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample(
        "replay_via_proxy",
        echo_request(fixture.port(), RECORDED_BODY),
    )
    .await;
    let upstream = ReplayUpstream::start_with_fault(&sample, Fault::Passthrough)
        .await
        .unwrap();
    assert_eq!(send(&upstream.base_url, RECORDED_BODY).await.0, 200);
    upstream.finish().unwrap();
}

fn expect(toml_text: &str) -> Expect {
    toml::from_str(toml_text).unwrap()
}

#[test]
fn compare_accepts_volatile_differences_only() {
    let wanted = json!({
        "id": "resp_a", "created": 100, "system_fingerprint": "fp_a",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "output": [{"id": "out_a", "type": "message"}],
        "error": {"message": "one", "type": "t"},
    });
    let got = json!({
        "id": "resp_b", "created": 999, "system_fingerprint": "fp_b",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "output": [{"id": "out_b", "type": "message"}],
        "error": {"message": "two", "type": "t"},
    });
    let expect = Expect {
        body: Some(wanted),
        ..expect("status = 200")
    };
    let observed = Observed {
        status: 200,
        body: Some(got),
        ..Observed::default()
    };
    assert_eq!(compare(&expect, &observed), vec![]);
}

#[test]
fn compare_reports_a_changed_value_a_missing_path_and_a_status() {
    let expect = Expect {
        body: Some(json!({"model": "m1", "choices": [{"text": "a"}], "extra": 1})),
        ..expect("status = 200")
    };
    let observed = Observed {
        status: 500,
        body: Some(json!({"model": "m2", "choices": [{"text": "a"}, {"text": "b"}]})),
        ..Observed::default()
    };
    let found = compare(&expect, &observed);
    let fields: Vec<&str> = found.iter().map(|m| m.field).collect();
    assert_eq!(fields, vec!["F3", "F5", "F5", "F5"]);
}

#[test]
fn compare_checks_usage_cost_settlement_and_error() {
    let expect = expect(
        r#"
status = 429
cost = "0.0100"
price_version = "pv1"
[usage]
input = 10
output = 5
[error]
error_type = "rate_limit"
code = "slow_down"
[settlement]
basis = "ProvenZero"
"#,
    );
    let ok = Observed {
        status: 429,
        usage: Some(
            [
                ("input".to_owned(), json!(10)),
                ("output".to_owned(), json!(5)),
            ]
            .into(),
        ),
        cost: Some("0.01".parse().unwrap()),
        price_version: Some("pv1".to_owned()),
        error: Some(ObservedError {
            error_type: "rate_limit".to_owned(),
            code: Some("slow_down".to_owned()),
        }),
        settlement: Some(ObservedSettlement {
            basis: "ProvenZero".to_owned(),
            evidence: None,
        }),
        headers: [("retry-after".to_owned(), "3".to_owned())].into(),
        ..Observed::default()
    };
    assert_eq!(compare(&expect, &ok), vec![]);

    let bad = Observed {
        usage: Some(
            [
                ("input".to_owned(), json!(11)),
                ("output".to_owned(), json!(5)),
            ]
            .into(),
        ),
        cost: Some("0.02".parse().unwrap()),
        settlement: Some(ObservedSettlement {
            basis: "ContractEstimated".to_owned(),
            evidence: None,
        }),
        headers: [("retry-after".to_owned(), "soon".to_owned())].into(),
        ..ok.clone()
    };
    let fields: Vec<&str> = compare(&expect, &bad).iter().map(|m| m.field).collect();
    assert_eq!(fields, vec!["F6", "F7", "F8", "F10"]);
}

fn event(kind: &str, index: Option<u64>, delta: Option<&str>) -> StreamEvent {
    StreamEvent {
        kind: kind.to_owned(),
        index,
        delta: delta.map(str::to_owned),
        sequence_number: None,
    }
}

#[test]
fn compare_collapses_deltas_and_requires_one_final_terminal_event() {
    let expect = expect(
        r#"
status = 200
[stream]
events = ["message_start", "content_block_delta+", "message_stop"]
content = ["Hello"]
terminal = "message_stop"
"#,
    );
    let events = vec![
        event("message_start", None, None),
        event("content_block_delta", Some(0), Some("Hel")),
        event("content_block_delta", Some(0), Some("lo")),
        event("message_stop", None, None),
    ];
    let observed = Observed {
        status: 200,
        events: events.clone(),
        ..Observed::default()
    };
    assert_eq!(compare(&expect, &observed), vec![]);

    let mut trailing = events;
    trailing.push(event("message_start", None, None));
    let observed = Observed {
        status: 200,
        events: trailing,
        ..Observed::default()
    };
    assert!(compare(&expect, &observed).iter().all(|m| m.field == "F9"));
    assert!(!compare(&expect, &observed).is_empty());
}

async fn send_with(
    base_url: &str,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: &'static str,
) -> u16 {
    let mut req = http::Request::builder()
        .method(method)
        .uri(format!("{base_url}{path}"));
    if let Some(content_type) = content_type {
        req = req.header("content-type", content_type);
    }
    let response = loopback_client()
        .unwrap()
        .send(req.body(Bytes::from(body)).unwrap())
        .await
        .unwrap();
    response.status.as_u16()
}

#[tokio::test]
async fn method_and_path_are_part_of_the_match() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample(
        "replay_method_path",
        echo_request(fixture.port(), RECORDED_BODY),
    )
    .await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    assert_eq!(
        send_with(&upstream.base_url, "PUT", "/echo", None, RECORDED_BODY).await,
        501
    );
    assert_eq!(
        send_with(&upstream.base_url, "POST", "/other", None, RECORDED_BODY).await,
        501
    );
    assert_eq!(
        send_with(&upstream.base_url, "POST", "/echo", None, RECORDED_BODY).await,
        200
    );
    let failure = upstream.finish().unwrap_err();
    assert_eq!(
        failure.unmatched,
        vec!["PUT /echo".to_owned(), "POST /other".to_owned()]
    );
    assert!(failure.unused.is_empty());
}

#[tokio::test]
async fn replay_applies_the_capture_redaction_to_the_incoming_body() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let form = "application/x-www-form-urlencoded";
    let req = http::Request::post(format!("http://127.0.0.1:{}/echo", fixture.port()))
        .header("content-type", form)
        .body(Bytes::from(
            "grant_type=refresh&client_secret=secret-one-aaa111&scope=a",
        ))
        .unwrap();
    let sample = record_sample("replay_form_redaction", req).await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    let status = send_with(
        &upstream.base_url,
        "POST",
        "/echo",
        Some(form),
        "grant_type=refresh&client_secret=secret-two-bbb222&scope=a",
    )
    .await;
    assert_eq!(status, 200);
    upstream.finish().unwrap();
}

#[tokio::test]
async fn dropping_an_unfinished_replay_fails_the_test() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample(
        "replay_unfinished",
        echo_request(fixture.port(), RECORDED_BODY),
    )
    .await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(upstream)));
    assert!(dropped.is_err());
}

#[tokio::test]
async fn recorded_gaps_are_compressed_but_order_is_kept() {
    let fixture = Arc::new(HttpFixture::start(None).await.unwrap());
    let gate = Arc::clone(&fixture);
    let release = tokio::spawn(async move {
        for _ in 0..CHUNK_COUNT {
            gate.release_chunks(1);
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    });
    let req = http::Request::get(format!("http://127.0.0.1:{}/chunks", fixture.port()))
        .body(Bytes::new())
        .unwrap();
    let sample = record_sample("replay_gaps", req).await;
    release.await.unwrap();
    let frames = &sample.exchanges[0].frames;
    let recorded_span = frames.last().unwrap().offset_us - frames.first().unwrap().offset_us;
    assert!(recorded_span >= 600_000, "recorded span {recorded_span} us");
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    let started = Instant::now();
    let req = http::Request::get(format!("{}/chunks", upstream.base_url))
        .body(Bytes::new())
        .unwrap();
    let response = loopback_client().unwrap().send(req).await.unwrap();
    let body = response.bytes_limited(1 << 20).await.unwrap();
    let expected: Vec<u8> = (0..CHUNK_COUNT).flat_map(|i| chunk(i).to_vec()).collect();
    assert_eq!(body.as_ref(), expected.as_slice());
    assert!(started.elapsed() < Duration::from_micros(recorded_span));
    upstream.finish().unwrap();
}

#[tokio::test]
async fn abandoning_a_replay_after_an_error_does_not_panic() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let sample = record_sample(
        "replay_abandoned",
        echo_request(fixture.port(), RECORDED_BODY),
    )
    .await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| upstream.abandon()));
    assert!(dropped.is_ok());
}

#[tokio::test]
async fn replay_matches_multipart_bodies_through_the_capture_redaction() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let content_type = "multipart/form-data; boundary=BOUND";
    let multipart = |secret: &str| {
        format!(
            "--BOUND\r\nContent-Disposition: form-data; name=\"client_secret\"\r\n\
             Content-Type: text/plain\r\n\r\n{secret}\r\n\
             --BOUND\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nfine-tune\r\n\
             --BOUND--\r\n"
        )
    };
    let req = http::Request::post(format!("http://127.0.0.1:{}/echo", fixture.port()))
        .header("content-type", content_type)
        .body(Bytes::from(multipart("recorded-secret-aaa111")))
        .unwrap();
    let sample = record_sample("replay_multipart_redaction", req).await;
    let upstream = ReplayUpstream::start(&sample).await.unwrap();

    let different_secret = multipart("incoming-secret-bbb222").leak();
    let status = send_with(
        &upstream.base_url,
        "POST",
        "/echo",
        Some(content_type),
        different_secret,
    )
    .await;
    assert_eq!(status, 200);
    upstream.finish().unwrap();

    let other_field = multipart("x").replace("fine-tune", "changed").leak();
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let status = send_with(
        &upstream.base_url,
        "POST",
        "/echo",
        Some(content_type),
        other_field,
    )
    .await;
    assert_ne!(status, 200);
    upstream.abandon();
}
