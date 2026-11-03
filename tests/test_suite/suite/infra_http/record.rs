use std::path::Path;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_infra_http::record::{
    AttemptTag, ExchangeRecord, ExchangeRecorder, REDACTED, RecordConfig, decode_frames,
};
use litellm_test_suite::dist_dir;
use litellm_test_suite::http_fixture::{CHUNK_COUNT, HttpFixture, chunk};
use litellm_test_suite::replay::{loopback_client, record_call};
use ulid::Ulid;

const BEARER: &str = "bearer-secret-aaa111";
const API_KEY: &str = "api-key-secret-bbb222";
const GOOG_KEY: &str = "goog-key-secret-ccc333";
const QUERY_KEY: &str = "query-key-secret-ddd444";

fn tag() -> AttemptTag {
    AttemptTag {
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        deployment: DeploymentId::new(Ulid::new()),
    }
}

fn exchange_path(dir: &Path, tag: &AttemptTag, ext: &str) -> std::path::PathBuf {
    dir.join(format!(
        "exchange-{}-{}.{ext}",
        tag.request_id, tag.attempt_index
    ))
}

#[tokio::test]
async fn auth_headers_redacted_at_capture() {
    let dir = dist_dir("record_auth_redacted").unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let tag = tag();
    let req = http::Request::get(format!(
        "http://127.0.0.1:{}/?key={QUERY_KEY}&model=m1",
        fixture.port()
    ))
    .header("authorization", format!("Bearer {BEARER}"))
    .header("x-api-key", API_KEY)
    .header("api-key", API_KEY)
    .header("x-goog-api-key", GOOG_KEY)
    .header("x-custom", "kept")
    .body(Bytes::new())
    .unwrap();
    let (status, _) = record_call(&loopback_client().unwrap(), &recorder, tag.clone(), req)
        .await
        .unwrap();
    assert_eq!(status, 200);

    let text = std::fs::read_to_string(exchange_path(&dir, &tag, "json")).unwrap();
    for secret in [BEARER, API_KEY, GOOG_KEY, QUERY_KEY] {
        assert!(!text.contains(secret), "a secret reached the recording");
    }
    let record: ExchangeRecord = serde_json::from_str(&text).unwrap();
    let header = |name: &str| {
        record
            .request
            .headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    for name in ["authorization", "x-api-key", "api-key", "x-goog-api-key"] {
        assert_eq!(header(name), Some(REDACTED), "{name}");
    }
    assert_eq!(header("x-custom"), Some("kept"));
    assert_eq!(
        record.request.query,
        vec![
            ("key".to_owned(), REDACTED.to_owned()),
            ("model".to_owned(), "m1".to_owned())
        ]
    );
    assert_eq!(record.request.path, "/");
    assert_eq!(record.response.unwrap().status, 200);
}

#[tokio::test]
async fn frames_recorded_with_offsets() {
    let dir = dist_dir("record_frames_offsets").unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let tag = tag();
    let req = http::Request::get(format!("http://127.0.0.1:{}/chunks", fixture.port()))
        .body(Bytes::new())
        .unwrap();
    let response = loopback_client()
        .unwrap()
        .send_recorded(req, recorder.attach(tag.clone()))
        .await
        .unwrap();
    let mut body = Box::pin(response.into_stream());
    for i in 0..CHUNK_COUNT {
        fixture.release_chunks(1);
        let got = tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(got, chunk(i));
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert!(body.next().await.is_none());

    let frames =
        decode_frames(&std::fs::read(exchange_path(&dir, &tag, "frames")).unwrap()).unwrap();
    assert_eq!(frames.len(), CHUNK_COUNT);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.bytes, chunk(i));
    }
    assert!(frames.windows(2).all(|w| w[0].offset_us < w[1].offset_us));
    let span = frames[CHUNK_COUNT - 1].offset_us - frames[0].offset_us;
    assert!(span >= 100_000, "offsets span only {span} us");
}
