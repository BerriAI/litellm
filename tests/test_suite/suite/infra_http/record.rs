use std::path::Path;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_infra_http::record::{
    AttemptTag, BodyEncoding, ExchangeRecord, ExchangeRecorder, REDACTED, RecordConfig,
    decode_frames,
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
        "exchange-{}-{}-000000.{ext}",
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

fn exchange_path_at(dir: &Path, tag: &AttemptTag, sequence: u32, ext: &str) -> std::path::PathBuf {
    dir.join(format!(
        "exchange-{}-{}-{sequence:06}.{ext}",
        tag.request_id, tag.attempt_index
    ))
}

async fn record_poll(
    fixture: &HttpFixture,
    recorder: &ExchangeRecorder,
    tag: &AttemptTag,
    query: &str,
) {
    let req = http::Request::get(format!("http://127.0.0.1:{}/{query}", fixture.port()))
        .body(Bytes::new())
        .unwrap();
    let (status, _) = record_call(&loopback_client().unwrap(), recorder, tag.clone(), req)
        .await
        .unwrap();
    assert_eq!(status, 200);
}

#[tokio::test]
async fn repeated_sends_of_one_attempt_keep_every_exchange_in_send_order() {
    let dir = dist_dir("record_polls_ordered").unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let tag = tag();
    for poll in 0..3 {
        record_poll(&fixture, &recorder, &tag, &format!("?model=poll{poll}")).await;
    }

    for poll in 0..3u32 {
        let text = std::fs::read_to_string(exchange_path_at(&dir, &tag, poll, "json")).unwrap();
        let record: ExchangeRecord = serde_json::from_str(&text).unwrap();
        assert_eq!(record.sequence, poll);
        assert_eq!(
            record.request.query,
            [("model".to_owned(), format!("poll{poll}"))]
        );
        assert!(exchange_path_at(&dir, &tag, poll, "frames").exists());
    }
    assert!(!exchange_path_at(&dir, &tag, 3, "json").exists());
}

#[tokio::test]
async fn an_exchange_already_on_disk_is_never_overwritten() {
    let dir = dist_dir("record_existing_kept").unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let tag = tag();
    let earlier = exchange_path_at(&dir, &tag, 0, "json");
    std::fs::write(&earlier, "earlier run").unwrap();
    record_poll(&fixture, &recorder, &tag, "").await;

    assert_eq!(std::fs::read_to_string(&earlier).unwrap(), "earlier run");
    let record: ExchangeRecord =
        serde_json::from_slice(&std::fs::read(exchange_path_at(&dir, &tag, 1, "json")).unwrap())
            .unwrap();
    assert_eq!(record.sequence, 1);
}

const SENSITIVE_REQUEST_HEADERS: [&str; 12] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "x-amz-security-token",
    "x-auth-token",
    "ocp-apim-subscription-key",
    "openai-organization",
    "openai-project",
    "anthropic-organization-id",
];

async fn record_get(path_and_query: &str, headers: &[(&str, &str)]) -> (String, ExchangeRecord) {
    let dir = dist_dir(&format!(
        "record_get_{}",
        Ulid::new().to_string().to_lowercase()
    ))
    .unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let tag = tag();
    let mut req = http::Request::get(format!(
        "http://127.0.0.1:{}{path_and_query}",
        fixture.port()
    ));
    for (name, value) in headers {
        req = req.header(*name, *value);
    }
    record_call(
        &loopback_client().unwrap(),
        &recorder,
        tag.clone(),
        req.body(Bytes::new()).unwrap(),
    )
    .await
    .unwrap();
    let text = std::fs::read_to_string(exchange_path(&dir, &tag, "json")).unwrap();
    let record = serde_json::from_str(&text).unwrap();
    (text, record)
}

#[tokio::test]
async fn every_sensitive_request_header_is_redacted() {
    let headers: Vec<(&str, String)> = SENSITIVE_REQUEST_HEADERS
        .iter()
        .map(|name| (*name, format!("secret-for-{name}-zz9")))
        .collect();
    let borrowed: Vec<(&str, &str)> = headers.iter().map(|(n, v)| (*n, v.as_str())).collect();
    let (text, record) = record_get("/", &borrowed).await;
    for (name, value) in &headers {
        assert!(!text.contains(value.as_str()), "{name} leaked");
        let stored = record.request.headers.iter().find(|(n, _)| n == name);
        assert_eq!(stored.map(|(_, v)| v.as_str()), Some(REDACTED), "{name}");
    }
}

#[tokio::test]
async fn sensitive_response_headers_are_redacted() {
    let (text, record) = record_get("/set-cookie", &[]).await;
    assert!(!text.contains("resp-secret-eee555"));
    assert!(!text.contains("resp-org-secret-fff666"));
    let headers = record.response.unwrap().headers;
    for name in ["set-cookie", "anthropic-organization-id"] {
        let stored = headers.iter().find(|(n, _)| n == name);
        assert_eq!(stored.map(|(_, v)| v.as_str()), Some(REDACTED), "{name}");
    }
}

#[tokio::test]
async fn query_names_are_redacted_case_insensitively() {
    let (text, record) =
        record_get("/?KEY=upper-secret-1&Api_Key=mixed-secret-2&Model=v", &[]).await;
    assert!(!text.contains("upper-secret-1") && !text.contains("mixed-secret-2"));
    assert_eq!(
        record.request.query,
        vec![
            ("KEY".to_owned(), REDACTED.to_owned()),
            ("Api_Key".to_owned(), REDACTED.to_owned()),
            ("Model".to_owned(), "v".to_owned()),
        ]
    );
}

async fn record_post(content_type: &str, body: Vec<u8>) -> (String, ExchangeRecord) {
    let dir = dist_dir(&format!(
        "record_post_{}",
        Ulid::new().to_string().to_lowercase()
    ))
    .unwrap();
    let fixture = HttpFixture::start(None).await.unwrap();
    let recorder = ExchangeRecorder::new(RecordConfig { dir: dir.clone() });
    let tag = tag();
    let req = http::Request::post(format!("http://127.0.0.1:{}/echo", fixture.port()))
        .header("content-type", content_type)
        .body(Bytes::from(body))
        .unwrap();
    record_call(&loopback_client().unwrap(), &recorder, tag.clone(), req)
        .await
        .unwrap();
    let text = std::fs::read_to_string(exchange_path(&dir, &tag, "json")).unwrap();
    let record = serde_json::from_str(&text).unwrap();
    (text, record)
}

#[tokio::test]
async fn form_credentials_are_redacted_by_field_name() {
    let body = "grant_type=refresh_token&client_secret=form-secret-a1&refresh_token=form-secret-b2\
                &assertion=form-secret-c3&password=form-secret-d4&scope=read"
        .as_bytes()
        .to_vec();
    let (text, record) = record_post("application/x-www-form-urlencoded", body).await;
    for secret in [
        "form-secret-a1",
        "form-secret-b2",
        "form-secret-c3",
        "form-secret-d4",
    ] {
        assert!(!text.contains(secret), "{secret} leaked");
    }
    let stored = record.request.body.content.as_str().unwrap().to_owned();
    assert!(stored.contains("grant_type=refresh_token") && stored.contains("scope=read"));
    assert!(stored.contains("client_secret=%3Credacted%3E"));
}

#[tokio::test]
async fn multipart_text_parts_are_redacted_and_file_parts_kept() {
    let body = "--BOUND\r\nContent-Disposition: form-data; name=\"client_secret\"\r\n\r\nmulti-secret-z9\r\n\
                --BOUND\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nfine-tune\r\n\
                --BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\n\r\nFILEBYTES\r\n\
                --BOUND--\r\n"
        .as_bytes()
        .to_vec();
    let (text, record) = record_post("multipart/form-data; boundary=BOUND", body).await;
    assert!(!text.contains("multi-secret-z9"));
    let stored = record.request.body.content.as_str().unwrap().to_owned();
    assert!(stored.contains("fine-tune") && stored.contains("FILEBYTES"));
    assert!(stored.contains(&format!("name=\"client_secret\"\r\n\r\n{REDACTED}\r\n")));
    assert!(stored.ends_with("--BOUND--\r\n"));
}

fn disposition_part(headers: &str, content: &[u8]) -> Vec<u8> {
    let mut part = format!("--BOUND\r\n{headers}\r\n\r\n").into_bytes();
    part.extend_from_slice(content);
    part.extend_from_slice(b"\r\n");
    part
}

async fn record_multipart(parts: Vec<Vec<u8>>) -> (String, Vec<u8>) {
    let mut body: Vec<u8> = parts.concat();
    body.extend_from_slice(b"--BOUND--\r\n");
    let (_, record) = record_post("multipart/form-data; boundary=BOUND", body).await;
    let stored = match record.request.body.encoding {
        BodyEncoding::Hex => hex::decode(record.request.body.content.as_str().unwrap()).unwrap(),
        _ => record
            .request
            .body
            .content
            .as_str()
            .unwrap()
            .as_bytes()
            .to_vec(),
    };
    (String::from_utf8_lossy(&stored).into_owned(), stored)
}

#[rstest::rstest]
#[case::trailing_header(
    "Content-Disposition: form-data; name=\"client_secret\"\r\nContent-Type: text/plain"
)]
#[case::upper_case_param("Content-Disposition: form-data; NAME=\"client_secret\"")]
#[case::upper_case_header("CONTENT-DISPOSITION: form-data; Name=\"Client_Secret\"")]
#[case::extended_name("Content-Disposition: form-data; name*=UTF-8''client%5Fsecret")]
#[case::semicolon_in_quotes("Content-Disposition: form-data; x=\"a;b\"; name=\"password\"")]
#[case::unquoted("Content-Disposition: form-data; name=refresh_token")]
#[case::name_unresolved("Content-Disposition: form-data")]
#[case::no_disposition("Content-Type: text/plain")]
#[case::duplicate_name("Content-Disposition: form-data; name=\"purpose\"; name=\"assertion\"")]
#[case::folded("Content-Disposition: form-data;\r\n name=\"password\"")]
#[tokio::test]
async fn multipart_name_forms_cannot_hide_a_credential(#[case] headers: &str) {
    let (text, _) = record_multipart(vec![disposition_part(headers, b"mp-secret-q7")]).await;
    assert!(!text.contains("mp-secret-q7"), "leaked with {headers:?}");
}

#[tokio::test]
async fn multipart_quoted_semicolon_name_stays_a_plain_field() {
    let part = disposition_part(
        "Content-Disposition: form-data; name=\"a;client_secret\"",
        b"plain-value",
    );
    let (text, _) = record_multipart(vec![part]).await;
    assert!(text.contains("plain-value"));
}

#[tokio::test]
async fn multipart_non_utf8_parts_are_handled_byte_exactly() {
    let binary: &[u8] = &[0xff, 0xfe, 0x00, 0x80, b'z'];
    let secret = disposition_part(
        "Content-Disposition: form-data; name=\"client_secret\"",
        &[0xff, 0xfe, b's', b'e', b'c'],
    );
    let file = disposition_part(
        "Content-Disposition: form-data; name=\"file\"; filename=\"b.bin\"",
        binary,
    );
    let (_, stored) = record_multipart(vec![secret, file]).await;
    assert!(stored.windows(binary.len()).any(|w| w == binary));
    assert!(!stored.windows(3).any(|w| w == [0xff, 0xfe, b's']));
}

#[tokio::test]
async fn form_field_names_are_matched_case_insensitively_and_percent_decoded() {
    let body = "CLIENT_SECRET=form-secret-u1&Refresh%5FToken=form-secret-p2&password%3D=keep-me"
        .as_bytes()
        .to_vec();
    let (text, _) = record_post("application/x-www-form-urlencoded", body).await;
    assert!(!text.contains("form-secret-u1") && !text.contains("form-secret-p2"));
    assert!(text.contains("keep-me"));
}

#[tokio::test]
async fn multipart_sensitive_name_is_redacted_even_with_a_filename() {
    let part = disposition_part(
        "Content-Disposition: form-data; name=\"client_secret\"; filename=\"k.json\"",
        b"file-secret-k3",
    );
    let (text, _) = record_multipart(vec![part]).await;
    assert!(!text.contains("file-secret-k3"));
}

#[tokio::test]
async fn multipart_part_without_a_header_separator_is_redacted() {
    let (text, _) = record_multipart(vec![
        b"--BOUND\r\nContent-Disposition: form-data; name=\"purpose\"\r\nmalformed-secret-m5\r\n"
            .to_vec(),
    ])
    .await;
    assert!(!text.contains("malformed-secret-m5"));
    assert!(text.ends_with("--BOUND--\r\n"));
}

#[tokio::test]
async fn multipart_other_file_parts_are_kept() {
    let part = disposition_part(
        "Content-Disposition: form-data; name=\"audio\"; filename=\"a.wav\"",
        b"RIFFwavbytes",
    );
    let (text, _) = record_multipart(vec![part]).await;
    assert!(text.contains("RIFFwavbytes"));
}

#[tokio::test]
async fn multipart_epilogue_after_the_closing_delimiter_is_redacted() {
    let body = b"--BOUND\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nfine-tune\r\n\
                 --BOUND--\r\nclient_secret=epilogue-secret-e8"
        .to_vec();
    let (text, _) = record_post("multipart/form-data; boundary=BOUND", body).await;
    assert!(!text.contains("epilogue-secret-e8"));
    assert!(text.contains("fine-tune"));
}

#[tokio::test]
async fn a_query_credential_under_a_custom_name_is_redacted() {
    let (text, record) = record_get(
        "/?x-tenant-auth=custom-secret-fff666&model=m1&api-version=2024-02-01",
        &[],
    )
    .await;
    assert!(!text.contains("custom-secret-fff666"));
    assert_eq!(
        record.request.query,
        vec![
            ("x-tenant-auth".to_owned(), REDACTED.to_owned()),
            ("model".to_owned(), "m1".to_owned()),
            ("api-version".to_owned(), "2024-02-01".to_owned()),
        ]
    );
}
