//! P5 Task 22c: gemini files and batches (design §7.4.2 E-P5T22-8 and E-P5T22-9). The upstream is
//! the `Upstream` of the parent module (narrow D2 exception), request bodies follow the Gemini API
//! pages and discovery document named in the design and are not claimed to be recorded; the facts
//! not verified live are in live register 42.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_ports::provider::{
    BatchesProvider, CancelAck, Created, DeleteOutcome, FilesProvider, JobPoll, JobTerminal,
    ProviderJobRef, ProviderResourceRef, Upload, UploadPart,
};
use litellm_protocol::{batches, files};

use super::*;

const UPLOAD_PATH: &str = "/upload/v1beta/files";
const UPLOAD_QUERY: &str = "upload_id=u1";
const NEXT_ADDRESS: &str = "/upload/v1beta/files?upload_id=u1&upload_protocol=resumable";

fn target(base: &str) -> Target {
    Target::gemini(base)
}

fn start_reply(address: &'static str) -> Reply {
    Reply {
        status: 200,
        content_type: "application/json",
        body: "{}".to_owned(),
        headers: vec![("x-goog-upload-url", address)],
    }
}

fn plain(status: u16, content_type: &'static str, body: &str) -> Reply {
    Reply {
        status,
        content_type,
        body: body.to_owned(),
        headers: Vec::new(),
    }
}

fn upload_routes(address: &'static str, finished: &Value) -> Vec<Route> {
    vec![
        route(
            "POST",
            UPLOAD_PATH,
            Some(UPLOAD_QUERY),
            Reply::json(200, finished),
        ),
        route("POST", UPLOAD_PATH, None, start_reply(address)),
    ]
}

fn finished(name: &str) -> Value {
    json!({"file": {"name": name, "sizeBytes": "321", "displayName": "litellm-x", "state": "ACTIVE"}})
}

fn input_line(custom_id: &str, content: &str) -> String {
    json!({
        "custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "client", "messages": [{"role": "user", "content": content}]}
    })
    .to_string()
}

fn part(field: &str, data: &str) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("in.jsonl".to_owned()),
        content_type: None,
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from(data.to_owned()))))
            .boxed(),
    }
}

fn upload_of(fields: Value, parts: Vec<UploadPart>) -> Upload<files::CreateRequest> {
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

async fn create_file(
    target: &Target,
    request: Upload<files::CreateRequest>,
) -> Result<Created<files::File>, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    FilesProvider::create_on(
        &GeminiAdapter::new(deps()),
        call(request, &view, &creds, &span),
    )
    .await
}

fn ref_of(name: &str) -> ProviderResourceRef {
    ProviderResourceRef::new(name)
}

async fn get_file(target: &Target, name: &str) -> Result<files::File, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    FilesProvider::get_on(&GeminiAdapter::new(deps()), &view, &creds, &ref_of(name)).await
}

async fn delete_file(target: &Target, name: &str) -> Result<DeleteOutcome, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    FilesProvider::delete_on(&GeminiAdapter::new(deps()), &view, &creds, &ref_of(name)).await
}

async fn file_text(target: &Target, name: &str) -> Result<String, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    let mut stream =
        FilesProvider::content_on(&GeminiAdapter::new(deps()), &view, &creds, &ref_of(name))
            .await?;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(String::from_utf8(out).unwrap())
}

fn route(method: &'static str, path: &str, query: Option<&'static str>, reply: Reply) -> Route {
    Route {
        method,
        path: path.to_owned(),
        query,
        reply,
    }
}

fn seen(upstream: &Upstream) -> Vec<Captured> {
    upstream
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn refused() -> (UpstreamErrorClass, bool) {
    (UpstreamErrorClass::BadRequest, false)
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn key_of(request: &Captured) -> &str {
    request.headers["x-goog-api-key"].to_str().unwrap()
}

#[tokio::test]
async fn an_upload_translates_the_lines_and_runs_the_resumable_protocol_on_the_deployments_host() {
    let upstream = Upstream::routed(upload_routes(NEXT_ADDRESS, &finished("files/abc-1"))).await;
    let input = format!(
        "{}\n\n{}\n",
        input_line("first", "hi"),
        input_line("second", "yo")
    );
    let request = upload_of(json!({"purpose": "batch"}), vec![part("file", &input)]);
    let created = create_file(&target(&upstream.base()), request)
        .await
        .unwrap();
    let sent = seen(&upstream);
    assert_eq!(sent.len(), 2);
    let (start, finish) = (&sent[0], &sent[1]);
    assert_eq!(
        (start.method.as_str(), start.path.as_str()),
        ("POST", UPLOAD_PATH)
    );
    for (name, value) in [
        ("x-goog-upload-protocol", "resumable"),
        ("x-goog-upload-command", "start"),
        ("x-goog-upload-header-content-type", "application/jsonl"),
    ] {
        assert_eq!(start.headers[name].to_str().unwrap(), value, "{name}");
    }
    assert_eq!(key_of(start), API_KEY);
    assert!(
        start.body["file"]["displayName"]
            .as_str()
            .unwrap()
            .starts_with("litellm-")
    );
    assert_eq!(
        finish.query.as_deref(),
        Some("upload_id=u1&upload_protocol=resumable")
    );
    assert_eq!(
        finish.headers["x-goog-upload-offset"].to_str().unwrap(),
        "0"
    );
    assert_eq!(
        finish.headers["x-goog-upload-command"].to_str().unwrap(),
        "upload, finalize"
    );
    assert_eq!(key_of(finish), API_KEY);
    assert_eq!(
        start.headers["x-goog-upload-header-content-length"]
            .to_str()
            .unwrap(),
        finish.raw.len().to_string()
    );
    let rows: Vec<Value> = finish
        .raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["key"], json!("first"));
    assert_eq!(rows[1]["key"], json!("second"));
    assert_eq!(
        rows[0]["request"]["contents"][0]["parts"][0]["text"],
        json!("hi")
    );
    assert_eq!(created.reference.expose(), "files/abc-1");
    assert_eq!(created.view.id, "abc-1");
    assert_eq!(created.view.bytes, Some(321));
    assert_eq!(created.view.purpose.as_deref(), Some("batch"));
    assert_eq!(created.view.filename.as_deref(), Some("in.jsonl"));
}

#[tokio::test]
async fn an_upload_that_cannot_be_expressed_is_refused_before_anything_is_sent() {
    let upstream = Upstream::routed(upload_routes(NEXT_ADDRESS, &finished("files/abc-1"))).await;
    let bad_url = json!({
        "custom_id": "a", "method": "POST", "url": "/v1/embeddings",
        "body": {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    })
    .to_string();
    let streaming = json!({
        "custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "m", "stream": true, "messages": [{"role": "user", "content": "x"}]}
    })
    .to_string();
    let good = input_line("a", "x");
    let cases = [
        upload_of(json!({"purpose": "assistants"}), vec![part("file", &good)]),
        upload_of(json!({"purpose": "fine-tune"}), vec![part("file", &good)]),
        upload_of(
            json!({"purpose": "batch", "expires_after": {"anchor": "created_at", "seconds": 3600}}),
            vec![part("file", &good)],
        ),
        upload_of(
            json!({"purpose": "batch", "other": 1}),
            vec![part("file", &good)],
        ),
        upload_of(json!({"purpose": "batch"}), vec![part("attachment", &good)]),
        upload_of(json!({"purpose": "batch"}), Vec::new()),
        upload_of(
            json!({"purpose": "batch"}),
            vec![part("file", &good), part("file", &good)],
        ),
        upload_of(json!({"purpose": "batch"}), vec![part("file", "")]),
        upload_of(json!({"purpose": "batch"}), vec![part("file", &bad_url)]),
        upload_of(json!({"purpose": "batch"}), vec![part("file", &streaming)]),
        upload_of(json!({"purpose": "batch"}), vec![part("file", "not json")]),
        upload_of(
            json!({"purpose": "batch"}),
            vec![part("file", &format!("{good}\n{good}"))],
        ),
    ];
    for request in cases {
        let error = create_file(&target(&upstream.base()), request)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused());
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn an_upload_address_off_the_deployment_host_or_path_is_never_followed() {
    let cases: [&'static str; 8] = [
        "https://127.0.0.1:{port}/upload/v1beta/files?upload_id=u1",
        "http://user:pw@127.0.0.1:{port}/upload/v1beta/files?upload_id=u1",
        "http://localhost:{port}/upload/v1beta/files?upload_id=u1",
        "http://127.0.0.1:1/upload/v1beta/files?upload_id=u1",
        "https://evil.example.com/upload/v1beta/files?upload_id=u1",
        "/v1beta/files/other?upload_id=u1",
        "/upload/v1beta/filesx?upload_id=u1",
        "//evil.example.com/upload/v1beta/files?upload_id=u1",
    ];
    for address in cases {
        let upstream = Upstream::routed(upload_routes(address, &finished("files/abc-1"))).await;
        let request = upload_of(
            json!({"purpose": "batch"}),
            vec![part("file", &input_line("a", "x"))],
        );
        let error = create_file(&target(&upstream.base()), request)
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{address}");
        assert_eq!(upstream.requests(), 1, "{address}");
    }
}

#[tokio::test]
async fn an_upload_whose_answer_names_no_valid_file_is_malformed() {
    for name in ["files/UPPER", "files/a/b", "other/abc", "files/"] {
        let upstream = Upstream::routed(upload_routes(NEXT_ADDRESS, &finished(name))).await;
        let request = upload_of(
            json!({"purpose": "batch"}),
            vec![part("file", &input_line("a", "x"))],
        );
        let error = create_file(&target(&upstream.base()), request)
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{name}");
    }
}

fn metadata(name: &str, extra: Value) -> Value {
    let mut body = json!({"name": name, "sizeBytes": "42", "displayName": "d", "state": "ACTIVE"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn a_file_is_sized_and_deleted_by_its_resource_name() {
    let upstream = Upstream::routed(vec![
        route(
            "GET",
            "/v1beta/files/abc-1",
            None,
            Reply::json(200, &metadata("files/abc-1", json!({}))),
        ),
        route(
            "DELETE",
            "/v1beta/files/abc-1",
            None,
            Reply::json(200, &json!({})),
        ),
    ])
    .await;
    let target = target(&upstream.base());
    let view = get_file(&target, "files/abc-1").await.unwrap();
    assert_eq!((view.id.as_str(), view.bytes), ("abc-1", Some(42)));
    assert_eq!(view.status.as_deref(), Some("processed"));
    assert_eq!(
        delete_file(&target, "files/abc-1").await.unwrap(),
        DeleteOutcome::Deleted
    );
    let sent = seen(&upstream);
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|request| key_of(request) == API_KEY));
}

#[tokio::test]
async fn a_metadata_answer_for_another_file_or_in_another_state_is_malformed() {
    for body in [
        metadata("files/other", json!({})),
        metadata("files/abc-1", json!({"state": "STATE_UNSPECIFIED"})),
        metadata("files/abc-1", json!({"sizeBytes": "many"})),
    ] {
        let upstream = Upstream::routed(vec![route(
            "GET",
            "/v1beta/files/abc-1",
            None,
            Reply::json(200, &body),
        )])
        .await;
        let error = get_file(&target(&upstream.base()), "files/abc-1")
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
    }
}

#[tokio::test]
async fn a_missing_file_is_not_found_or_already_gone() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = target(&upstream.base());
    let error = get_file(&target, "files/gone").await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::NotFound);
    assert_eq!(
        delete_file(&target, "files/gone").await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
}

#[tokio::test]
async fn a_reference_that_is_not_a_gateway_resource_never_reaches_the_upstream() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = target(&upstream.base());
    for name in [
        "gs://bucket/object",
        "s3://bucket/key",
        "https://evil.example.com/files/abc",
        "files/a/b",
        "files/UPPER",
        "files/../batches/x",
        "litellm/files/abc",
        "",
    ] {
        assert_eq!(
            unsent(&get_file(&target, name).await.unwrap_err()),
            refused(),
            "{name}"
        );
        assert_eq!(
            unsent(&delete_file(&target, name).await.unwrap_err()),
            refused(),
            "{name}"
        );
        assert_eq!(
            unsent(&file_text(&target, name).await.unwrap_err()),
            refused(),
            "{name}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn an_uploaded_file_cannot_be_read_back() {
    let upstream = Upstream::routed(vec![route(
        "GET",
        "/v1beta/files/abc-1",
        None,
        Reply::json(200, &metadata("files/abc-1", json!({"source": "UPLOADED"}))),
    )])
    .await;
    let error = file_text(&target(&upstream.base()), "files/abc-1")
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(
        seen(&upstream)
            .iter()
            .all(|request| !request.path.starts_with("/download/")),
    );
}

const OUT: &str = "files/out-1";
const BATCH: &str = "batches/b-77";

fn batch_job() -> ProviderJobRef {
    ProviderJobRef::new(BATCH)
}

fn submit_request(input: &str) -> batches::CreateRequest {
    serde_json::from_value(json!({
        "input_file_id": input, "endpoint": "/v1/chat/completions", "completion_window": "24h"
    }))
    .unwrap()
}

async fn submit_batch(
    target: &Target,
    request: batches::CreateRequest,
) -> Result<ProviderJobRef, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    BatchesProvider::submit(
        &GeminiAdapter::new(deps()),
        call(request, &view, &creds, &span),
    )
    .await
}

async fn poll_batch(
    target: &Target,
    job: &ProviderJobRef,
) -> Result<JobPoll<batches::Batch>, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    BatchesProvider::poll(&GeminiAdapter::new(deps()), &view, &creds, job).await
}

async fn finalize_batch(target: &Target, status: &batches::Batch) -> Result<Usage, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    BatchesProvider::finalize(
        &GeminiAdapter::new(deps()),
        &view,
        &creds,
        &batch_job(),
        status,
    )
    .await
}

fn batch_path(suffix: &str) -> String {
    format!("/v1beta/{BATCH}{suffix}")
}

fn operation(state: &str, extra: Value) -> Value {
    let mut batch = json!({"name": BATCH, "state": state});
    batch
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    json!({"name": BATCH, "metadata": batch})
}

#[tokio::test]
async fn a_batch_is_created_over_the_named_input_file_for_the_deployments_model() {
    let upstream = Upstream::routed(vec![route(
        "POST",
        "/v1beta/models/gemini-2.5-flash:batchGenerateContent",
        None,
        Reply::json(200, &json!({"name": BATCH})),
    )])
    .await;
    let job = submit_batch(&target(&upstream.base()), submit_request("files/abc-1"))
        .await
        .unwrap();
    let sent = upstream.only_request();
    assert_eq!(key_of(&sent), API_KEY);
    let name = sent.body["batch"]["displayName"].as_str().unwrap();
    assert!(name.starts_with("litellm-"), "{name}");
    assert_eq!(
        sent.body["batch"]["inputConfig"],
        json!({"fileName": "files/abc-1"})
    );
    assert_eq!(job.expose(), BATCH);
}

#[tokio::test]
async fn a_batch_the_upstream_cannot_be_asked_for_is_refused_before_anything_is_sent() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = target(&upstream.base());
    for input in [
        "gs://bucket/in.jsonl",
        "s3://bucket/in.jsonl",
        "https://evil.example.com/files/abc",
        "files/a/b",
        "files/UPPER",
        "litellm/files/abc",
    ] {
        let error = submit_batch(&target, submit_request(input))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), refused(), "{input}");
    }
    let mut other_endpoint = submit_request("files/abc-1");
    other_endpoint.endpoint = "/v1/embeddings".to_owned();
    let with_metadata: batches::CreateRequest = serde_json::from_value(json!({
        "input_file_id": "files/abc-1", "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "metadata": {"a": "b"}
    }))
    .unwrap();
    let with_extra: batches::CreateRequest = serde_json::from_value(json!({
        "input_file_id": "files/abc-1", "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "other": 1
    }))
    .unwrap();
    for request in [other_endpoint, with_metadata, with_extra] {
        let error = submit_batch(&target, request).await.unwrap_err();
        assert_eq!(unsent(&error), refused());
    }
    let model = Target::of(row("gemini", &upstream.base(), "embedding-001", &[]));
    let error = submit_batch(&model, submit_request("files/abc-1"))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), refused());
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_created_batch_must_be_named_by_a_valid_resource_name() {
    for name in ["batches/", "files/abc", "batches/a/b", "batches/UP", "x"] {
        let upstream = Upstream::routed(vec![route(
            "POST",
            "/v1beta/models/gemini-2.5-flash:batchGenerateContent",
            None,
            Reply::json(200, &json!({"name": name})),
        )])
        .await;
        let error = submit_batch(&target(&upstream.base()), submit_request("files/abc-1"))
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{name}");
    }
}

async fn polled(body: Value) -> Result<JobPoll<batches::Batch>, UpstreamError> {
    let upstream = Upstream::routed(vec![route(
        "GET",
        &batch_path(""),
        None,
        Reply::json(200, &body),
    )])
    .await;
    poll_batch(&target(&upstream.base()), &batch_job()).await
}

fn stats(requests: &str, ok: &str, failed: &str, pending: &str) -> Value {
    json!({"batchStats": {
        "requestCount": requests, "successfulRequestCount": ok,
        "failedRequestCount": failed, "pendingRequestCount": pending
    }})
}

#[tokio::test]
async fn a_running_batch_is_in_progress_and_shows_no_output_file() {
    for state in [
        "BATCH_STATE_PENDING",
        "BATCH_STATE_RUNNING",
        "JOB_STATE_RUNNING",
        "BATCH_STATE_UNSPECIFIED",
        "PAUSED",
    ] {
        let body = operation(state, stats("5", "2", "1", "2"));
        let JobPoll::Running(status) = polled(body).await.unwrap() else {
            panic!("{state} is not terminal");
        };
        assert_eq!(status.status, "in_progress", "{state}");
        assert_eq!(status.id, "b-77");
        assert!(status.output_file_id.value().is_none());
        let counts = status.request_counts.unwrap();
        assert_eq!((counts.total, counts.completed, counts.failed), (5, 2, 1));
    }
}

#[tokio::test]
async fn a_terminal_batch_maps_its_state_and_names_the_result_files() {
    let cases = [
        ("BATCH_STATE_SUCCEEDED", "completed", JobTerminal::Completed),
        ("JOB_STATE_SUCCEEDED", "completed", JobTerminal::Completed),
        ("BATCH_STATE_FAILED", "failed", JobTerminal::Failed),
        ("BATCH_STATE_CANCELLED", "cancelled", JobTerminal::Cancelled),
        ("BATCH_STATE_EXPIRED", "expired", JobTerminal::Expired),
    ];
    for (state, literal, ended) in cases {
        let mut extra = stats("4", "3", "1", "0");
        extra["output"] = json!({"responsesFile": OUT});
        let JobPoll::Terminal(status, got) = polled(operation(state, extra)).await.unwrap() else {
            panic!("{state} is terminal");
        };
        assert_eq!((status.status.as_str(), got), (literal, ended), "{state}");
        assert_eq!(status.output_file_id.value().map(String::as_str), Some(OUT));
        assert_eq!(
            status.error_file_id.value().map(String::as_str),
            Some("batch-error/out-1")
        );
    }
}

#[tokio::test]
async fn the_result_file_is_found_wherever_the_pages_put_it_and_no_error_file_without_failures() {
    let mut inside = json!({"name": BATCH, "done": true, "response": {"responsesFile": OUT}});
    inside["metadata"] = json!({"state": "BATCH_STATE_SUCCEEDED"});
    let flat = json!({"state": "BATCH_STATE_SUCCEEDED", "output": {"responsesFile": OUT}});
    for body in [inside, flat] {
        let JobPoll::Terminal(status, _) = polled(body.clone()).await.unwrap() else {
            panic!("terminal");
        };
        assert_eq!(
            status.output_file_id.value().map(String::as_str),
            Some(OUT),
            "{body}"
        );
        assert!(status.error_file_id.value().is_none());
    }
}

#[tokio::test]
async fn a_batch_answer_that_is_not_readable_is_malformed() {
    let bad_file = |name: &str| {
        let mut extra = stats("1", "1", "0", "0");
        extra["output"] = json!({"responsesFile": name});
        operation("BATCH_STATE_SUCCEEDED", extra)
    };
    let bad_count = operation("BATCH_STATE_RUNNING", stats("x", "0", "0", "0"));
    for body in [
        json!({"name": BATCH}),
        json!({"metadata": {"state": 7}}),
        bad_file("files/../x"),
        bad_file("https://evil.example.com/files/x"),
        bad_count,
    ] {
        let error = polled(body.clone()).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
    }
}

#[tokio::test]
async fn a_batch_the_upstream_does_not_know_is_not_found() {
    let upstream = Upstream::routed(Vec::new()).await;
    assert!(matches!(
        poll_batch(&target(&upstream.base()), &batch_job())
            .await
            .unwrap(),
        JobPoll::NotFound
    ));
}

#[tokio::test]
async fn a_job_reference_that_is_not_a_batch_name_is_never_sent() {
    let upstream = Upstream::routed(Vec::new()).await;
    for name in ["files/abc", "batches/a/b", "https://evil.example.com/x", ""] {
        let error = poll_batch(&target(&upstream.base()), &ProviderJobRef::new(name))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{name}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn cancelling_posts_the_cancel_method_and_reads_a_finished_batch_as_terminal() {
    for (status, expected) in [
        (200u16, CancelAck::Accepted),
        (400, CancelAck::AlreadyTerminal),
        (409, CancelAck::AlreadyTerminal),
    ] {
        let upstream = Upstream::routed(vec![route(
            "POST",
            &batch_path(":cancel"),
            None,
            plain(status, "application/json", "{}"),
        )])
        .await;
        let (view, creds) = (target(&upstream.base()), api_key());
        let ack = BatchesProvider::cancel(
            &GeminiAdapter::new(deps()),
            &view.view(),
            &creds,
            &batch_job(),
        )
        .await
        .unwrap();
        assert_eq!(ack, expected, "{status}");
        assert_eq!(upstream.only_request().path, batch_path(":cancel"));
    }
}

fn output_file() -> String {
    let answer = gemini_answer();
    let no_usage = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}]});
    [
        json!({"key": "first", "response": answer}),
        json!({"key": "second", "error": {"code": 500, "message": "internal detail"}}),
        json!({"key": "third", "response": no_usage}),
    ]
    .iter()
    .map(|row| format!("{row}\n"))
    .collect()
}

fn download_route(body: &str) -> Route {
    route(
        "GET",
        &format!("/download/v1beta/{OUT}:download"),
        Some("alt=media"),
        plain(200, "application/octet-stream", body),
    )
}

fn terminal_routes(extra: Value, body: &str) -> Vec<Route> {
    vec![
        route(
            "GET",
            &batch_path(""),
            None,
            Reply::json(200, &operation("BATCH_STATE_SUCCEEDED", extra)),
        ),
        download_route(body),
    ]
}

fn finished_status() -> batches::Batch {
    serde_json::from_value(json!({"id": "b-77", "status": "completed"})).unwrap()
}

#[tokio::test]
async fn finalize_sums_the_answered_rows_and_counts_an_unreadable_row_as_one_request() {
    let mut extra = stats("3", "2", "1", "0");
    extra["output"] = json!({"responsesFile": OUT});
    let upstream = Upstream::routed(terminal_routes(extra, &output_file())).await;
    let usage = finalize_batch(&target(&upstream.base()), &finished_status())
        .await
        .unwrap();
    let (_, expected) = read(&gemini_answer());
    assert_eq!(usage.input_uncached, expected.input_uncached);
    assert_eq!(usage.cache_read, expected.cache_read);
    assert_eq!(usage.output_text, expected.output_text);
    assert_eq!(usage.output_reasoning, expected.output_reasoning);
    assert_eq!(usage.requests, 2);
    let sent = seen(&upstream);
    assert_eq!(sent.len(), 2);
    assert_eq!(key_of(&sent[1]), API_KEY);
}

#[tokio::test]
async fn finalize_without_a_result_file_bills_nothing_only_when_nothing_succeeded() {
    let none_ok = Upstream::routed(vec![route(
        "GET",
        &batch_path(""),
        None,
        Reply::json(
            200,
            &operation("BATCH_STATE_FAILED", stats("2", "0", "2", "0")),
        ),
    )])
    .await;
    let usage = finalize_batch(&target(&none_ok.base()), &finished_status())
        .await
        .unwrap();
    assert_eq!(usage.requests, 0);
    for (state, counts) in [
        ("BATCH_STATE_SUCCEEDED", stats("2", "2", "0", "0")),
        ("BATCH_STATE_FAILED", stats("2", "1", "1", "0")),
        ("BATCH_STATE_FAILED", json!({})),
        ("BATCH_STATE_RUNNING", stats("2", "0", "0", "2")),
    ] {
        let upstream = Upstream::routed(vec![route(
            "GET",
            &batch_path(""),
            None,
            Reply::json(200, &operation(state, counts.clone())),
        )])
        .await;
        let error = finalize_batch(&target(&upstream.base()), &finished_status())
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{state} {counts}");
    }
}

#[tokio::test]
async fn the_result_file_is_read_as_openai_rows_keyed_by_the_custom_id() {
    let metadata_route = route(
        "GET",
        "/v1beta/files/out-1",
        None,
        Reply::json(200, &metadata(OUT, json!({"source": "GENERATED"}))),
    );
    let upstream = Upstream::routed(vec![metadata_route, download_route(&output_file())]).await;
    let text = file_text(&target(&upstream.base()), OUT).await.unwrap();
    let rows: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["custom_id"], json!("first"));
    assert_eq!(rows[0]["response"]["status_code"], json!(200));
    assert_eq!(
        rows[0]["response"]["body"]["choices"][0]["message"]["content"],
        json!("Hello there")
    );
    assert_eq!(rows[0]["error"], Value::Null);
    assert_eq!(rows[1]["custom_id"], json!("third"));
    assert!(!text.contains("internal detail"));
}

#[tokio::test]
async fn the_error_file_holds_only_failed_rows_with_a_fixed_message() {
    let upstream = Upstream::routed(vec![download_route(&output_file())]).await;
    let text = file_text(&target(&upstream.base()), "batch-error/out-1")
        .await
        .unwrap();
    let rows: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["custom_id"], json!("second"));
    assert_eq!(rows[0]["response"], Value::Null);
    assert_eq!(rows[0]["error"]["code"], json!("upstream_error"));
    assert!(!text.contains("internal detail"));
}

#[tokio::test]
async fn a_result_row_without_a_key_is_malformed_not_guessed() {
    let body = format!("{}\n", json!({"response": gemini_answer()}));
    let upstream = Upstream::routed(vec![download_route(&body)]).await;
    let error = file_text(&target(&upstream.base()), "batch-error/out-1")
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[tokio::test]
async fn the_error_file_is_virtual_for_get_and_delete() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = target(&upstream.base());
    let view = get_file(&target, "batch-error/out-1").await.unwrap();
    assert_eq!(view.id, "out-1");
    assert_eq!(
        delete_file(&target, "batch-error/out-1").await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
    assert_eq!(upstream.requests(), 0);
}
