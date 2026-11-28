//! P5 Task 23: the anthropic Files API (design §7.4.2 E-P5T23-2) and Message Batches (E-P5T23-1).
//! The upstream is a recording server, the shapes follow
//! https://platform.claude.com/docs/en/build-with-claude/files and
//! https://platform.claude.com/docs/en/api/creating-message-batches (checked 2026-11-12 and
//! 2026-11-13, doc example, not recorded). The facts not verified live are in live registers 43
//! and 45.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::ServiceTier;
use litellm_ports::provider::{
    BatchesProvider, CancelAck, Created, DeleteOutcome, FilesProvider, JobPoll, JobTerminal,
    ProviderJobRef, ProviderResourceRef, ResolvedCredentials, Upload, UploadPart, UpstreamError,
};
use litellm_protocol::{batches, files};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use serde_json::{Value, json};
use std::sync::Arc;

use super::wire::{FixedClock, SECRET, Target, Ulids, call, header, http, loopback};

fn adapter() -> litellm_infra_providers_anthropic::SkillsAdapter {
    litellm_infra_providers_anthropic::SkillsAdapter::new(
        litellm_infra_providers_anthropic::SkillsDeps {
            http: http(),
            global_policy: loopback(),
            clock: Arc::new(FixedClock),
            ids: Arc::new(Ulids),
        },
    )
}

fn part(field: &str) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("notes.txt".to_owned()),
        content_type: Some("text/plain".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(b"hello"))))
            .boxed(),
    }
}

fn upload(fields: Value, parts: Vec<UploadPart>) -> Upload<files::CreateRequest> {
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

fn stored(id: &str) -> Value {
    json!({
        "id": id, "type": "file", "filename": "notes.txt", "mime_type": "text/plain",
        "size_bytes": 5, "created_at": "2026-11-12T00:00:00Z", "downloadable": false,
        "expires_at": null
    })
}

async fn create(
    server: &RecordingServer,
    request: Upload<files::CreateRequest>,
    credentials: &ResolvedCredentials,
) -> Result<Created<files::File>, litellm_ports::provider::UpstreamError> {
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let (view, span) = (target.view(), tracing::Span::none());
    adapter()
        .create_on(call(request, &view, credentials, &span))
        .await
}

fn credentials() -> ResolvedCredentials {
    header("x-api-key", SECRET)
}

#[tokio::test]
async fn an_upload_is_one_multipart_file_part_with_the_expiry_in_seconds() {
    let server = RecordingServer::start().await.unwrap();
    let mut answer = stored("file_01");
    answer["expires_at"] = json!("2026-12-01T00:00:00Z");
    server.queue(Reply::json(200, &answer));
    let request = upload(
        json!({"purpose": "user_data", "expires_after": {"anchor": "created_at", "seconds": 86400}}),
        vec![part("file")],
    );
    let created = create(&server, request, &credentials()).await.unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v1/files")
    );
    assert_eq!(sent[0].header("x-api-key"), Some(SECRET));
    assert!(
        sent[0]
            .header("content-type")
            .is_some_and(|value| value.starts_with("multipart/form-data; boundary="))
    );
    let body = sent[0].text();
    assert_eq!(body.matches("name=\"file\"").count(), 1);
    assert!(body.contains("filename=\"notes.txt\""));
    assert!(body.contains("name=\"expires_in_seconds\"\r\n\r\n86400\r\n"));
    assert!(!body.contains("purpose"));
    assert_eq!(created.reference.expose(), "file_01");
    let view = created.view;
    assert_eq!(view.id, "file_01");
    assert_eq!(view.bytes, Some(5));
    assert_eq!(view.filename.as_deref(), Some("notes.txt"));
    assert_eq!(view.purpose.as_deref(), Some("user_data"));
    assert_eq!(view.expires_at.value().copied(), Some(1_796_083_200));
}

#[tokio::test]
async fn an_upload_without_an_expiry_sends_no_expiry_field() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &stored("file_02")));
    let created = create(
        &server,
        upload(json!({"purpose": "vision"}), vec![part("file")]),
        &credentials(),
    )
    .await
    .unwrap();
    assert!(!server.requests()[0].text().contains("expires_in_seconds"));
    assert!(created.view.expires_at.value().is_none());
}

#[tokio::test]
async fn an_upload_that_cannot_be_expressed_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    let cases = [
        upload(json!({"purpose": "fine-tune"}), vec![part("file")]),
        upload(json!({"purpose": "assistants"}), vec![part("file")]),
        upload(
            json!({"purpose": "user_data", "other": 1}),
            vec![part("file")],
        ),
        upload(json!({"purpose": "user_data"}), vec![part("attachment")]),
        upload(json!({"purpose": "user_data"}), Vec::new()),
        upload(
            json!({"purpose": "user_data"}),
            vec![part("file"), part("file")],
        ),
    ];
    for request in cases {
        let error = create(&server, request, &credentials()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    for expires_after in [
        json!({"anchor": "created_at", "seconds": 3599}),
        json!({"anchor": "created_at", "seconds": 7_776_001}),
        json!({"anchor": "last_active_at", "seconds": 86400}),
        json!({"anchor": "created_at", "seconds": 86400, "extra": 1}),
        json!({"seconds": 86400}),
        json!("tomorrow"),
    ] {
        let request = upload(
            json!({"purpose": "user_data", "expires_after": expires_after}),
            vec![part("file")],
        );
        let error = create(&server, request, &credentials()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    let unauthenticated = create(
        &server,
        upload(json!({"purpose": "user_data"}), vec![part("file")]),
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    assert_eq!(
        (unauthenticated.class, unauthenticated.sent),
        (UpstreamErrorClass::Auth, false)
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn the_expiry_boundaries_are_accepted() {
    for seconds in [3600, 7_776_000] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(200, &stored("file_03")));
        let request = upload(
            json!({"purpose": "user_data", "expires_after": {"anchor": "created_at", "seconds": seconds}}),
            vec![part("file")],
        );
        create(&server, request, &credentials()).await.unwrap();
        assert!(
            server.requests()[0]
                .text()
                .contains(&format!("name=\"expires_in_seconds\"\r\n\r\n{seconds}\r\n"))
        );
    }
}

fn reference(id: &str) -> ProviderResourceRef {
    ProviderResourceRef::new(id)
}

#[tokio::test]
async fn a_file_is_read_deleted_and_downloaded_by_its_checked_id() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &stored("file_01")));
    server.queue(Reply::json(
        200,
        &json!({"id": "file_01", "type": "file_deleted"}),
    ));
    server.queue(Reply::json(
        404,
        &json!({"type": "error", "error": {"type": "not_found_error", "message": "gone"}}),
    ));
    server.queue(Reply::bytes("application/octet-stream", b"chart-bytes"));
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let (view, creds) = (target.view(), credentials());
    let adapter = adapter();
    let file = adapter
        .get_on(&view, &creds, &reference("file_01"))
        .await
        .unwrap();
    assert_eq!((file.id.as_str(), file.bytes), ("file_01", Some(5)));
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &reference("file_01"))
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &reference("file_01"))
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let mut stream = adapter
        .content_on(&view, &creds, &reference("file_01"))
        .await
        .unwrap();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        bytes.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(bytes, b"chart-bytes");
    let sent = server.requests();
    let seen: Vec<(&str, &str)> = sent
        .iter()
        .map(|request| (request.method.as_str(), request.path.as_str()))
        .collect();
    assert_eq!(
        seen,
        [
            ("GET", "/v1/files/file_01"),
            ("DELETE", "/v1/files/file_01"),
            ("DELETE", "/v1/files/file_01"),
            ("GET", "/v1/files/file_01/content"),
        ]
    );
    assert!(
        sent.iter()
            .all(|request| request.header("x-api-key") == Some(SECRET))
    );
}

#[tokio::test]
async fn an_id_that_is_not_an_anthropic_file_id_never_reaches_the_upstream() {
    let server = RecordingServer::start().await.unwrap();
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let (view, creds) = (target.view(), credentials());
    let adapter = adapter();
    for id in [
        "file_",
        "skill_01",
        "file_a/b",
        "file_../skills",
        "https://evil.example.com/v1/files/file_01",
        "gs://bucket/object",
        "s3://bucket/key",
        "files/abc",
        "",
    ] {
        let reference = reference(id);
        let errors = [
            adapter
                .get_on(&view, &creds, &reference)
                .await
                .map(drop)
                .unwrap_err(),
            adapter
                .delete_on(&view, &creds, &reference)
                .await
                .map(drop)
                .unwrap_err(),
            adapter
                .content_on(&view, &creds, &reference)
                .await
                .map(drop)
                .unwrap_err(),
        ];
        for error in errors {
            assert_eq!(
                (error.class, error.sent),
                (UpstreamErrorClass::BadRequest, false),
                "{id}"
            );
        }
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn an_answer_for_another_file_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &stored("file_other")));
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let (view, creds) = (target.view(), credentials());
    let error = adapter()
        .get_on(&view, &creds, &reference("file_01"))
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[tokio::test]
async fn an_uploaded_file_that_cannot_be_downloaded_is_the_upstreams_bad_request() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        400,
        &json!({"type": "error", "error": {"type": "invalid_request_error", "message": "file is not downloadable"}}),
    ));
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let (view, creds) = (target.view(), credentials());
    let error = adapter()
        .content_on(&view, &creds, &reference("file_01"))
        .await
        .map(drop)
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, true)
    );
}

const MODEL: &str = "claude-sonnet-4-5";
const BATCH: &str = "msgbatch_01HkcTjaV5uDC8jWR4ZsDV8d";

async fn stored_input(server: &RecordingServer) -> ProviderResourceRef {
    create(
        server,
        upload(json!({"purpose": "batch"}), vec![part("file")]),
        &credentials(),
    )
    .await
    .unwrap()
    .reference
}

#[tokio::test]
async fn a_batch_input_upload_is_read_to_its_end_and_nothing_is_sent_upstream() {
    let server = RecordingServer::start().await.unwrap();
    let created = create(
        &server,
        upload(json!({"purpose": "batch"}), vec![part("file")]),
        &credentials(),
    )
    .await
    .unwrap();
    assert_eq!(created.view.bytes, Some(5));
    assert_eq!(created.view.purpose.as_deref(), Some("batch"));
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let (view, creds) = (target.view(), credentials());
    let adapter = adapter();
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &created.reference)
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let file = adapter
        .get_on(&view, &creds, &created.reference)
        .await
        .unwrap();
    assert_eq!(file.purpose.as_deref(), Some("batch"));
    let content = adapter
        .content_on(&view, &creds, &created.reference)
        .await
        .map(drop)
        .unwrap_err();
    assert_eq!(
        (content.class, content.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_batch_input_upload_that_is_not_one_file_part_is_refused() {
    let server = RecordingServer::start().await.unwrap();
    let cases = [
        upload(json!({"purpose": "batch"}), Vec::new()),
        upload(json!({"purpose": "batch"}), vec![part("attachment")]),
        upload(
            json!({"purpose": "batch"}),
            vec![part("file"), part("file")],
        ),
        upload(json!({"purpose": "batch", "other": 1}), vec![part("file")]),
    ];
    for request in cases {
        let error = create(&server, request, &credentials()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    assert!(server.requests().is_empty());
}

fn chat_line(id: &str, body: Value) -> String {
    let mut line = json!({
        "custom_id": id, "method": "POST", "url": "/v1/chat/completions",
        "body": {"model": "claude-group", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
    });
    if let (Some(target), Value::Object(extra)) = (line["body"].as_object_mut(), body) {
        target.extend(extra);
    }
    line.to_string()
}

fn batch_request(input: &ProviderResourceRef) -> batches::CreateRequest {
    serde_json::from_value(json!({
        "input_file_id": input.expose(),
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h"
    }))
    .unwrap()
}

fn batch_object(status: &str, counts: [u64; 5], cancel: Option<&str>) -> Value {
    json!({
        "id": BATCH, "type": "message_batch", "processing_status": status,
        "request_counts": {
            "processing": counts[0], "succeeded": counts[1], "errored": counts[2],
            "canceled": counts[3], "expired": counts[4]
        },
        "created_at": "2026-11-13T00:00:00Z", "ended_at": null,
        "expires_at": "2026-11-14T00:00:00Z", "cancel_initiated_at": cancel,
        "results_url": "https://evil.example.com/v1/messages/batches/results"
    })
}

async fn submit(
    server: &RecordingServer,
    request: batches::CreateRequest,
    lines: &str,
) -> Result<ProviderJobRef, UpstreamError> {
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds, span) = (target.view(), credentials(), tracing::Span::none());
    adapter()
        .submit_stored(call(request, &view, &creds, &span), lines.as_bytes())
        .await
}

#[tokio::test]
async fn a_batch_is_created_inline_with_every_line_translated_for_the_deployments_model() {
    let server = RecordingServer::start().await.unwrap();
    let input = stored_input(&server).await;
    server.queue(Reply::json(
        200,
        &batch_object("in_progress", [2, 0, 0, 0, 0], None),
    ));
    let lines = [
        chat_line("first-1", json!({})),
        chat_line("second_2", json!({"temperature": 0.5})),
    ]
    .join("\n");
    let job = submit(&server, batch_request(&input), &lines)
        .await
        .unwrap();
    assert_eq!(job.expose(), BATCH);
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v1/messages/batches")
    );
    assert_eq!(sent[0].header("x-api-key"), Some(SECRET));
    assert_eq!(sent[0].header("content-type"), Some("application/json"));
    let body = sent[0].json();
    let requests = body["requests"].as_array().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["custom_id"], "first-1");
    assert_eq!(requests[1]["custom_id"], "second_2");
    for request in requests {
        assert_eq!(request["params"]["model"], MODEL);
        assert_eq!(request["params"]["max_tokens"], 16);
        assert_eq!(request["params"]["messages"][0]["role"], "user");
        assert!(request["params"].get("stream").is_none());
    }
    assert_eq!(requests[1]["params"]["temperature"], 0.5);
    assert!(requests[0]["params"].get("temperature").is_none());
}

#[tokio::test]
async fn a_batch_that_cannot_be_expressed_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    let input = stored_input(&server).await;
    let long_id = "a".repeat(65);
    let cases: Vec<String> = vec![
        chat_line("", json!({})),
        chat_line(&long_id, json!({})),
        chat_line("has space", json!({})),
        chat_line("ok", json!({"stream": true})),
        chat_line("ok", json!({"max_tokens": 0})),
        chat_line("ok", json!({"logprobs": true})),
        chat_line("ok", json!({"n": 2})),
        [chat_line("dup", json!({})), chat_line("dup", json!({}))].join("\n"),
        chat_line("ok", json!({})).replace("POST", "GET"),
        chat_line("ok", json!({})).replace("/v1/chat/completions", "/v1/embeddings"),
        chat_line("ok", json!({})).replace("\"max_tokens\":16", "\"x\":1"),
        "not json".to_owned(),
        String::new(),
    ];
    for lines in cases {
        let error = submit(&server, batch_request(&input), &lines)
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{lines}"
        );
    }
    let mut foreign = batch_request(&input);
    foreign.input_file_id = "file_01".to_owned();
    let mut expiring = batch_request(&input);
    expiring.output_expires_after = Some(json!({"anchor": "created_at", "seconds": 3600}));
    let mut other_endpoint = batch_request(&input);
    other_endpoint.endpoint = "/v1/embeddings".to_owned();
    for request in [foreign, expiring, other_endpoint] {
        let error = submit(&server, request, &chat_line("ok", json!({})))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_batch_the_upstream_names_by_a_foreign_id_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    let input = stored_input(&server).await;
    let mut answer = batch_object("in_progress", [1, 0, 0, 0, 0], None);
    answer["id"] = json!("../v1/files");
    server.queue(Reply::json(200, &answer));
    let error = submit(&server, batch_request(&input), &chat_line("ok", json!({})))
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

async fn poll(server: &RecordingServer) -> Result<JobPoll<batches::Batch>, UpstreamError> {
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds) = (target.view(), credentials());
    adapter()
        .poll(&view, &creds, &ProviderJobRef::new(BATCH))
        .await
}

fn terminal(polled: JobPoll<batches::Batch>) -> (batches::Batch, JobTerminal) {
    match polled {
        JobPoll::Terminal(batch, terminal) => (batch, terminal),
        JobPoll::Running(_) | JobPoll::NotFound => panic!("the batch is not terminal"),
    }
}

#[tokio::test]
async fn a_running_batch_reports_its_progress_and_has_no_files() {
    for (status, literal) in [("in_progress", "in_progress"), ("canceling", "cancelling")] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(
            200,
            &batch_object(status, [3, 1, 1, 0, 0], None),
        ));
        let JobPoll::Running(batch) = poll(&server).await.unwrap() else {
            panic!("{status} is not terminal");
        };
        assert_eq!(batch.status, literal);
        assert!(batch.output_file_id.value().is_none());
        assert!(batch.error_file_id.value().is_none());
        let counts = batch.request_counts.unwrap();
        assert_eq!((counts.total, counts.completed, counts.failed), (5, 1, 1));
        assert_eq!(
            server.requests()[0].path,
            format!("/v1/messages/batches/{BATCH}")
        );
    }
}

#[tokio::test]
async fn an_ended_batch_is_terminal_with_the_files_its_rows_call_for() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &batch_object("ended", [0, 3, 1, 1, 1], None),
    ));
    let (batch, ended) = terminal(poll(&server).await.unwrap());
    assert_eq!(
        (batch.status.as_str(), ended),
        ("completed", JobTerminal::Completed)
    );
    assert_eq!(
        batch.output_file_id.value().map(String::as_str),
        Some(format!("batch-out/{BATCH}").as_str())
    );
    assert_eq!(
        batch.error_file_id.value().map(String::as_str),
        Some(format!("batch-error/{BATCH}").as_str())
    );
    let counts = batch.request_counts.unwrap();
    assert_eq!((counts.total, counts.completed, counts.failed), (6, 3, 3));

    let only_ok = RecordingServer::start().await.unwrap();
    only_ok.queue(Reply::json(
        200,
        &batch_object("ended", [0, 2, 0, 0, 0], None),
    ));
    let (batch, _) = terminal(poll(&only_ok).await.unwrap());
    assert!(batch.output_file_id.value().is_some());
    assert!(batch.error_file_id.value().is_none());

    let only_failed = RecordingServer::start().await.unwrap();
    only_failed.queue(Reply::json(
        200,
        &batch_object("ended", [0, 0, 2, 0, 0], None),
    ));
    let (batch, ended) = terminal(poll(&only_failed).await.unwrap());
    assert_eq!(ended, JobTerminal::Completed);
    assert!(batch.output_file_id.value().is_none());
    assert!(batch.error_file_id.value().is_some());
}

#[tokio::test]
async fn an_ended_batch_is_cancelled_when_a_cancel_began_and_expired_when_every_row_expired() {
    let cancelled = RecordingServer::start().await.unwrap();
    cancelled.queue(Reply::json(
        200,
        &batch_object("ended", [0, 1, 0, 2, 0], Some("2026-11-13T01:00:00Z")),
    ));
    let (batch, ended) = terminal(poll(&cancelled).await.unwrap());
    assert_eq!(
        (batch.status.as_str(), ended),
        ("cancelled", JobTerminal::Cancelled)
    );

    let expired = RecordingServer::start().await.unwrap();
    expired.queue(Reply::json(
        200,
        &batch_object("ended", [0, 0, 0, 0, 4], None),
    ));
    let (batch, ended) = terminal(poll(&expired).await.unwrap());
    assert_eq!(
        (batch.status.as_str(), ended),
        ("expired", JobTerminal::Expired)
    );

    let partly = RecordingServer::start().await.unwrap();
    partly.queue(Reply::json(
        200,
        &batch_object("ended", [0, 1, 0, 0, 3], None),
    ));
    let (_, ended) = terminal(poll(&partly).await.unwrap());
    assert_eq!(ended, JobTerminal::Completed);
}

#[tokio::test]
async fn a_poll_that_names_another_batch_or_a_missing_one_is_judged_not_trusted() {
    let server = RecordingServer::start().await.unwrap();
    let mut other = batch_object("ended", [0, 1, 0, 0, 0], None);
    other["id"] = json!("msgbatch_other");
    server.queue(Reply::json(200, &other));
    let error = poll(&server).await.map(drop).unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);

    let missing = RecordingServer::start().await.unwrap();
    missing.queue(Reply::json(
        404,
        &json!({"type": "error", "error": {"type": "not_found_error", "message": "gone"}}),
    ));
    assert!(matches!(poll(&missing).await.unwrap(), JobPoll::NotFound));

    let unknown = RecordingServer::start().await.unwrap();
    unknown.queue(Reply::json(
        200,
        &batch_object("archived", [0, 1, 0, 0, 0], None),
    ));
    assert!(matches!(poll(&unknown).await.unwrap(), JobPoll::Running(_)));
}

#[tokio::test]
async fn a_cancel_is_posted_and_an_ended_batch_is_already_terminal() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &batch_object("canceling", [1, 0, 0, 0, 0], Some("2026-11-13T01:00:00Z")),
    ));
    for status in [400, 409] {
        server.queue(Reply::json(
            status,
            &json!({"type": "error", "error": {"type": "invalid_request_error", "message": "ended"}}),
        ));
    }
    server.queue(Reply::json(
        500,
        &json!({"type": "error", "error": {"type": "api_error", "message": "boom"}}),
    ));
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds) = (target.view(), credentials());
    let adapter = adapter();
    let job = ProviderJobRef::new(BATCH);
    assert_eq!(
        adapter.cancel(&view, &creds, &job).await.unwrap(),
        CancelAck::Accepted
    );
    for _ in 0..2 {
        assert_eq!(
            adapter.cancel(&view, &creds, &job).await.unwrap(),
            CancelAck::AlreadyTerminal
        );
    }
    assert_eq!(
        adapter.cancel(&view, &creds, &job).await.unwrap_err().class,
        UpstreamErrorClass::Server
    );
    assert!(server.requests().iter().all(|request| {
        request.method == "POST" && request.path == format!("/v1/messages/batches/{BATCH}/cancel")
    }));
}

#[tokio::test]
async fn a_job_reference_that_is_not_a_batch_id_never_reaches_the_upstream() {
    let server = RecordingServer::start().await.unwrap();
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds) = (target.view(), credentials());
    let adapter = adapter();
    for id in [
        "",
        "msgbatch_",
        "msgbatch_a/b",
        "msgbatch_../x",
        "batch_01",
        "https://evil.example.com",
    ] {
        let job = ProviderJobRef::new(id);
        assert!(adapter.poll(&view, &creds, &job).await.is_err(), "{id}");
        assert!(adapter.cancel(&view, &creds, &job).await.is_err(), "{id}");
    }
    assert!(server.requests().is_empty());
}

fn message(id: &str, text: &str, input: u64, output: u64) -> Value {
    json!({
        "id": id, "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": input, "output_tokens": output,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    })
}

fn results(rows: &[Value]) -> Reply {
    let body: String = rows.iter().map(|row| format!("{row}\n")).collect();
    Reply::bytes("application/x-jsonl", body.as_bytes())
}

fn succeeded(custom_id: &str, message: Value) -> Value {
    json!({"custom_id": custom_id, "result": {"type": "succeeded", "message": message}})
}

fn failed(custom_id: &str, kind: &str) -> Value {
    let mut result = json!({"type": kind});
    if kind == "errored" {
        result["error"] = json!({"type": "error", "error": {"type": "api_error", "message": "internal-db-host-10.0.0.7"}});
    }
    json!({"custom_id": custom_id, "result": result})
}

async fn finalize(server: &RecordingServer) -> Result<litellm_domain::usage::Usage, UpstreamError> {
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds) = (target.view(), credentials());
    let status = batches::Batch {
        id: BATCH.to_owned(),
        status: "completed".to_owned(),
        object: None,
        endpoint: None,
        input_file_id: None,
        completion_window: None,
        output_file_id: litellm_protocol::Nullable::Absent,
        error_file_id: litellm_protocol::Nullable::Absent,
        request_counts: None,
        extra: Default::default(),
    };
    adapter()
        .finalize(&view, &creds, &ProviderJobRef::new(BATCH), &status)
        .await
}

#[tokio::test]
async fn a_finished_batch_is_billed_by_the_usage_of_its_answered_rows_at_the_batch_tier() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &batch_object("ended", [0, 2, 1, 1, 1], None),
    ));
    server.queue(results(&[
        succeeded("b", message("msg_b", "two", 30, 7)),
        failed("c", "errored"),
        succeeded("a", message("msg_a", "one", 10, 5)),
        failed("d", "expired"),
        failed("e", "canceled"),
    ]));
    let usage = finalize(&server).await.unwrap();
    assert_eq!(usage.input_uncached, 40);
    assert_eq!(usage.output_text, 12);
    assert_eq!(usage.requests, 2);
    assert_eq!(usage.service_tier, ServiceTier::Batch);
    let paths: Vec<String> = server.requests().iter().map(|r| r.path.clone()).collect();
    assert_eq!(
        paths,
        [
            format!("/v1/messages/batches/{BATCH}"),
            format!("/v1/messages/batches/{BATCH}/results"),
        ]
    );
}

#[tokio::test]
async fn cache_creation_and_reads_of_the_rows_are_summed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &batch_object("ended", [0, 2, 0, 0, 0], None),
    ));
    let mut cached = message("msg_a", "one", 10, 5);
    cached["usage"]["cache_creation_input_tokens"] = json!(100);
    cached["usage"]["cache_read_input_tokens"] = json!(40);
    let mut again = message("msg_b", "two", 10, 5);
    again["usage"]["cache_creation_input_tokens"] = json!(60);
    again["usage"]["cache_read_input_tokens"] = json!(2);
    server.queue(results(&[succeeded("a", cached), succeeded("b", again)]));
    let usage = finalize(&server).await.unwrap();
    assert_eq!(usage.cache_read, 42);
    assert_eq!(usage.cache_write_5m + usage.cache_write_1h, 160);
    assert_eq!(usage.input_uncached, 20);
}

#[tokio::test]
async fn a_batch_without_an_answered_row_is_zero_and_never_reads_the_results() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &batch_object("ended", [0, 0, 2, 0, 1], None),
    ));
    let usage = finalize(&server).await.unwrap();
    assert_eq!(
        (usage.requests, usage.input_uncached, usage.output_text),
        (0, 0, 0)
    );
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn a_batch_that_has_not_ended_or_whose_results_disagree_with_its_counts_is_not_settled() {
    let running = RecordingServer::start().await.unwrap();
    running.queue(Reply::json(
        200,
        &batch_object("in_progress", [1, 1, 0, 0, 0], None),
    ));
    assert_eq!(
        finalize(&running).await.unwrap_err().class,
        UpstreamErrorClass::Server
    );

    let short = RecordingServer::start().await.unwrap();
    short.queue(Reply::json(
        200,
        &batch_object("ended", [0, 2, 0, 0, 0], None),
    ));
    short.queue(results(&[succeeded("a", message("msg_a", "one", 10, 5))]));
    assert_eq!(
        finalize(&short).await.unwrap_err().class,
        UpstreamErrorClass::Server
    );

    let unknown = RecordingServer::start().await.unwrap();
    unknown.queue(Reply::json(
        200,
        &batch_object("ended", [0, 1, 0, 0, 0], None),
    ));
    unknown.queue(results(&[
        json!({"custom_id": "a", "result": {"type": "mystery"}}),
    ]));
    assert_eq!(
        finalize(&unknown).await.unwrap_err().class,
        UpstreamErrorClass::Server
    );
}

#[tokio::test]
async fn a_row_whose_usage_cannot_be_read_counts_as_a_request_without_tokens() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &batch_object("ended", [0, 2, 0, 0, 0], None),
    ));
    let mut unreadable = message("msg_b", "two", 1, 1);
    unreadable["usage"] = Value::Null;
    server.queue(results(&[
        succeeded("a", message("msg_a", "one", 10, 5)),
        succeeded("b", unreadable),
    ]));
    let usage = finalize(&server).await.unwrap();
    assert_eq!(
        (usage.requests, usage.input_uncached, usage.output_text),
        (2, 10, 5)
    );
}

async fn read_file(server: &RecordingServer, reference: &str) -> Result<Vec<Value>, UpstreamError> {
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds) = (target.view(), credentials());
    let mut stream = adapter()
        .content_on(&view, &creds, &ProviderResourceRef::new(reference))
        .await?;
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        bytes.extend_from_slice(&chunk?);
    }
    Ok(bytes
        .split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect())
}

#[tokio::test]
async fn the_output_file_holds_the_answered_rows_as_openai_rows() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(results(&[
        succeeded("b", message("msg_b", "two", 30, 7)),
        failed("c", "errored"),
        succeeded("a", message("msg_a", "one", 10, 5)),
    ]));
    let rows = read_file(&server, &format!("batch-out/{BATCH}"))
        .await
        .unwrap();
    assert_eq!(rows.len(), 2);
    let ids: Vec<&str> = rows
        .iter()
        .map(|row| row["custom_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["b", "a"]);
    for (row, text, request) in [(&rows[0], "two", "msg_b"), (&rows[1], "one", "msg_a")] {
        assert!(row["id"].as_str().unwrap().starts_with("batch_req_"));
        assert_eq!(row["error"], Value::Null);
        assert_eq!(row["response"]["status_code"], 200);
        assert_eq!(row["response"]["request_id"], request);
        assert_eq!(row["response"]["body"]["object"], "chat.completion");
        assert_eq!(
            row["response"]["body"]["choices"][0]["message"]["content"],
            text
        );
    }
    assert_eq!(rows[0]["response"]["body"]["usage"]["prompt_tokens"], 30);
    assert_eq!(
        server.requests()[0].path,
        format!("/v1/messages/batches/{BATCH}/results")
    );
}

#[tokio::test]
async fn the_error_file_holds_the_failed_rows_with_fixed_messages() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(results(&[
        succeeded("a", message("msg_a", "one", 10, 5)),
        failed("c", "errored"),
        failed("d", "expired"),
        failed("e", "canceled"),
    ]));
    let rows = read_file(&server, &format!("batch-error/{BATCH}"))
        .await
        .unwrap();
    let seen: Vec<(&str, &str)> = rows
        .iter()
        .map(|row| {
            (
                row["custom_id"].as_str().unwrap(),
                row["error"]["code"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        seen,
        [
            ("c", "upstream_error"),
            ("d", "batch_expired"),
            ("e", "batch_cancelled")
        ]
    );
    assert!(rows.iter().all(|row| row["response"] == Value::Null));
    assert!(
        !serde_json::to_string(&rows)
            .unwrap()
            .contains("internal-db-host")
    );
}

#[tokio::test]
async fn a_virtual_result_file_of_a_foreign_batch_id_never_reaches_the_upstream() {
    let server = RecordingServer::start().await.unwrap();
    for reference in [
        "batch-out/",
        "batch-out/msgbatch_",
        "batch-out/../files/file_01",
        "batch-out/msgbatch_a/b",
        "batch-error/file_01",
        "batch-out/https://evil.example.com",
    ] {
        let error = read_file(&server, reference).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{reference}"
        );
    }
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds) = (target.view(), credentials());
    let virtual_file = ProviderResourceRef::new(format!("batch-out/{BATCH}"));
    assert_eq!(
        adapter()
            .delete_on(&view, &creds, &virtual_file)
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_batch_call_without_header_credentials_is_refused_unsent() {
    let server = RecordingServer::start().await.unwrap();
    let input = stored_input(&server).await;
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, span) = (target.view(), tracing::Span::none());
    let none = ResolvedCredentials::None;
    let error = adapter()
        .submit_stored(
            call(batch_request(&input), &view, &none, &span),
            chat_line("ok", json!({})).as_bytes(),
        )
        .await
        .unwrap_err();
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    let polled = adapter()
        .poll(&view, &none, &ProviderJobRef::new(BATCH))
        .await
        .map(drop)
        .unwrap_err();
    assert_eq!(polled.class, UpstreamErrorClass::Auth);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn the_batches_port_takes_its_requests_inline_and_refuses_a_file_reference() {
    let server = RecordingServer::start().await.unwrap();
    let input = stored_input(&server).await;
    let ports = adapter().ports();
    let batches = ports.families.batches.expect("anthropic serves batches");
    assert!(batches.takes_stored_lines());
    let target = Target::new("anthropic", &server.base_url(), MODEL);
    let (view, creds, span) = (target.view(), credentials(), tracing::Span::none());
    let error = batches
        .submit(call(batch_request(&input), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
}
