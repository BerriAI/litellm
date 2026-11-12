//! P5 Task 23: the anthropic Files API (design §7.4.2 E-P5T23-2). The upstream is a recording
//! server, the shapes follow https://platform.claude.com/docs/en/build-with-claude/files (checked
//! 2026-11-12, doc example, not recorded). The facts not verified live are in live register 43.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Created, DeleteOutcome, FilesProvider, ProviderResourceRef, ResolvedCredentials, Upload,
    UploadPart,
};
use litellm_protocol::files;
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
        upload(json!({"purpose": "batch"}), vec![part("file")]),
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
