//! Manus files (plan P5 Task 33c): the two-step upload (a record under the key, then the bytes to
//! the upload URL Manus answered, without the key), retrieve, delete and content. The upstream is
//! `RecordingServer`, whose answers follow the reference gateway
//! (`litellm/llms/manus/files/transformation.py`, git a713ed6bab), reference behaviour, not
//! recorded.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_native::manus::{ManusAdapter, PROVIDER_ID, adapter, files_url};
use litellm_infra_providers_native::rest::RestDeps;
use litellm_ports::provider::{
    DeleteOutcome, FilesProvider, Provider, ProviderResourceRef, ResolvedCredentials, Upload,
    UploadPart, UpstreamError,
};
use litellm_protocol::files;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use super::azure_ai::{
    FixedClock, KEY, base_of, call, deployment_row, deployment_view, loopback, with_provider_params,
};
use super::wire::RealCatalog;

const MODEL: &str = "manus/manus-1.6";
const FILE: &str = "file-abc123";
const PDF: &[u8] = b"%PDF-1.7 bytes";

fn manus() -> ManusAdapter {
    adapter(RestDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
    })
}

fn part(field: &str, filename: Option<&str>) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: filename.map(str::to_owned),
        content_type: Some("application/pdf".to_owned()),
        body: futures_util::stream::once(async { Ok(Bytes::from_static(PDF)) }).boxed(),
    }
}

fn fields(body: Value) -> files::CreateRequest {
    serde_json::from_value(body).unwrap()
}

fn record(base: &str, upload_url: Option<&str>) -> Value {
    let mut answer = json!({
        "id": FILE,
        "object": "file",
        "filename": "doc.pdf",
        "status": "pending",
        "created_at": "2026-12-04T10:00:00Z",
        "upload_expires_at": "2026-12-04T11:00:00Z",
    });
    let url = upload_url.map_or_else(|| format!("{base}/upload/abc?sig=1"), str::to_owned);
    if upload_url != Some("") {
        answer["upload_url"] = json!(url);
    }
    answer
}

fn key(adapter: &ManusAdapter) -> ResolvedCredentials {
    adapter.credentials_for(&SecretValue::new(KEY)).unwrap()
}

async fn upload(
    adapter: &ManusAdapter,
    base: &str,
    request: files::CreateRequest,
    parts: Vec<UploadPart>,
    credentials: &ResolvedCredentials,
) -> Result<(String, files::File), UpstreamError> {
    let row = deployment_row(PROVIDER_ID, base, MODEL, with_provider_params(&[]));
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let created = adapter
        .create_on(call(
            Upload {
                fields: request,
                files: parts,
            },
            &view,
            credentials,
            &span,
        ))
        .await?;
    Ok((created.reference.expose().to_owned(), created.view))
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

#[test]
fn manus_files_url_takes_v1_unless_the_base_already_ends_in_it() {
    for (base, expected) in [
        ("https://api.manus.im", "https://api.manus.im/v1/files"),
        ("https://api.manus.im/", "https://api.manus.im/v1/files"),
        ("https://api.manus.im/v1", "https://api.manus.im/v1/files"),
        (
            "https://proxy.test/manus/v1/",
            "https://proxy.test/manus/v1/files",
        ),
    ] {
        assert_eq!(
            files_url(&Url::parse(base).unwrap()).as_str(),
            expected,
            "{base}"
        );
    }
}

#[test]
fn manus_ports_carry_the_files_family() {
    assert!(manus().ports().families.files.is_some());
}

#[tokio::test]
async fn manus_upload_creates_the_record_with_the_key_then_puts_the_bytes_to_the_upload_url_without_it()
 {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    server.queue(Reply::json(200, &record(&base, None)));
    server.queue(Reply::bytes("text/plain", b""));
    let adapter = manus();
    let (reference, view) = upload(
        &adapter,
        &base,
        fields(json!({"purpose": "user_data"})),
        vec![part("file", Some("doc.pdf"))],
        &key(&adapter),
    )
    .await
    .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v1/files")
    );
    assert_eq!(sent[0].header("api_key"), Some(KEY));
    assert_eq!(sent[0].header("content-type"), Some("application/json"));
    assert_eq!(sent[0].json(), json!({"filename": "doc.pdf"}));
    assert_eq!(
        (sent[1].method.as_str(), sent[1].path.as_str()),
        ("PUT", "/upload/abc")
    );
    assert_eq!(sent[1].query.as_deref(), Some("sig=1"));
    assert_eq!(
        sent[1].header("api_key"),
        None,
        "the key never goes to the upload URL"
    );
    assert_eq!(sent[1].header("authorization"), None);
    assert_eq!(sent[1].body.as_ref(), PDF);
    assert_eq!(reference, FILE);
    assert_eq!(view.id, FILE);
    assert_eq!(view.status.as_deref(), Some("uploaded"));
    assert_eq!(view.purpose.as_deref(), Some("user_data"));
    assert_eq!(view.filename.as_deref(), Some("doc.pdf"));
    assert_eq!(
        view.extra.get("created_at"),
        Some(&json!(1_796_378_400_i64))
    );
    assert!(
        view.extra.get("upload_url").is_none(),
        "the upload URL is not returned to the client"
    );
}

#[tokio::test]
async fn manus_upload_without_a_filename_names_the_file_by_the_clock() {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    server.queue(Reply::json(200, &record(&base, None)));
    server.queue(Reply::bytes("text/plain", b""));
    let adapter = manus();
    upload(
        &adapter,
        &base,
        fields(json!({"purpose": "assistants"})),
        vec![part("file", None)],
        &key(&adapter),
    )
    .await
    .unwrap();
    let name = server.requests()[0].json()["filename"]
        .as_str()
        .unwrap()
        .to_owned();
    let seconds = name.strip_prefix("file_").unwrap();
    assert!(seconds.parse::<i64>().is_ok(), "{name}");
}

#[tokio::test]
async fn manus_upload_refuses_an_expiry_extra_fields_and_other_parts_before_sending() {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    let adapter = manus();
    let credentials = key(&adapter);
    let cases: Vec<(Value, Vec<UploadPart>)> = vec![
        (
            json!({"purpose": "assistants", "expires_after": {"anchor": "created_at", "seconds": 3600}}),
            vec![part("file", Some("doc.pdf"))],
        ),
        (
            json!({"purpose": "assistants", "upload_url": "http://elsewhere.test/"}),
            vec![part("file", Some("doc.pdf"))],
        ),
        (
            json!({"purpose": "assistants"}),
            vec![part("other", Some("doc.pdf"))],
        ),
        (json!({"purpose": "assistants"}), Vec::new()),
        (
            json!({"purpose": "assistants"}),
            vec![part("file", Some("a.pdf")), part("file", Some("b.pdf"))],
        ),
    ];
    for (body, parts) in cases {
        let error = upload(&adapter, &base, fields(body.clone()), parts, &credentials)
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    let error = upload(
        &adapter,
        &base,
        fields(json!({"purpose": "assistants"})),
        vec![part("file", Some("doc.pdf"))],
        &ResolvedCredentials::None,
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn manus_upload_url_that_is_missing_or_not_a_plain_address_never_receives_the_bytes() {
    for upload_url in [
        "",
        "http://user:pw@127.0.0.1:9/upload",
        "ftp://127.0.0.1/upload",
    ] {
        let server = RecordingServer::start().await.unwrap();
        let base = server.base_url();
        server.queue(Reply::json(200, &record(&base, Some(upload_url))));
        let adapter = manus();
        let error = upload(
            &adapter,
            &base,
            fields(json!({"purpose": "assistants"})),
            vec![part("file", Some("doc.pdf"))],
            &key(&adapter),
        )
        .await
        .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{upload_url}");
        let sent = server.requests();
        assert_eq!(sent.len(), 1, "only the record was created: {upload_url}");
        assert_eq!(sent[0].method, "POST");
    }
}

#[tokio::test]
async fn manus_upload_answer_without_a_plain_file_id_is_unreadable() {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    let mut answer = record(&base, None);
    answer["id"] = json!("../files");
    server.queue(Reply::json(200, &answer));
    let adapter = manus();
    let error = upload(
        &adapter,
        &base,
        fields(json!({"purpose": "assistants"})),
        vec![part("file", Some("doc.pdf"))],
        &key(&adapter),
    )
    .await
    .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn manus_retrieve_delete_and_content_use_the_file_url_with_the_key() {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    server.queue(Reply::json(
        200,
        &json!({"id": FILE, "object": "file", "filename": "doc.pdf", "bytes": 14, "purpose": "assistants"}),
    ));
    server.queue(Reply::bytes("application/pdf", PDF));
    server.queue(Reply::json(
        200,
        &json!({"id": FILE, "object": "file", "deleted": true}),
    ));
    server.queue(Reply::json(404, &json!({"error": "not found"})));
    let adapter = manus();
    let credentials = key(&adapter);
    let row = deployment_row(PROVIDER_ID, &base, MODEL, with_provider_params(&[]));
    let url = base_of(&row);
    let view = deployment_view(&row, &url);
    let file = ProviderResourceRef::new(FILE);

    let read = adapter.get_on(&view, &credentials, &file).await.unwrap();
    assert_eq!(
        (read.id.as_str(), read.bytes, read.status.as_deref()),
        (FILE, Some(14), Some("uploaded"))
    );
    let mut content = adapter
        .content_on(&view, &credentials, &file)
        .await
        .unwrap();
    let mut body = Vec::new();
    while let Some(chunk) = content.next().await {
        body.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(body, PDF);
    assert_eq!(
        adapter.delete_on(&view, &credentials, &file).await.unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        adapter.delete_on(&view, &credentials, &file).await.unwrap(),
        DeleteOutcome::AlreadyGone
    );

    let sent = server.requests();
    let calls: Vec<(&str, &str)> = sent
        .iter()
        .map(|request| (request.method.as_str(), request.path.as_str()))
        .collect();
    let one = format!("/v1/files/{FILE}");
    let content_path = format!("/v1/files/{FILE}/content");
    assert_eq!(
        calls,
        [
            ("GET", one.as_str()),
            ("GET", content_path.as_str()),
            ("DELETE", one.as_str()),
            ("DELETE", one.as_str()),
        ]
    );
    assert!(
        sent.iter()
            .all(|request| request.header("api_key") == Some(KEY)
                && request.header("content-type") == Some("application/json"))
    );
}

#[tokio::test]
async fn manus_answers_naming_another_file_or_not_deleting_it_fail() {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    server.queue(Reply::json(
        200,
        &json!({"id": "file-other", "object": "file"}),
    ));
    server.queue(Reply::json(
        200,
        &json!({"id": FILE, "object": "file", "deleted": false}),
    ));
    let adapter = manus();
    let credentials = key(&adapter);
    let row = deployment_row(PROVIDER_ID, &base, MODEL, with_provider_params(&[]));
    let url = base_of(&row);
    let view = deployment_view(&row, &url);
    let file = ProviderResourceRef::new(FILE);
    let error = adapter
        .get_on(&view, &credentials, &file)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
    let error = adapter
        .delete_on(&view, &credentials, &file)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn manus_file_reference_that_is_not_a_plain_id_or_a_call_without_the_key_is_refused_before_sending()
 {
    let server = RecordingServer::start().await.unwrap();
    let base = server.base_url();
    let adapter = manus();
    let credentials = key(&adapter);
    let row = deployment_row(PROVIDER_ID, &base, MODEL, with_provider_params(&[]));
    let url = base_of(&row);
    let view = deployment_view(&row, &url);
    for id in ["../admin", "", "a/b", "file abc"] {
        let file = ProviderResourceRef::new(id);
        let error = adapter
            .get_on(&view, &credentials, &file)
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{id}"
        );
        let error = adapter
            .delete_on(&view, &credentials, &file)
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
        assert!(
            adapter
                .content_on(&view, &credentials, &file)
                .await
                .is_err()
        );
    }
    let file = ProviderResourceRef::new(FILE);
    let error = adapter
        .get_on(&view, &ResolvedCredentials::None, &file)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(server.requests().is_empty());
}
