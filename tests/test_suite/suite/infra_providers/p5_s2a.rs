//! The mistral services the shipped spec adds beyond S1 (plan P5 Task 19a, design §7.4.2): OCR,
//! files and batch jobs. Each call is checked against the spec the gateway ships. Wire facts come
//! from the Mistral API references (https://docs.mistral.ai/api/endpoint/ocr, /files and /batch),
//! checked 2026-11-11, doc examples, not recorded. The batch output rows are not documented there,
//! so the rows below are the OpenAI row shape, a live fact pending in the acceptance register.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::jobs::JobTerminal;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceTier, ServiceUnit};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_infra_providers_compat::services::SERVICE_IMPLS;
use litellm_infra_providers_compat::spec::ProviderSpec;
use litellm_infra_providers_compat::validate::validate_services;
use litellm_ports::provider::{
    BatchesProvider, CancelAck, DeleteOutcome, FilesProvider, JobPoll, OcrProvider, ProviderJobRef,
    ProviderResourceRef, ResolvedCredentials, Upload, UploadPart, UpstreamError,
};
use litellm_protocol::{batches, ocr};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

fn spec_text(id: &str) -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == id)
        .map(|(_, text)| *text)
        .unwrap()
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new(model: &str) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        let adapter = adapter(spec_text("mistral"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        Rig {
            target: Target::new("mistral", &base, model),
            server,
            adapter,
            creds,
        }
    }
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn ocr_request(document: Value) -> ocr::Request {
    serde_json::from_value(json!({"model": "group", "document": document})).unwrap()
}

fn batch_request(extra: Value) -> batches::CreateRequest {
    let mut body = json!({
        "input_file_id": "file-in", "endpoint": "/v1/chat/completions", "completion_window": "24h"
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

fn job(status: &str, extra: Value) -> Value {
    let mut body = json!({
        "id": "job-1", "object": "batch", "endpoint": "/v1/chat/completions", "status": status,
        "input_files": ["file-in"], "total_requests": 4, "completed_requests": 4,
        "succeeded_requests": 3, "failed_requests": 1, "errors": [], "created_at": 1_700_000_000,
        "output_file": null, "error_file": null, "model": "mistral-small-latest"
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn row(id: &str, status: u64, usage: Value) -> String {
    json!({"custom_id": id, "response": {"status_code": status, "body": {"usage": usage}}})
        .to_string()
}

#[tokio::test]
async fn mistral_ocr_pages_processed_is_the_authoritative_unit() {
    let rig = Rig::new("mistral-ocr-latest").await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "pages": [{"index": 0, "markdown": "a"}, {"index": 1, "markdown": "b"}],
            "model": "mistral-ocr-latest",
            "usage_info": {"pages_processed": 3, "doc_size_bytes": null}
        }),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = ocr_request(
        json!({"type": "document_url", "document_url": "data:application/pdf;base64,JVBERi0="}),
    );
    let (response, usage) = rig
        .adapter
        .ocr(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.pages.len(), 2);
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::OcrPages)
            .map(|quantity| quantity.value()),
        Some(Decimal::from(3))
    );
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/ocr");
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    assert_eq!(sent.json()["model"], "mistral-ocr-latest");
}

#[tokio::test]
async fn mistral_ocr_url_document_goes_through_url_policy() {
    let rig = Rig::new("mistral-ocr-latest").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for document in [
        json!({"type": "document_url", "document_url": "https://evil.test/a.pdf"}),
        json!({"type": "image_url", "image_url": {"url": "http://127.0.0.1/a.png"}}),
    ] {
        let Err(error) = rig
            .adapter
            .ocr(call(
                ocr_request(document.clone()),
                &view,
                &rig.creds,
                &span,
            ))
            .await
        else {
            panic!("refused: {document}");
        };
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn mistral_files_upload_streams_without_buffering() {
    let rig = Rig::new("mistral-small-latest").await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "id": "f-1", "object": "file", "bytes": null, "created_at": 1_700_000_000,
            "filename": "rows.jsonl", "purpose": "batch", "sample_type": "batch_request",
            "source": "upload"
        }),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let chunks = futures_util::stream::iter([
        Ok(Bytes::from_static(b"{\"custom_id\":\"1\"}\n")),
        Ok(Bytes::from_static(b"{\"custom_id\":\"2\"}\n")),
    ])
    .boxed();
    let upload = Upload {
        fields: serde_json::from_value(json!({"purpose": "batch"})).unwrap(),
        files: vec![UploadPart {
            field: "file".to_owned(),
            filename: Some("rows.jsonl".to_owned()),
            content_type: Some("application/jsonl".to_owned()),
            body: chunks,
        }],
    };
    let created = rig
        .adapter
        .create_on(call(upload, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), "f-1");
    assert_eq!(created.view.purpose.as_deref(), Some("batch"));
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/files")
    );
    let body = sent.text();
    assert!(body.contains("name=\"purpose\"\r\n\r\nbatch"));
    assert!(body.contains("name=\"file\"; filename=\"rows.jsonl\""));
    assert!(body.contains("{\"custom_id\":\"1\"}\n{\"custom_id\":\"2\"}\n"));
}

#[tokio::test]
async fn mistral_files_get_delete_and_content_use_the_files_paths() {
    let rig = Rig::new("mistral-small-latest").await;
    let view = rig.target.view();
    let file = ProviderResourceRef::new("f-1".to_owned());
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "f-1", "object": "file", "bytes": 7, "filename": "o.jsonl", "purpose": "batch"}),
    ));
    let got = rig.adapter.get_on(&view, &rig.creds, &file).await.unwrap();
    assert_eq!(got.bytes, Some(7));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "f-1", "object": "file", "deleted": true}),
    ));
    assert_eq!(
        rig.adapter
            .delete_on(&view, &rig.creds, &file)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    rig.server
        .queue(Reply::bytes("application/octet-stream", b"row1\nrow2\n"));
    let mut content = rig
        .adapter
        .content_on(&view, &rig.creds, &file)
        .await
        .unwrap();
    let mut bytes = Vec::new();
    while let Some(chunk) = content.next().await {
        bytes.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(bytes, b"row1\nrow2\n");
    let seen: Vec<(String, String)> = rig
        .server
        .requests()
        .into_iter()
        .map(|sent| (sent.method.clone(), sent.path.clone()))
        .collect();
    assert_eq!(
        seen,
        [
            ("GET".to_owned(), "/v1/files/f-1".to_owned()),
            ("DELETE".to_owned(), "/v1/files/f-1".to_owned()),
            ("GET".to_owned(), "/v1/files/f-1/content".to_owned()),
        ]
    );
}

#[tokio::test]
async fn mistral_batch_submit_sends_the_input_file_and_the_deployment_model() {
    let rig = Rig::new("mistral-small-latest").await;
    rig.server
        .queue(Reply::json(200, &job("QUEUED", json!({}))));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = batch_request(json!({"metadata": {"team": "a"}, "model": "client-chosen"}));
    let started = rig
        .adapter
        .submit(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(started.expose(), "job-1");
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/batch/jobs");
    assert_eq!(
        sent.json(),
        json!({
            "input_files": ["file-in"], "endpoint": "/v1/chat/completions",
            "model": "mistral-small-latest", "timeout_hours": 24, "metadata": {"team": "a"}
        })
    );
}

#[tokio::test]
async fn mistral_batch_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = Rig::new("mistral-small-latest").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"completion_window": "7d"}),
        json!({"completion_window": "0h"}),
        json!({"output_expires_after": {"anchor": "created_at", "seconds": 3600}}),
        json!({"agent_id": "a"}),
    ] {
        let error = rig
            .adapter
            .submit(call(batch_request(extra), &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn mistral_batch_poll_maps_status_literals_without_rewriting_them() {
    let rig = Rig::new("mistral-small-latest").await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("job-1".to_owned());
    let cases = [
        ("QUEUED", None),
        ("RUNNING", None),
        ("CANCELLATION_REQUESTED", None),
        ("SUCCESS", Some(JobTerminal::Completed)),
        ("FAILED", Some(JobTerminal::Failed)),
        ("TIMEOUT_EXCEEDED", Some(JobTerminal::Expired)),
        ("CANCELLED", Some(JobTerminal::Cancelled)),
    ];
    for (literal, terminal) in cases {
        rig.server.queue(Reply::json(
            200,
            &job(
                literal,
                json!({"output_file": "file-out", "error_file": "file-err"}),
            ),
        ));
        let polled = rig.adapter.poll(&view, &rig.creds, &job_ref).await.unwrap();
        let status = match (polled, terminal) {
            (JobPoll::Running(status), None) => status,
            (JobPoll::Terminal(status, ended), Some(expected)) => {
                assert_eq!(ended, expected, "{literal}");
                status
            }
            _ => panic!("wrong phase for {literal}"),
        };
        assert_eq!(status.status, literal);
        assert_eq!(
            status.output_file_id.value().map(String::as_str),
            Some("file-out")
        );
        assert_eq!(
            status.error_file_id.value().map(String::as_str),
            Some("file-err")
        );
        assert_eq!(status.input_file_id.as_deref(), Some("file-in"));
        let counts = status.request_counts.unwrap();
        assert_eq!((counts.total, counts.completed, counts.failed), (4, 3, 1));
    }
    assert!(
        rig.server
            .requests()
            .iter()
            .all(|sent| sent.method == "GET" && sent.path == "/v1/batch/jobs/job-1")
    );
}

#[tokio::test]
async fn mistral_batch_poll_of_an_unknown_job_is_not_found() {
    let rig = Rig::new("mistral-small-latest").await;
    rig.server
        .queue(Reply::json(404, &json!({"message": "not found"})));
    let view = rig.target.view();
    let polled = rig
        .adapter
        .poll(&view, &rig.creds, &ProviderJobRef::new("gone".to_owned()))
        .await
        .unwrap();
    assert!(matches!(polled, JobPoll::NotFound));
}

#[tokio::test]
async fn mistral_batch_cancel_posts_to_the_cancel_path_and_reads_409_as_ended() {
    let rig = Rig::new("mistral-small-latest").await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("job-1".to_owned());
    rig.server
        .queue(Reply::json(200, &job("CANCELLATION_REQUESTED", json!({}))));
    assert_eq!(
        rig.adapter
            .cancel(&view, &rig.creds, &job_ref)
            .await
            .unwrap(),
        CancelAck::Accepted
    );
    rig.server
        .queue(Reply::json(409, &json!({"message": "already ended"})));
    assert_eq!(
        rig.adapter
            .cancel(&view, &rig.creds, &job_ref)
            .await
            .unwrap(),
        CancelAck::AlreadyTerminal
    );
    assert!(
        rig.server
            .requests()
            .iter()
            .all(|sent| sent.method == "POST" && sent.path == "/v1/batch/jobs/job-1/cancel")
    );
}

#[tokio::test]
async fn mistral_batch_finalize_sums_the_usage_of_the_successful_rows() {
    let rig = Rig::new("mistral-small-latest").await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("job-1".to_owned());
    let output = [
        row(
            "1",
            200,
            json!({"prompt_tokens": 10, "completion_tokens": 4}),
        ),
        row(
            "2",
            200,
            json!({"prompt_tokens": 7, "completion_tokens": 3}),
        ),
        row("3", 200, json!(null)),
        row(
            "4",
            500,
            json!({"prompt_tokens": 900, "completion_tokens": 900}),
        ),
        json!({"custom_id": "5", "error": {"message": "bad"}, "response": null}).to_string(),
    ]
    .join("\n");
    rig.server
        .queue(Reply::bytes("application/jsonl", output.as_bytes()));
    rig.server.queue(Reply::bytes(
        "application/jsonl",
        row(
            "6",
            200,
            json!({"prompt_tokens": 1, "completion_tokens": 1}),
        )
        .as_bytes(),
    ));
    let status: batches::Batch = serde_json::from_value(json!({
        "id": "job-1", "status": "SUCCESS", "output_file_id": "file-out", "error_file_id": "file-err"
    }))
    .unwrap();
    let usage = rig
        .adapter
        .finalize(&view, &rig.creds, &job_ref, &status)
        .await
        .unwrap();
    assert_eq!(usage.service_tier, ServiceTier::Batch);
    assert_eq!(usage.input_uncached, 18);
    assert_eq!(usage.output_text, 8);
    assert_eq!(usage.requests, 4);
    let paths: Vec<String> = rig
        .server
        .requests()
        .iter()
        .map(|sent| sent.path.clone())
        .collect();
    assert_eq!(
        paths,
        ["/v1/files/file-out/content", "/v1/files/file-err/content"]
    );
}

#[tokio::test]
async fn mistral_batch_finalize_rejects_a_row_that_is_not_json() {
    let rig = Rig::new("mistral-small-latest").await;
    rig.server
        .queue(Reply::bytes("application/jsonl", b"not json\n"));
    let status: batches::Batch = serde_json::from_value(
        json!({"id": "job-1", "status": "SUCCESS", "output_file_id": "file-out"}),
    )
    .unwrap();
    let view = rig.target.view();
    let error = rig
        .adapter
        .finalize(
            &view,
            &rig.creds,
            &ProviderJobRef::new("job-1".to_owned()),
            &status,
        )
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[test]
fn native_service_impl_id_must_be_registered() {
    for (id, text) in BUILTIN_SPECS.iter() {
        let spec = ProviderSpec::from_toml(text).unwrap();
        assert!(
            validate_services(&spec, &SERVICE_IMPLS).is_empty(),
            "{id} names a native service that is not registered for it"
        );
    }
}

#[test]
fn the_mistral_spec_exposes_the_ocr_files_and_batches_ports() {
    let ports = adapter(spec_text("mistral")).ports();
    assert!(ports.families.ocr.is_some());
    assert!(ports.families.files.is_some());
    assert!(ports.families.batches.is_some());
}
