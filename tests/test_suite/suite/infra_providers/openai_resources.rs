//! Task 21c: the OpenAI files, batches, fine-tuning and vector store adapters (plan Task 21c,
//! design §8.18.3): the request each port builds, the status literals it maps, the usage it sums
//! from batch files, and the failures it classifies. The upstream is a recording server whose
//! answers the tests write; the file rows below follow the shape of the Batch API's documented
//! output file (https://platform.openai.com/docs/api-reference/batch/request-output, checked
//! 2026-11-08, doc example, not recorded). Real provider bytes are `e2e::p4_openai_live`.

use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::ServiceTier;
use litellm_infra_providers_openai::{Flavor, OpenAiFamilies};
use litellm_ports::passthrough::{FaultKind, UpstreamFault};
use litellm_ports::provider::{
    BatchesProvider, CancelAck, DeleteOutcome, FilesProvider, FineTuningProvider, JobPoll,
    JobTerminal, Provider, ProviderJobRef, ProviderResourceRef, ResolvedCredentials,
    TrainingReport, Upload, VectorStoresProvider,
};
use litellm_protocol::{batches, files, fine_tuning, vector_stores};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::wire::{SECRET, ScriptedDialer, Target, bearer, call, header, openai_adapter};

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: OpenAiFamilies,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new() -> Rig {
        Rig::flavored(Flavor::OpenAi, "openai", "/v1", DeploymentParams::default()).await
    }

    async fn flavored(
        flavor: Flavor,
        provider: &str,
        prefix: &str,
        params: DeploymentParams,
    ) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}{prefix}", server.base_url());
        let target = Target::owned(provider, &base, "gpt-4o-mini", None, params);
        let dialer = ScriptedDialer::with(Err(UpstreamFault {
            kind: FaultKind::Connect,
            sent: false,
        }));
        Rig {
            server,
            target,
            adapter: openai_adapter(flavor, dialer),
            creds: bearer(),
        }
    }
}

fn upload_part(
    field: &str,
    name: &str,
    data: &'static [u8],
) -> litellm_ports::provider::UploadPart {
    litellm_ports::provider::UploadPart {
        field: field.to_owned(),
        filename: Some(name.to_owned()),
        content_type: Some("application/jsonl".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(bytes::Bytes::from_static(data))))
            .boxed(),
    }
}

fn create_file(
    extra: Value,
    parts: Vec<litellm_ports::provider::UploadPart>,
) -> Upload<files::CreateRequest> {
    let mut fields = json!({"purpose": "batch"});
    fields
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

fn file_json(id: &str) -> Value {
    json!({"id": id, "object": "file", "bytes": 3, "filename": "in.jsonl", "purpose": "batch"})
}

#[tokio::test]
async fn files_create_builds_multipart_with_boundary_purpose_and_expiry() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(200, &file_json("file-up1")));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let request = create_file(
        json!({"expires_after": {"anchor": "created_at", "seconds": 3600}}),
        vec![upload_part("file", "in.jsonl", b"{}\n")],
    );
    let created = FilesProvider::create_on(&rig.adapter, call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), "file-up1");
    assert_eq!(created.view.id, "file-up1");
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/files")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    let content_type = sent.header("content-type").unwrap();
    let boundary = content_type
        .strip_prefix("multipart/form-data; boundary=")
        .unwrap();
    let body = sent.text();
    assert!(body.starts_with(&format!("--{boundary}\r\n")));
    assert!(body.ends_with(&format!("--{boundary}--\r\n")));
    for expected in [
        "name=\"purpose\"\r\n\r\nbatch\r\n",
        "name=\"expires_after[anchor]\"\r\n\r\ncreated_at\r\n",
        "name=\"expires_after[seconds]\"\r\n\r\n3600\r\n",
        "name=\"file\"; filename=\"in.jsonl\"\r\nContent-Type: application/jsonl\r\n\r\n{}\n\r\n",
    ] {
        assert!(body.contains(expected), "{expected}");
    }
}

#[tokio::test]
async fn a_client_filename_cannot_break_out_of_its_header() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(200, &file_json("file-up1")));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let request = create_file(
        json!({}),
        vec![upload_part("file", "a\"; name=\"purpose\r\nx: y", b"{}")],
    );
    FilesProvider::create_on(&rig.adapter, call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    let body = rig.server.requests()[0].text();
    assert!(body.contains("filename=\"a%22; name=%22purpose%0D%0Ax: y\""));
    assert_eq!(body.matches("name=\"purpose\"").count(), 1);
}

#[tokio::test]
async fn files_create_refuses_a_part_it_does_not_know_and_a_second_file() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let span = tracing::Span::none();
    for parts in [
        vec![upload_part("evil", "a.jsonl", b"{}")],
        vec![
            upload_part("file", "a.jsonl", b"{}"),
            upload_part("file", "b.jsonl", b"{}"),
        ],
        Vec::new(),
    ] {
        let refused = FilesProvider::create_on(
            &rig.adapter,
            call(create_file(json!({}), parts), &view, &rig.creds, &span),
        )
        .await
        .unwrap_err();
        assert_eq!(refused.class, UpstreamErrorClass::BadRequest);
        assert!(!refused.sent);
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn files_content_streams_the_body_and_ids_are_path_segments() {
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::bytes("application/jsonl", b"line one\nline two\n"));
    let view = rig.target.view();
    let reference = ProviderResourceRef::new("file-a/../b");
    let mut chunks = rig
        .adapter
        .content_on(&view, &rig.creds, &reference)
        .await
        .unwrap();
    let mut got = Vec::new();
    while let Some(chunk) = chunks.next().await {
        got.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(got, b"line one\nline two\n");
    assert_eq!(
        rig.server.requests()[0].path,
        "/v1/files/file-a%2F..%2Fb/content"
    );
}

#[tokio::test]
async fn deleting_what_the_upstream_no_longer_has_is_reported_as_already_gone() {
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::json(200, &json!({"id": "file-1", "deleted": true})));
    rig.server.queue(Reply::json(
        404,
        &json!({"error": {"message": "No such File", "code": null}}),
    ));
    rig.server
        .queue(Reply::json(500, &json!({"error": {"message": "boom"}})));
    let view = rig.target.view();
    let file = ProviderResourceRef::new("file-1");
    assert_eq!(
        FilesProvider::delete_on(&rig.adapter, &view, &rig.creds, &file)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        FilesProvider::delete_on(&rig.adapter, &view, &rig.creds, &file)
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let failed = FilesProvider::delete_on(&rig.adapter, &view, &rig.creds, &file)
        .await
        .unwrap_err();
    assert_eq!(
        (failed.class, failed.status),
        (UpstreamErrorClass::Server, Some(500))
    );
    let requests = rig.server.requests();
    assert!(
        requests
            .iter()
            .all(|r| r.method == "DELETE" && r.path == "/v1/files/file-1")
    );
}

#[tokio::test]
async fn a_call_without_credentials_is_refused_and_nothing_is_sent() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let file = ProviderResourceRef::new("file-1");
    let refused = FilesProvider::get_on(&rig.adapter, &view, &ResolvedCredentials::None, &file)
        .await
        .unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::Auth);
    assert!(!refused.sent);
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn a_failed_call_carries_status_class_code_and_retry_hint() {
    let rig = Rig::new().await;
    rig.server.queue(
        Reply::json(
            429,
            &json!({"error": {"message": "quota", "type": "insufficient_quota", "code": "insufficient_quota"}}),
        )
        .with_header("retry-after", "3"),
    );
    let view = rig.target.view();
    let failed = FilesProvider::get_on(
        &rig.adapter,
        &view,
        &rig.creds,
        &ProviderResourceRef::new("file-1"),
    )
    .await
    .unwrap_err();
    assert_eq!(failed.class, UpstreamErrorClass::RateLimited);
    assert_eq!(failed.status, Some(429));
    assert_eq!(failed.provider_code.as_deref(), Some("insufficient_quota"));
    assert_eq!(failed.retry_after, Some(std::time::Duration::from_secs(3)));
    assert!(failed.sent);
}

#[tokio::test]
async fn azure_sends_below_openai_v1_with_the_configured_api_version() {
    let mut params = DeploymentParams::default();
    params
        .provider
        .insert("api_version".to_owned(), "preview".to_owned());
    let rig = Rig::flavored(Flavor::Azure, "azure", "", params).await;
    rig.server.queue(Reply::json(200, &file_json("file-1")));
    let view = rig.target.view();
    let creds = header("api-key", SECRET);
    FilesProvider::get_on(
        &rig.adapter,
        &view,
        &creds,
        &ProviderResourceRef::new("file-1"),
    )
    .await
    .unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/openai/v1/files/file-1");
    assert_eq!(sent.query.as_deref(), Some("api-version=preview"));
    assert_eq!(sent.header("api-key"), Some(SECRET));
    assert_eq!(sent.header("authorization"), None);
}

fn batch_request() -> batches::CreateRequest {
    serde_json::from_value(json!({
        "input_file_id": "file-in", "endpoint": "/v1/chat/completions",
        "completion_window": "24h", "metadata": {"k": "v"}
    }))
    .unwrap()
}

#[tokio::test]
async fn batches_submit_builds_input_file_id_endpoint_and_window() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "batch_1", "status": "validating", "object": "batch"}),
    ));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let job = BatchesProvider::submit(
        &rig.adapter,
        call(batch_request(), &view, &rig.creds, &span),
    )
    .await
    .unwrap();
    assert_eq!(job.expose(), "batch_1");
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/batches")
    );
    assert_eq!(
        sent.json(),
        json!({"input_file_id": "file-in", "endpoint": "/v1/chat/completions",
               "completion_window": "24h", "metadata": {"k": "v"}})
    );
}

#[tokio::test]
async fn batches_poll_maps_status_literals_to_job_poll() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job = ProviderJobRef::new("batch_1");
    let cases = [
        ("validating", None),
        ("in_progress", None),
        ("finalizing", None),
        ("cancelling", None),
        ("a_status_from_the_future", None),
        ("completed", Some(JobTerminal::Completed)),
        ("failed", Some(JobTerminal::Failed)),
        ("expired", Some(JobTerminal::Expired)),
        ("cancelled", Some(JobTerminal::Cancelled)),
    ];
    for (status, terminal) in cases {
        rig.server.queue(Reply::json(
            200,
            &json!({"id": "batch_1", "status": status}),
        ));
        let polled = BatchesProvider::poll(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap();
        match (polled, terminal) {
            (JobPoll::Running(batch), None) => assert_eq!(batch.status, status),
            (JobPoll::Terminal(batch, end), Some(expected)) => {
                assert_eq!((batch.status.as_str(), end), (status, expected));
            }
            _ => panic!("{status}"),
        }
    }
    rig.server
        .queue(Reply::json(404, &json!({"error": {"message": "gone"}})));
    assert!(matches!(
        BatchesProvider::poll(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap(),
        JobPoll::NotFound
    ));
    assert_eq!(rig.server.requests()[0].path, "/v1/batches/batch_1");
}

#[tokio::test]
async fn batches_cancel_of_an_ended_batch_is_already_terminal() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "batch_1", "status": "cancelling"}),
    ));
    rig.server.queue(Reply::json(
        409,
        &json!({"error": {"message": "Cannot cancel a batch with status 'completed'."}}),
    ));
    let view = rig.target.view();
    let job = ProviderJobRef::new("batch_1");
    assert_eq!(
        BatchesProvider::cancel(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap(),
        CancelAck::Accepted
    );
    assert_eq!(
        BatchesProvider::cancel(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap(),
        CancelAck::AlreadyTerminal
    );
    assert_eq!(rig.server.requests()[0].path, "/v1/batches/batch_1/cancel");
}

fn row(status: u64, body: Value) -> String {
    format!(
        "{}\n",
        json!({"id": "batch_req_1", "custom_id": "request-1",
               "response": {"status_code": status, "request_id": "req_1", "body": body},
               "error": null})
    )
}

#[tokio::test]
async fn batches_finalize_reads_output_and_error_files_line_by_line() {
    let rig = Rig::new().await;
    let chat = |prompt: u64, cached: u64, completion: u64, reasoning: u64| {
        json!({"usage": {"prompt_tokens": prompt, "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning}}})
    };
    let output = [
        row(200, chat(100, 40, 30, 10)),
        row(
            200,
            json!({"usage": {"input_tokens": 5, "output_tokens": 2}}),
        ),
        row(400, chat(9_999, 0, 9_999, 0)),
        row(200, json!({"id": "no usage here"})),
    ]
    .concat();
    let errors = row(200, chat(1, 0, 1, 0));
    rig.server
        .queue(Reply::bytes("application/jsonl", output.as_bytes()));
    rig.server
        .queue(Reply::bytes("application/jsonl", errors.as_bytes()));
    let view = rig.target.view();
    let status: batches::Batch = serde_json::from_value(json!({
        "id": "batch_1", "status": "completed",
        "output_file_id": "file-out", "error_file_id": "file-err"
    }))
    .unwrap();
    let usage = BatchesProvider::finalize(
        &rig.adapter,
        &view,
        &rig.creds,
        &ProviderJobRef::new("batch_1"),
        &status,
    )
    .await
    .unwrap();
    assert_eq!(usage.input_uncached, (100 - 40) + 5 + 1);
    assert_eq!(usage.cache_read, 40);
    assert_eq!(usage.output_text, (30 - 10) + 2 + 1);
    assert_eq!(usage.output_reasoning, 10);
    assert_eq!(usage.requests, 4);
    assert_eq!(usage.service_tier, ServiceTier::Batch);
    let paths: Vec<_> = rig
        .server
        .requests()
        .iter()
        .map(|r| r.path.clone())
        .collect();
    assert_eq!(
        paths,
        ["/v1/files/file-out/content", "/v1/files/file-err/content"]
    );
}

#[tokio::test]
async fn batches_finalize_of_a_batch_without_files_reads_nothing() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let status: batches::Batch =
        serde_json::from_value(json!({"id": "b", "status": "failed", "output_file_id": null}))
            .unwrap();
    let usage = BatchesProvider::finalize(
        &rig.adapter,
        &view,
        &rig.creds,
        &ProviderJobRef::new("b"),
        &status,
    )
    .await
    .unwrap();
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.requests),
        (0, 0, 0)
    );
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn fine_tuning_submit_builds_the_job_on_the_deployments_model() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "ftjob-1", "status": "validating_files", "object": "fine_tuning.job"}),
    ));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let request: fine_tuning::CreateRequest = serde_json::from_value(json!({
        "model": "the-clients-group", "training_file": "file-t",
        "hyperparameters": {"n_epochs": 2}, "suffix": "x"
    }))
    .unwrap();
    let job = FineTuningProvider::submit(&rig.adapter, call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(job.expose(), "ftjob-1");
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/fine_tuning/jobs");
    assert_eq!(
        sent.json(),
        json!({"model": "gpt-4o-mini", "training_file": "file-t",
               "hyperparameters": {"n_epochs": 2}, "suffix": "x"})
    );
}

#[tokio::test]
async fn fine_tuning_poll_cancel_and_report() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job = ProviderJobRef::new("ftjob-1");
    for (status, terminal) in [
        ("running", None),
        ("succeeded", Some(JobTerminal::Completed)),
        ("failed", Some(JobTerminal::Failed)),
        ("cancelled", Some(JobTerminal::Cancelled)),
    ] {
        rig.server.queue(Reply::json(
            200,
            &json!({"id": "ftjob-1", "status": status}),
        ));
        let polled = FineTuningProvider::poll(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap();
        assert_eq!(
            matches!(&polled, JobPoll::Terminal(_, end) if Some(*end) == terminal),
            terminal.is_some(),
            "{status}"
        );
    }
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "ftjob-1", "status": "cancelled"}),
    ));
    assert_eq!(
        FineTuningProvider::cancel(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap(),
        CancelAck::Accepted
    );
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/fine_tuning/jobs/ftjob-1");
    assert_eq!(requests[4].path, "/v1/fine_tuning/jobs/ftjob-1/cancel");
    let report = |status: &str, trained: Value| -> fine_tuning::FineTuningJob {
        serde_json::from_value(json!({"id": "j", "status": status, "trained_tokens": trained}))
            .unwrap()
    };
    for (job_status, expected) in [
        (
            report("succeeded", json!(4200)),
            TrainingReport::Tokens(4200),
        ),
        (report("cancelled", json!(0)), TrainingReport::Tokens(0)),
        (report("queued", Value::Null), TrainingReport::NotStarted),
        (
            report("validating_files", Value::Null),
            TrainingReport::NotStarted,
        ),
        (report("cancelled", Value::Null), TrainingReport::Unreported),
        (report("failed", Value::Null), TrainingReport::Unreported),
    ] {
        let got = FineTuningProvider::finalize(&rig.adapter, &view, &rig.creds, &job, &job_status)
            .await
            .unwrap();
        assert_eq!(got, expected, "{}", job_status.status);
    }
}

#[tokio::test]
async fn vector_store_create_and_search_build_expected_requests() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "vs_1", "object": "vector_store", "status": "in_progress"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"object": "vector_store.search_results.page", "data": [], "has_more": false}),
    ));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let create: vector_stores::CreateRequest =
        serde_json::from_value(json!({"name": "docs", "file_ids": ["file-1"]})).unwrap();
    let created =
        VectorStoresProvider::create_on(&rig.adapter, call(create, &view, &rig.creds, &span))
            .await
            .unwrap();
    assert_eq!(created.reference.expose(), "vs_1");
    let search: vector_stores::SearchRequest = serde_json::from_value(json!({
        "query": "secret question", "max_num_results": 3
    }))
    .unwrap();
    let (result, usage) = rig
        .adapter
        .search_on(&created.reference, call(search, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert!(result.data.is_empty());
    assert_eq!(usage.requests, 1);
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/vector_stores");
    assert_eq!(
        requests[0].json(),
        json!({"name": "docs", "file_ids": ["file-1"]})
    );
    assert_eq!(requests[1].path, "/v1/vector_stores/vs_1/search");
    assert_eq!(requests[1].query, None);
    assert_eq!(
        requests[1].json(),
        json!({"query": "secret question", "max_num_results": 3})
    );
}

/// User ruling 122: a key the vector store types do not name never goes on under the key.
#[tokio::test]
async fn vector_store_create_attach_search_with_unknown_field_are_refused() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let span = tracing::Span::none();
    let store = ProviderResourceRef::new("vs_1");
    let create: vector_stores::CreateRequest =
        serde_json::from_value(json!({"name": "docs", "__unknown__": 1})).unwrap();
    assert!(
        VectorStoresProvider::create_on(&rig.adapter, call(create, &view, &rig.creds, &span))
            .await
            .is_err()
    );
    let attach: vector_stores::CreateFileRequest =
        serde_json::from_value(json!({"file_id": "file-1", "__unknown__": 1})).unwrap();
    assert!(
        rig.adapter
            .create_file_on(&store, call(attach, &view, &rig.creds, &span))
            .await
            .is_err()
    );
    let search: vector_stores::SearchRequest =
        serde_json::from_value(json!({"query": "q", "__unknown__": 1})).unwrap();
    assert!(
        rig.adapter
            .search_on(&store, call(search, &view, &rig.creds, &span))
            .await
            .is_err()
    );
    assert!(rig.server.requests().is_empty(), "nothing was sent");
}

#[tokio::test]
async fn vector_store_files_are_addressed_below_their_store() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "file-1", "object": "vector_store.file", "vector_store_id": "vs_1"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "file-1", "object": "vector_store.file.deleted", "deleted": true}),
    ));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let store = ProviderResourceRef::new("vs_1");
    let attach: vector_stores::CreateFileRequest =
        serde_json::from_value(json!({"file_id": "file-1"})).unwrap();
    let attached = rig
        .adapter
        .create_file_on(&store, call(attach, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        rig.adapter
            .delete_file_on(&view, &rig.creds, &store, &attached.reference)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/vector_stores/vs_1/files");
    assert_eq!(requests[1].path, "/v1/vector_stores/vs_1/files/file-1");
    assert_eq!(requests[1].method, "DELETE");
}

/// [用户裁定 2026-12-06：ruling 91] The reference's OpenAI vector store files config: an update
/// posts only the string attributes but `hidden_params` below the file, and the content is read
/// from `.../content` and passed back as the provider paged it.
#[tokio::test]
async fn vector_store_file_update_sends_only_visible_string_attributes_and_content_is_read_below_the_file()
 {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "file-1", "object": "vector_store.file", "vector_store_id": "vs_1",
                "status": "completed", "attributes": {"team": "red"}}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"object": "vector_store.file_content.page",
                "data": [{"type": "text", "text": "chunk one"}],
                "has_more": false, "next_page": null}),
    ));
    let view = rig.target.view();
    let store = ProviderResourceRef::new("vs_1");
    let file = ProviderResourceRef::new("file-1");
    let update: vector_stores::UpdateFileRequest = serde_json::from_value(json!({
        "attributes": {"team": "red", "year": 2026, "draft": true, "hidden_params": "x"}
    }))
    .unwrap();
    let updated = rig
        .adapter
        .update_file_on(&view, &rig.creds, &store, &file, &update)
        .await
        .unwrap();
    assert_eq!(updated.status.as_deref(), Some("completed"));
    let content = rig
        .adapter
        .file_content_on(&view, &rig.creds, &store, &file)
        .await
        .unwrap();
    assert_eq!(
        content.data,
        Some(json!([{"type": "text", "text": "chunk one"}]))
    );
    assert_eq!(content.has_more, Some(false));
    let requests = rig.server.requests();
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/v1/vector_stores/vs_1/files/file-1");
    assert_eq!(requests[0].json(), json!({"attributes": {"team": "red"}}));
    assert_eq!(requests[1].method, "GET");
    assert_eq!(
        requests[1].path,
        "/v1/vector_stores/vs_1/files/file-1/content"
    );
    let unknown = serde_json::from_value::<vector_stores::UpdateFileRequest>(
        json!({"attributes": {}, "file_id": "file-2"}),
    );
    assert!(unknown.is_err(), "a field beside attributes is refused");
}

#[tokio::test]
async fn proven_zero_statuses_declared_per_family() {
    for (flavor, provider, prefix) in [
        (Flavor::OpenAi, "openai", "/v1"),
        (Flavor::Azure, "azure", ""),
    ] {
        let rig = Rig::flavored(flavor, provider, prefix, DeploymentParams::default()).await;
        let zero = Provider::proven_zero_statuses(&rig.adapter, &rig.target.view());
        for status in [400, 401, 403, 404, 409, 422, 429] {
            assert!(zero.contains(&status), "{provider} {status}");
        }
        for status in [408, 500, 502, 503, 504, 529] {
            assert!(!zero.contains(&status), "{provider} {status}");
        }
    }
}

#[tokio::test]
async fn pg_vector_sidecar_serves_vector_stores_below_v1_of_its_root_with_a_bearer_key() {
    let rig = Rig::flavored(
        Flavor::PgVector,
        "pg_vector",
        "",
        DeploymentParams::default(),
    )
    .await;
    let creds = Provider::credentials_for(&rig.adapter, &SecretValue::new(SECRET)).unwrap();
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "vs_1", "object": "vector_store", "status": "completed"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"object": "vector_store.search_results.page", "data": [], "has_more": false}),
    ));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let create: vector_stores::CreateRequest =
        serde_json::from_value(json!({"name": "docs"})).unwrap();
    let created = VectorStoresProvider::create_on(&rig.adapter, call(create, &view, &creds, &span))
        .await
        .unwrap();
    let search: vector_stores::SearchRequest =
        serde_json::from_value(json!({"query": "q", "max_num_results": 3})).unwrap();
    rig.adapter
        .search_on(&created.reference, call(search, &view, &creds, &span))
        .await
        .unwrap();
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/vector_stores");
    assert_eq!(requests[1].path, "/v1/vector_stores/vs_1/search");
    assert_eq!(
        requests[1].json(),
        json!({"query": "q", "max_num_results": 3})
    );
    for request in &requests {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Bearer {SECRET}").as_str())
        );
    }
}

#[tokio::test]
async fn pg_vector_call_without_a_key_is_refused_before_sending() {
    let rig = Rig::flavored(
        Flavor::PgVector,
        "pg_vector",
        "",
        DeploymentParams::default(),
    )
    .await;
    let view = rig.target.view();
    let span = tracing::Span::none();
    let search: vector_stores::SearchRequest =
        serde_json::from_value(json!({"query": "q"})).unwrap();
    let store = ProviderResourceRef::new("vs_1");
    let error = rig
        .adapter
        .search_on(
            &store,
            call(search, &view, &ResolvedCredentials::None, &span),
        )
        .await
        .unwrap_err();
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn pg_vector_serves_no_family_but_vector_stores_and_declares_no_proven_zero_status() {
    let rig = Rig::flavored(
        Flavor::PgVector,
        "pg_vector",
        "",
        DeploymentParams::default(),
    )
    .await;
    let view = rig.target.view();
    assert!(Provider::proven_zero_statuses(&rig.adapter, &view).is_empty());
    assert!(
        Provider::capabilities(&rig.adapter, &view)
            .native
            .is_empty()
    );
    let ports = rig.adapter.ports();
    assert!(ports.families.vector_stores.is_some());
    assert!(ports.chat.is_none() && ports.embeddings.is_none());
    assert!(ports.families.images.is_none() && ports.families.audio.is_none());
    assert!(ports.families.files.is_none() && ports.families.batches.is_none());
    assert_eq!(ports.provider().id().0, "pg_vector");
}

#[tokio::test]
async fn openai_and_azure_adapters_leave_credential_formatting_to_their_specs() {
    for flavor in [Flavor::OpenAi, Flavor::Azure] {
        let rig = Rig::flavored(flavor, "openai", "/v1", DeploymentParams::default()).await;
        assert!(Provider::credentials_for(&rig.adapter, &SecretValue::new(SECRET)).is_none());
    }
}
