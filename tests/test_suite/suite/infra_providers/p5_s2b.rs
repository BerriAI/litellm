//! The xai services the shipped spec adds beyond S1 (plan P5 Task 19b, design §7.4.2): batches,
//! video and files. Wire facts come from the xAI API documentation (batch API, video generation
//! and managing files pages), checked 2026-11-12, doc examples, not recorded.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::jobs::JobTerminal;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceTier, ServiceUnit};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_ports::provider::{
    CancelAck, DeleteOutcome, JobPoll, ProviderJobRef, ProviderResourceRef, ResolvedCredentials,
    Upload, UploadPart, UpstreamError, VideoRequest,
};
use litellm_protocol::{batches, video};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new() -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        let text = BUILTIN_SPECS
            .iter()
            .find(|(spec, _)| *spec == "xai")
            .map(|(_, text)| *text)
            .unwrap();
        let adapter = adapter(text);
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        Rig {
            target: Target::new("xai", &base, "grok-imagine-video"),
            server,
            adapter,
            creds,
        }
    }
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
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

fn state(pending: u64, success: u64, error: u64, cancelled: u64) -> Value {
    json!({
        "batch_id": "b-1", "name": "n", "expires_at": "2026-12-01T00:00:00Z",
        "state": {
            "num_requests": pending + success + error + cancelled, "num_pending": pending,
            "num_success": success, "num_error": error, "num_cancelled": cancelled
        }
    })
}

fn result(id: &str, usage: Value) -> Value {
    json!({
        "batch_request_id": id,
        "batch_result": {"response": {"chat_get_completion": {"usage": usage}}}
    })
}

#[tokio::test]
async fn xai_batch_submit_sends_a_named_batch_over_the_input_file() {
    use litellm_ports::provider::BatchesProvider;
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(200, &state(2, 0, 0, 0)));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let started = rig
        .adapter
        .submit(call(
            batch_request(json!({"model": "client-chosen"})),
            &view,
            &rig.creds,
            &span,
        ))
        .await
        .unwrap();
    assert_eq!(started.expose(), "b-1");
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/batches")
    );
    assert_eq!(
        sent.json(),
        json!({"name": "litellm-file-in", "input_file_id": "file-in"})
    );
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
}

#[tokio::test]
async fn xai_batch_refuses_what_its_wire_cannot_carry_before_sending() {
    use litellm_ports::provider::BatchesProvider;
    let rig = Rig::new().await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"metadata": {"team": "a"}}),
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
async fn xai_batch_poll_synthesizes_the_status_from_the_counters() {
    use litellm_ports::provider::BatchesProvider;
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("b-1".to_owned());
    let mut unsettled = state(0, 3, 1, 0);
    unsettled["state"]["num_requests"] = json!(5);
    let mut empty = state(0, 0, 0, 0);
    empty["state"]["num_requests"] = json!(0);
    let mut no_counters = state(0, 1, 0, 0);
    no_counters.as_object_mut().unwrap().remove("state");
    let cases = [
        (state(2, 1, 0, 0), "in_progress", None),
        (unsettled, "in_progress", None),
        (empty, "in_progress", None),
        (no_counters, "in_progress", None),
        (state(0, 3, 1, 0), "completed", Some(JobTerminal::Completed)),
        (state(0, 2, 0, 2), "cancelled", Some(JobTerminal::Cancelled)),
    ];
    for (body, literal, terminal) in cases {
        rig.server.queue(Reply::json(200, &body));
        let polled = rig.adapter.poll(&view, &rig.creds, &job_ref).await.unwrap();
        let status = match (polled, terminal) {
            (JobPoll::Running(status), None) => status,
            (JobPoll::Terminal(status, ended), Some(expected)) => {
                assert_eq!(ended, expected, "{literal}");
                status
            }
            _ => panic!("wrong phase for {body}"),
        };
        assert_eq!(status.status, literal);
    }
    rig.server.queue(Reply::json(200, &state(0, 3, 1, 0)));
    let JobPoll::Terminal(status, _) = rig.adapter.poll(&view, &rig.creds, &job_ref).await.unwrap()
    else {
        panic!("terminal");
    };
    let counts = status.request_counts.unwrap();
    assert_eq!((counts.total, counts.completed, counts.failed), (4, 3, 1));
    assert!(
        rig.server
            .requests()
            .iter()
            .all(|sent| sent.method == "GET" && sent.path == "/v1/batches/b-1")
    );
}

#[tokio::test]
async fn xai_batch_cancel_posts_to_the_colon_cancel_path() {
    use litellm_ports::provider::BatchesProvider;
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("b-1".to_owned());
    rig.server.queue(Reply::json(200, &state(0, 1, 0, 1)));
    assert_eq!(
        rig.adapter
            .cancel(&view, &rig.creds, &job_ref)
            .await
            .unwrap(),
        CancelAck::Accepted
    );
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/batches/b-1:cancel")
    );
}

#[tokio::test]
async fn xai_batch_finalize_reads_every_result_page_and_bills_only_tokens() {
    use litellm_ports::provider::BatchesProvider;
    let rig = Rig::new().await;
    let view = rig.target.view();
    rig.server.queue(Reply::json(
        200,
        &json!({
            "results": [
                result("1", json!({"prompt_tokens": 10, "completion_tokens": 4, "cost_in_usd_ticks": 999_999})),
                result("2", json!({"prompt_tokens": 7, "completion_tokens": 3})),
            ],
            "pagination_token": "next-1"
        }),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({
            "results": [
                result("3", json!(null)),
                {"batch_request_id": "4", "error_message": "bad", "batch_result": null},
                {"batch_request_id": "5", "error_message": "worse",
                 "batch_result": {"response": {"chat_get_completion": {"usage": {"prompt_tokens": 900, "completion_tokens": 900}}}}},
            ]
        }),
    ));
    let status: batches::Batch =
        serde_json::from_value(json!({"id": "b-1", "status": "completed"})).unwrap();
    let usage = rig
        .adapter
        .finalize(
            &view,
            &rig.creds,
            &ProviderJobRef::new("b-1".to_owned()),
            &status,
        )
        .await
        .unwrap();
    assert_eq!(usage.service_tier, ServiceTier::Batch);
    assert_eq!((usage.input_uncached, usage.output_text), (17, 7));
    assert_eq!(usage.requests, 3);
    let queries: Vec<Option<String>> = rig
        .server
        .requests()
        .iter()
        .map(|sent| {
            assert_eq!(sent.path, "/v1/batches/b-1/results");
            sent.query.clone()
        })
        .collect();
    assert_eq!(
        queries,
        [
            Some("limit=100".to_owned()),
            Some("limit=100&pagination_token=next-1".to_owned())
        ]
    );
}

#[tokio::test]
async fn xai_batch_finalize_fails_closed_on_an_unknown_result_shape() {
    use litellm_ports::provider::BatchesProvider;
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::json(200, &json!({"data": [{"id": "x"}]})));
    let status: batches::Batch =
        serde_json::from_value(json!({"id": "b-1", "status": "completed"})).unwrap();
    let view = rig.target.view();
    let error = rig
        .adapter
        .finalize(
            &view,
            &rig.creds,
            &ProviderJobRef::new("b-1".to_owned()),
            &status,
        )
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

fn video_request(extra: Value) -> video::CreateRequest {
    let mut body = json!({"prompt": "a fox", "model": "client-chosen"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

#[tokio::test]
async fn xai_video_submit_posts_to_generations_with_the_declared_fields() {
    use litellm_ports::provider::VideoProvider;
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::json(200, &json!({"request_id": "v-1"})));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = video_request(json!({"seconds": "8", "size": "1280x720"}));
    let started = rig
        .adapter
        .submit(call(
            VideoRequest::Create(request),
            &view,
            &rig.creds,
            &span,
        ))
        .await
        .unwrap();
    assert_eq!(started.expose(), "v-1");
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/videos/generations")
    );
    assert_eq!(
        sent.json(),
        json!({
            "prompt": "a fox", "model": "grok-imagine-video", "duration": 8, "resolution": "720p"
        })
    );
}

#[tokio::test]
async fn xai_video_refuses_what_its_wire_cannot_carry_before_sending() {
    use litellm_ports::provider::VideoProvider;
    let rig = Rig::new().await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let remix: video::RemixRequest = serde_json::from_value(json!({"prompt": "p"})).unwrap();
    let mut refused = vec![VideoRequest::Remix {
        source: ProviderResourceRef::new("v-0".to_owned()),
        request: remix,
    }];
    refused.extend(
        [
            json!({"seconds": "16"}),
            json!({"seconds": "0"}),
            json!({"seconds": "eight"}),
            json!({"size": "1024x1024"}),
            json!({"size": "big"}),
            json!({"input_reference": "x"}),
        ]
        .map(|extra| VideoRequest::Create(video_request(extra))),
    );
    for request in refused {
        let error = rig
            .adapter
            .submit(call(request, &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn xai_video_poll_maps_each_status_and_surfaces_the_clip_url_without_fetching_it() {
    use litellm_ports::provider::VideoProvider;
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("v-1".to_owned());
    let done = json!({
        "status": "done", "model": "grok-imagine-video",
        "video": {"url": "https://vidgen.x.ai/a.mp4", "duration": 8, "respect_moderation": true}
    });
    let failed = json!({"status": "failed", "error": {"code": "internal_error", "message": "secret detail"}});
    let cases = [
        (json!({"status": "pending"}), None),
        (done, Some(JobTerminal::Completed)),
        (failed, Some(JobTerminal::Failed)),
        (json!({"status": "expired"}), Some(JobTerminal::Expired)),
    ];
    for (body, terminal) in cases {
        rig.server.queue(Reply::json(200, &body));
        let polled = rig.adapter.poll(&view, &rig.creds, &job_ref).await.unwrap();
        let (status, ended) = match polled {
            JobPoll::Running(status) => (status, None),
            JobPoll::Terminal(status, ended) => (status, Some(ended)),
            JobPoll::NotFound => panic!("found"),
        };
        assert_eq!(ended, terminal, "{body}");
        assert_eq!(status.id, "v-1");
        assert_eq!(status.status, body["status"]);
        match terminal {
            Some(JobTerminal::Completed) => {
                assert_eq!(status.seconds.as_deref(), Some("8"));
                assert_eq!(status.extra["video_url"], "https://vidgen.x.ai/a.mp4");
            }
            Some(JobTerminal::Failed) => {
                assert_eq!(status.extra["error"], json!({"code": "internal_error"}));
                assert_eq!(status.seconds, None);
            }
            _ => assert_eq!(status.seconds, None),
        }
    }
    assert!(
        rig.server
            .requests()
            .iter()
            .all(|sent| sent.method == "GET" && sent.path == "/v1/videos/v-1")
    );
}

#[tokio::test]
async fn xai_video_bills_only_a_finished_clip_and_never_fetches_content() {
    use litellm_ports::provider::VideoProvider;
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job_ref = ProviderJobRef::new("v-1".to_owned());
    let finished: video::Video =
        serde_json::from_value(json!({"id": "v-1", "status": "done", "seconds": "8"})).unwrap();
    let usage = rig
        .adapter
        .finalize(&view, &rig.creds, &job_ref, &finished)
        .await
        .unwrap();
    let billed: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::VideoOutSeconds { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(billed, Decimal::from(8));
    for status in ["failed", "expired"] {
        let ended: video::Video =
            serde_json::from_value(json!({"id": "v-1", "status": status})).unwrap();
        let usage = rig
            .adapter
            .finalize(&view, &rig.creds, &job_ref, &ended)
            .await
            .unwrap();
        assert!(usage.service.is_empty(), "{status}");
    }
    let Err(error) = rig.adapter.content_on(&view, &rig.creds, &job_ref).await else {
        panic!("content refused");
    };
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn xai_files_upload_and_delete_use_the_files_paths() {
    use litellm_ports::provider::FilesProvider;
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "id": "file_1", "object": "file", "bytes": 3, "created_at": 1_700_000_000,
            "expires_at": null, "filename": "rows.jsonl", "purpose": "batch"
        }),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: serde_json::from_value(json!({"purpose": "batch"})).unwrap(),
        files: vec![UploadPart {
            field: "file".to_owned(),
            filename: Some("rows.jsonl".to_owned()),
            content_type: Some("application/jsonl".to_owned()),
            body: futures_util::stream::iter([Ok(Bytes::from_static(b"{}\n"))]).boxed(),
        }],
    };
    let created = rig
        .adapter
        .create_on(call(upload, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), "file_1");
    rig.server
        .queue(Reply::json(200, &json!({"id": "file_1", "deleted": true})));
    let file = ProviderResourceRef::new("file_1".to_owned());
    assert_eq!(
        rig.adapter
            .delete_on(&view, &rig.creds, &file)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    let seen: Vec<(String, String)> = rig
        .server
        .requests()
        .into_iter()
        .map(|sent| (sent.method.clone(), sent.path.clone()))
        .collect();
    assert_eq!(
        seen,
        [
            ("POST".to_owned(), "/v1/files".to_owned()),
            ("DELETE".to_owned(), "/v1/files/file_1".to_owned()),
        ]
    );
}

#[test]
fn the_xai_spec_exposes_the_files_video_and_batches_ports() {
    let ports = adapter(
        BUILTIN_SPECS
            .iter()
            .find(|(spec, _)| *spec == "xai")
            .map(|(_, text)| *text)
            .unwrap(),
    )
    .ports();
    assert!(ports.families.files.is_some());
    assert!(ports.families.video.is_some());
    assert!(ports.families.batches.is_some());
}

#[tokio::test]
async fn xai_files_retrieve_and_content_read_the_file_by_its_upstream_id() {
    use litellm_ports::provider::FilesProvider;
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "id": "file_1", "object": "file", "bytes": 3, "created_at": 1_700_000_000,
            "filename": "rows.jsonl", "purpose": "batch"
        }),
    ));
    let view = rig.target.view();
    let file = ProviderResourceRef::new("file_1".to_owned());
    let read = rig.adapter.get_on(&view, &rig.creds, &file).await.unwrap();
    assert_eq!(read.id, "file_1");
    rig.server
        .queue(Reply::bytes("application/octet-stream", b"{}\n"));
    let mut chunks = rig
        .adapter
        .content_on(&view, &rig.creds, &file)
        .await
        .unwrap();
    let mut bytes = Vec::new();
    while let Some(chunk) = chunks.next().await {
        bytes.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(bytes, b"{}\n");
    let seen: Vec<(String, String)> = rig
        .server
        .requests()
        .into_iter()
        .map(|sent| (sent.method, sent.path))
        .collect();
    assert_eq!(
        seen,
        [
            ("GET".to_owned(), "/v1/files/file_1".to_owned()),
            ("GET".to_owned(), "/v1/files/file_1/content".to_owned()),
        ]
    );
}
