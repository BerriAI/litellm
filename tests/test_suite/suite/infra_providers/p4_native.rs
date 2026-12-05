//! Task 21e: the OpenAI assistants, containers and evals adapters, the Gemini generateContent and
//! Live adapter and the Anthropic skills adapter (plan Task 21e, design §8.18.3): the request each
//! port builds, the job references that carry their parents, the model a client cannot choose,
//! and the credentials that are never replaced by the host's. The upstream is a recording server
//! or a scripted socket whose answers the tests write; the Gemini usage shape follows
//! https://ai.google.dev/api/generate-content#UsageMetadata and the Skills shapes follow
//! https://platform.claude.com/docs/en/api/skills/create (checked 2026-11-08, doc example, not
//! recorded). Real provider bytes are `e2e::p4_native_live`.

use std::sync::Arc;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_openai::{Flavor, OpenAiFamilies};
use litellm_ports::passthrough::{FaultKind, SocketMessage, UpstreamFault};
use litellm_ports::provider::{
    AssistantsProvider, CancelAck, ContainersProvider, DeleteOutcome, EvalsProvider,
    GeminiGenerateProvider, JobPoll, JobTerminal, Outcome, ProviderJobRef, ProviderResourceRef,
    ResolvedCredentials, SkillsProvider, StreamItem, Upload, UploadPart, UpstreamError,
};
use litellm_ports::session::{ClientFrameBytes, RealtimeProvider, SessionOpen, UpstreamEvent};
use litellm_protocol::generate_content::Invocation;
use litellm_protocol::{assistants, containers, evals, skills};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::wire::{
    FixedClock, RealCatalog, SECRET, ScriptedDialer, Target, Ulids, bearer, call, header, http,
    loopback, openai_adapter, socket,
};

fn google_adapter(sockets: Arc<ScriptedDialer>) -> litellm_infra_providers_google::GoogleAdapter {
    litellm_infra_providers_google::GoogleAdapter::new(
        litellm_infra_providers_google::GoogleNativeDeps {
            http: http(),
            global_policy: loopback(),
            sockets,
            prices: Arc::new(RealCatalog),
            clock: Arc::new(FixedClock),
        },
    )
}

fn anthropic_adapter() -> litellm_infra_providers_anthropic::SkillsAdapter {
    litellm_infra_providers_anthropic::SkillsAdapter::new(
        litellm_infra_providers_anthropic::SkillsDeps {
            http: http(),
            global_policy: loopback(),
            clock: Arc::new(FixedClock),
            ids: Arc::new(Ulids),
        },
    )
}

/// A dialer that never opens a socket, for adapters whose test sends no handshake.
fn no_sockets() -> Arc<ScriptedDialer> {
    ScriptedDialer::with(Err(UpstreamFault {
        kind: FaultKind::Connect,
        sent: false,
    }))
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: OpenAiFamilies,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new() -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        Rig {
            target: Target::new("openai", &base, "gpt-4o-mini"),
            server,
            adapter: openai_adapter(Flavor::OpenAi, no_sockets()),
            creds: bearer(),
        }
    }
}

#[tokio::test]
async fn assistants_threads_runs_build_expected_requests() {
    let rig = Rig::new().await;
    for body in [
        json!({"id": "asst_1", "model": "gpt-4o-mini", "object": "assistant"}),
        json!({"id": "thread_1", "object": "thread"}),
        json!({"id": "run_1", "status": "queued", "thread_id": "thread_1"}),
        json!({"id": "run_2", "status": "queued", "thread_id": "thread_1"}),
    ] {
        rig.server.queue(Reply::json(200, &body));
    }
    let view = rig.target.view();
    let span = tracing::Span::none();
    let assistant: assistants::CreateAssistantRequest =
        serde_json::from_value(json!({"model": "the-clients-group", "name": "n"})).unwrap();
    let created = rig
        .adapter
        .create_assistant_on(call(assistant, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), "asst_1");
    let thread = rig
        .adapter
        .create_thread_on(call(
            assistants::CreateThreadRequest::default(),
            &view,
            &rig.creds,
            &span,
        ))
        .await
        .unwrap();
    let run: assistants::CreateRunRequest = serde_json::from_value(json!({
        "assistant_id": "asst_1", "model": "the-clients-group"
    }))
    .unwrap();
    let job = AssistantsProvider::submit_run(
        &rig.adapter,
        &thread.reference,
        call(run, &view, &rig.creds, &span),
    )
    .await
    .unwrap();
    assert_eq!(job.expose(), "thread_1:run_1");
    let outputs: assistants::SubmitToolOutputsRequest =
        serde_json::from_value(json!({"tool_outputs": [{"tool_call_id": "c", "output": "o"}]}))
            .unwrap();
    let continued = rig
        .adapter
        .submit_tool_outputs(
            &thread.reference,
            &job,
            call(outputs, &view, &rig.creds, &span),
        )
        .await
        .unwrap();
    assert_eq!(continued.expose(), "thread_1:run_2");
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/assistants");
    assert_eq!(requests[0].json()["model"], json!("gpt-4o-mini"));
    assert_eq!(requests[1].path, "/v1/threads");
    assert_eq!(requests[2].path, "/v1/threads/thread_1/runs");
    assert_eq!(requests[2].json()["model"], json!("gpt-4o-mini"));
    assert_eq!(
        requests[3].path,
        "/v1/threads/thread_1/runs/run_1/submit_tool_outputs"
    );
    for request in &requests {
        assert_eq!(request.header("openai-beta"), Some("assistants=v2"));
    }
}

#[tokio::test]
async fn assistants_run_poll_cancel_and_finalize_use_the_parent_in_the_reference() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let job = ProviderJobRef::new("thread_1:run_1");
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "run_1", "status": "completed",
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}}),
    ));
    let JobPoll::Terminal(run, JobTerminal::Completed) =
        AssistantsProvider::poll_run(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap()
    else {
        panic!("completed");
    };
    let usage = AssistantsProvider::finalize_run(&rig.adapter, &view, &rig.creds, &job, &run)
        .await
        .unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (20, 8));
    rig.server.queue(Reply::json(
        409,
        &json!({"error": {"message": "already completed"}}),
    ));
    assert_eq!(
        AssistantsProvider::cancel_run(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap(),
        CancelAck::AlreadyTerminal
    );
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/threads/thread_1/runs/run_1");
    assert_eq!(requests[1].path, "/v1/threads/thread_1/runs/run_1/cancel");
    let malformed = AssistantsProvider::poll_run(
        &rig.adapter,
        &view,
        &rig.creds,
        &ProviderJobRef::new("no-parent"),
    )
    .await
    .unwrap_err();
    assert!(!malformed.sent);
}

#[tokio::test]
async fn a_streamed_run_is_not_started_as_a_job() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let span = tracing::Span::none();
    let run: assistants::CreateRunRequest =
        serde_json::from_value(json!({"assistant_id": "a", "stream": true})).unwrap();
    let refused = AssistantsProvider::submit_run(
        &rig.adapter,
        &ProviderResourceRef::new("thread_1"),
        call(run, &view, &rig.creds, &span),
    )
    .await
    .unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::BadRequest);
    assert!(rig.server.requests().is_empty());
}

fn file_part(field: &str, data: &'static [u8]) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("note.txt".to_owned()),
        content_type: Some("text/plain".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(data)))).boxed(),
    }
}

#[tokio::test]
async fn containers_create_and_files_build_expected_requests() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "cntr_1", "object": "container"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "cfile_1", "object": "container.file", "container_id": "cntr_1"}),
    ));
    rig.server
        .queue(Reply::json(200, &json!({"id": "cfile_1", "deleted": true})));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let create: containers::CreateRequest =
        serde_json::from_value(json!({"name": "box", "memory_limit": "4g"})).unwrap();
    let container =
        ContainersProvider::create_on(&rig.adapter, call(create, &view, &rig.creds, &span))
            .await
            .unwrap();
    let upload = Upload {
        fields: containers::CreateFileRequest::default(),
        files: vec![file_part("file", b"hello")],
    };
    let file = rig
        .adapter
        .create_file_on(&container.reference, call(upload, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        rig.adapter
            .delete_file_on(&view, &rig.creds, &container.reference, &file.reference)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/containers");
    assert_eq!(
        requests[0].json(),
        json!({"name": "box", "memory_limit": "4g"})
    );
    assert_eq!(requests[1].path, "/v1/containers/cntr_1/files");
    assert!(
        requests[1]
            .text()
            .contains("name=\"file\"; filename=\"note.txt\"")
    );
    assert_eq!(requests[2].path, "/v1/containers/cntr_1/files/cfile_1");
    assert_eq!(requests[2].method, "DELETE");
}

#[tokio::test]
async fn a_container_file_needs_a_file_or_a_file_id() {
    let rig = Rig::new().await;
    let view = rig.target.view();
    let span = tracing::Span::none();
    let upload = Upload {
        fields: containers::CreateFileRequest::default(),
        files: Vec::new(),
    };
    let refused = rig
        .adapter
        .create_file_on(
            &ProviderResourceRef::new("cntr_1"),
            call(upload, &view, &rig.creds, &span),
        )
        .await
        .unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::BadRequest);
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn evals_and_eval_runs_build_expected_requests_and_pass_status_literals() {
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::json(200, &json!({"id": "eval_1", "object": "eval"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "evalrun_1", "status": "queued"}),
    ));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let create: evals::CreateRequest = serde_json::from_value(json!({
        "data_source_config": {"type": "custom", "item_schema": {}},
        "testing_criteria": [{"type": "string_check"}], "name": "e"
    }))
    .unwrap();
    let eval = EvalsProvider::create_on(&rig.adapter, call(create, &view, &rig.creds, &span))
        .await
        .unwrap();
    let run: evals::CreateRunRequest =
        serde_json::from_value(json!({"data_source": {"type": "completions"}})).unwrap();
    let job = EvalsProvider::submit_run(
        &rig.adapter,
        &eval.reference,
        call(run, &view, &rig.creds, &span),
    )
    .await
    .unwrap();
    assert_eq!(job.expose(), "eval_1:evalrun_1");
    for (status, expected) in [
        ("in_progress", None),
        ("a_status_from_the_future", None),
        ("completed", Some(JobTerminal::Completed)),
        ("failed", Some(JobTerminal::Failed)),
        ("canceled", Some(JobTerminal::Cancelled)),
    ] {
        rig.server.queue(Reply::json(
            200,
            &json!({"id": "evalrun_1", "status": status,
                "per_model_usage": [
                    {"model_name": "gpt-4o-mini", "prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 30},
                    {"model_name": "gpt-4o", "prompt_tokens": 10, "completion_tokens": 5}
                ]}),
        ));
        let polled = EvalsProvider::poll_run(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap();
        match (polled, expected) {
            (JobPoll::Running(_), None) => {}
            (JobPoll::Terminal(run, end), Some(expected)) => {
                assert_eq!(end, expected);
                let usage =
                    EvalsProvider::finalize_run(&rig.adapter, &view, &rig.creds, &job, &run)
                        .await
                        .unwrap();
                assert_eq!(usage.input_uncached, (100 - 30) + 10);
                assert_eq!(usage.cache_read, 30);
                assert_eq!(usage.output_text, 25);
            }
            _ => panic!("{status}"),
        }
    }
    let requests = rig.server.requests();
    assert_eq!(requests[0].path, "/v1/evals");
    assert_eq!(requests[1].path, "/v1/evals/eval_1/runs");
    assert_eq!(requests[2].path, "/v1/evals/eval_1/runs/evalrun_1");
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "evalrun_1", "status": "canceled"}),
    ));
    assert_eq!(
        EvalsProvider::cancel_run(&rig.adapter, &view, &rig.creds, &job)
            .await
            .unwrap(),
        CancelAck::Accepted
    );
    assert_eq!(rig.server.requests().last().unwrap().method, "POST");
}

#[tokio::test]
async fn an_eval_cancel_posts_an_empty_body_to_the_cancel_path_and_reads_the_eval() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "eval_1", "object": "eval", "status": "cancelled"}),
    ));
    let view = rig.target.view();
    let eval = ProviderResourceRef::new("eval_1");
    let answer = EvalsProvider::cancel_on(&rig.adapter, &view, &rig.creds, &eval)
        .await
        .unwrap();
    assert_eq!(answer.id, "eval_1");
    assert_eq!(answer.extra.get("status"), Some(&json!("cancelled")));
    let requests = rig.server.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/v1/evals/eval_1/cancel");
    assert!(requests[0].body.is_empty(), "the cancel carries no body");
}

fn invocation(extra: Value, stream: bool) -> Invocation {
    let mut body = json!({
        "model": "the-clients-group", "stream": stream,
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}]
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

fn gemini_target(server: &RecordingServer, model: &str) -> Target {
    Target::new("gemini", &server.base_url(), model)
}

#[tokio::test]
async fn gemini_generate_content_builds_model_path_and_reads_usage() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]},
                "finishReason": "STOP", "index": 0}],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 5,
                "thoughtsTokenCount": 3, "cachedContentTokenCount": 4, "totalTokenCount": 19}}),
    ));
    let target = gemini_target(&server, "gemini-2.5-flash");
    let adapter = google_adapter(no_sockets());
    let (view, creds) = (target.view(), header("x-goog-api-key", SECRET));
    let span = tracing::Span::none();
    let Outcome::Complete(response, usage) = adapter
        .generate(call(invocation(json!({}), false), &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response");
    };
    assert_eq!(response.candidates.as_ref().unwrap().len(), 1);
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.output_text,
            usage.output_reasoning
        ),
        (7, 4, 5, 3)
    );
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1beta/models/gemini-2.5-flash:generateContent");
    assert_eq!(sent.query, None);
    assert_eq!(sent.header("x-goog-api-key"), Some(SECRET));
    let body = sent.json();
    assert!(body.get("model").is_none() && body.get("stream").is_none());
    assert_eq!(body["contents"][0]["parts"][0]["text"], json!("hi"));
}

#[tokio::test]
async fn gemini_stream_generate_content_uses_alt_sse_and_ends_with_the_last_usage() {
    let server = RecordingServer::start().await.unwrap();
    let first = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "he"}]}}]});
    let last = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "llo"}]},
            "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "totalTokenCount": 11}});
    server.queue(Reply::sse(&[&first.to_string(), &last.to_string()]));
    let target = gemini_target(&server, "models/gemini-2.5-flash");
    let adapter = google_adapter(no_sockets());
    let (view, creds) = (target.view(), header("x-goog-api-key", SECRET));
    let span = tracing::Span::none();
    let outcome = adapter
        .generate(call(invocation(json!({}), true), &view, &creds, &span))
        .await
        .unwrap();
    let Outcome::Stream(items) = outcome else {
        panic!("a stream");
    };
    let items: Vec<_> = items.collect().await;
    assert_eq!(items.len(), 3);
    let StreamItem::Usage(usage) = items[2].as_ref().unwrap() else {
        panic!("usage last");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (9, 2));
    let sent = &server.requests()[0];
    assert_eq!(
        sent.path,
        "/v1beta/models/gemini-2.5-flash:streamGenerateContent"
    );
    assert_eq!(sent.query.as_deref(), Some("alt=sse"));
}

#[tokio::test]
async fn gemini_refuses_a_model_that_is_not_one_plain_path_segment() {
    let server = RecordingServer::start().await.unwrap();
    let adapter = google_adapter(no_sockets());
    let span = tracing::Span::none();
    let creds = header("x-goog-api-key", SECRET);
    for model in ["a/../b", "a:b", "", "gemini 2"] {
        let target = gemini_target(&server, model);
        let view = target.view();
        let refused = adapter
            .generate(call(invocation(json!({}), false), &view, &creds, &span))
            .await
            .err()
            .unwrap();
        assert_eq!(refused.class, UpstreamErrorClass::BadRequest, "{model}");
        assert!(!refused.sent);
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn gemini_without_credentials_sends_nothing() {
    let server = RecordingServer::start().await.unwrap();
    let target = gemini_target(&server, "gemini-2.5-flash");
    let adapter = google_adapter(no_sockets());
    let view = target.view();
    let span = tracing::Span::none();
    let refused = adapter
        .generate(call(
            invocation(json!({}), false),
            &view,
            &ResolvedCredentials::None,
            &span,
        ))
        .await
        .err()
        .unwrap();
    assert_eq!(refused.class, UpstreamErrorClass::Auth);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn gemini_live_connect_builds_ws_url_and_auth_and_pins_the_model() {
    let setup = json!({"setup": {"model": "models/gemini-2.5-pro",
        "generationConfig": {"maxOutputTokens": 100}}});
    let turn = json!({"serverContent": {"turnComplete": true},
        "usageMetadata": {"promptTokenCount": 3}});
    let (socket, sent) = socket(vec![SocketMessage::Binary(Bytes::from(turn.to_string()))]);
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = google_adapter(dialer.clone());
    let target = Target::new(
        "gemini",
        "https://generativelanguage.googleapis.com",
        "gemini-live-2.5-flash",
    );
    let (view, creds) = (target.view(), header("x-goog-api-key", SECRET));
    let open = SessionOpen {
        query: vec![("model".to_owned(), "the-clients-group".to_owned())],
        max_response_output_tokens: None,
        cancel: CancellationToken::new(),
    };
    let mut session = adapter.connect(&view, &creds, open).await.unwrap();
    let dialed = dialer.dialed();
    assert_eq!(dialed[0].url.scheme(), "wss");
    assert_eq!(
        dialed[0].url.path(),
        "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    );
    assert_eq!(dialed[0].url.query(), None);
    assert_eq!(dialed[0].headers.injected[0].0, "x-goog-api-key");
    session
        .sink
        .send(ClientFrameBytes(Bytes::from(setup.to_string())))
        .await
        .unwrap();
    session
        .sink
        .send(ClientFrameBytes(Bytes::from_static(
            br#"{"realtimeInput":{"text":"hi"}}"#,
        )))
        .await
        .unwrap();
    let recorded = sent.lock().unwrap().clone();
    let SocketMessage::Text(first) = &recorded[0] else {
        panic!("text");
    };
    let first: Value = serde_json::from_str(first).unwrap();
    assert_eq!(
        first["setup"]["model"],
        json!("models/gemini-live-2.5-flash")
    );
    assert_eq!(
        first["setup"]["generationConfig"]["maxOutputTokens"],
        json!(100)
    );
    assert!(matches!(&recorded[1], SocketMessage::Text(text) if text.contains("realtimeInput")));
    let events: Vec<_> = session.events.collect().await;
    let UpstreamEvent::Event(event) = events[0].as_ref().unwrap() else {
        panic!("a binary frame of JSON is an event");
    };
    assert!(matches!(
        event.as_ref(),
        litellm_protocol::realtime::ServerEvent::Other(raw) if raw.get().contains("turnComplete")
    ));
}

fn skill_part(field: &str, name: &str) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some(name.to_owned()),
        content_type: Some("text/markdown".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(
            b"---\nname: x\n---\n",
        ))))
        .boxed(),
    }
}

#[tokio::test]
async fn skills_create_get_delete_build_expected_requests() {
    let server = RecordingServer::start().await.unwrap();
    let skill = json!({"id": "skill_01", "type": "skill", "display_name": "My skill",
        "latest_version_id": "v1", "source": {"type": "custom"}});
    server.queue(Reply::json(200, &skill));
    server.queue(Reply::json(200, &skill));
    server.queue(Reply::json(
        200,
        &json!({"id": "skill_01", "type": "skill_deleted"}),
    ));
    server.queue(Reply::json(
        404,
        &json!({"error": {"type": "not_found_error", "message": "gone"}}),
    ));
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let adapter = anthropic_adapter();
    let (view, creds) = (target.view(), header("x-api-key", SECRET));
    let span = tracing::Span::none();
    let upload = Upload {
        fields: serde_json::from_value::<skills::CreateRequest>(
            json!({"display_name": "My skill"}),
        )
        .unwrap(),
        files: vec![
            skill_part("files", "my-skill/SKILL.md"),
            skill_part("files[]", "my-skill/extra.md"),
        ],
    };
    let created = adapter
        .create_on(call(upload, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(created.reference.expose(), "skill_01");
    assert_eq!(created.view.display_name.as_deref(), Some("My skill"));
    adapter
        .get_on(&view, &creds, &created.reference)
        .await
        .unwrap();
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &created.reference)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    assert_eq!(
        adapter
            .delete_on(&view, &creds, &created.reference)
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let requests = server.requests();
    assert_eq!(
        (requests[0].method.as_str(), requests[0].path.as_str()),
        ("POST", "/v1/skills")
    );
    let body = requests[0].text();
    assert!(body.contains("name=\"display_name\"\r\n\r\nMy skill\r\n"));
    assert_eq!(body.matches("name=\"files[]\"").count(), 2);
    assert!(body.contains("filename=\"my-skill/SKILL.md\""));
    assert_eq!(requests[0].header("x-api-key"), Some(SECRET));
    assert_eq!(requests[0].header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(requests[1].path, "/v1/skills/skill_01");
    assert_eq!(requests[2].method, "DELETE");
}

#[tokio::test]
async fn skills_refuse_a_foreign_part_and_missing_credentials() {
    let server = RecordingServer::start().await.unwrap();
    let target = Target::new("anthropic", &server.base_url(), "unused");
    let adapter = anthropic_adapter();
    let view = target.view();
    let span = tracing::Span::none();
    let make = |field: &str| Upload {
        fields: skills::CreateRequest::default(),
        files: vec![skill_part(field, "SKILL.md")],
    };
    let creds = header("x-api-key", SECRET);
    let refused = adapter
        .create_on(call(make("evil"), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::BadRequest);
    let unauthenticated = adapter
        .create_on(call(
            make("files[]"),
            &view,
            &ResolvedCredentials::None,
            &span,
        ))
        .await
        .unwrap_err();
    assert_eq!(unauthenticated.class, UpstreamErrorClass::Auth);
    assert!(!unauthenticated.sent);
    assert!(server.requests().is_empty());
}

const RUN_EVENTS: &str = concat!(
    "event: thread.run.created\ndata: {\"id\":\"run_1\",\"object\":\"thread.run\",\"status\":\"queued\"}\n\n",
    "event: thread.run.in_progress\ndata: {\"id\":\"run_1\",\"object\":\"thread.run\",\"status\":\"in_progress\"}\n\n",
    "event: thread.message.delta\ndata: {\"id\":\"msg_1\",\"object\":\"thread.message.delta\",\"delta\":{}}\n\n",
    "event: thread.run.completed\ndata: {\"id\":\"run_1\",\"object\":\"thread.run\",\"status\":\"completed\",\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
    "event: done\ndata: [DONE]\n\n",
);

type RunItems = Vec<Result<StreamItem<assistants::RunEvent>, UpstreamError>>;

async fn streamed_run(rig: &Rig, body: &str) -> RunItems {
    rig.server
        .queue(Reply::bytes("text/event-stream", body.as_bytes()));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let run: assistants::CreateRunRequest = serde_json::from_value(json!({
        "assistant_id": "asst_1", "model": "the-clients-group"
    }))
    .unwrap();
    let outcome = AssistantsProvider::stream_run(
        &rig.adapter,
        &ProviderResourceRef::new("thread_1"),
        call(run, &view, &rig.creds, &span),
    )
    .await
    .unwrap();
    let Outcome::Stream(stream) = outcome else {
        panic!("a streamed run answers a stream");
    };
    stream.collect().await
}

fn event_names(items: &RunItems) -> Vec<String> {
    items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(event)) => Some(event.event.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_streamed_run_posts_stream_true_and_keeps_the_event_names_in_order() {
    let rig = Rig::new().await;
    let items = streamed_run(&rig, RUN_EVENTS).await;
    assert_eq!(
        event_names(&items),
        [
            "thread.run.created",
            "thread.run.in_progress",
            "thread.message.delta",
            "thread.run.completed"
        ]
    );
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("the stream ends with the usage of the completed run: {items:?}");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (10, 5));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/threads/thread_1/runs");
    assert_eq!(sent.json()["stream"], json!(true));
    assert_eq!(sent.json()["model"], json!("gpt-4o-mini"));
    assert_eq!(sent.header("openai-beta"), Some("assistants=v2"));
    assert_eq!(sent.header("accept"), Some("text/event-stream"));
}

#[tokio::test]
async fn a_stream_that_stops_for_tool_outputs_ends_without_usage_of_its_own() {
    let rig = Rig::new().await;
    let body = concat!(
        "event: thread.run.created\ndata: {\"id\":\"run_1\",\"object\":\"thread.run\",\"status\":\"queued\"}\n\n",
        "event: thread.run.requires_action\ndata: {\"id\":\"run_1\",\"object\":\"thread.run\",\"status\":\"requires_action\",\"usage\":null,\"required_action\":{\"type\":\"submit_tool_outputs\"}}\n\n",
        "event: done\ndata: [DONE]\n\n",
    );
    let items = streamed_run(&rig, body).await;
    assert_eq!(
        event_names(&items),
        ["thread.run.created", "thread.run.requires_action"]
    );
    let last_run = items.iter().rev().find_map(|item| match item {
        Ok(StreamItem::Event(event)) => event.run(),
        _ => None,
    });
    assert_eq!(
        last_run.map(|run| run.status),
        Some("requires_action".to_owned())
    );
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("{items:?}");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (0, 0));
}

#[tokio::test]
async fn a_stream_cut_before_a_run_ends_is_an_upstream_failure() {
    let rig = Rig::new().await;
    let body = "event: thread.run.created\ndata: {\"id\":\"run_1\",\"object\":\"thread.run\",\"status\":\"queued\"}\n\n";
    let items = streamed_run(&rig, body).await;
    assert_eq!(event_names(&items), ["thread.run.created"]);
    let Some(Err(error)) = items.last() else {
        panic!("{items:?}");
    };
    assert_eq!(error.class, UpstreamErrorClass::Connection);
    assert!(error.sent);
}

#[tokio::test]
async fn an_error_event_is_an_in_band_failure_and_an_unnamed_event_is_malformed() {
    let rig = Rig::new().await;
    let body = "event: error\ndata: {\"error\":{\"code\":\"server_error\",\"message\":\"x\"}}\n\n";
    let items = streamed_run(&rig, body).await;
    let Some(Err(error)) = items.last() else {
        panic!("{items:?}");
    };
    assert_eq!(error.class, UpstreamErrorClass::Server);
    assert_eq!(error.provider_code.as_deref(), Some("server_error"));
    assert!(error.sent);

    let unnamed = streamed_run(&rig, "data: {\"id\":\"run_1\"}\n\n").await;
    assert!(
        matches!(unnamed.last(), Some(Err(error)) if error.class != UpstreamErrorClass::Connection),
        "{unnamed:?}"
    );
}

#[tokio::test]
async fn a_streamed_continuation_posts_tool_outputs_with_stream_true() {
    let rig = Rig::new().await;
    rig.server
        .queue(Reply::bytes("text/event-stream", RUN_EVENTS.as_bytes()));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let outputs: assistants::SubmitToolOutputsRequest =
        serde_json::from_value(json!({"tool_outputs": [{"tool_call_id": "c", "output": "o"}]}))
            .unwrap();
    let outcome = AssistantsProvider::stream_tool_outputs(
        &rig.adapter,
        &ProviderResourceRef::new("thread_1"),
        &ProviderJobRef::new("thread_1:run_1"),
        call(outputs, &view, &rig.creds, &span),
    )
    .await
    .unwrap();
    let Outcome::Stream(stream) = outcome else {
        panic!("a streamed continuation answers a stream");
    };
    let items: RunItems = stream.collect().await;
    assert!(matches!(items.last(), Some(Ok(StreamItem::Usage(_)))));
    let sent = &rig.server.requests()[0];
    assert_eq!(
        sent.path,
        "/v1/threads/thread_1/runs/run_1/submit_tool_outputs"
    );
    assert_eq!(sent.json()["stream"], json!(true));
}
