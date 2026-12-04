//! DashScope and MiniMax video tasks: created and polled on the root of the deployment's host,
//! not below its chat base (reference `litellm/llms/dashscope/videos` and
//! `litellm/llms/minimax/videos`, read 2026-12-04). The vendor answers are shaped from the
//! reference's parsing code, not recorded.

use litellm_domain::jobs::JobTerminal;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::ServiceUnit;
use litellm_ports::provider::{
    JobPoll, ProviderJobRef, UpstreamError, VideoProvider, VideoRequest,
};
use litellm_protocol::video;
use litellm_test_suite::recording_server::Reply;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::wire::{SECRET, ServiceRig, call};

impl ServiceRig {
    async fn dashscope() -> ServiceRig {
        ServiceRig::new("dashscope", "/compatible-mode/v1", "wan3.0-video").await
    }

    async fn minimax() -> ServiceRig {
        ServiceRig::new("minimax", "/v1", "MiniMax-H3").await
    }

    async fn submit(&self, extra: Value) -> Result<ProviderJobRef, UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        let mut body = json!({"prompt": "a fox", "model": "client-chosen"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: video::CreateRequest = serde_json::from_value(body).unwrap();
        self.adapter
            .submit(call(
                VideoRequest::Create(request),
                &view,
                &self.creds,
                &span,
            ))
            .await
    }

    async fn poll(&self, id: &str, body: &Value) -> JobPoll<video::Video> {
        self.server.queue(Reply::json(200, body));
        let view = self.target.view();
        self.adapter
            .poll(&view, &self.creds, &ProviderJobRef::new(id.to_owned()))
            .await
            .unwrap()
    }

    async fn billed(&self, finished: &video::Video) -> Vec<(String, Decimal)> {
        let view = self.target.view();
        let usage = self
            .adapter
            .finalize(
                &view,
                &self.creds,
                &ProviderJobRef::new("t-1".to_owned()),
                finished,
            )
            .await
            .unwrap();
        usage
            .service
            .iter()
            .filter_map(|(unit, quantity)| match unit {
                ServiceUnit::VideoOutSeconds { resolution } => {
                    Some((resolution.as_str().to_owned(), quantity.value()))
                }
                _ => None,
            })
            .collect()
    }
}

fn ended(polled: JobPoll<video::Video>) -> (video::Video, Option<JobTerminal>) {
    match polled {
        JobPoll::Running(status) => (status, None),
        JobPoll::Terminal(status, ended) => (status, Some(ended)),
        JobPoll::NotFound => panic!("found"),
    }
}

#[tokio::test]
async fn dashscope_task_is_created_at_the_host_root_with_the_async_header_and_the_tier_of_the_size()
{
    let rig = ServiceRig::dashscope().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"output": {"task_id": "t-1", "task_status": "PENDING"}, "request_id": "r"}),
    ));
    let started = rig
        .submit(json!({"seconds": "5", "size": "1280x720"}))
        .await
        .unwrap();
    assert_eq!(started.expose(), "t-1");
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        (
            "POST",
            "/api/v1/services/aigc/video-generation/video-synthesis"
        )
    );
    assert_eq!(sent.header("x-dashscope-async"), Some("enable"));
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({
            "model": "wan3.0-video", "input": {"prompt": "a fox"},
            "parameters": {"duration": 5, "ratio": "16:9", "resolution": "720P"}
        })
    );
}

#[tokio::test]
async fn dashscope_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = ServiceRig::dashscope().await;
    for extra in [
        json!({"seconds": "0"}),
        json!({"seconds": "five"}),
        json!({"size": "big"}),
        json!({"size": "0x720"}),
        json!({"input_reference": "x"}),
    ] {
        let error = rig.submit(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn dashscope_poll_reads_the_task_path_at_the_host_root_and_maps_each_status() {
    let rig = ServiceRig::dashscope().await;
    let succeeded = json!({
        "output": {"task_id": "t-1", "task_status": "SUCCEEDED", "video_url": "https://oss.example/a.mp4"},
        "usage": {"duration": 5, "SR": 720, "ratio": "16:9"}
    });
    let failed = json!({"output": {"task_id": "t-1", "task_status": "FAILED", "code": "InternalError", "message": "secret detail"}});
    let cases = [
        (
            json!({"output": {"task_id": "t-1", "task_status": "PENDING"}}),
            None,
        ),
        (
            json!({"output": {"task_id": "t-1", "task_status": "RUNNING"}}),
            None,
        ),
        (succeeded, Some(JobTerminal::Completed)),
        (failed, Some(JobTerminal::Failed)),
        (
            json!({"output": {"task_id": "t-1", "task_status": "CANCELED"}}),
            Some(JobTerminal::Cancelled),
        ),
    ];
    for (body, terminal) in cases {
        let (status, reached) = ended(rig.poll("t-1", &body).await);
        assert_eq!(reached, terminal, "{body}");
        assert_eq!(status.id, "t-1");
        assert_eq!(status.status, body["output"]["task_status"]);
        match terminal {
            Some(JobTerminal::Completed) => {
                assert_eq!(status.seconds.as_deref(), Some("5"));
                assert_eq!(status.size.as_deref(), Some("1280x720"));
                assert_eq!(status.extra["video_url"], "https://oss.example/a.mp4");
            }
            Some(JobTerminal::Failed) => {
                assert_eq!(status.extra["error"], json!({"code": "InternalError"}));
                assert_eq!(status.seconds, None);
            }
            _ => assert_eq!(status.seconds, None),
        }
    }
    assert!(
        rig.server
            .requests()
            .iter()
            .all(|sent| sent.method == "GET" && sent.path == "/api/v1/tasks/t-1")
    );
}

#[tokio::test]
async fn dashscope_unknown_task_is_not_found_and_a_succeeded_task_without_seconds_is_refused() {
    let rig = ServiceRig::dashscope().await;
    let unknown = json!({"output": {"task_id": "t-9", "task_status": "UNKNOWN"}});
    rig.server.queue(Reply::json(200, &unknown));
    let view = rig.target.view();
    let polled = rig
        .adapter
        .poll(&view, &rig.creds, &ProviderJobRef::new("t-9".to_owned()))
        .await
        .unwrap();
    assert!(matches!(polled, JobPoll::NotFound));
    let no_usage = json!({"output": {"task_id": "t-1", "task_status": "SUCCEEDED"}});
    rig.server.queue(Reply::json(200, &no_usage));
    let Err(error) = rig
        .adapter
        .poll(&view, &rig.creds, &ProviderJobRef::new("t-1".to_owned()))
        .await
    else {
        panic!("refused")
    };
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[tokio::test]
async fn dashscope_poll_refuses_a_task_id_that_would_change_the_path_before_sending() {
    let rig = ServiceRig::dashscope().await;
    let view = rig.target.view();
    for id in ["", ".", ".."] {
        let Err(error) = rig
            .adapter
            .poll(&view, &rig.creds, &ProviderJobRef::new(id.to_owned()))
            .await
        else {
            panic!("refused")
        };
        assert!(!error.sent, "{id}");
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn dashscope_bills_a_finished_task_at_the_tier_it_rendered_and_a_failed_one_at_nothing() {
    let rig = ServiceRig::dashscope().await;
    let finished: video::Video = serde_json::from_value(
        json!({"id": "t-1", "status": "SUCCEEDED", "seconds": "5", "size": "1280x720"}),
    )
    .unwrap();
    assert_eq!(
        rig.billed(&finished).await,
        vec![("720p".to_owned(), Decimal::from(5))]
    );
    let failed: video::Video =
        serde_json::from_value(json!({"id": "t-1", "status": "FAILED"})).unwrap();
    assert!(rig.billed(&failed).await.is_empty());
}

#[tokio::test]
async fn minimax_task_is_created_at_the_host_root_with_the_default_tier_and_the_size_ratio() {
    let rig = ServiceRig::minimax().await;
    rig.server
        .queue(Reply::json(200, &json!({"task_id": "m-1"})));
    let started = rig
        .submit(json!({"seconds": "6", "size": "1024x576"}))
        .await
        .unwrap();
    assert_eq!(started.expose(), "m-1");
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v2/video_generation")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({
            "model": "MiniMax-H3", "content": [{"type": "text", "text": "a fox"}],
            "resolution": "768P", "duration": 6, "ratio": "16:9"
        })
    );
}

#[tokio::test]
async fn minimax_task_without_seconds_or_size_takes_five_seconds_at_sixteen_to_nine() {
    let rig = ServiceRig::minimax().await;
    rig.server
        .queue(Reply::json(200, &json!({"task_id": "m-1"})));
    rig.submit(json!({})).await.unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.json()["duration"], 5);
    assert_eq!(sent.json()["ratio"], "16:9");
}

#[tokio::test]
async fn minimax_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = ServiceRig::minimax().await;
    for extra in [
        json!({"seconds": "0"}),
        json!({"seconds": "-3"}),
        json!({"size": "wide"}),
        json!({"size": "0x0"}),
        json!({"input_reference": "x"}),
    ] {
        let error = rig.submit(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

fn task(status: &str, extra: Value) -> Value {
    let mut task = json!({"id": "m-1", "model": "MiniMax-H3", "status": status});
    task.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    json!({"task": task})
}

#[tokio::test]
async fn minimax_poll_reads_the_query_path_at_the_host_root_and_maps_each_status() {
    let rig = ServiceRig::minimax().await;
    let done = task(
        "succeeded",
        json!({
            "resolution": "768P", "duration": 6, "ratio": "16:9",
            "content": {"url": "https://cdn.example/m.mp4"}
        }),
    );
    let failed = task(
        "failed",
        json!({"error": {"code": "1004", "message": "secret detail"}}),
    );
    let cases = [
        (task("queued", json!({})), None),
        (task("running", json!({})), None),
        (done, Some(JobTerminal::Completed)),
        (failed, Some(JobTerminal::Failed)),
        (task("cancelled", json!({})), Some(JobTerminal::Cancelled)),
    ];
    for (body, terminal) in cases {
        let (status, reached) = ended(rig.poll("m-1", &body).await);
        assert_eq!(reached, terminal, "{body}");
        assert_eq!(status.id, "m-1");
        assert_eq!(status.status, body["task"]["status"]);
        match terminal {
            Some(JobTerminal::Completed) => {
                assert_eq!(status.seconds.as_deref(), Some("6"));
                assert_eq!(status.size.as_deref(), Some("1365x768"));
                assert_eq!(status.extra["video_url"], "https://cdn.example/m.mp4");
            }
            Some(JobTerminal::Failed) => {
                assert_eq!(status.extra["error"], json!({"code": "1004"}));
                assert_eq!(status.seconds, None);
            }
            _ => assert_eq!(status.seconds, None),
        }
    }
    assert!(
        rig.server
            .requests()
            .iter()
            .all(|sent| sent.method == "GET" && sent.path == "/v2/query/video_generation/m-1")
    );
}

#[tokio::test]
async fn minimax_refuses_a_task_answer_it_cannot_bill_or_does_not_know() {
    let rig = ServiceRig::minimax().await;
    let view = rig.target.view();
    let job = ProviderJobRef::new("m-1".to_owned());
    for body in [
        task("succeeded", json!({"resolution": "768P"})),
        task("succeeded", json!({"duration": 6})),
        task("succeeded", json!({"resolution": "2K", "duration": 6})),
        task("exploded", json!({})),
        json!({"unrelated": true}),
    ] {
        rig.server.queue(Reply::json(200, &body));
        let Err(error) = rig.adapter.poll(&view, &rig.creds, &job).await else {
            panic!("refused")
        };
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
    }
}

#[tokio::test]
async fn minimax_bills_a_finished_task_at_the_tier_it_rendered_and_a_failed_one_at_nothing() {
    let rig = ServiceRig::minimax().await;
    let finished: video::Video = serde_json::from_value(
        json!({"id": "m-1", "status": "succeeded", "seconds": "6", "size": "1365x768"}),
    )
    .unwrap();
    assert_eq!(
        rig.billed(&finished).await,
        vec![("768p".to_owned(), Decimal::from(6))]
    );
    let failed: video::Video =
        serde_json::from_value(json!({"id": "m-1", "status": "failed"})).unwrap();
    assert!(rig.billed(&failed).await.is_empty());
}

#[tokio::test]
async fn dashscope_poll_keeps_a_task_id_with_a_slash_inside_one_encoded_path_segment() {
    let rig = ServiceRig::dashscope().await;
    let body = json!({"output": {"task_id": "a/b", "task_status": "RUNNING"}});
    let (status, reached) = ended(rig.poll("a/b", &body).await);
    assert_eq!((status.status.as_str(), reached), ("RUNNING", None));
    assert_eq!(rig.server.requests()[0].path, "/api/v1/tasks/a%2Fb");
}

#[tokio::test]
async fn minimax_unknown_task_answered_500_record_not_found_is_a_bad_request_not_a_server_fault() {
    let rig = ServiceRig::minimax().await;
    rig.server.queue(Reply::json(
        500,
        &json!({"base_resp": {"status_code": 1004, "status_msg": "record not found"}}),
    ));
    let view = rig.target.view();
    let Err(error) = rig
        .adapter
        .poll(&view, &rig.creds, &ProviderJobRef::new("m-404".to_owned()))
        .await
    else {
        panic!("refused")
    };
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    rig.server.queue(Reply::json(
        500,
        &json!({"base_resp": {"status_msg": "boom"}}),
    ));
    let Err(error) = rig
        .adapter
        .poll(&view, &rig.creds, &ProviderJobRef::new("m-500".to_owned()))
        .await
    else {
        panic!("refused")
    };
    assert_eq!(error.class, UpstreamErrorClass::Server);
}
