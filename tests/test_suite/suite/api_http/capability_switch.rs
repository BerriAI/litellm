//! The endpoint family switch: which paths belong to which family, and that the gate refuses a
//! switched-off family before the handler runs while every other path is served.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use axum::routing::post;
use litellm_api_http::capability_switch::{EndpointFamily, family_of, gate};
use tower::ServiceExt;

#[test]
fn every_path_form_of_a_family_maps_to_it_and_other_paths_to_none() {
    use EndpointFamily::*;
    let cases = [
        ("/v1/chat/completions", Some(Chat)),
        ("/chat/completions", Some(Chat)),
        ("/openai/deployments/gpt/chat/completions", Some(Chat)),
        ("/engines/gpt/chat/completions", Some(Chat)),
        ("/openai/v1/chat/completions", Some(Chat)),
        ("/v1/completions", Some(Completions)),
        ("/engines/gpt/completions", Some(Completions)),
        ("/v1/messages", Some(Messages)),
        ("/v1/messages/count_tokens", Some(Messages)),
        ("/v1/embeddings", Some(Embeddings)),
        ("/embeddings", Some(Embeddings)),
        ("/openai/deployments/e/embeddings", Some(Embeddings)),
        ("/v1/responses", Some(Responses)),
        ("/responses/resp_1", Some(Responses)),
        ("/v1/realtime", Some(Realtime)),
        ("/v1/files/file_1/content", Some(Files)),
        ("/v1/batches", Some(Batches)),
        ("/v1/fine_tuning/jobs", Some(FineTuning)),
        ("/v1/images/generations", Some(Images)),
        ("/v1/audio/speech", Some(Audio)),
        ("/v1/videos", Some(Videos)),
        ("/v1/moderations", Some(Moderations)),
        ("/v1/rerank", Some(Rerank)),
        ("/v2/rerank", Some(Rerank)),
        ("/v1/ocr", Some(Ocr)),
        ("/v1/assistants", Some(Assistants)),
        ("/threads/t_1/messages", Some(Assistants)),
        ("/v1/search/web", Some(Search)),
        ("/v1/models", None),
        ("/v1/models/gpt", None),
        ("/health/ready", None),
        ("/admin/v1/keys", None),
        ("/utils/token_counter", None),
        ("/", None),
        ("", None),
    ];
    for (path, family) in cases {
        assert_eq!(family_of(path), family, "{path}");
    }
}

#[test]
fn configuration_names_are_the_closed_set_and_round_trip() {
    let all: BTreeSet<EndpointFamily> = serde_json::from_str(
        r#"["chat","completions","messages","embeddings","responses","realtime","files","batches",
            "fine_tuning","images","audio","videos","moderations","rerank","ocr","assistants","search"]"#,
    )
    .unwrap();
    assert_eq!(all.len(), 17);
    for family in &all {
        let quoted = format!("\"{}\"", family.name());
        assert_eq!(
            serde_json::from_str::<EndpointFamily>(&quoted).unwrap(),
            *family
        );
    }
    assert!(serde_json::from_str::<EndpointFamily>("\"chats\"").is_err());
}

async fn call(app: &Router, path: &str) -> (StatusCode, String) {
    let reply = app
        .clone()
        .oneshot(Request::post(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = reply.status();
    let body = to_bytes(reply.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn served(reached: Arc<AtomicUsize>) -> &'static str {
    reached.fetch_add(1, Ordering::SeqCst);
    "served"
}

#[tokio::test]
async fn a_switched_off_family_is_refused_before_its_handler_and_the_rest_is_served() {
    let reached = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route(
            "/v1/embeddings",
            post({
                let reached = Arc::clone(&reached);
                move || served(reached)
            }),
        )
        .route(
            "/v1/chat/completions",
            post({
                let reached = Arc::clone(&reached);
                move || served(reached)
            }),
        )
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(BTreeSet::from([EndpointFamily::Embeddings])),
            gate,
        ));
    let (status, body) = call(&app, "/v1/embeddings").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], "capability_disabled");
    assert_eq!(reached.load(Ordering::SeqCst), 0, "the handler ran");
    let (status, body) = call(&app, "/v1/chat/completions").await;
    assert_eq!((status, body.as_str()), (StatusCode::OK, "served"));
    assert_eq!(reached.load(Ordering::SeqCst), 1);
}
