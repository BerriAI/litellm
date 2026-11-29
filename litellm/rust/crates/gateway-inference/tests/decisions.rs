mod support;

use std::time::Duration;

use axum::Router;
use litellm_http::Client;
use rstest::rstest;
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::oneshot, time::timeout};

async fn post(app: Router, path: &str, body: &str) -> (u16, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown, stopped) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .await
    });

    let response = Client::for_test()
        .post(format!("http://{address}{path}"))
        .timeout(Duration::from_secs(5))
        .header("content-type", "application/json")
        .body(body.to_owned())
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = response.text().await.unwrap();
    println!("POST {path} returned {status} {body}");

    shutdown.send(()).unwrap();
    timeout(Duration::from_secs(5), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    (status, body)
}

#[rstest]
#[case::decisions("/decisions", r#"{"model":"public/model","input":"Input","questions":[{"type":"predicate","instructions":"Question"}]}"#)]
#[case::versioned_decisions("/v1/decisions", r#"{"model":"public/model","input":"Input","questions":[{"type":"predicate","instructions":"Question"}]}"#)]
#[case::systemone("/systemone", r#"{"model":"public/model","state":"State","questions":{"urgent":{"type":"noul","instructions":"Question"}}}"#)]
#[case::versioned_systemone("/v1/systemone", r#"{"model":"public/model","state":"State","questions":{"urgent":{"type":"noul","instructions":"Question"}}}"#)]
#[tokio::test]
async fn decision_routes_return_the_expected_http_status(#[case] path: &str, #[case] body: &str) {
    let app = support::app("public/model", "http://127.0.0.1:9");
    let (status, response) = post(app, path, body).await;
    assert_eq!(status, 501);
    assert_eq!(
        serde_json::from_str::<Value>(&response).unwrap(),
        json!({
            "error": {
                "message": "Rust decision inference is not implemented yet",
                "type": "not_implemented",
                "code": "not_implemented"
            }
        })
    );
}

#[rstest]
#[case::decisions("/decisions", r#"{"model":"public/model","input":"Input"}"#)]
#[case::systemone("/v1/systemone", r#"{"model":"public/model","state":"State"}"#)]
#[tokio::test]
async fn decision_routes_reject_missing_questions(#[case] path: &str, #[case] body: &str) {
    let app = support::app("public/model", "http://127.0.0.1:9");
    let (status, _) = post(app, path, body).await;
    assert_eq!(status, 400);
}
