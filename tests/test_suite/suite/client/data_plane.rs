use std::time::Duration;

use futures_util::StreamExt as _;
use litellm_client::ClientError;
use litellm_protocol::chat::Request;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::fixture::{Reply, Script, client_for};

fn chat_request() -> Request {
    serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap()
}

fn chunk_event(text: &str) -> String {
    format!(
        "data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n"
    )
}

#[tokio::test]
async fn models_decode_x_litellm_extension_and_ignore_unknown_fields() {
    let script = Script::start(|_| {
        Reply::json(
            200,
            r#"{"object":"list","top_unknown":1,"data":[{"id":"gpt","object":"model","zzz":true,
               "x_litellm":{"mode":"chat","max_input_tokens":8000,"input_cost_per_mtok":2.5,"future_field":[1]}}]}"#,
        )
    })
    .await;
    let list = script.client().data().models().await.unwrap();
    let info = list.data[0].x_litellm.as_ref().unwrap();
    assert_eq!(info.mode.as_deref(), Some("chat"));
    assert_eq!(info.max_input_tokens, Some(8000));
    assert_eq!(
        info.input_cost_per_mtok.as_ref().unwrap().to_string(),
        "2.5"
    );
}

#[tokio::test]
async fn model_id_is_one_path_segment_and_expand_is_a_query() {
    let script = Script::start(|_| Reply::json(200, r#"{"id":"a/b","object":"model"}"#)).await;
    script.client().data().model("a/b", true).await.unwrap();
    assert_eq!(
        script.seen()[0].target,
        "/v1/models/a%2Fb?expand=model_info"
    );
}

#[tokio::test]
async fn chat_stream_yields_chunks_then_ends_on_done() {
    let body = format!(
        "{}{}data: [DONE]\n\n{}",
        chunk_event("he"),
        chunk_event("llo"),
        chunk_event("after")
    );
    let script = Script::start(move |_| Reply::event_stream(body.clone())).await;
    let stream = script
        .client()
        .data()
        .chat_stream(&chat_request())
        .await
        .unwrap();
    let chunks: Vec<_> = stream.collect().await;
    assert_eq!(chunks.len(), 2);
    let sent: serde_json::Value = serde_json::from_slice(&script.seen()[0].body).unwrap();
    assert_eq!(sent["stream"], true);
}

#[tokio::test]
async fn sse_event_over_limit_is_a_decode_error_not_an_allocation() {
    let body = format!("data: {}", "x".repeat(17 * 1024 * 1024));
    let script = Script::start(move |_| Reply::event_stream(body.clone())).await;
    let mut stream = script
        .client()
        .data()
        .chat_stream(&chat_request())
        .await
        .unwrap();
    let first = stream.next().await.unwrap();
    assert!(matches!(first, Err(ClientError::Decode { .. })));
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn non_json_event_is_a_decode_error() {
    let script = Script::start(|_| Reply::event_stream("data: not json\n\n".to_owned())).await;
    let mut stream = script
        .client()
        .data()
        .chat_stream(&chat_request())
        .await
        .unwrap();
    assert!(matches!(
        stream.next().await.unwrap(),
        Err(ClientError::Decode { .. })
    ));
}

// A raw TCP server sends the head of an event stream and one chunk, then waits for the peer to
// close. Dropping the stream must close the connection, which is how an upstream call is cancelled.
#[tokio::test]
async fn dropping_the_stream_cancels_the_upstream_request() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (closed_tx, closed_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buffer = vec![0u8; 16 * 1024];
        let mut head = Vec::new();
        while !head.windows(4).any(|w| w == b"\r\n\r\n") {
            let n = socket.read(&mut buffer).await.unwrap();
            head.extend_from_slice(&buffer[..n]);
        }
        let first = chunk_event("one");
        let reply = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{first}\r\n",
            first.len()
        );
        socket.write_all(reply.as_bytes()).await.unwrap();
        // The peer closing shows as EOF (or a reset) on read.
        loop {
            match socket.read(&mut buffer).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
        closed_tx.send(()).unwrap();
    });
    let client = client_for(url::Url::parse(&format!("http://127.0.0.1:{port}")).unwrap());
    let mut stream = client.data().chat_stream(&chat_request()).await.unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    drop(stream);
    tokio::time::timeout(Duration::from_secs(5), closed_rx)
        .await
        .expect("the server did not see the connection close")
        .unwrap();
}

#[tokio::test]
async fn session_summary_decodes_the_gateway_answer() {
    let script = Script::start(|_| {
        Reply::json(
            200,
            r#"{"session_id":"s1","requests":3,"cost_display":"$0.0123","last_served_model":"m"}"#,
        )
    })
    .await;
    let summary = script.client().data().session_summary("s1").await.unwrap();
    assert_eq!(summary.requests, 3);
    assert_eq!(script.seen()[0].target, "/v1/sessions/s1/summary");
}
