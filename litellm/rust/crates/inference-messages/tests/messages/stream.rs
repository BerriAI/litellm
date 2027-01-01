use std::{
    ops::ControlFlow,
    sync::{Mutex, mpsc},
};

use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt};
use litellm_inference_messages::{
    MessagesCallResponse,
    route::{Messages, MessagesStreamHead},
};
use litellm_inference_testing::{RecordingSecrets, no_secrets};
use litellm_tracing::{Logger, Metadata, Record, Sink};
use rstest::rstest;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    task::JoinHandle,
};

use super::*;

const UPSTREAM_HEADERS: [(&str, &str); 2] = [
    ("request-id", "req_upstream_123"),
    ("anthropic-ratelimit-requests-remaining", "41"),
];

const SSE_BODY: &str = "event: message_start\ndata: {\"type\":\"message_start\"}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

enum Seen {
    Open(Vec<(String, String)>),
    Deliver(Bytes),
}

struct TraceSink(mpsc::Sender<(String, Value)>);

impl Sink for TraceSink {
    fn is_enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target().starts_with("litellm_inference_messages")
    }

    fn emit(&self, record: &Record) {
        self.0
            .send((record.message.clone(), Value::Object(record.fields.clone())))
            .unwrap();
    }
}

/// Projects like `LocalMessagesHost`, records every stream op in the order the route
/// performs it, and detaches after `detach_after` ops.
struct RecordingStreamHost {
    call: LocalMessagesHost,
    detach_after: usize,
    seen: Mutex<Vec<Seen>>,
}

impl RecordingStreamHost {
    fn new(call: MessagesCall, detach_after: usize) -> Self {
        Self {
            call: LocalMessagesHost::new(call),
            detach_after,
            seen: Mutex::new(Vec::new()),
        }
    }

    fn record(&self, op: Seen) -> ControlFlow<()> {
        let mut seen = self.seen.lock().unwrap();
        seen.push(op);
        match seen.len() < self.detach_after {
            true => ControlFlow::Continue(()),
            false => ControlFlow::Break(()),
        }
    }
}

impl RecordingStreamHost {
    pub fn request(&self) -> Result<MessagesCall, Error> {
        self.call.request()
    }
    pub fn runtime(&self) -> litellm_host_rust::in_process::Host<'_, (), Self, Self> {
        litellm_host_rust::in_process::Host {
            services: &(),
            interceptors: self,
            stream: self,
            observers: None,
        }
    }
}

impl litellm_host_rust::in_process::StreamConsumer<Messages> for RecordingStreamHost {
    async fn open_stream(&self, head: MessagesStreamHead) -> Result<ControlFlow<()>, Error> {
        Ok(self.record(Seen::Open(head.headers)))
    }
    async fn send_chunk(&self, chunk: Bytes) -> Result<ControlFlow<()>, Error> {
        Ok(self.record(Seen::Deliver(chunk)))
    }
}
impl litellm_host::lifecycle::CallObserver for RecordingStreamHost {
    fn observe(&self, _: litellm_host::lifecycle::CallEvent) {}
}
impl litellm_host::interceptors::Interceptors<<Messages as litellm_host::protocol::Protocol>::Error>
    for RecordingStreamHost
{
    async fn before_provider_request(
        &self,
        wire: litellm_host::interceptors::WireRequest,
        _: litellm_host::interceptors::RequestContext,
    ) -> Result<
        litellm_host::interceptors::WireRequest,
        <Messages as litellm_host::protocol::Protocol>::Error,
    > {
        Ok(wire)
    }
    async fn after_provider_response(
        &self,
        raw: litellm_host::interceptors::RawResponse,
    ) -> Result<(), <Messages as litellm_host::protocol::Protocol>::Error> {
        litellm_host::lifecycle::CallObserver::observe(
            self,
            litellm_host::lifecycle::CallEvent::Execution(
                litellm_host::lifecycle::ExecutionEvent::ProviderResponseReceived { raw },
            ),
        );
        Ok(())
    }
}

fn streaming(call: MessagesCall, api_base: String) -> MessagesCall {
    MessagesCall {
        api_key: Some("sk-ant".into()),
        api_base: Some(api_base),
        ..with_fields(call, json!({"stream": true}))
    }
}

fn sse_response() -> ResponseTemplate {
    UPSTREAM_HEADERS.iter().fold(
        ResponseTemplate::new(200).set_body_raw(SSE_BODY, "text/event-stream"),
        |response, (name, value)| response.insert_header(*name, *value),
    )
}

async fn stream_through(host: &RecordingStreamHost) -> Result<MessagesOutput, Error> {
    litellm_host_rust::in_process::run_hosted(
        machine(Arc::new(RecordingSecrets::empty()))(host.request()?),
        host.runtime(),
    )
    .await
}

#[rstest]
#[tokio::test]
async fn upstream_headers_are_on_the_stream_head_before_the_first_chunk(
    call: MessagesCall,
    #[values("anthropic", "minimax")] provider: &str,
) {
    let upstream = upstream([sse_response()]).await;
    let host = RecordingStreamHost::new(
        streaming(
            MessagesCall {
                custom_llm_provider: Some(provider.into()),
                ..call
            },
            upstream.uri(),
        ),
        usize::MAX,
    );

    let outcome = stream_through(&host).await.expect("streamed call succeeds");

    assert!(matches!(outcome, MessagesOutput::StreamEnded));
    let seen = host.seen.into_inner().unwrap();
    let [Seen::Open(headers), chunks @ ..] = seen.as_slice() else {
        panic!("the stream opens before any chunk is delivered");
    };
    let surfaced: Vec<(&str, &str)> = headers
        .iter()
        .filter(|(name, _)| {
            UPSTREAM_HEADERS
                .iter()
                .any(|(upstream, _)| upstream == name)
        })
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(surfaced, UPSTREAM_HEADERS);
    let delivered: Vec<u8> = chunks
        .iter()
        .flat_map(|step| match step {
            Seen::Deliver(chunk) => chunk.to_vec(),
            Seen::Open(_) => panic!("the stream opens exactly once"),
        })
        .collect();
    assert_eq!(delivered, SSE_BODY.as_bytes());
}

#[rstest]
#[tokio::test]
async fn debug_trace_keeps_provider_input_and_every_stream_chunk(call: MessagesCall) {
    let upstream = upstream([sse_response()]).await;
    let host = RecordingStreamHost::new(streaming(call, upstream.uri()), usize::MAX);
    let (sender, receiver) = mpsc::channel();

    Logger::new(TraceSink(sender))
        .instrument(stream_through(&host))
        .await
        .unwrap();

    let records: Vec<(String, Value)> = receiver.try_iter().collect();
    let request = records
        .iter()
        .find(|(message, _)| message == "provider request")
        .unwrap();
    let body: Value = serde_json::from_str(request.1["body"].as_str().unwrap()).unwrap();
    assert_eq!(body["messages"][0]["content"], "hi");
    assert_eq!(request.1["stream"], true);
    let chunks: String = records
        .iter()
        .filter(|(message, fields)| {
            message == "stream chunk" && fields["stage"] == "provider_response"
        })
        .map(|(_, fields)| fields["chunk"].as_str().unwrap())
        .collect();
    assert_eq!(chunks, SSE_BODY);
    assert!(!format!("{records:?}").contains("sk-ant"));
}

#[rstest]
#[tokio::test]
async fn debug_trace_hides_mcp_server_tokens_that_still_reach_the_provider(call: MessagesCall) {
    let upstream = upstream([sse_response()]).await;
    let servers = json!([{
        "type": "url",
        "url": "https://mcp.example.com/sse",
        "name": "docs",
        "authorization_token": "mcp-server-token"
    }]);
    let call = with_fields(call, json!({"mcp_servers": servers}));
    let host = RecordingStreamHost::new(streaming(call, upstream.uri()), usize::MAX);
    let (sender, receiver) = mpsc::channel();

    Logger::new(TraceSink(sender))
        .instrument(stream_through(&host))
        .await
        .unwrap();

    let records: Vec<(String, Value)> = receiver.try_iter().collect();
    let request = records
        .iter()
        .find(|(message, _)| message == "provider request")
        .unwrap();
    let logged: Value = serde_json::from_str(request.1["body"].as_str().unwrap()).unwrap();
    assert_eq!(logged["mcp_servers"][0]["name"], "docs");
    assert!(!format!("{records:?}").contains("mcp-server-token"));
    let sent: Value = upstream.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap();
    assert_eq!(sent["mcp_servers"], servers);
}

#[rstest]
#[case::at_open(1)]
#[case::after_the_first_chunk(2)]
#[tokio::test]
async fn a_detached_caller_receives_nothing_more(call: MessagesCall, #[case] detach_after: usize) {
    let upstream = upstream([sse_response()]).await;
    let host = RecordingStreamHost::new(streaming(call, upstream.uri()), detach_after);

    let outcome = stream_through(&host)
        .await
        .expect("a detached stream still completes");

    assert!(matches!(outcome, MessagesOutput::Detached));
    assert_eq!(host.seen.into_inner().unwrap().len(), detach_after);
}

#[rstest]
#[case::text_body(ResponseTemplate::new(429).set_body_string("slow down"), "slow down")]
#[case::json_envelope(
    status_response(429, json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}})),
    r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#
)]
#[rstest::rstest]
#[tokio::test]
async fn an_upstream_error_fails_the_call_without_opening_the_stream(
    call: MessagesCall,
    #[case] response: ResponseTemplate,
    #[case] body: &str,
) {
    let upstream = upstream([response]).await;
    let host = RecordingStreamHost::new(streaming(call, upstream.uri()), usize::MAX);

    let error = stream_through(&host)
        .await
        .expect_err("upstream error propagates");

    assert_eq!(error.upstream_response(), Some((429, body)));
    assert!(host.seen.into_inner().unwrap().is_empty());
}

/// The native route relays bytes as they are. Python's synthetic `api_error` for a stream
/// that never reaches `message_stop` lives in its SSE wrapper, above this route.
#[rstest]
#[tokio::test]
async fn a_stream_that_ends_without_message_stop_is_relayed_as_is(call: MessagesCall) {
    const INCOMPLETE: &str = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n";
    let upstream =
        upstream([ResponseTemplate::new(200).set_body_raw(INCOMPLETE, "text/event-stream")]).await;
    let host = RecordingStreamHost::new(streaming(call, upstream.uri()), usize::MAX);

    stream_through(&host).await.expect("streamed call succeeds");

    let delivered: Vec<u8> = host
        .seen
        .into_inner()
        .unwrap()
        .iter()
        .flat_map(|step| match step {
            Seen::Deliver(chunk) => chunk.to_vec(),
            Seen::Open(_) => Vec::new(),
        })
        .collect();
    assert_eq!(delivered, INCOMPLETE.as_bytes());
}

/// Serves one SSE chunk and then holds the connection open without ever finishing.
async fn stalling_upstream() -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let connection = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = vec![0; 4096];
        let _ = socket.read(&mut request).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n\
                  1f\r\nevent: message_start\ndata: {}\n\n\r\n",
            )
            .await
            .unwrap();
        let _ = socket.read_to_end(&mut Vec::new()).await;
    });
    (base, connection)
}

#[rstest]
#[tokio::test]
async fn the_timeout_covers_a_stalled_stream_body(call: MessagesCall) {
    let (base, connection) = stalling_upstream().await;
    let host = RecordingStreamHost::new(
        MessagesCall {
            timeout: Some(Duration::from_millis(300)),
            ..streaming(call, base)
        },
        usize::MAX,
    );

    let error = tokio::time::timeout(Duration::from_secs(5), stream_through(&host))
        .await
        .expect("the stalled stream gives up within the timeout")
        .expect_err("a stalled body fails the call");

    assert!(error.may_have_reached_provider(), "{error:?}");
    assert!(!error.is_request(), "{error:?}");
    assert_eq!(error.upstream_response(), None);
    let seen = host.seen.into_inner().unwrap();
    assert!(
        matches!(seen.as_slice(), [Seen::Open(_), Seen::Deliver(chunk)] if chunk.as_ref() == b"event: message_start\ndata: {}\n\n"),
        "the chunk before the stall reached the caller, saw {} ops",
        seen.len()
    );
    tokio::time::timeout(Duration::from_secs(5), connection)
        .await
        .expect("timing out closes the upstream connection")
        .unwrap();
}

#[rstest]
#[case::anthropic("anthropic")]
#[case::azure_ai("azure_ai")]
#[case::edenai("edenai")]
#[tokio::test]
async fn the_sdk_returns_stream_headers_and_every_sse_byte(
    call: MessagesCall,
    #[case] provider: &str,
) {
    let upstream = upstream([sse_response()]).await;
    let response = messages_route(no_secrets())
        .execute(
            MessagesCall {
                custom_llm_provider: Some(provider.into()),
                api_key: Some("stream-key".into()),
                litellm_params: Default::default(),
                ..streaming(call, upstream.uri())
            },
            &(),
            None,
        )
        .await
        .unwrap();

    let MessagesCallResponse::Stream { head, chunks } = response else {
        panic!("a streaming request returns a stream");
    };
    for (name, value) in UPSTREAM_HEADERS {
        assert!(head.headers.contains(&(name.into(), value.into())));
    }
    let delivered = chunks.try_collect::<Vec<_>>().await.unwrap().concat();
    assert_eq!(delivered, SSE_BODY.as_bytes());
    assert_eq!(only_request(&upstream).await.json()["stream"], true);
}

#[rstest]
#[tokio::test]
async fn the_sdk_returns_http_errors_before_opening_a_stream(call: MessagesCall) {
    let upstream = upstream([ResponseTemplate::new(429).set_body_string("slow down")]).await;
    let error = messages_route(no_secrets())
        .execute(streaming(call, upstream.uri()), &(), None)
        .await
        .err()
        .expect("upstream failure is returned by messages()");

    assert_eq!(error.upstream_response(), Some((429, "slow down")));
}

#[rstest]
#[case::before_reading(false)]
#[case::after_reading(true)]
#[tokio::test]
async fn dropping_the_sdk_stream_closes_the_unfinished_upstream(
    call: MessagesCall,
    #[case] read_chunk: bool,
) {
    let (base, connection) = stalling_upstream().await;
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        messages_route(no_secrets()).execute(
            MessagesCall {
                timeout: Some(Duration::from_secs(30)),
                ..streaming(call, base)
            },
            &(),
            None,
        ),
    )
    .await
    .expect("messages() returns before the upstream finishes")
    .unwrap();

    let MessagesCallResponse::Stream { mut chunks, .. } = response else {
        panic!("a streaming request returns a stream");
    };
    if read_chunk {
        let chunk = tokio::time::timeout(Duration::from_secs(5), chunks.next())
            .await
            .expect("the first chunk arrives before the upstream finishes")
            .unwrap()
            .unwrap();
        assert_eq!(chunk.as_ref(), b"event: message_start\ndata: {}\n\n");
    }
    assert!(!connection.is_finished());
    drop(chunks);
    tokio::time::timeout(Duration::from_secs(5), connection)
        .await
        .expect("dropping the stream closes the upstream connection")
        .unwrap();
}

/// Answers with an error head whose promised body never arrives.
async fn stalling_error_upstream() -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let connection = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = vec![0; 4096];
        let _ = socket.read(&mut request).await;
        socket
            .write_all(b"HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n")
            .await
            .unwrap();
        let _ = socket.read_to_end(&mut Vec::new()).await;
    });
    (base, connection)
}

#[rstest]
#[tokio::test]
async fn a_stalled_stream_error_body_reads_as_empty(call: MessagesCall) {
    let (base, connection) = stalling_error_upstream().await;
    let host = RecordingStreamHost::new(
        MessagesCall {
            timeout: Some(Duration::from_millis(300)),
            ..streaming(call, base)
        },
        usize::MAX,
    );

    let error = tokio::time::timeout(Duration::from_secs(5), stream_through(&host))
        .await
        .expect("the stalled error body gives up within the timeout")
        .expect_err("a stalled error body fails the call");

    assert!(error.may_have_reached_provider(), "{error:?}");
    assert_eq!(error.upstream_response(), Some((429, "")));
    assert!(host.seen.into_inner().unwrap().is_empty());
    tokio::time::timeout(Duration::from_secs(5), connection)
        .await
        .expect("timing out closes the upstream connection")
        .unwrap();
}

#[rstest]
#[tokio::test]
async fn the_sdk_yields_a_body_error_once_after_delivered_chunks(call: MessagesCall) {
    let (base, connection) = stalling_upstream().await;
    let response = messages_route(no_secrets())
        .execute(
            MessagesCall {
                timeout: Some(Duration::from_millis(300)),
                ..streaming(call, base)
            },
            &(),
            None,
        )
        .await
        .unwrap();

    let MessagesCallResponse::Stream { mut chunks, .. } = response else {
        panic!("a streaming request returns a stream");
    };
    assert_eq!(
        chunks.next().await.unwrap().unwrap().as_ref(),
        b"event: message_start\ndata: {}\n\n"
    );
    let error = tokio::time::timeout(Duration::from_secs(5), chunks.next())
        .await
        .expect("the stalled body times out")
        .unwrap()
        .unwrap_err();
    assert!(error.may_have_reached_provider(), "{error:?}");
    assert!(!error.is_request(), "{error:?}");
    assert_eq!(error.upstream_response(), None);
    assert!(chunks.next().await.is_none());
    tokio::time::timeout(Duration::from_secs(5), connection)
        .await
        .expect("the failed stream closes its upstream connection")
        .unwrap();
}

#[rstest]
#[tokio::test]
async fn a_host_on_anthropic_sse_is_relayed_byte_for_byte(call: MessagesCall) {
    let upstream = upstream([sse_response()]).await;
    let host = RecordingStreamHost::new(
        MessagesCall {
            custom_llm_provider: Some("azure_ai".into()),
            litellm_params: Default::default(),
            ..streaming(call, upstream.uri())
        },
        usize::MAX,
    );

    let outcome = stream_through(&host).await.expect("azure streams");

    assert!(matches!(outcome, MessagesOutput::StreamEnded));
    let seen = host.seen.into_inner().unwrap();
    let delivered: Vec<u8> = seen
        .iter()
        .filter_map(|step| match step {
            Seen::Deliver(chunk) => Some(chunk.to_vec()),
            Seen::Open(_) => None,
        })
        .flatten()
        .collect();
    assert_eq!(delivered, SSE_BODY.as_bytes());
}
