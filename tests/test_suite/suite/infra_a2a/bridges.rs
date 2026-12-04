//! The bridges to agent platforms that do not speak A2A (design §8.23.7), over the real outbound
//! client against local servers that record what they receive and answer what the test says. The
//! credential is a typed stand-in; the request each platform is sent, the way its answer is read
//! and what a bridge refuses to send are the code under test.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::http::HeaderValue;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_infra_a2a::{
    A2aLimits, AgentCoreBridge, DatabricksAgentBridge, HttpA2aClient, LangflowBridge,
    LanggraphBridge, WatsonxOrchestrateBridge,
};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_ports::a2a::{
    A2aError, AgentBridge, BridgeBackend, BridgeCredential, BridgeReply, BridgeRequest,
};
use litellm_ports::platform::NetworkScope;
use litellm_ports::provider::{AwsCredentials, AwsSessionKeys, SigningError};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

const KEY: &str = "platform-api-key-8d21";

fn client() -> Arc<HttpA2aClient> {
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    Arc::new(HttpA2aClient::new(
        Arc::new(clients),
        vec!["127.0.0.0/8".parse().unwrap()],
        A2aLimits::default(),
    ))
}

fn backend(server: &RecordingServer, credential: BridgeCredential) -> BridgeBackend {
    BridgeBackend {
        url: Some(Url::parse(&format!("{}/", server.base_url())).unwrap()),
        network: NetworkScope::PrivateAllowed,
        headers: Vec::new(),
        credential,
        timeout: Duration::from_secs(5),
        binding: "agent-1".to_owned(),
    }
}

fn bearer() -> BridgeCredential {
    BridgeCredential::Header {
        name: "authorization".to_owned(),
        value: SecretValue::new(format!("Bearer {KEY}")),
    }
}

fn object(value: &Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

async fn ask(
    bridge: &dyn AgentBridge,
    backend: &BridgeBackend,
    params: &Value,
    session: Option<&str>,
) -> Result<BridgeReply, A2aError> {
    let params = object(params);
    bridge
        .call(BridgeRequest {
            backend,
            params: &params,
            text: "what is the answer",
            session,
            request_id: "req-1",
        })
        .await
}

fn text(reply: Result<BridgeReply, A2aError>) -> String {
    reply.expect("the platform answered").text
}

#[tokio::test]
async fn langgraph_runs_the_registered_assistant_and_reads_the_last_ai_message() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"messages": [
            {"type": "human", "content": "what is the answer"},
            {"type": "ai", "content": "first"},
            {"type": "ai", "content": [{"type": "text", "text": "forty"}, {"type": "text", "text": "-two"}]},
        ]}),
    ));
    let bridge = LanggraphBridge::new(client());
    let params =
        json!({"assistant_id": "agent", "thread_id": "t-1", "config": {"recursion_limit": 3}});
    let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
    assert_eq!(text(reply), "forty-two");

    let seen = server.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        (seen[0].method.as_str(), seen[0].path.as_str()),
        ("POST", "/runs/wait")
    );
    assert_eq!(
        seen[0].json(),
        json!({
            "assistant_id": "agent",
            "input": {"messages": [{"role": "human", "content": "what is the answer"}]},
            "thread_id": "t-1",
            "config": {"recursion_limit": 3},
        })
    );
    assert_eq!(
        seen[0].header("authorization"),
        Some(&*format!("Bearer {KEY}"))
    );
}

#[tokio::test]
async fn langgraph_falls_back_to_values_messages_and_refuses_an_answer_it_cannot_read() {
    let server = RecordingServer::start().await.unwrap();
    let bridge = LanggraphBridge::new(client());
    let params = json!({"assistant_id": "agent"});
    server.queue(Reply::json(
        200,
        &json!({"values": {"messages": [{"type": "ai", "content": "from values"}]}}),
    ));
    let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
    assert_eq!(text(reply), "from values");

    for unreadable in [
        json!({"unrelated": true}),
        json!({"messages": [{"type": "human", "content": "x"}]}),
    ] {
        server.queue(Reply::json(200, &unreadable));
        let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
        assert_eq!(
            reply,
            Err(A2aError::Malformed),
            "{unreadable}: no raw JSON is handed on"
        );
    }
    server.queue(Reply::bytes("text/plain", b"not json"));
    let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
    assert_eq!(reply, Err(A2aError::Malformed));
    server.queue(Reply::json(500, &json!({})));
    let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
    assert_eq!(reply, Err(A2aError::Status { status: 500 }));
}

#[tokio::test]
async fn langflow_runs_the_registered_flow_with_the_scoped_session_and_no_other_input() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"outputs": [{"outputs": [{"results": {"message": {"text": "flow says hi"}}}]}]}),
    ));
    let bridge = LangflowBridge::new(client());
    let params = json!({"flow_id": "a flow/1", "tweaks": {"Component": {"x": 1}}});
    let reply = ask(
        &bridge,
        &backend(&server, bearer()),
        &params,
        Some("abc-ctx"),
    )
    .await;
    assert_eq!(text(reply), "flow says hi");

    let seen = server.requests();
    assert_eq!(
        seen[0].path, "/api/v1/run/a%20flow%2F1",
        "the flow id is one encoded segment"
    );
    assert_eq!(
        seen[0].json(),
        json!({
            "input_value": "what is the answer",
            "input_type": "chat",
            "output_type": "chat",
            "session_id": "abc-ctx",
        }),
        "operator tweaks are not forwarded and the body holds the message text only"
    );
}

#[tokio::test]
async fn langflow_reads_the_nested_output_and_refuses_a_flow_without_a_chat_output() {
    let server = RecordingServer::start().await.unwrap();
    let bridge = LangflowBridge::new(client());
    let params = json!({"flow_id": "f"});
    server.queue(Reply::json(
        200,
        &json!({"outputs": [{"outputs": [{"outputs": {"chat": {"message": {"text": "nested"}}}}]}]}),
    ));
    let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
    assert_eq!(text(reply), "nested");

    server.queue(Reply::json(
        200,
        &json!({"outputs": [{"outputs": [{"results": {}}]}]}),
    ));
    let reply = ask(&bridge, &backend(&server, bearer()), &params, None).await;
    assert_eq!(reply, Err(A2aError::Malformed));
}

#[tokio::test]
async fn databricks_agent_posts_to_the_address_the_registration_names() {
    let server = RecordingServer::start().await.unwrap();
    let answer = json!({"output": [
        {"type": "reasoning", "content": [{"type": "output_text", "text": "hidden"}]},
        {"type": "message", "content": [{"type": "output_text", "text": "part one "}, {"type": "output_text", "text": "and two"}]},
        {"type": "message", "content": [{"type": "output_text", "text": "next message"}]},
    ]});
    let bridge = DatabricksAgentBridge::new(client());

    server.queue(Reply::json(200, &answer));
    let reply = ask(
        &bridge,
        &backend(&server, bearer()),
        &json!({"endpoint": "my agent"}),
        None,
    )
    .await;
    assert_eq!(text(reply), "part one and two\n\nnext message");
    let seen = server.requests();
    assert_eq!(seen[0].path, "/serving-endpoints/my%20agent/invocations");
    assert_eq!(
        seen[0].json(),
        json!({"input": [{"role": "user", "content": "what is the answer"}]})
    );
    assert_eq!(
        seen[0].header("authorization"),
        Some(&*format!("Bearer {KEY}"))
    );

    let unified = BridgeBackend {
        url: Some(
            Url::parse(&format!(
                "{}/serving-endpoints/responses",
                server.base_url()
            ))
            .unwrap(),
        ),
        ..backend(&server, bearer())
    };
    server.queue(Reply::json(200, &answer));
    let reply = ask(&bridge, &unified, &json!({"endpoint": "my-agent"}), None).await;
    assert!(reply.is_ok());
    let seen = server.requests();
    assert_eq!(seen[1].path, "/serving-endpoints/responses");
    assert_eq!(seen[1].json()["model"], "my-agent");

    let app = BridgeBackend {
        url: Some(Url::parse(&format!("{}/responses", server.base_url())).unwrap()),
        ..backend(&server, bearer())
    };
    server.queue(Reply::json(200, &answer));
    assert!(ask(&bridge, &app, &json!({}), None).await.is_ok());
    assert_eq!(server.requests()[2].path, "/responses");
}

#[tokio::test]
async fn databricks_agent_refuses_an_answer_that_is_not_a_responses_answer() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"choices": []})));
    let bridge = DatabricksAgentBridge::new(client());
    let reply = ask(
        &bridge,
        &backend(&server, bearer()),
        &json!({"endpoint": "e"}),
        None,
    )
    .await;
    assert_eq!(reply, Err(A2aError::Malformed));
}

fn cp4d_params() -> Value {
    json!({"instance_id": "inst-1", "wxo_agent_id": "wxo-9", "auth_mode": "cp4d", "username": "svc", "thread_id": "th-1"})
}

fn finished_run() -> Value {
    json!({"status": "completed", "last_message": {"content": [{"text": "orchestrated"}]}})
}

#[tokio::test]
async fn watsonx_orchestrate_exchanges_the_key_polls_the_run_and_never_sends_the_key_to_the_runs_api()
 {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"token": "cp4d-bearer"})));
    server.queue(Reply::json(
        200,
        &json!({"run_id": "run-7", "status": "running"}),
    ));
    server.queue(Reply::json(200, &json!({"status": "running"})));
    server.queue(Reply::json(200, &finished_run()));
    let bridge = WatsonxOrchestrateBridge::new(client()).with_endpoints(
        Url::parse("http://127.0.0.1:9/identity/token").unwrap(),
        Duration::from_millis(1),
        10,
    );
    let credential = BridgeCredential::Header {
        name: "x-agent-key".to_owned(),
        value: SecretValue::new(KEY),
    };
    let reply = ask(&bridge, &backend(&server, credential), &cp4d_params(), None).await;
    assert_eq!(text(reply), "orchestrated");

    let seen = server.requests();
    assert_eq!(seen.len(), 4);
    assert_eq!(seen[0].path, "/icp4d-api/v1/authorize");
    assert_eq!(seen[0].json(), json!({"username": "svc", "api_key": KEY}));
    assert_eq!(
        seen[1].path,
        "/orchestrate/cpd/instances/inst-1/v1/orchestrate/runs"
    );
    assert_eq!(
        seen[1].json(),
        json!({
            "agent_id": "wxo-9",
            "message": {"role": "user", "content": [{"response_type": "text", "text": "what is the answer"}]},
            "thread_id": "th-1",
        })
    );
    assert_eq!(
        seen[2].path,
        "/orchestrate/cpd/instances/inst-1/v1/orchestrate/runs/run-7"
    );
    for run_call in &seen[1..] {
        assert_eq!(run_call.header("authorization"), Some("Bearer cp4d-bearer"));
        assert!(
            !run_call.text().contains(KEY),
            "the key stays with the token exchange"
        );
        assert!(
            run_call
                .headers
                .iter()
                .all(|(_, value)| !value.contains(KEY))
        );
    }
}

#[tokio::test]
async fn watsonx_orchestrate_ibm_cloud_key_goes_to_iam_only() {
    let runs = RecordingServer::start().await.unwrap();
    let iam = RecordingServer::start().await.unwrap();
    iam.queue(Reply::json(
        200,
        &json!({"access_token": "iam-bearer", "expires_in": 3600}),
    ));
    runs.queue(Reply::json(200, &finished_run()));
    let bridge = WatsonxOrchestrateBridge::new(client()).with_endpoints(
        Url::parse(&format!("{}/identity/token", iam.base_url())).unwrap(),
        Duration::from_millis(1),
        3,
    );
    let params =
        json!({"instance_id": "inst-1", "wxo_agent_id": "wxo-9", "auth_mode": "ibm_cloud"});
    let credential = BridgeCredential::Header {
        name: "x-agent-key".to_owned(),
        value: SecretValue::new(KEY),
    };
    let mut composed = backend(&runs, credential);
    composed.headers = vec![(
        "x-team-note".to_owned(),
        SecretValue::new("composed-header"),
    )];
    let reply = ask(&bridge, &composed, &params, None).await;
    assert_eq!(text(reply), "orchestrated");

    let token_call = &iam.requests()[0];
    assert_eq!(token_call.path, "/identity/token");
    assert!(
        token_call.text().contains(&format!("apikey={KEY}")),
        "{}",
        token_call.text()
    );
    assert!(
        token_call
            .text()
            .contains("grant_type=urn%3Aibm%3Aparams%3Aoauth%3Agrant-type%3Aapikey")
    );
    assert_eq!(
        token_call.header("x-team-note"),
        None,
        "the headers composed for the agent do not go to the token endpoint"
    );
    let run_call = &runs.requests()[0];
    assert_eq!(run_call.header("x-team-note"), Some("composed-header"));
    assert_eq!(run_call.header("authorization"), Some("Bearer iam-bearer"));
    assert!(!run_call.text().contains(KEY));
    assert_eq!(
        bridge.credential_origin(
            &object(&params),
            Some(&Url::parse("https://wxo.example.com/").unwrap())
        ),
        Some(format!(
            "http://127.0.0.1:{}",
            iam.base_url().rsplit(':').next().unwrap()
        )),
        "the credential is resolved for the origin that gets the key"
    );
}

#[tokio::test]
async fn watsonx_orchestrate_fails_closed_on_a_failed_a_stuck_and_an_empty_run() {
    let server = RecordingServer::start().await.unwrap();
    let bridge = WatsonxOrchestrateBridge::new(client()).with_endpoints(
        Url::parse("http://127.0.0.1:9/identity/token").unwrap(),
        Duration::from_millis(1),
        2,
    );
    let credential = || BridgeCredential::Header {
        name: "x-agent-key".to_owned(),
        value: SecretValue::new(KEY),
    };
    for (run, expected) in [
        (
            json!({"status": "failed"}),
            A2aError::Status { status: 502 },
        ),
        (
            json!({"run_id": "r", "status": "running"}),
            A2aError::Timeout,
        ),
        (json!({"status": "completed"}), A2aError::Malformed),
    ] {
        server.queue(Reply::json(200, &json!({"token": "t"})));
        server.queue(Reply::json(200, &run));
        if expected == A2aError::Timeout {
            server.queue(Reply::json(200, &json!({"status": "running"})));
            server.queue(Reply::json(200, &json!({"status": "running"})));
        }
        let reply = ask(
            &bridge,
            &backend(&server, credential()),
            &cp4d_params(),
            None,
        )
        .await;
        assert_eq!(reply, Err(expected), "{run}");
    }
    let reply = ask(
        &bridge,
        &backend(&server, BridgeCredential::None),
        &cp4d_params(),
        None,
    )
    .await;
    assert_eq!(reply, Err(A2aError::Refused), "a key is required");
}

struct Signer {
    signed: AtomicUsize,
}

impl AwsCredentials for Signer {
    fn sign<'a>(
        &'a self,
        request: &'a mut axum::http::Request<Bytes>,
        service: &'a str,
        region: &'a str,
        _at: std::time::SystemTime,
    ) -> BoxFuture<'a, Result<(), SigningError>> {
        self.signed.fetch_add(1, Ordering::SeqCst);
        request.headers_mut().insert(
            "authorization",
            HeaderValue::from_str(&format!("AWS4-HMAC-SHA256 stub/{service}/{region}")).unwrap(),
        );
        Box::pin(std::future::ready(Ok(())))
    }

    fn session_keys(&self) -> BoxFuture<'_, Result<AwsSessionKeys, SigningError>> {
        Box::pin(std::future::ready(Err(SigningError(
            "the stub only signs".to_owned(),
        ))))
    }
}

const ARN: &str = "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/hosted_agent_r9jvp";

fn agentcore_answer() -> Value {
    json!({"jsonrpc": "2.0", "id": "req-1", "result": {
        "kind": "message", "role": "agent", "messageId": "m", "parts": [{"kind": "text", "text": "from agentcore"}]}})
}

#[tokio::test]
async fn agentcore_signs_a_message_send_envelope_for_the_runtime_arn() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &agentcore_answer()));
    let bridge = AgentCoreBridge::new(client()).with_base(Url::parse(&server.base_url()).unwrap());
    let signer = Arc::new(Signer {
        signed: AtomicUsize::new(0),
    });
    let credential = BridgeCredential::AwsSigV4(Arc::clone(&signer) as Arc<dyn AwsCredentials>);
    let session = "0123456789abcdef-conversation-of-thirty-three-chars";
    let params = json!({"runtime_arn": ARN, "qualifier": "prod", "runtime_user_id": "svc-user"});
    let mut composed = backend(&server, credential);
    composed.url = None;
    let reply = ask(&bridge, &composed, &params, Some(session)).await;
    assert_eq!(text(reply), "from agentcore");
    assert_eq!(signer.signed.load(Ordering::SeqCst), 1);

    let seen = server.requests();
    assert_eq!(
        seen[0].path,
        "/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aus-west-2%3A123456789012%3Aruntime%2Fhosted_agent_r9jvp/invocations"
    );
    assert_eq!(seen[0].query.as_deref(), Some("qualifier=prod"));
    assert_eq!(
        seen[0].header("authorization"),
        Some("AWS4-HMAC-SHA256 stub/bedrock-agentcore/us-west-2")
    );
    assert_eq!(
        seen[0].header("x-amzn-bedrock-agentcore-runtime-session-id"),
        Some(session)
    );
    assert_eq!(
        seen[0].header("x-amzn-bedrock-agentcore-runtime-user-id"),
        Some("svc-user")
    );
    let body = seen[0].json();
    assert_eq!(body["method"], "message/send");
    assert_eq!(
        body["params"]["message"]["parts"][0]["text"],
        "what is the answer"
    );
    assert_eq!(body["params"]["message"]["contextId"], session);
}

#[tokio::test]
async fn agentcore_refuses_a_runtime_that_is_not_an_official_arn_and_a_short_session() {
    let server = RecordingServer::start().await.unwrap();
    let bridge = AgentCoreBridge::new(client()).with_base(Url::parse(&server.base_url()).unwrap());
    for arn in [
        "arn:aws:bedrock-agentcore:us-west-2:1234:runtime/x",
        "arn:evil:bedrock-agentcore:us-west-2:123456789012:runtime/x",
        "arn:aws:s3:us-west-2:123456789012:runtime/x",
        "https://evil.example.com/runtimes/x/invocations",
        "arn:aws:bedrock-agentcore:us-west-2.evil.com/x:123456789012:runtime/x",
    ] {
        let params = object(&json!({"runtime_arn": arn}));
        assert!(
            bridge.validate(&params, None).is_err(),
            "{arn} must fail validation before any call"
        );
    }
    assert!(
        bridge
            .validate(&object(&json!({"runtime_arn": ARN})), None)
            .is_ok()
    );

    let signer = Arc::new(Signer {
        signed: AtomicUsize::new(0),
    });
    let credential = BridgeCredential::AwsSigV4(signer as Arc<dyn AwsCredentials>);
    let params = json!({"runtime_arn": ARN});
    let reply = ask(
        &bridge,
        &backend(&server, credential),
        &params,
        Some("too-short"),
    )
    .await;
    assert_eq!(
        reply,
        Err(A2aError::Refused),
        "AWS needs 33 to 256 characters"
    );
    assert!(server.requests().is_empty());

    let reply = ask(
        &bridge,
        &backend(&server, BridgeCredential::None),
        &params,
        None,
    )
    .await;
    assert_eq!(
        reply,
        Err(A2aError::Refused),
        "an unsigned call is not made"
    );
    assert!(server.requests().is_empty());
}

/// A credential the bridge accepts: the runtime request is signed by the gateway.
fn signed() -> BridgeCredential {
    BridgeCredential::AwsSigV4(Arc::new(Signer {
        signed: AtomicUsize::new(0),
    }) as Arc<dyn AwsCredentials>)
}

#[tokio::test]
async fn agentcore_reads_an_error_answer_as_the_agents_failure() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"jsonrpc": "2.0", "id": "req-1", "error": {"code": -32000, "message": "boom"}}),
    ));
    let bridge = AgentCoreBridge::new(client()).with_base(Url::parse(&server.base_url()).unwrap());
    let reply = ask(
        &bridge,
        &backend(&server, signed()),
        &json!({"runtime_arn": ARN}),
        // A session of the length AWS asks for: the id generated from this test's short request id is not.
        Some(&"s".repeat(40)),
    )
    .await;
    assert_eq!(reply, Err(A2aError::Status { status: 502 }));
    assert!(
        bridge.reserves("X-Amz-Date")
            && bridge.reserves("authorization")
            && !bridge.reserves("x-trace")
    );
}

#[tokio::test]
async fn bridges_refuse_a_registration_that_names_nothing_to_call() {
    let url = Url::parse("https://platform.example.com/").unwrap();
    let client = client();
    let cases: Vec<(Arc<dyn AgentBridge>, Value, Option<&Url>)> = vec![
        (
            Arc::new(LanggraphBridge::new(Arc::clone(&client))),
            json!({}),
            Some(&url),
        ),
        (
            Arc::new(LanggraphBridge::new(Arc::clone(&client))),
            json!({"assistant_id": "a"}),
            None,
        ),
        (
            Arc::new(LangflowBridge::new(Arc::clone(&client))),
            json!({}),
            Some(&url),
        ),
        (
            Arc::new(DatabricksAgentBridge::new(Arc::clone(&client))),
            json!({}),
            Some(&url),
        ),
        (
            Arc::new(WatsonxOrchestrateBridge::new(Arc::clone(&client))),
            json!({"instance_id": "i", "wxo_agent_id": "w"}),
            Some(&url),
        ),
        (
            Arc::new(WatsonxOrchestrateBridge::new(Arc::clone(&client))),
            json!({"instance_id": "i", "wxo_agent_id": "w", "auth_mode": "other", "username": "u"}),
            Some(&url),
        ),
    ];
    for (bridge, params, url) in cases {
        assert!(
            bridge.validate(&object(&params), url).is_err(),
            "{} with {params}",
            bridge.kind()
        );
    }
    let ok = [
        (
            Arc::new(LanggraphBridge::new(Arc::clone(&client))) as Arc<dyn AgentBridge>,
            json!({"assistant_id": "a"}),
        ),
        (
            Arc::new(LangflowBridge::new(Arc::clone(&client))),
            json!({"flow_id": "f"}),
        ),
        (
            Arc::new(DatabricksAgentBridge::new(Arc::clone(&client))),
            json!({"endpoint": "e"}),
        ),
        (
            Arc::new(WatsonxOrchestrateBridge::new(Arc::clone(&client))),
            json!({"instance_id": "i", "wxo_agent_id": "w", "username": "u"}),
        ),
    ];
    for (bridge, params) in ok {
        assert!(
            bridge.validate(&object(&params), Some(&url)).is_ok(),
            "{}",
            bridge.kind()
        );
        assert_eq!(
            bridge
                .credential_origin(&object(&params), Some(&url))
                .as_deref(),
            Some("https://platform.example.com:443")
        );
    }
}

#[tokio::test]
async fn databricks_agent_reports_the_usage_of_its_answer_only_when_it_gives_both_figures() {
    let server = RecordingServer::start().await.unwrap();
    let bridge = DatabricksAgentBridge::new(client());
    let output = json!([{"type": "message", "content": [{"type": "output_text", "text": "hi"}]}]);
    for (usage, expected) in [
        (
            json!({"input_tokens": 12, "output_tokens": 3, "total_tokens": 15}),
            Some(litellm_ports::a2a::BridgeUsage {
                input_tokens: 12,
                output_tokens: 3,
            }),
        ),
        (json!({"input_tokens": 12}), None),
        (json!("many"), None),
    ] {
        server.queue(Reply::json(200, &json!({"output": output, "usage": usage})));
        let reply = ask(
            &bridge,
            &backend(&server, bearer()),
            &json!({"endpoint": "e"}),
            None,
        )
        .await
        .unwrap();
        assert_eq!(reply.usage, expected, "{usage}");
    }
}
