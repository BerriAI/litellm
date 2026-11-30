//! The tool loop and Deep Agents harnesses of the runner (plan P9 Task 24). The tool loop talks
//! to a local stand-in for the gateway's `/harness/v1/chat/completions`; Deep Agents runs the
//! scripted stand-in for its image entrypoint and its volume saver is a file the test checks.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::sandbox::harness::{Harness, Permission};
use litellm_domain::sandbox::harness::{PrecheckError, SessionRequest, precheck};
use litellm_domain::sandbox::harness_wire::{HarnessEventWire, HarnessTurnBody, StopReason};
use litellm_sandbox_runner::harness::HarnessError;
use litellm_sandbox_runner::harness::events::Decision;
use litellm_sandbox_runner::harness::session::HarnessSessions;
use litellm_test_suite::runner_harness::capture_logs;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::harness::{Rig, TOKEN, finished, max_resources, script};

#[derive(Clone, Copy)]
enum Mode {
    AlwaysTool,
    ToolThenText,
    Text,
}

struct Seen {
    authorization: String,
    path: String,
    body: Value,
}

struct Gateway {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    mode: Arc<Mutex<Mode>>,
    task: tokio::task::JoinHandle<()>,
}

#[derive(Clone)]
struct GatewayState {
    seen: Arc<Mutex<Vec<Seen>>>,
    mode: Arc<Mutex<Mode>>,
}

fn json_reply(value: &Value) -> Response {
    let mut response = Response::new(Body::from(value.to_string()));
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    response
}

async fn chat(State(state): State<GatewayState>, headers: HeaderMap, body: Bytes) -> Response {
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let index = {
        let mut seen = state.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.push(Seen {
            authorization: headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_owned(),
            path: "/harness/v1/chat/completions".to_owned(),
            body: parsed.clone(),
        });
        seen.len()
    };
    let mode = *state.mode.lock().unwrap_or_else(PoisonError::into_inner);
    let last_role = parsed["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["role"].as_str())
        .unwrap_or_default()
        .to_owned();
    let tool_call = json!({"choices": [{"message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [{"id": format!("call_{index}"), "type": "function",
            "function": {"name": "lookup", "arguments": "{\"q\":1}"}}],
    }}]});
    let text = json!({"choices": [{"message": {"role": "assistant", "content": "the answer"}}]});
    match mode {
        Mode::AlwaysTool => json_reply(&tool_call),
        Mode::Text => json_reply(&text),
        Mode::ToolThenText if last_role == "tool" => json_reply(&text),
        Mode::ToolThenText => json_reply(&tool_call),
    }
}

async fn refuse() -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::NOT_FOUND;
    response
}

impl Gateway {
    async fn start(mode: Mode) -> Gateway {
        let state = GatewayState {
            seen: Arc::new(Mutex::new(Vec::new())),
            mode: Arc::new(Mutex::new(mode)),
        };
        let app = Router::new()
            .route("/harness/v1/chat/completions", post(chat))
            .fallback(refuse)
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("fake gateway stopped: {error}");
            }
        });
        Gateway {
            addr,
            seen: state.seen,
            mode: state.mode,
            task,
        }
    }

    fn origin(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn set(&self, mode: Mode) {
        *self.mode.lock().unwrap_or_else(PoisonError::into_inner) = mode;
    }

    fn count(&self) -> usize {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

impl Drop for Gateway {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn loop_rig(case: &str, gateway: &Gateway, approval_secs: u64) -> Rig {
    let origin = gateway.origin();
    Rig::with(case, &[], move |cfg| {
        cfg.callback_origins = vec![origin];
        cfg.approval_timeout_secs = approval_secs;
    })
}

async fn create_loop(rig: &Rig, gateway: &Gateway, permissions: &str) -> Ulid {
    let id = Ulid::new();
    let mut body = rig.body(id, "tool_loop", permissions);
    body.callback_base_url = format!("{}/harness", gateway.origin());
    body.instructions = Some("be brief".to_owned());
    rig.sessions
        .create(&body, SecretValue::new(TOKEN))
        .await
        .unwrap();
    id
}

#[tokio::test]
async fn tool_loop_stops_at_100_calls_per_turn() {
    let (logs, _guard) = capture_logs();
    let gateway = Gateway::start(Mode::AlwaysTool).await;
    let rig = loop_rig("loop_100", &gateway, 30).await;
    let id = create_loop(&rig, &gateway, "full").await;
    let events = rig.run(id, "first").await;
    let calls = events
        .iter()
        .filter(|e| matches!(e, HarnessEventWire::ToolCall { .. }))
        .count();
    assert_eq!(calls, 100);
    assert_eq!(gateway.count(), 100);
    let denied = events
        .iter()
        .filter(|e| {
            matches!(e, HarnessEventWire::ToolResult { output, is_error: true, .. }
                if output.contains("unknown tool"))
        })
        .count();
    assert_eq!(denied, 100);
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(
        done.text.contains("exceeded 100 model calls"),
        "{}",
        done.text
    );
    {
        let seen = gateway.seen.lock().unwrap();
        assert_eq!(seen[0].authorization, format!("Bearer {TOKEN}"));
        assert_eq!(seen[0].path, "/harness/v1/chat/completions");
        assert_eq!(seen[0].body["model"], "group-a");
        let first: Vec<&str> = seen[0].body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(first, ["system", "user"]);
        assert_eq!(seen[1].body["messages"].as_array().unwrap().len(), 4);
        assert!(seen[0].body.get("tools").is_none());
    }
    gateway.set(Mode::Text);
    let events = rig.run(id, "second").await;
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::Done);
    assert_eq!(done.text, "the answer");
    assert_eq!(done.native, None);
    {
        let seen = gateway.seen.lock().unwrap();
        let last = &seen.last().unwrap().body["messages"];
        let messages = last.as_array().unwrap();
        assert_eq!(messages[1]["content"], "first");
        assert_eq!(messages[messages.len() - 1]["content"], "second");
        assert!(messages.len() > 200);
    }
    assert!(!logs.text().contains(TOKEN));
    assert!(!serde_json::to_string(&events).unwrap().contains(TOKEN));
}

#[tokio::test]
async fn tool_loop_resume_is_a_precheck_error() {
    let caps = Harness::ToolLoop.capabilities();
    let request = SessionRequest {
        harness: Harness::ToolLoop,
        permissions: Permission::Full,
        max_turns: None,
        timeout_seconds: None,
        structured_output: false,
        custom_tools: false,
        skills: false,
        disable_tools: false,
        resume: true,
    };
    assert_eq!(
        precheck(&request, &caps),
        Err(PrecheckError::ResumeUnsupported(Harness::ToolLoop))
    );
    let gateway = Gateway::start(Mode::Text).await;
    let rig = loop_rig("loop_resume", &gateway, 30).await;
    let mut body = rig.body(Ulid::new(), "tool_loop", "full");
    body.callback_base_url = format!("{}/harness", gateway.origin());
    body.resume = true;
    assert_eq!(
        rig.sessions
            .create(&body, SecretValue::new(TOKEN))
            .await
            .unwrap_err(),
        HarnessError::Invalid("resume_unsupported")
    );
    body.resume = false;
    body.permissions = "read-only".to_owned();
    assert_eq!(
        rig.sessions
            .create(&body, SecretValue::new(TOKEN))
            .await
            .unwrap_err(),
        HarnessError::Invalid("permission_unsupported")
    );
}

async fn ask_turn(rig: &Rig, id: Ulid, answer: Option<&str>) -> Vec<HarnessEventWire> {
    let body = HarnessTurnBody {
        prompt: "look it up".to_owned(),
        max_turns: None,
        timeout_secs: None,
    };
    let mut stream = Box::pin(
        rig.sessions
            .start_turn(rig.org, id, &body)
            .await
            .unwrap()
            .into_stream(),
    );
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        if let (HarnessEventWire::Approval { approval_id, .. }, Some(reason)) = (&event, answer) {
            let delivered = rig
                .sessions
                .answer(rig.org, id, approval_id, Decision::deny(reason))
                .unwrap();
            assert!(delivered);
        }
        events.push(event);
    }
    events
}

#[tokio::test]
async fn tool_loop_in_ask_mode_denies_a_tool_that_is_refused_or_never_answered() {
    let gateway = Gateway::start(Mode::ToolThenText).await;
    let rig = loop_rig("loop_ask", &gateway, 1).await;
    let id = create_loop(&rig, &gateway, "ask").await;
    let events = ask_turn(&rig, id, Some("nope")).await;
    assert!(events.iter().any(|e| matches!(
        e,
        HarnessEventWire::Approval { tool, input, .. } if tool == "lookup" && input["q"] == 1
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        HarnessEventWire::ToolResult { output, is_error: true, .. } if output == "denied: nope"
    )));
    assert_eq!(finished(&events).stop, StopReason::Done);
    let events = ask_turn(&rig, id, None).await;
    assert!(events.iter().any(|e| matches!(
        e,
        HarnessEventWire::ToolResult { output, is_error: true, .. }
            if output.starts_with("denied: approval not answered")
    )));
    assert_eq!(finished(&events).text, "the answer");
}

#[tokio::test]
async fn tool_loop_model_failure_is_a_runtime_error_without_leaking_the_token() {
    let gateway = Gateway::start(Mode::Text).await;
    let origin = gateway.origin();
    let rig = Rig::with("loop_fail", &[], move |cfg| {
        cfg.callback_origins = vec![origin]
    });
    let id = Ulid::new();
    let mut body = rig.body(id, "tool_loop", "full");
    body.callback_base_url = format!("{}/not-routed", gateway.origin());
    rig.sessions
        .create(&body, SecretValue::new(TOKEN))
        .await
        .unwrap();
    let events = rig.run(id, "x").await;
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(
        done.text.contains("refused with status 404"),
        "{}",
        done.text
    );
    assert!(!done.text.contains(TOKEN));
}

#[tokio::test]
async fn deepagents_state_survives_runner_restart_via_the_volume_saver() {
    let rig = Rig::start("deepagents_restart", &["litellm-deepagents"]);
    let record = rig.rec_pattern("litellm-deepagents");
    let first = json!({
        "stdin": "line",
        "record": record,
        "checkpoint": {"write": "graph-state-after-turn-1"},
        "lines": [
            {"type": "text", "delta": "working"},
            {"type": "tool_call", "id": "t1", "name": "ls", "input": {"path": "."}},
            {"type": "tool_result", "id": "t1", "output": "a b", "is_error": false},
            {"type": "result", "text": "first done", "thread_id": "thread-x"},
        ],
    });
    let second = json!({
        "stdin": "line",
        "record": record,
        "checkpoint": {"read": true, "write": "graph-state-after-turn-2"},
        "lines": [{"type": "result", "text": "second done"}],
    });
    script(
        &rig.bin,
        "litellm-deepagents",
        &json!({"turns": [first, second.clone(), second]}),
    );
    let id = Ulid::new();
    rig.create(id, "deepagents", "full").await.unwrap();
    let events = rig.run(id, "turn one").await;
    assert!(events.contains(&HarnessEventWire::Text {
        delta: "working".to_owned()
    }));
    assert!(events.contains(&HarnessEventWire::ToolCall {
        id: "t1".to_owned(),
        name: "ls".to_owned(),
        native_name: "ls".to_owned(),
        input: json!({"path": "."}),
        builtin: false,
    }));
    let done = finished(&events);
    assert_eq!(done.text, "first done");
    assert_eq!(done.native.as_deref(), Some("thread-x"));
    let argv = |n: usize| -> Vec<String> {
        rig.record("litellm-deepagents", n)["argv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect()
    };
    let first_argv = argv(0);
    assert!(!first_argv.contains(&"--resume".to_owned()));
    let thread = first_argv
        .windows(2)
        .find(|w| w[0] == "--thread-id")
        .map(|w| w[1].clone())
        .unwrap();
    assert_eq!(thread, id.to_string());
    let saver = rig
        .volume(id)
        .join("native/deepagents/checkpoints")
        .join(format!("{thread}.ckpt"));
    assert_eq!(
        std::fs::read_to_string(&saver).unwrap(),
        "graph-state-after-turn-1"
    );

    let restarted = HarnessSessions::new(rig.cfg.clone(), max_resources()).unwrap();
    let mut body = rig.body(id, "deepagents", "full");
    body.resume = true;
    restarted
        .create(&body, SecretValue::new(TOKEN))
        .await
        .unwrap();
    let stream = restarted
        .start_turn(
            rig.org,
            id,
            &HarnessTurnBody {
                prompt: "turn two".to_owned(),
                max_turns: None,
                timeout_secs: None,
            },
        )
        .await
        .unwrap()
        .into_stream();
    let events: Vec<HarnessEventWire> = stream.collect().await;
    assert_eq!(finished(&events).text, "second done");
    assert!(argv(1).contains(&"--resume".to_owned()));
    let record = rig.record("litellm-deepagents", 1);
    assert_eq!(record["checkpoint_read"], "graph-state-after-turn-1");
    assert_eq!(
        std::fs::read_to_string(&saver).unwrap(),
        "graph-state-after-turn-2"
    );
    assert_eq!(
        record["stdin"].as_str().unwrap().trim(),
        json!({"type": "prompt", "text": "turn two"}).to_string()
    );

    std::fs::remove_file(&saver).unwrap();
    let again = restarted
        .start_turn(
            rig.org,
            id,
            &HarnessTurnBody {
                prompt: "turn three".to_owned(),
                max_turns: None,
                timeout_secs: None,
            },
        )
        .await
        .unwrap()
        .into_stream();
    let _: Vec<HarnessEventWire> = again.collect().await;
    assert!(
        !argv(2).contains(&"--resume".to_owned()),
        "a lost saver file must not be passed off as resumable state"
    );
}
