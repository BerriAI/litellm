use std::os::unix::fs::PermissionsExt as _;
use std::time::Duration;

use litellm_cli::cmd::chat::{Input, Session, parse_input};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

use super::{Home, cli_binary, run_cli, stderr, stdout};
use crate::client::fixture::{Reply, Script};

const KEY: &str = "sk-chat-key-123";
const OAUTH_TOKEN: &str = "oauth-login-token";

fn event(text: &str) -> String {
    format!(
        "data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n"
    )
}

fn gateway() -> impl Fn(&crate::client::fixture::Seen) -> Reply + Send + Sync + 'static {
    |seen| match (seen.method.as_str(), seen.target.as_str()) {
        ("GET", "/admin/v1/me") => Reply::json(200, r#"{"teams":["t1"]}"#),
        ("POST", "/admin/v1/me/cli-keys") => Reply::json(
            201,
            &format!(
                r#"{{"key_id":"k1","secret":"{KEY}","expires_at":"2099-01-01T00:00:00Z","scopes":["inference"],"replaced_key_ids":[]}}"#
            ),
        ),
        ("POST", "/v1/chat/completions") => {
            Reply::event_stream(format!("{}{}data: [DONE]\n\n", event("Hel"), event("lo")))
        }
        _ => Reply::json(404, "{}"),
    }
}

#[test]
fn slash_commands_are_parsed_and_plain_text_is_a_message() {
    assert_eq!(
        parse_input("hello there"),
        Input::Message("hello there".into())
    );
    assert_eq!(parse_input("  "), Input::Empty);
    assert_eq!(
        parse_input("/model gpt-x"),
        Input::Model(Some("gpt-x".into()))
    );
    assert_eq!(parse_input("/model"), Input::Model(None));
    assert_eq!(parse_input("/save a.json"), Input::Save("a.json".into()));
    assert_eq!(parse_input("/load a.json"), Input::Load("a.json".into()));
    assert_eq!(parse_input("/history"), Input::History);
    assert_eq!(parse_input("/clear"), Input::Clear);
    assert_eq!(parse_input("/exit"), Input::Exit);
    assert!(matches!(parse_input("/save"), Input::Unknown(_)));
    assert!(matches!(parse_input("/nope"), Input::Unknown(_)));
}

#[tokio::test]
async fn slash_commands_are_not_sent_as_messages() {
    let script = Script::start(gateway()).await;
    let home = Home::new("cli_chat_slash");
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[
            ("LITELLM_API_KEY", OAUTH_TOKEN),
            ("LITELLM_TEST_DUMMY", "1"),
        ],
        Some("/clear\n/history\n/nope\n/exit\n"),
        &["chat", "--model", "m"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        script
            .seen()
            .iter()
            .all(|s| s.target != "/v1/chat/completions")
    );
    assert!(stderr(&output).contains("unknown command"));
}

#[tokio::test]
async fn uses_a_cli_login_key_not_the_oauth_token() {
    let script = Script::start(gateway()).await;
    let home = Home::new("cli_chat_key");
    let output = run_cli(
        &home,
        script.url().as_str(),
        &[("LITELLM_API_KEY", OAUTH_TOKEN)],
        Some("hi\n/exit\n"),
        &["chat", "--model", "m"],
    )
    .await;
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stdout(&output).contains("Hello"));
    let seen = script.seen();
    let issue = seen
        .iter()
        .find(|s| s.target == "/admin/v1/me/cli-keys")
        .unwrap();
    assert_eq!(
        issue.headers["authorization"],
        format!("Bearer {OAUTH_TOKEN}")
    );
    let chat = seen
        .iter()
        .find(|s| s.target == "/v1/chat/completions")
        .unwrap();
    assert_eq!(chat.headers["authorization"], format!("Bearer {KEY}"));
    assert!(!stdout(&output).contains(KEY) && !stderr(&output).contains(KEY));
}

#[test]
fn save_and_load_roundtrip_without_key_material() {
    let dir = litellm_test_suite::dist_dir("cli_chat_save").unwrap();
    let file = dir.join("session.json");
    let mut session = Session {
        model: "m1".into(),
        messages: Vec::new(),
    };
    session.push("user", "question");
    session.push("assistant", "answer");
    session.save(&file).unwrap();
    assert_eq!(
        std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(!text.contains("sk-") && !text.to_lowercase().contains("authorization"));
    let loaded = Session::load(&file).unwrap();
    assert_eq!(loaded.model, "m1");
    assert_eq!(loaded.messages, session.messages);
}

// A raw server sends one event, then holds the stream until it is told to go on, so the test can
// tell "printed as it arrived" from "printed at the end".
async fn slow_gateway() -> (u16, tokio::sync::mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (go, mut gate) = tokio::sync::mpsc::channel::<()>(1);
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut head = Vec::new();
            let mut buffer = vec![0u8; 8192];
            // Read the request head and the body (the head says how long the body is).
            loop {
                let n = socket.read(&mut buffer).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                head.extend_from_slice(&buffer[..n]);
                let text = String::from_utf8_lossy(&head).into_owned();
                if let Some(end) = text.find("\r\n\r\n") {
                    let length = text[..end]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                        })
                        .unwrap_or(0);
                    if head.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            let text = String::from_utf8_lossy(&head).into_owned();
            let (status, content_type, body) = if text.starts_with("GET /admin/v1/me ") {
                (
                    "200 OK",
                    "application/json",
                    r#"{"teams":["t1"]}"#.to_owned(),
                )
            } else if text.starts_with("POST /admin/v1/me/cli-keys") {
                (
                    "201 Created",
                    "application/json",
                    format!(
                        r#"{{"key_id":"k1","secret":"{KEY}","expires_at":"2099-01-01T00:00:00Z"}}"#
                    ),
                )
            } else {
                ("200 OK", "text/event-stream", String::new())
            };
            if content_type == "application/json" {
                let reply = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
                continue;
            }
            let first = event("first-token");
            let reply = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{first}\r\n",
                first.len()
            );
            socket.write_all(reply.as_bytes()).await.unwrap();
            gate.recv().await;
            let rest = format!("{}data: [DONE]\n\n", event("second-token"));
            let chunk = format!("{:x}\r\n{rest}\r\n0\r\n\r\n", rest.len());
            if socket.write_all(chunk.as_bytes()).await.is_err() {
                return;
            }
        }
    });
    (port, go)
}

async fn spawn_chat(home: &Home, port: u16) -> tokio::process::Child {
    tokio::process::Command::new(cli_binary())
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", home.home())
        .env("LITELLM_CONFIG_DIR", home.config_dir())
        .env("LITELLM_API_KEY", OAUTH_TOKEN)
        .args([
            "--base-url",
            &format!("http://127.0.0.1:{port}"),
            "chat",
            "--model",
            "m",
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap()
}

/// Reads the child's standard output as it comes (tokens have no newline until the reply ends).
struct Tail {
    out: tokio::process::ChildStdout,
    seen: String,
}

impl Tail {
    /// Waits until `needle` was printed; returns the text up to and including it.
    async fn wait_for(&mut self, needle: &str) -> String {
        let result = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if let Some(at) = self.seen.find(needle) {
                    let end = at + needle.len();
                    return self.seen.drain(..end).collect::<String>();
                }
                let mut buffer = [0u8; 4096];
                let n = self.out.read(&mut buffer).await.unwrap();
                assert!(
                    n > 0,
                    "the chat ended before printing `{needle}`; saw: {}",
                    self.seen
                );
                self.seen.push_str(&String::from_utf8_lossy(&buffer[..n]));
            }
        })
        .await;
        result.unwrap_or_else(|_| panic!("timed out waiting for `{needle}`"))
    }
}

#[tokio::test]
async fn streams_tokens_as_they_arrive() {
    let (port, go) = slow_gateway().await;
    let home = Home::new("cli_chat_stream");
    let mut child = spawn_chat(&home, port).await;
    let mut stdin = child.stdin.take().unwrap();
    let mut out = Tail {
        out: child.stdout.take().unwrap(),
        seen: String::new(),
    };
    stdin.write_all(b"hello\n").await.unwrap();
    // The first token is on stdout while the server still holds the rest back.
    out.wait_for("first-token").await;
    go.send(()).await.unwrap();
    out.wait_for("second-token").await;
    stdin.write_all(b"/exit\n").await.unwrap();
    assert!(child.wait().await.unwrap().success());
}

#[tokio::test]
async fn ctrl_c_cancels_stream_and_keeps_session() {
    let (port, go) = slow_gateway().await;
    let home = Home::new("cli_chat_ctrl_c");
    let mut child = spawn_chat(&home, port).await;
    let pid = child.id().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut out = Tail {
        out: child.stdout.take().unwrap(),
        seen: String::new(),
    };
    stdin.write_all(b"remember me\n").await.unwrap();
    out.wait_for("first-token").await;
    let status = std::process::Command::new("kill")
        .args(["-INT", &pid.to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    out.wait_for("[cancelled]").await;
    drop(go);
    stdin.write_all(b"/history\n/exit\n").await.unwrap();
    let rest = out.wait_for("assistant: first-token").await;
    assert!(rest.contains("user: remember me"), "{rest}");
    assert!(
        child.wait().await.unwrap().success(),
        "the chat must survive Ctrl-C"
    );
}
