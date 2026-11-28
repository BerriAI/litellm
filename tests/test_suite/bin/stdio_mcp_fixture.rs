#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
//! A stdio MCP server for the sandbox runner tests. It also serves as the runner's
//! `exec-limited` helper, so the tests need no separately built runner binary.

use std::io::{BufRead, Write};
use std::process::{Command, ExitCode};

use litellm_sandbox_runner::backend::limits_helper::{self, SUBCOMMAND};
use serde_json::{Value, json};

fn text(value: impl Into<String>) -> Value {
    json!({ "content": [{ "type": "text", "text": value.into() }] })
}

fn tool_result(name: &str, arguments: &Value) -> Value {
    match name {
        "dump_env" => {
            let vars: serde_json::Map<String, Value> = std::env::vars()
                .map(|(k, v)| (k, Value::String(v)))
                .collect();
            text(Value::Object(vars).to_string())
        }
        "argv" => text(json!(std::env::args().collect::<Vec<_>>()).to_string()),
        "cwd" => text(std::env::current_dir().unwrap().display().to_string()),
        "echo" => text(arguments["text"].as_str().unwrap_or_default()),
        "spawn_child" => {
            #[allow(clippy::zombie_processes)]
            let child = Command::new("/bin/sleep").arg("300").spawn().unwrap();
            text(child.id().to_string())
        }
        "big_output" => {
            let size = usize::try_from(arguments["bytes"].as_u64().unwrap_or(0)).unwrap();
            text("x".repeat(size))
        }
        "crash" => std::process::exit(3),
        _ => json!({ "isError": true, "content": [] }),
    }
}

fn respond(message: &Value) -> Option<Value> {
    let id = message.get("id")?.clone();
    let method = message["method"].as_str()?;
    let result = match method {
        "initialize" => json!({
            "protocolVersion": "2025-06-18",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "stdio-fixture", "version": "1" },
        }),
        "tools/list" => json!({ "tools": [
            { "name": "dump_env", "inputSchema": { "type": "object" } },
            { "name": "argv", "inputSchema": { "type": "object" } },
            { "name": "cwd", "inputSchema": { "type": "object" } },
            { "name": "echo", "inputSchema": { "type": "object" } },
            { "name": "spawn_child", "inputSchema": { "type": "object" } },
            { "name": "big_output", "inputSchema": { "type": "object" } },
            { "name": "crash", "inputSchema": { "type": "object" } },
        ] }),
        "tools/call" => tool_result(
            message["params"]["name"].as_str().unwrap_or_default(),
            &message["params"]["arguments"],
        ),
        _ => json!({}),
    };
    Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some(SUBCOMMAND) {
        let code = limits_helper::run(&args[1..]);
        return ExitCode::from(u8::try_from(code).unwrap_or(70));
    }
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if let Some(reply) = respond(&message) {
            writeln!(stdout, "{reply}").unwrap();
            stdout.flush().unwrap();
        }
    }
    ExitCode::SUCCESS
}
