#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
//! A scripted stand-in for the harness CLIs (claude, codex, opencode, pi, litellm-deepagents).
//! It is copied under the CLI's name next to a `<name>.script.json`, replays that script's
//! stdout lines for the n-th invocation and records what the runner gave it: argv, the whole
//! environment, the working directory and stdin. Nothing here talks to a model.

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{Value, json};

fn script_for(exe: &std::path::Path) -> Value {
    let mut path = exe.as_os_str().to_owned();
    path.push(".script.json");
    let text = std::fs::read_to_string(PathBuf::from(path)).unwrap_or_else(|_| "{}".to_owned());
    serde_json::from_str(&text).unwrap()
}

fn next_count(exe: &std::path::Path) -> usize {
    let mut path = exe.as_os_str().to_owned();
    path.push(".count");
    let path = PathBuf::from(path);
    let count = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| t.trim().parse::<usize>().ok())
        .unwrap_or(0);
    std::fs::write(&path, (count + 1).to_string()).unwrap();
    count
}

fn arg_after(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn write_record(turn: &Value, count: usize, record: &Value) {
    if let Some(path) = turn.get("record").and_then(Value::as_str) {
        let path = path.replace("{n}", &count.to_string());
        std::fs::write(path, record.to_string()).unwrap();
    }
}

fn main() {
    let exe = std::env::current_exe().unwrap();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let count = next_count(&exe);
    let script = script_for(&exe);
    let turns = script["turns"].as_array().cloned().unwrap_or_default();
    let turn = turns
        .get(count.min(turns.len().saturating_sub(1)))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let stdin = std::io::stdin();
    let prompt = if turn["stdin"].as_str() == Some("line") {
        let mut line = String::new();
        stdin.lock().read_line(&mut line).unwrap();
        line
    } else {
        let mut all = String::new();
        stdin.lock().read_to_string(&mut all).unwrap();
        all
    };
    let env: BTreeMap<String, String> = std::env::vars().collect();
    let mut record = json!({
        "argv": args,
        "env": env,
        "cwd": std::env::current_dir().unwrap().display().to_string(),
        "stdin": prompt,
    });
    write_record(&turn, count, &record);
    if let Some(read) = turn.get("native_read") {
        let dir = std::env::var(read["env"].as_str().unwrap()).unwrap_or_default();
        let path = PathBuf::from(dir).join(read["path"].as_str().unwrap());
        record["native_read"] = json!(std::fs::read_to_string(path).ok());
    }
    if let Some(write) = turn.get("native_write") {
        let dir = std::env::var(write["env"].as_str().unwrap()).unwrap();
        let path = PathBuf::from(dir).join(write["path"].as_str().unwrap());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, write["content"].as_str().unwrap()).unwrap();
    }
    if turn["checkpoint"].is_object() {
        let dir = arg_after(&args, "--checkpoint-dir").unwrap();
        let thread = arg_after(&args, "--thread-id").unwrap();
        let path = PathBuf::from(dir).join(format!("{thread}.ckpt"));
        if turn["checkpoint"]["read"].as_bool() == Some(true) {
            record["checkpoint_read"] = json!(std::fs::read_to_string(&path).ok());
        }
        if let Some(content) = turn["checkpoint"]["write"].as_str() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, content).unwrap();
        }
    }
    if let Some(files) = turn["write_files"].as_array() {
        for entry in files {
            let path = PathBuf::from(entry[0].as_str().unwrap());
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, entry[1].as_str().unwrap()).unwrap();
        }
    }
    if let Some(pidfile) = turn["spawn_stubborn"].as_str() {
        #[allow(clippy::zombie_processes)]
        let child = Command::new("/bin/sh")
            .args(["-c", "trap '' TERM; while :; do sleep 1; done"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        std::fs::write(pidfile, child.id().to_string()).unwrap();
    }
    if let Some(pidfile) = turn["spawn_sleeper"].as_str() {
        #[allow(clippy::zombie_processes)]
        let child = Command::new("/bin/sleep")
            .arg("300")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        std::fs::write(pidfile, child.id().to_string()).unwrap();
    }
    let out = std::io::stdout();
    let mut out = out.lock();
    for item in turn["lines"].as_array().cloned().unwrap_or_default() {
        if let Some(ms) = item["sleep_ms"].as_u64() {
            std::thread::sleep(Duration::from_millis(ms));
        } else if let Some(text) = item.as_str() {
            writeln!(out, "{text}").unwrap();
            out.flush().unwrap();
        } else {
            writeln!(out, "{item}").unwrap();
            out.flush().unwrap();
        }
    }
    if let Some(size) = turn["oversize"].as_u64() {
        let chunk = "x".repeat(8192);
        let mut written = 0u64;
        while written < size {
            if out.write_all(chunk.as_bytes()).is_err() {
                break;
            }
            written += 8192;
        }
        out.write_all(b"\n").ok();
        out.flush().ok();
    }
    if turn["approval_request"].is_object() {
        let request = &turn["approval_request"];
        writeln!(
            out,
            "{}",
            json!({"type": "approval_request", "id": request["id"], "tool": request["tool"], "input": request["input"]})
        )
        .unwrap();
        out.flush().unwrap();
        let mut answer = String::new();
        stdin.lock().read_line(&mut answer).unwrap();
        record["approval_response"] = serde_json::from_str(answer.trim()).unwrap_or(Value::Null);
        for item in turn["lines_after"].as_array().cloned().unwrap_or_default() {
            writeln!(out, "{}", item.as_str().unwrap_or_default()).unwrap();
            out.flush().unwrap();
        }
    }
    if let Some(name) = turn["stderr_env"].as_str() {
        eprintln!(
            "request failed with credential {}",
            std::env::var(name).unwrap_or_default()
        );
    }
    write_record(&turn, count, &record);
    if let Some(ms) = turn["hold_ms"].as_u64() {
        std::thread::sleep(Duration::from_millis(ms));
    }
    std::process::exit(i32::try_from(turn["exit"].as_i64().unwrap_or(0)).unwrap());
}
