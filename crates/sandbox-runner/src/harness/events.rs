//! What a harness producer hands the turn engine: events, approval requests, capped JSONL line
//! reading and the bounded stderr tail.

use std::collections::VecDeque;

use litellm_domain::sandbox::harness_wire::HarnessEventWire;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::sync::oneshot;

pub const STDERR_TAIL_LINES: usize = 40;
const CHUNK: usize = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub allow: bool,
    pub reason: String,
}

impl Decision {
    pub fn deny(reason: impl Into<String>) -> Decision {
        Decision {
            allow: false,
            reason: reason.into(),
        }
    }
}

pub enum Produced {
    Event(HarnessEventWire),
    Approval {
        tool: String,
        input: Value,
        reply: oneshot::Sender<Decision>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum Line {
    Data(Vec<u8>),
    TooLong,
    Eof,
}

pub struct LineReader<R> {
    inner: R,
    buf: Vec<u8>,
    cap: usize,
    eof: bool,
}

impl<R: AsyncRead + Unpin> LineReader<R> {
    pub fn new(inner: R, cap: usize) -> LineReader<R> {
        LineReader {
            inner,
            buf: Vec::new(),
            cap,
            eof: false,
        }
    }

    pub async fn next_line(&mut self) -> std::io::Result<Line> {
        loop {
            if let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
                if pos > self.cap {
                    return Ok(Line::TooLong);
                }
                let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
                line.pop();
                return Ok(Line::Data(line));
            }
            if self.buf.len() > self.cap {
                return Ok(Line::TooLong);
            }
            if self.eof {
                if self.buf.is_empty() {
                    return Ok(Line::Eof);
                }
                return Ok(Line::Data(std::mem::take(&mut self.buf)));
            }
            let mut chunk = vec![0u8; CHUNK];
            let read = self.inner.read(&mut chunk).await?;
            if read == 0 {
                self.eof = true;
                continue;
            }
            chunk.truncate(read);
            self.buf.extend_from_slice(&chunk);
        }
    }
}

pub fn decode_json_line(line: &[u8]) -> Option<Value> {
    let text = std::str::from_utf8(line).ok()?.trim();
    if text.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(text)
        .ok()
        .filter(Value::is_object)
}

#[derive(Debug, Default)]
pub struct StderrTail {
    lines: VecDeque<String>,
}

impl StderrTail {
    pub fn push(&mut self, line: String) {
        if self.lines.len() == STDERR_TAIL_LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    pub fn lines(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }
}

pub fn stderr_tail_text(tail: &[String]) -> String {
    tail.iter()
        .filter(|line| !line.trim().is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn str_field<'a>(value: &'a Value, name: &str) -> Option<&'a str> {
    value.get(name).and_then(Value::as_str)
}

pub fn text_event(delta: &str) -> HarnessEventWire {
    HarnessEventWire::Text {
        delta: delta.to_owned(),
    }
}

pub fn reasoning_event(delta: &str) -> HarnessEventWire {
    HarnessEventWire::Reasoning {
        delta: delta.to_owned(),
    }
}

pub fn tool_call_event(
    id: &str,
    native: &str,
    mapped: &[(&str, &str)],
    input: Value,
    builtin: bool,
) -> HarnessEventWire {
    let name = mapped
        .iter()
        .find(|(from, _)| *from == native)
        .map_or(native, |(_, to)| *to);
    HarnessEventWire::ToolCall {
        id: id.to_owned(),
        name: name.to_owned(),
        native_name: native.to_owned(),
        input,
        builtin,
    }
}

pub fn tool_result_event(id: &str, output: String, is_error: bool) -> HarnessEventWire {
    HarnessEventWire::ToolResult {
        id: id.to_owned(),
        output,
        is_error,
    }
}

/// The normalized tool names expanded to the CLI's native names, duplicates dropped, order kept.
pub fn native_tool_names(normalized: &[String], mapping: &[(&str, &[&str])]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in normalized {
        let natives: Vec<String> = mapping
            .iter()
            .find(|(from, _)| *from == name)
            .map_or_else(
                || vec![name.clone()],
                |(_, natives)| natives.iter().map(|n| (*n).to_owned()).collect(),
            );
        for native in natives {
            if !out.contains(&native) {
                out.push(native);
            }
        }
    }
    out
}
