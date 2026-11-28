//! The stdio bridge (design §8.10.13): one MCP session per process, JSON-RPC frames converted
//! between streamable HTTP and the process's stdin and stdout. Frame size is capped in both
//! directions, and an oversized frame closes the session.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{oneshot, watch};
use ulid::Ulid;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BridgeError {
    #[error("the request body is not one JSON-RPC message")]
    BadMessage,
    #[error("the message is larger than the frame limit")]
    TooLarge,
    #[error("this process already serves an MCP session")]
    SessionExists,
    #[error("the MCP session is unknown")]
    UnknownSession,
    #[error("the request id is already in flight")]
    DuplicateId,
    #[error("the stdio process is gone")]
    ProcessGone,
    #[error("the stdio process did not answer in time")]
    Timeout,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BridgeReply {
    Json {
        session: Option<String>,
        body: Vec<u8>,
    },
    Accepted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameError {
    TooLarge,
    Io,
}

async fn read_frame<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max: usize,
) -> Result<Option<Vec<u8>>, FrameError> {
    let mut frame = Vec::new();
    loop {
        let available = reader.fill_buf().await.map_err(|_| FrameError::Io)?;
        if available.is_empty() {
            return Ok(None);
        }
        match available.iter().position(|b| *b == b'\n') {
            Some(newline) => {
                let (line, _) = available.split_at_checked(newline).ok_or(FrameError::Io)?;
                if frame.len() + line.len() > max {
                    return Err(FrameError::TooLarge);
                }
                frame.extend_from_slice(line);
                reader.consume(newline + 1);
                if !frame.is_empty() {
                    return Ok(Some(frame));
                }
            }
            None => {
                let len = available.len();
                if frame.len() + len > max {
                    return Err(FrameError::TooLarge);
                }
                frame.extend_from_slice(available);
                reader.consume(len);
            }
        }
    }
}

type Pending = Mutex<HashMap<String, oneshot::Sender<Value>>>;

pub struct StdioBridge {
    writer: tokio::sync::Mutex<Box<dyn AsyncWrite + Send + Unpin>>,
    pending: Pending,
    session: Mutex<Option<String>>,
    init_gate: tokio::sync::Mutex<()>,
    closed: watch::Sender<bool>,
    oversized: AtomicBool,
    inflight: AtomicUsize,
    max_frame: usize,
}

impl std::fmt::Debug for StdioBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioBridge").finish_non_exhaustive()
    }
}

fn id_key(message: &Value) -> Option<String> {
    message
        .get("id")
        .filter(|id| !id.is_null())
        .map(Value::to_string)
}

impl StdioBridge {
    pub fn start(
        stdin: Box<dyn AsyncWrite + Send + Unpin>,
        stdout: Box<dyn AsyncRead + Send + Unpin>,
        max_frame: usize,
    ) -> std::sync::Arc<StdioBridge> {
        let (closed, _) = watch::channel(false);
        let bridge = std::sync::Arc::new(StdioBridge {
            writer: tokio::sync::Mutex::new(stdin),
            pending: Mutex::new(HashMap::new()),
            session: Mutex::new(None),
            init_gate: tokio::sync::Mutex::new(()),
            closed,
            oversized: AtomicBool::new(false),
            inflight: AtomicUsize::new(0),
            max_frame,
        });
        tokio::spawn(read_loop(std::sync::Arc::clone(&bridge), stdout));
        bridge
    }

    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::Acquire)
    }

    pub fn closed_signal(&self) -> watch::Receiver<bool> {
        self.closed.subscribe()
    }

    pub fn was_oversized(&self) -> bool {
        self.oversized.load(Ordering::Acquire)
    }

    pub fn close(&self) {
        self.closed.send_replace(true);
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    fn is_closed(&self) -> bool {
        *self.closed.borrow()
    }

    fn bound_session(&self) -> Option<String> {
        self.session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    async fn write(&self, message: &Value) -> Result<(), BridgeError> {
        let mut line = serde_json::to_vec(message).map_err(|_| BridgeError::BadMessage)?;
        line.push(b'\n');
        let mut writer = self.writer.lock().await;
        writer
            .write_all(&line)
            .await
            .map_err(|_| BridgeError::ProcessGone)?;
        writer.flush().await.map_err(|_| BridgeError::ProcessGone)
    }

    async fn call(&self, message: &Value, key: String) -> Result<Value, BridgeError> {
        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            if self.is_closed() {
                return Err(BridgeError::ProcessGone);
            }
            if pending.contains_key(&key) {
                return Err(BridgeError::DuplicateId);
            }
            pending.insert(key.clone(), tx);
        }
        self.inflight.fetch_add(1, Ordering::AcqRel);
        let outcome = self.exchange(message, rx).await;
        self.inflight.fetch_sub(1, Ordering::AcqRel);
        if outcome.is_err() {
            self.pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&key);
        }
        outcome
    }

    async fn exchange(
        &self,
        message: &Value,
        rx: oneshot::Receiver<Value>,
    ) -> Result<Value, BridgeError> {
        self.write(message).await?;
        match tokio::time::timeout(REQUEST_TIMEOUT, rx).await {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(_)) => Err(BridgeError::ProcessGone),
            Err(_) => Err(BridgeError::Timeout),
        }
    }

    pub async fn post(
        &self,
        session_header: Option<&str>,
        body: &[u8],
    ) -> Result<BridgeReply, BridgeError> {
        if body.len() > self.max_frame {
            self.oversized.store(true, Ordering::Release);
            self.close();
            return Err(BridgeError::TooLarge);
        }
        let message: Value = serde_json::from_slice(body).map_err(|_| BridgeError::BadMessage)?;
        if !message.is_object() {
            return Err(BridgeError::BadMessage);
        }
        let method = message.get("method").and_then(Value::as_str);
        if method == Some("initialize") {
            return self.initialize(&message).await;
        }
        let bound = self.bound_session();
        if bound.is_none() || bound.as_deref() != session_header {
            return Err(BridgeError::UnknownSession);
        }
        match (method, id_key(&message)) {
            (Some(_), Some(key)) => {
                let response = self.call(&message, key).await?;
                Ok(BridgeReply::Json {
                    session: None,
                    body: serde_json::to_vec(&response).map_err(|_| BridgeError::BadMessage)?,
                })
            }
            _ => {
                self.write(&message).await?;
                Ok(BridgeReply::Accepted)
            }
        }
    }

    async fn initialize(&self, message: &Value) -> Result<BridgeReply, BridgeError> {
        let _gate = self.init_gate.lock().await;
        if self.bound_session().is_some() {
            return Err(BridgeError::SessionExists);
        }
        let key = id_key(message).ok_or(BridgeError::BadMessage)?;
        let response = self.call(message, key).await?;
        let session = response
            .get("error")
            .is_none()
            .then(|| Ulid::new().to_string());
        if let Some(session) = &session {
            *self.session.lock().unwrap_or_else(PoisonError::into_inner) = Some(session.clone());
        }
        Ok(BridgeReply::Json {
            session,
            body: serde_json::to_vec(&response).map_err(|_| BridgeError::BadMessage)?,
        })
    }

    pub fn session_matches(&self, session_header: Option<&str>) -> bool {
        let bound = self.bound_session();
        bound.is_some() && bound.as_deref() == session_header
    }
}

async fn read_loop(bridge: std::sync::Arc<StdioBridge>, stdout: Box<dyn AsyncRead + Send + Unpin>) {
    let mut reader = BufReader::new(stdout);
    loop {
        match read_frame(&mut reader, bridge.max_frame).await {
            Ok(Some(frame)) => deliver(&bridge, &frame),
            Ok(None) | Err(FrameError::Io) => break,
            Err(FrameError::TooLarge) => {
                bridge.oversized.store(true, Ordering::Release);
                break;
            }
        }
    }
    bridge.close();
}

fn deliver(bridge: &StdioBridge, frame: &[u8]) {
    let Ok(message) = serde_json::from_slice::<Value>(frame) else {
        tracing::debug!("dropped a stdout line that is not JSON");
        return;
    };
    if message.get("method").is_some() {
        tracing::debug!("dropped a server initiated message");
        return;
    }
    let Some(key) = id_key(&message) else {
        return;
    };
    let waiter = bridge
        .pending
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&key);
    if let Some(waiter) = waiter {
        waiter.send(message).ok();
    }
}
