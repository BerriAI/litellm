#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]
//! A raw HTTP MCP client for the interop matrix and the multi-process fault injection (plan P7
//! Tasks 41 and 42). It speaks the three downstream transports of design §8.10.5 over a real
//! socket (stateful streamable HTTP, stateless streamable HTTP, legacy HTTP+SSE) and carries the
//! protocol version in `MCP-Protocol-Version` itself, so every version is driven the same way and
//! no rmcp constant is needed. It never builds a second protocol implementation: it only frames
//! JSON-RPC messages and reads SSE.

use std::time::Duration;

use serde_json::{Value, json};

use crate::SupportError;

/// How long one read of a reply or of a stream event may take.
pub const READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Header carrying the protocol version of every request after `initialize`.
pub const PROTOCOL_VERSION_HEADER: &str = "mcp-protocol-version";
/// Header carrying the id of a stateful session.
pub const SESSION_HEADER: &str = "mcp-session-id";
/// Header carrying the id of the last event a client received.
pub const LAST_EVENT_ID_HEADER: &str = "last-event-id";
/// The five protocol versions of the gateway (design §8.10.5), oldest first.
pub const VERSIONS: [&str; 5] = [
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
    "2026-07-28",
];
/// The path of the legacy HTTP+SSE stream.
pub const LEGACY_SSE_PATH: &str = "/mcp/sse";

/// The first protocol version whose requests mirror the method and the name into the standard
/// headers `Mcp-Method` and `Mcp-Name` (SEP-2243); the server refuses a request without them.
const STANDARD_HEADERS_VERSION: &str = "2026-07-28";

/// The `Mcp-Method` and `Mcp-Name` headers a client of `STANDARD_HEADERS_VERSION` or later sends
/// with `body`, unless `extra` already carries them (a test that sends them wrong sets them itself).
fn standard_headers(extra: &[(&str, &str)], body: &Value) -> Vec<(&'static str, String)> {
    let version = extra
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(PROTOCOL_VERSION_HEADER))
        .map(|(_, value)| *value);
    let Some(method) = body.get("method").and_then(Value::as_str) else {
        return Vec::new();
    };
    if version.is_none_or(|version| version < STANDARD_HEADERS_VERSION) {
        return Vec::new();
    }
    let carried = |header: &str| {
        extra
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case(header))
    };
    let mut headers = Vec::new();
    if !carried("mcp-method") {
        headers.push(("mcp-method", method.to_owned()));
    }
    let key = match method {
        "tools/call" | "prompts/get" => Some("name"),
        "resources/read" | "resources/subscribe" | "resources/unsubscribe" => Some("uri"),
        _ => None,
    };
    let name = key
        .and_then(|key| body.pointer(&format!("/params/{key}")))
        .and_then(Value::as_str);
    if let Some(name) = name
        && !carried("mcp-name")
    {
        headers.push(("mcp-name", name.to_owned()));
    }
    headers
}

/// `body` with the `_meta` every request of `STANDARD_HEADERS_VERSION` or later carries (the
/// protocol version and the client capabilities), unless the message is not a request, is an
/// `initialize`, or already carries its own `_meta` (a test that sends it wrong sets it itself).
fn with_request_meta(extra: &[(&str, &str)], body: &Value) -> Value {
    let version = extra
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(PROTOCOL_VERSION_HEADER))
        .map(|(_, value)| *value);
    let is_request = body.get("id").is_some() && body.get("method").is_some();
    let initialize = body.get("method").and_then(Value::as_str) == Some("initialize");
    let Some(version) = version else {
        return body.clone();
    };
    if !is_request
        || initialize
        || version < STANDARD_HEADERS_VERSION
        || body.pointer("/params/_meta").is_some()
    {
        return body.clone();
    }
    let mut body = body.clone();
    if let Some(params) = body.get_mut("params").and_then(Value::as_object_mut) {
        params.insert(
            "_meta".to_owned(),
            json!({
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": {},
            }),
        );
    }
    body
}

fn net(error: reqwest::Error) -> SupportError {
    SupportError::Command(format!("mcp client request failed: {error}"))
}

fn is_response(message: &Value) -> bool {
    message.get("id").is_some()
        && message.get("method").is_none()
        && (message.get("result").is_some() || message.get("error").is_some())
}

/// A JSON-RPC request.
pub fn rpc_body(id: i64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// A JSON-RPC notification.
pub fn notification_body(method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "method": method, "params": params})
}

/// An `initialize` request announcing `version` and the client `capabilities`.
pub fn initialize_body(version: &str, capabilities: Value) -> Value {
    rpc_body(
        1,
        "initialize",
        json!({
            "protocolVersion": version,
            "capabilities": capabilities,
            "clientInfo": {"name": "suite", "version": "1"},
        }),
    )
}

/// One Server-Sent Event.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SseEvent {
    /// The `id` field.
    pub id: Option<String>,
    /// The `event` field.
    pub event: Option<String>,
    /// The `retry` field in milliseconds.
    pub retry: Option<u64>,
    /// The `data` lines joined with a newline.
    pub data: String,
}

impl SseEvent {
    /// The data parsed as one JSON-RPC message.
    pub fn json(&self) -> Option<Value> {
        if self.data.is_empty() {
            None
        } else {
            serde_json::from_str(&self.data).ok()
        }
    }
}

/// The event of one frame; a frame of comments only (keep-alives) has none.
fn parse_frame(frame: &str) -> Option<SseEvent> {
    let mut event = SseEvent::default();
    let mut data: Vec<&str> = Vec::new();
    let mut seen = false;
    for line in frame.lines() {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        seen = true;
        match field {
            "id" => event.id = Some(value.to_owned()),
            "event" => event.event = Some(value.to_owned()),
            "retry" => event.retry = value.trim().parse().ok(),
            "data" => data.push(value),
            _ => {}
        }
    }
    event.data = data.join("\n");
    seen.then_some(event)
}

/// What one request was answered with.
#[derive(Debug, Clone)]
pub struct McpReply {
    /// The HTTP status.
    pub status: u16,
    /// The response headers (names lowercase).
    pub headers: Vec<(String, String)>,
    /// The body as text; for an event stream the data of the events read.
    pub body: String,
    /// The JSON-RPC messages read: the body, or the events up to the first response.
    pub messages: Vec<Value>,
}

impl McpReply {
    /// The value of a response header.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// The JSON-RPC response with `id`.
    pub fn response(&self, id: i64) -> Option<&Value> {
        self.messages
            .iter()
            .find(|message| is_response(message) && message["id"] == json!(id))
    }

    /// The `result` of the first message that has one.
    pub fn result(&self) -> &Value {
        self.messages
            .iter()
            .find_map(|message| message.get("result"))
            .unwrap_or(&Value::Null)
    }

    /// The JSON-RPC error code of the first message that has one.
    pub fn error_code(&self) -> Option<i64> {
        self.messages
            .iter()
            .find_map(|message| message.pointer("/error/code"))
            .and_then(Value::as_i64)
    }

    /// Whether the request was refused in the explicit way of design §8.10.5: HTTP 400 or
    /// JSON-RPC `-32602`, with a body that names the reason.
    pub fn is_explicit_version_refusal(&self) -> bool {
        let refused = self.status == 400 || self.error_code() == Some(-32602);
        let reason = self.body.to_ascii_lowercase();
        refused && (reason.contains("version") || reason.contains("transport"))
    }
}

/// An open response body read as Server-Sent Events.
pub struct McpStream {
    response: reqwest::Response,
    buffer: String,
    finished: bool,
}

impl McpStream {
    fn new(response: reqwest::Response) -> McpStream {
        McpStream {
            response,
            buffer: String::new(),
            finished: false,
        }
    }

    /// The HTTP status of the response.
    pub fn status(&self) -> u16 {
        self.response.status().as_u16()
    }

    /// The value of a response header.
    pub fn header(&self, name: &str) -> Option<String> {
        self.response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    }

    /// The next event; `Ok(None)` once the stream has ended (a reset connection ends it too, as
    /// it does for a client of a killed server); a timeout is an error.
    pub async fn next_event(&mut self, wait: Duration) -> Result<Option<SseEvent>, SupportError> {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            if let Some(end) = self.buffer.find("\n\n") {
                let frame: String = self.buffer.drain(..end + 2).collect();
                if let Some(event) = parse_frame(&frame) {
                    return Ok(Some(event));
                }
                continue;
            }
            if self.finished {
                return Ok(None);
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            match tokio::time::timeout(remaining, self.response.chunk()).await {
                Err(_) => {
                    return Err(SupportError::Timeout(format!("no event within {wait:?}")));
                }
                Ok(Ok(Some(chunk))) => self
                    .buffer
                    .push_str(&String::from_utf8_lossy(&chunk).replace('\r', "")),
                Ok(Ok(None) | Err(_)) => self.finished = true,
            }
        }
    }

    /// The rest of the body as text, for a response that is not an event stream (a refusal).
    pub async fn into_text(self, wait: Duration) -> String {
        match tokio::time::timeout(wait, self.response.text()).await {
            Ok(Ok(text)) => text,
            Ok(Err(_)) | Err(_) => String::new(),
        }
    }

    /// Every event until the stream ends or `wait` runs out; the events read so far are kept
    /// when it runs out.
    pub async fn drain(&mut self, wait: Duration) -> Vec<SseEvent> {
        let mut events = Vec::new();
        while let Ok(Some(event)) = self.next_event(wait).await {
            events.push(event);
        }
        events
    }
}

async fn read_reply(response: reqwest::Response) -> Result<McpReply, SupportError> {
    let status = response.status().as_u16();
    let headers: Vec<(String, String)> = response
        .headers()
        .iter()
        .map(|(name, value)| {
            (
                name.as_str().to_owned(),
                value.to_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    let is_stream = headers
        .iter()
        .any(|(name, value)| name == "content-type" && value.starts_with("text/event-stream"));
    if !is_stream {
        let body = tokio::time::timeout(READ_TIMEOUT, response.text())
            .await
            .map_err(|_| SupportError::Timeout("reading the response body".to_owned()))?
            .map_err(net)?;
        let messages = serde_json::from_str::<Value>(&body)
            .map(|value| vec![value])
            .unwrap_or_default();
        return Ok(McpReply {
            status,
            headers,
            body,
            messages,
        });
    }
    let mut stream = McpStream::new(response);
    let mut messages = Vec::new();
    let mut body = String::new();
    while let Some(event) = stream.next_event(READ_TIMEOUT).await? {
        body.push_str(&event.data);
        body.push('\n');
        if let Some(message) = event.json() {
            let done = is_response(&message);
            messages.push(message);
            if done {
                break;
            }
        }
    }
    Ok(McpReply {
        status,
        headers,
        body,
        messages,
    })
}

/// One client of one gateway: a base URL, the bearer token and the `Host` and `Origin` it
/// presents.
#[derive(Clone)]
pub struct McpTestClient {
    http: reqwest::Client,
    base: String,
    token: Option<String>,
    host: Option<String>,
    origin: Option<String>,
}

impl McpTestClient {
    /// A client of `base_url` (`http://127.0.0.1:<port>`) that sends no credentials.
    pub fn new(base_url: &str) -> Result<McpTestClient, SupportError> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(net)?;
        Ok(McpTestClient {
            http,
            base: base_url.trim_end_matches('/').to_owned(),
            token: None,
            host: None,
            origin: None,
        })
    }

    /// Presents `token` as a bearer credential.
    pub fn with_token(mut self, token: &str) -> McpTestClient {
        self.token = Some(token.to_owned());
        self
    }

    /// Presents `host` as the `Host` header.
    pub fn with_host(mut self, host: &str) -> McpTestClient {
        self.host = Some(host.to_owned());
        self
    }

    /// Presents `origin` as the `Origin` header.
    pub fn with_origin(mut self, origin: &str) -> McpTestClient {
        self.origin = Some(origin.to_owned());
        self
    }

    /// The base URL.
    pub fn base_url(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        if path.starts_with("http://") || path.starts_with("https://") {
            path.to_owned()
        } else {
            format!("{}{path}", self.base)
        }
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        extra: &[(&str, &str)],
        body: Option<&Value>,
    ) -> Result<reqwest::RequestBuilder, SupportError> {
        let method = reqwest::Method::from_bytes(method.as_bytes())
            .map_err(|error| SupportError::Fixture(format!("http method: {error}")))?;
        let mut builder = self
            .http
            .request(method, self.url(path))
            .header("accept", "application/json, text/event-stream");
        if let Some(host) = &self.host {
            builder = builder.header("host", host);
        }
        if let Some(origin) = &self.origin {
            builder = builder.header("origin", origin);
        }
        if let Some(token) = &self.token {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        for (name, value) in extra {
            builder = builder.header(*name, *value);
        }
        if let Some(body) = body {
            for (name, value) in standard_headers(extra, body) {
                builder = builder.header(name, value);
            }
        }
        if let Some(body) = body {
            builder = builder
                .header("content-type", "application/json")
                .body(with_request_meta(extra, body).to_string());
        }
        Ok(builder)
    }

    /// Sends one request and reads the reply: a JSON body whole, an event stream up to the first
    /// JSON-RPC response.
    pub async fn send(
        &self,
        method: &str,
        path: &str,
        extra: &[(&str, &str)],
        body: Option<&Value>,
    ) -> Result<McpReply, SupportError> {
        let response = self
            .request(method, path, extra, body)?
            .send()
            .await
            .map_err(net)?;
        read_reply(response).await
    }

    /// Sends one request and returns the open response, to read as events.
    pub async fn open_stream(
        &self,
        method: &str,
        path: &str,
        extra: &[(&str, &str)],
        body: Option<&Value>,
    ) -> Result<McpStream, SupportError> {
        let response = self
            .request(method, path, extra, body)?
            .send()
            .await
            .map_err(net)?;
        Ok(McpStream::new(response))
    }
}

/// The three downstream transports of design §8.10.5 and OD-9.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    /// Streamable HTTP with an `Mcp-Session-Id`.
    StatefulStreamable,
    /// Streamable HTTP without a session.
    StatelessStreamable,
    /// The 2024-11-05 HTTP+SSE transport (`GET /mcp/sse` and its messages endpoint).
    LegacySse,
}

impl Transport {
    /// The transport as a cell coordinate.
    pub fn name(self) -> &'static str {
        match self {
            Transport::StatefulStreamable => "stateful_streamable",
            Transport::StatelessStreamable => "stateless_streamable",
            Transport::LegacySse => "legacy_sse",
        }
    }
}

struct Legacy {
    stream: McpStream,
    endpoint: String,
}

/// What opening a session of one cell came to.
pub enum Opened {
    /// The session is usable.
    Ready(Box<McpSession>),
    /// The gateway refused the cell; the reply says how.
    Refused(McpReply),
}

/// One protocol session over one transport at one protocol version.
pub struct McpSession {
    client: McpTestClient,
    transport: Transport,
    version: String,
    path: String,
    session_id: Option<String>,
    legacy: Option<Legacy>,
    next_id: i64,
}

fn failure(what: &str, reply: &McpReply) -> SupportError {
    SupportError::Command(format!(
        "{what}: status {} body {}",
        reply.status, reply.body
    ))
}

impl McpSession {
    /// Opens a session of `transport` at `version` on `path` (`/mcp`, `/mcp/<server>`, ...).
    /// Stateful: `initialize` and `notifications/initialized`. Stateless: one `tools/list` that
    /// proves the version is served. Legacy: the SSE stream, its `endpoint` event, `initialize`
    /// and `notifications/initialized`.
    pub async fn open(
        client: McpTestClient,
        transport: Transport,
        version: &str,
        path: &str,
        capabilities: Value,
    ) -> Result<Opened, SupportError> {
        let mut session = McpSession {
            client,
            transport,
            version: version.to_owned(),
            path: path.to_owned(),
            session_id: None,
            legacy: None,
            next_id: 2,
        };
        match transport {
            Transport::StatefulStreamable => {
                let reply = session
                    .client
                    .send(
                        "POST",
                        path,
                        &[],
                        Some(&initialize_body(version, capabilities)),
                    )
                    .await?;
                let Some(sid) = reply.header(SESSION_HEADER).map(str::to_owned) else {
                    return Ok(Opened::Refused(reply));
                };
                if reply.status != 200 || reply.error_code().is_some() {
                    return Ok(Opened::Refused(reply));
                }
                session.session_id = Some(sid);
                let initialized = session
                    .notify("notifications/initialized", json!({}))
                    .await?;
                if initialized.status != 202 {
                    return Ok(Opened::Refused(initialized));
                }
            }
            Transport::StatelessStreamable => {
                let id = session.take_id();
                let reply = session
                    .client
                    .send(
                        "POST",
                        path,
                        &[(PROTOCOL_VERSION_HEADER, version)],
                        Some(&rpc_body(id, "tools/list", json!({}))),
                    )
                    .await?;
                if reply.status != 200 || reply.error_code().is_some() {
                    return Ok(Opened::Refused(reply));
                }
            }
            Transport::LegacySse => {
                let mut stream = session
                    .client
                    .open_stream(
                        "GET",
                        LEGACY_SSE_PATH,
                        &[(PROTOCOL_VERSION_HEADER, version)],
                        None,
                    )
                    .await?;
                if stream.status() != 200 {
                    let status = stream.status();
                    let body = stream.into_text(Duration::from_secs(5)).await;
                    return Ok(Opened::Refused(McpReply {
                        status,
                        headers: Vec::new(),
                        body,
                        messages: Vec::new(),
                    }));
                }
                let endpoint = stream.next_event(READ_TIMEOUT).await?;
                let Some(endpoint) = endpoint
                    .filter(|event| event.event.as_deref() == Some("endpoint"))
                    .map(|event| event.data)
                else {
                    return Err(SupportError::Command(
                        "the legacy stream did not start with an endpoint event".to_owned(),
                    ));
                };
                session.legacy = Some(Legacy { stream, endpoint });
                let init = initialize_body(version, capabilities);
                let status = session.legacy_post(&init).await?;
                if status != 202 {
                    return Err(SupportError::Command(format!(
                        "legacy initialize answered {status}"
                    )));
                }
                let answer = session
                    .legacy_read(|m| is_response(m) && m["id"] == json!(1))
                    .await?;
                if answer.get("error").is_some() {
                    return Ok(Opened::Refused(McpReply {
                        status: 200,
                        headers: Vec::new(),
                        body: answer.to_string(),
                        messages: vec![answer],
                    }));
                }
                let initialized = session
                    .notify("notifications/initialized", json!({}))
                    .await?;
                if initialized.status != 202 {
                    return Ok(Opened::Refused(initialized));
                }
            }
        }
        Ok(Opened::Ready(Box::new(session)))
    }

    /// The transport of the session.
    pub fn transport(&self) -> Transport {
        self.transport
    }

    /// The session id of a stateful session.
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// The client of the session.
    pub fn client(&self) -> &McpTestClient {
        &self.client
    }

    fn take_id(&mut self) -> i64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn extra(&self) -> Vec<(&str, &str)> {
        let mut extra = vec![(PROTOCOL_VERSION_HEADER, self.version.as_str())];
        if let Some(sid) = &self.session_id {
            extra.push((SESSION_HEADER, sid.as_str()));
        }
        extra
    }

    async fn legacy_post(&self, body: &Value) -> Result<u16, SupportError> {
        let legacy = self
            .legacy
            .as_ref()
            .ok_or_else(|| SupportError::Fixture("no legacy stream".to_owned()))?;
        let reply = self
            .client
            .send(
                "POST",
                &legacy.endpoint,
                &[(PROTOCOL_VERSION_HEADER, self.version.as_str())],
                Some(body),
            )
            .await?;
        Ok(reply.status)
    }

    async fn legacy_read(
        &mut self,
        wanted: impl Fn(&Value) -> bool,
    ) -> Result<Value, SupportError> {
        let legacy = self
            .legacy
            .as_mut()
            .ok_or_else(|| SupportError::Fixture("no legacy stream".to_owned()))?;
        loop {
            let Some(event) = legacy.stream.next_event(READ_TIMEOUT).await? else {
                return Err(SupportError::Command(
                    "the legacy stream ended before the answer".to_owned(),
                ));
            };
            if let Some(message) = event.json()
                && wanted(&message)
            {
                return Ok(message);
            }
        }
    }

    /// Sends a request and returns its JSON-RPC response message (a result or an error).
    pub async fn rpc(&mut self, method: &str, params: Value) -> Result<Value, SupportError> {
        let id = self.take_id();
        let body = rpc_body(id, method, params);
        if self.transport == Transport::LegacySse {
            let status = self.legacy_post(&body).await?;
            if status != 202 {
                return Err(SupportError::Command(format!(
                    "legacy {method} answered {status}"
                )));
            }
            return self
                .legacy_read(|m| is_response(m) && m["id"] == json!(id))
                .await;
        }
        let reply = self
            .client
            .send("POST", &self.path, &self.extra(), Some(&body))
            .await?;
        reply
            .response(id)
            .cloned()
            .ok_or_else(|| failure(&format!("{method} had no response"), &reply))
    }

    /// Sends a notification and returns the reply (202 when accepted).
    pub async fn notify(&mut self, method: &str, params: Value) -> Result<McpReply, SupportError> {
        let body = notification_body(method, params);
        if self.transport == Transport::LegacySse {
            let status = self.legacy_post(&body).await?;
            return Ok(McpReply {
                status,
                headers: Vec::new(),
                body: String::new(),
                messages: Vec::new(),
            });
        }
        self.client
            .send("POST", &self.path, &self.extra(), Some(&body))
            .await
    }

    /// A `tools/call` that makes the server ask the client (`elicitation/create`), answered
    /// with `answer`: returns the server's request and the final response. Stateful streamable
    /// and legacy only; a stateless request has no channel to ask on.
    pub async fn call_answering_elicitation(
        &mut self,
        name: &str,
        arguments: Value,
        answer: Value,
    ) -> Result<(Value, Value), SupportError> {
        let id = self.take_id();
        let body = rpc_body(
            id,
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        );
        match self.transport {
            Transport::StatelessStreamable => Err(SupportError::Fixture(
                "a stateless request cannot be asked".to_owned(),
            )),
            Transport::StatefulStreamable => {
                let mut stream = self
                    .client
                    .open_stream("POST", &self.path, &self.extra(), Some(&body))
                    .await?;
                if stream.status() != 200 {
                    return Err(SupportError::Command(format!(
                        "tools/call answered {}",
                        stream.status()
                    )));
                }
                let mut asked: Option<Value> = None;
                loop {
                    let Some(event) = stream.next_event(READ_TIMEOUT).await? else {
                        return Err(SupportError::Command(
                            "the call stream ended before the response".to_owned(),
                        ));
                    };
                    let Some(message) = event.json() else {
                        continue;
                    };
                    if message["method"] == json!("elicitation/create") {
                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": message["id"].clone(),
                            "result": answer.clone(),
                        });
                        let sent = self
                            .client
                            .send("POST", &self.path, &self.extra(), Some(&reply))
                            .await?;
                        if sent.status != 202 {
                            return Err(failure("the elicitation answer", &sent));
                        }
                        asked = Some(message);
                    } else if is_response(&message) && message["id"] == json!(id) {
                        return asked.map(|ask| (ask, message)).ok_or_else(|| {
                            SupportError::Command("the call finished without asking".to_owned())
                        });
                    }
                }
            }
            Transport::LegacySse => {
                let status = self.legacy_post(&body).await?;
                if status != 202 {
                    return Err(SupportError::Command(format!(
                        "legacy tools/call answered {status}"
                    )));
                }
                let ask = self
                    .legacy_read(|m| m["method"] == json!("elicitation/create"))
                    .await?;
                let reply = json!({
                    "jsonrpc": "2.0",
                    "id": ask["id"].clone(),
                    "result": answer,
                });
                let status = self.legacy_post(&reply).await?;
                if status != 202 {
                    return Err(SupportError::Command(format!(
                        "the legacy elicitation answer got {status}"
                    )));
                }
                let done = self
                    .legacy_read(|m| is_response(m) && m["id"] == json!(id))
                    .await?;
                Ok((ask, done))
            }
        }
    }

    /// Ends a stateful session (`DELETE`) and returns the reply.
    pub async fn close(&mut self) -> Result<McpReply, SupportError> {
        self.client
            .send("DELETE", &self.path, &self.extra(), None)
            .await
    }
}
