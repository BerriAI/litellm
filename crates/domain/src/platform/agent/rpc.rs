//! A2A JSON-RPC rules (§8.23.7): the methods the gateway forwards, their A2A 1.0 PascalCase
//! aliases, the error codes and the push notification URL rule.

use serde_json::{Value, json};
use url::Url;

use crate::net::is_internal_host_literal;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Method {
    MessageSend,
    MessageStream,
    TasksGet,
    TasksList,
    TasksCancel,
    TasksResubscribe,
    PushConfigSet,
    PushConfigGet,
    PushConfigList,
    PushConfigDelete,
    GetAuthenticatedExtendedCard,
}

pub const ALL_METHODS: [Method; 11] = [
    Method::MessageSend,
    Method::MessageStream,
    Method::TasksGet,
    Method::TasksList,
    Method::TasksCancel,
    Method::TasksResubscribe,
    Method::PushConfigSet,
    Method::PushConfigGet,
    Method::PushConfigList,
    Method::PushConfigDelete,
    Method::GetAuthenticatedExtendedCard,
];

impl Method {
    pub fn wire_name(&self) -> &'static str {
        match self {
            Method::MessageSend => "message/send",
            Method::MessageStream => "message/stream",
            Method::TasksGet => "tasks/get",
            Method::TasksList => "tasks/list",
            Method::TasksCancel => "tasks/cancel",
            Method::TasksResubscribe => "tasks/resubscribe",
            Method::PushConfigSet => "tasks/pushNotificationConfig/set",
            Method::PushConfigGet => "tasks/pushNotificationConfig/get",
            Method::PushConfigList => "tasks/pushNotificationConfig/list",
            Method::PushConfigDelete => "tasks/pushNotificationConfig/delete",
            Method::GetAuthenticatedExtendedCard => "agent/getAuthenticatedExtendedCard",
        }
    }

    pub fn pascal_name(&self) -> &'static str {
        match self {
            Method::MessageSend => "SendMessage",
            Method::MessageStream => "SendStreamingMessage",
            Method::TasksGet => "GetTask",
            Method::TasksList => "ListTasks",
            Method::TasksCancel => "CancelTask",
            Method::TasksResubscribe => "SubscribeToTask",
            Method::PushConfigSet => "CreateTaskPushNotificationConfig",
            Method::PushConfigGet => "GetTaskPushNotificationConfig",
            Method::PushConfigList => "ListTaskPushNotificationConfigs",
            Method::PushConfigDelete => "DeleteTaskPushNotificationConfig",
            Method::GetAuthenticatedExtendedCard => "GetExtendedAgentCard",
        }
    }
}

/// Maps a wire method name, in its 0.3 slash form or its 1.0 PascalCase form, to the method.
pub fn from_wire(name: &str) -> Option<Method> {
    ALL_METHODS
        .into_iter()
        .find(|method| method.wire_name() == name || method.pascal_name() == name)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    InvalidRequest,
    MethodNotFound,
    InvalidParams,
    Internal,
    Server,
}

impl ErrorCode {
    pub fn code(&self) -> i32 {
        match self {
            ErrorCode::InvalidRequest => -32600,
            ErrorCode::MethodNotFound => -32601,
            ErrorCode::InvalidParams => -32602,
            ErrorCode::Internal => -32603,
            ErrorCode::Server => -32000,
        }
    }
}

/// A push notification callback must be https and must not be an internal address literal. Names
/// are checked again at connect time by the outbound URL policy.
pub fn push_url_ok(url: &Url) -> bool {
    url.scheme() == "https" && !is_internal_host_literal(url)
}

/// The longest method name echoed back in a refusal.
const METHOD_ECHO_MAX: usize = 64;

/// A JSON-RPC 2.0 request that names a method the gateway serves.
#[derive(Debug, Clone, PartialEq)]
pub struct RpcRequest {
    pub id: Value,
    pub method: Method,
    pub params: Value,
}

/// A request the gateway refuses before any agent is called.
#[derive(Debug, Clone, PartialEq)]
pub struct RpcFailure {
    pub id: Value,
    pub code: ErrorCode,
    pub message: String,
}

impl RpcFailure {
    fn new(id: &Value, code: ErrorCode, message: impl Into<String>) -> RpcFailure {
        RpcFailure {
            id: id.clone(),
            code,
            message: message.into(),
        }
    }
}

/// A JSON-RPC 2.0 error response.
pub fn error_body(id: &Value, code: ErrorCode, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code.code(), "message": message}})
}

fn request_id(body: &Value) -> Value {
    match body.get("id") {
        Some(id @ (Value::String(_) | Value::Number(_))) => id.clone(),
        _ => Value::Null,
    }
}

fn echoed(name: &str) -> String {
    name.chars()
        .filter(|c| !c.is_control())
        .take(METHOD_ECHO_MAX)
        .collect()
}

fn needs_message(method: Method) -> bool {
    matches!(method, Method::MessageSend | Method::MessageStream)
}

const PUSH_KEYS: [&str; 3] = [
    "pushNotificationConfig",
    "taskPushNotificationConfig",
    "pushNotification",
];

const PUSH_MAX_DEPTH: usize = 16;

/// The push configurations a message request carries: under a push key of the params and of their
/// `configuration`. Only these places are read, so a `url` in a message part is never taken for a
/// callback.
fn message_push_configs(params: &Value) -> Vec<&Value> {
    [Some(params), params.get("configuration")]
        .into_iter()
        .flatten()
        .flat_map(|container| PUSH_KEYS.iter().filter_map(|key| container.get(*key)))
        .collect()
}

fn check_callback_url(id: &Value, url: &Value) -> Result<(), RpcFailure> {
    let invalid = |message: &str| RpcFailure::new(id, ErrorCode::InvalidParams, message);
    let Some(text) = url.as_str() else {
        return Err(invalid("Push notification URL must be a string"));
    };
    let url = Url::parse(text).map_err(|_| invalid("Push notification URL is not valid"))?;
    if url.scheme() != "https" {
        return Err(invalid("Push notification URL must use HTTPS"));
    }
    if !push_url_ok(&url) {
        return Err(invalid("Push notification URL is not allowed"));
    }
    Ok(())
}

/// All of the params of a configuration set are push configuration, so every `url` key at any
/// depth is a callback. Nesting past the limit is refused, never skipped.
fn check_every_url(id: &Value, value: &Value, depth: usize) -> Result<(), RpcFailure> {
    if depth > PUSH_MAX_DEPTH {
        return Err(RpcFailure::new(
            id,
            ErrorCode::InvalidParams,
            "the push notification configuration is nested too deeply",
        ));
    }
    match value {
        Value::Object(fields) => fields.iter().try_for_each(|(key, child)| {
            if key == "url" {
                check_callback_url(id, child)?;
            }
            check_every_url(id, child, depth + 1)
        }),
        Value::Array(items) => items
            .iter()
            .try_for_each(|child| check_every_url(id, child, depth + 1)),
        _ => Ok(()),
    }
}

/// Every callback url of a push configuration must be https and not an internal address. A
/// configuration that is not an object, or a `url` that is not a string, is refused, so a shape
/// the gateway cannot read never reaches the agent.
fn check_push_params(id: &Value, params: &Value, is_set: bool) -> Result<(), RpcFailure> {
    for config in message_push_configs(params) {
        if !config.is_object() {
            return Err(RpcFailure::new(
                id,
                ErrorCode::InvalidParams,
                "a push notification configuration must be an object",
            ));
        }
        check_every_url(id, config, 0)?;
    }
    if is_set {
        return check_every_url(id, params, 0);
    }
    Ok(())
}

/// Reads one JSON-RPC 2.0 request body. The refusal carries the id of the request when it has a
/// usable one.
pub fn parse_request(body: &Value) -> Result<RpcRequest, RpcFailure> {
    let id = request_id(body);
    let Some(fields) = body.as_object() else {
        return Err(RpcFailure::new(
            &id,
            ErrorCode::InvalidRequest,
            "Invalid Request: the body must be a JSON object",
        ));
    };
    if fields.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Err(RpcFailure::new(
            &id,
            ErrorCode::InvalidRequest,
            "Invalid Request: jsonrpc must be '2.0'",
        ));
    }
    let name = fields.get("method").and_then(Value::as_str).unwrap_or("");
    let method = from_wire(name).ok_or_else(|| {
        RpcFailure::new(
            &id,
            ErrorCode::MethodNotFound,
            format!("Method '{}' not found", echoed(name)),
        )
    })?;
    let params = fields
        .get("params")
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    if !params.is_object() {
        return Err(RpcFailure::new(
            &id,
            ErrorCode::InvalidParams,
            "Invalid params: params must be an object",
        ));
    }
    if needs_message(method) && !params.get("message").is_some_and(Value::is_object) {
        return Err(RpcFailure::new(
            &id,
            ErrorCode::InvalidParams,
            "Invalid params: message is required",
        ));
    }
    if matches!(
        method,
        Method::PushConfigSet | Method::MessageSend | Method::MessageStream
    ) {
        check_push_params(&id, &params, method == Method::PushConfigSet)?;
    }
    Ok(RpcRequest { id, method, params })
}
