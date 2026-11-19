//! A2A JSON-RPC rules (§8.23.7): the methods the gateway forwards, their A2A 1.0 PascalCase
//! aliases, the error codes and the push notification URL rule.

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
