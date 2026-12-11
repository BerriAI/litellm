//! The v3 public key space and hook table, pinned against `contract.json` on both sides.

use serde::{Deserialize, Serialize};

macro_rules! closed_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident = $spelling:literal,)* }) => {
        $(#[$meta])*
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
            strum::VariantArray, strum::IntoStaticStr, strum::EnumString,
        )]
        pub enum $name {
            $(
                #[serde(rename = $spelling)]
                #[strum(serialize = $spelling)]
                $variant,
            )*
        }
    };
}

closed_enum!(
    /// A request or response region a handler reads or patches.
    Surface {
        RequestMessages = "request.messages",
        RequestParams = "request.params",
        RequestHeaders = "request.headers",
        Route = "route",
        ProviderRequest = "provider.request",
        ProviderResponse = "provider.response",
        ResponseBody = "response.body",
        ResponseHeaders = "response.headers",
        Metadata = "metadata",
    }
);

closed_enum!(
    /// A small record every handler may read without declaring it.
    Record {
        Model = "model",
        KeyIdentity = "key_identity",
        KeyLimits = "key_limits",
        Outcome = "outcome",
        Usage = "usage",
        Cost = "cost",
        AttemptTiming = "attempt_timing",
        LogId = "log_id",
        Error = "error",
    }
);

closed_enum!(
    Hook {
        PreCall = "pre_call",
        PreRoute = "pre_route",
        FilterDeployments = "filter_deployments",
        PromptResolve = "prompt_resolve",
        PreDeploymentCall = "pre_deployment_call",
        DuringCall = "during_call",
        PostDeploymentCall = "post_deployment_call",
        PostCall = "post_call",
        StreamChunk = "stream_chunk",
        ResponseHeaders = "response_headers",
        LogPrepare = "log_prepare",
        LifecycleEvent = "lifecycle_event",
        ListModels = "list_models",
        McpToolResult = "mcp_tool_result",
    }
);

closed_enum!(
    /// A hook point of custom callbacks v2, kept so v2 and legacy handlers map onto v3 hooks.
    V2Hook {
        PromptResolve = "prompt_resolve",
        PreRoute = "pre_route",
        FilterDeployments = "filter_deployments",
        PreCall = "pre_call",
        DuringCall = "during_call",
        PreDeploymentCall = "pre_deployment_call",
        PostDeploymentSuccess = "post_deployment_success",
        PostDeploymentFailure = "post_deployment_failure",
        PostCallSuccess = "post_call_success",
        PostCallFailure = "post_call_failure",
        ResponseHeaders = "response_headers",
        StreamChunk = "stream_chunk",
        ListModels = "list_models",
        McpToolResult = "mcp_tool_result",
        LogPrepare = "log_prepare",
        ProviderRequestSent = "provider_request_sent",
        ProviderResponseReceived = "provider_response_received",
        AttemptEnded = "attempt_ended",
        CallEnded = "call_ended",
        RouterEvent = "router_event",
        AuditEvent = "audit_event",
    }
);

closed_enum!(
    LifecycleKind {
        ProviderRequestSent = "provider_request_sent",
        ProviderResponseReceived = "provider_response_received",
        AttemptEnded = "attempt_ended",
        CallEnded = "call_ended",
        RouterEvent = "router_event",
        AuditEvent = "audit_event",
    }
);

closed_enum!(
    OutcomeKind {
        Abort = "abort",
        Reroute = "reroute",
        Respond = "respond",
    }
);

closed_enum!(
    CapabilityKind {
        Counters = "counters",
        Kv = "kv",
        Lookup = "lookup",
        Sink = "sink",
        Http = "http",
        Secrets = "secrets",
    }
);

closed_enum!(
    FailPolicy {
        FailClosed = "fail_closed",
        FailOpen = "fail_open",
    }
);

closed_enum!(
    Activation {
        DefaultOn = "default_on",
        OptIn = "opt_in",
        Required = "required",
    }
);

/// The value a hook hands its handlers beside the surfaces, such as the stream chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HookValue {
    pub name: &'static str,
    pub writable: bool,
}
