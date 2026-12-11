//! The v3 public key space and hook table, pinned against `contract.json` on both sides.

use serde::{Deserialize, Serialize};

macro_rules! closed_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident = $spelling:literal,)* }) => {
        $(#[$meta])*
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
            strum::VariantArray, strum::IntoStaticStr, strum::EnumString, strum::Display,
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
    /// A v3 hook point. Its row in `contract.json` says what its handlers may write and return.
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
    /// What happened, for handlers of [`Hook::LifecycleEvent`].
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

impl Surface {
    pub fn writable(self) -> bool {
        !matches!(self, Self::ProviderResponse)
    }
}

impl CapabilityKind {
    /// Namespaced kinds share state under a namespace that defaults to the callback's name.
    pub fn namespaced(self) -> bool {
        matches!(self, Self::Counters | Self::Kv)
    }
}

impl Hook {
    /// False for hooks that run after the response, off the caller's path.
    pub fn request_path(self) -> bool {
        !matches!(self, Self::LogPrepare | Self::LifecycleEvent)
    }

    pub fn writes(self) -> &'static [Surface] {
        use Surface::*;
        match self {
            Self::PreCall => &[
                Metadata,
                RequestHeaders,
                RequestMessages,
                RequestParams,
                Route,
            ],
            Self::PreRoute => &[RequestMessages, Route],
            Self::FilterDeployments => &[Route],
            Self::PromptResolve => &[RequestMessages, RequestParams, Route],
            Self::PreDeploymentCall => &[ProviderRequest, RequestHeaders],
            Self::PostDeploymentCall => &[ResponseBody],
            Self::PostCall => &[Metadata, ResponseBody],
            Self::ResponseHeaders => &[ResponseHeaders],
            Self::DuringCall
            | Self::StreamChunk
            | Self::LogPrepare
            | Self::LifecycleEvent
            | Self::ListModels
            | Self::McpToolResult => &[],
        }
    }

    /// Whether handlers may replace the call's [`Record::Error`].
    pub fn writes_error(self) -> bool {
        matches!(self, Self::PostDeploymentCall | Self::PostCall)
    }

    pub fn hook_value(self) -> Option<HookValue> {
        let (name, writable) = match self {
            Self::PostDeploymentCall => ("deployment_result", false),
            Self::PostCall => ("call_result", false),
            Self::StreamChunk => ("stream_chunk", true),
            Self::LogPrepare => ("log_payload", true),
            Self::LifecycleEvent => ("event", false),
            Self::ListModels => ("model_list", true),
            Self::McpToolResult => ("tool_result", true),
            Self::PreCall
            | Self::PreRoute
            | Self::FilterDeployments
            | Self::PromptResolve
            | Self::PreDeploymentCall
            | Self::DuringCall
            | Self::ResponseHeaders => return None,
        };
        Some(HookValue { name, writable })
    }

    pub fn outcomes(self) -> &'static [OutcomeKind] {
        use OutcomeKind::*;
        match self {
            Self::PreCall => &[Abort, Reroute, Respond],
            Self::FilterDeployments | Self::StreamChunk | Self::ListModels => &[Abort],
            Self::PreRoute
            | Self::PromptResolve
            | Self::PreDeploymentCall
            | Self::DuringCall
            | Self::PostDeploymentCall
            | Self::PostCall
            | Self::McpToolResult => &[Abort, Respond],
            Self::ResponseHeaders | Self::LogPrepare | Self::LifecycleEvent => &[],
        }
    }

    pub fn may_abort(self) -> bool {
        self.outcomes().contains(&OutcomeKind::Abort)
    }
}

impl V2Hook {
    /// The v3 hook a v2 hook runs as, with the lifecycle kind for v2 lifecycle hooks.
    pub fn v3(self) -> (Hook, Option<LifecycleKind>) {
        let lifecycle = |kind| (Hook::LifecycleEvent, Some(kind));
        match self {
            Self::PromptResolve => (Hook::PromptResolve, None),
            Self::PreRoute => (Hook::PreRoute, None),
            Self::FilterDeployments => (Hook::FilterDeployments, None),
            Self::PreCall => (Hook::PreCall, None),
            Self::DuringCall => (Hook::DuringCall, None),
            Self::PreDeploymentCall => (Hook::PreDeploymentCall, None),
            Self::PostDeploymentSuccess | Self::PostDeploymentFailure => {
                (Hook::PostDeploymentCall, None)
            }
            Self::PostCallSuccess | Self::PostCallFailure => (Hook::PostCall, None),
            Self::ResponseHeaders => (Hook::ResponseHeaders, None),
            Self::StreamChunk => (Hook::StreamChunk, None),
            Self::ListModels => (Hook::ListModels, None),
            Self::McpToolResult => (Hook::McpToolResult, None),
            Self::LogPrepare => (Hook::LogPrepare, None),
            Self::ProviderRequestSent => lifecycle(LifecycleKind::ProviderRequestSent),
            Self::ProviderResponseReceived => lifecycle(LifecycleKind::ProviderResponseReceived),
            Self::AttemptEnded => lifecycle(LifecycleKind::AttemptEnded),
            Self::CallEnded => lifecycle(LifecycleKind::CallEnded),
            Self::RouterEvent => lifecycle(LifecycleKind::RouterEvent),
            Self::AuditEvent => lifecycle(LifecycleKind::AuditEvent),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use strum::VariantArray;

    use super::*;

    const CONTRACT: &str = include_str!("../contract.json");

    fn name<T: Into<&'static str>>(value: T) -> Value {
        Value::String(value.into().to_owned())
    }

    fn sorted_names(values: impl Iterator<Item = &'static str>) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = values.collect();
        names.sort_unstable();
        names
    }

    fn hook_writes(hook: Hook) -> Vec<&'static str> {
        let surfaces = hook
            .writes()
            .iter()
            .map(|surface| <&'static str>::from(*surface));
        let error = hook
            .writes_error()
            .then_some(<&'static str>::from(Record::Error));
        sorted_names(surfaces.chain(error))
    }

    fn rust_table() -> Value {
        json!({
            "surfaces": Surface::VARIANTS.iter().map(|surface| json!({
                "name": name(*surface),
                "writable": surface.writable(),
            })).collect::<Vec<_>>(),
            "records": Record::VARIANTS.iter().map(|record| json!({
                "name": name(*record),
                "writable_in": sorted_names(
                    Hook::VARIANTS
                        .iter()
                        .filter(|hook| *record == Record::Error && hook.writes_error())
                        .map(|hook| <&'static str>::from(*hook)),
                ),
            })).collect::<Vec<_>>(),
            "hooks": Hook::VARIANTS.iter().map(|hook| json!({
                "name": name(*hook),
                "request_path": hook.request_path(),
                "writes": hook_writes(*hook),
                "hook_value": hook.hook_value().map(|value| json!({
                    "name": value.name,
                    "writable": value.writable,
                })),
                "outcomes": sorted_names(hook.outcomes().iter().map(|outcome| <&'static str>::from(*outcome))),
                "v2": sorted_names(
                    V2Hook::VARIANTS
                        .iter()
                        .filter(|v2| v2.v3().0 == *hook)
                        .map(|v2| <&'static str>::from(*v2)),
                ),
            })).collect::<Vec<_>>(),
            "lifecycle_kinds": sorted_names(LifecycleKind::VARIANTS.iter().map(|kind| <&'static str>::from(*kind))),
            "outcomes": sorted_names(OutcomeKind::VARIANTS.iter().map(|outcome| <&'static str>::from(*outcome))),
            "capability_kinds": CapabilityKind::VARIANTS.iter().map(|kind| json!({
                "name": name(*kind),
                "namespaced": kind.namespaced(),
            })).collect::<Vec<_>>(),
            "fail_policies": sorted_names(FailPolicy::VARIANTS.iter().map(|policy| <&'static str>::from(*policy))),
            "activations": sorted_names(Activation::VARIANTS.iter().map(|activation| <&'static str>::from(*activation))),
        })
    }

    #[rstest::rstest]
    fn the_rust_contract_matches_contract_json() {
        let pinned: Value = serde_json::from_str(CONTRACT).unwrap();
        assert_eq!(rust_table(), pinned);
    }

    #[rstest::rstest]
    fn every_lifecycle_kind_has_the_v2_hook_of_the_same_name() {
        let mapped: Vec<Option<LifecycleKind>> = V2Hook::VARIANTS
            .iter()
            .filter(|v2| <&'static str>::from(**v2).parse::<LifecycleKind>().is_ok())
            .map(|v2| v2.v3().1)
            .collect();
        let expected: Vec<Option<LifecycleKind>> = V2Hook::VARIANTS
            .iter()
            .filter_map(|v2| <&'static str>::from(*v2).parse::<LifecycleKind>().ok())
            .map(Some)
            .collect();
        assert_eq!(mapped, expected);
    }
}
