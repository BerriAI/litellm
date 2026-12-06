//! The static admission rule of every request control (§8.4.1.2 item 4, A.3.13).

use std::fmt;

/// An RBAC capability (§6.2) a key or its team must hold to use a `Capability` control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Capability {
    Mock,
    DeploymentPin,
    ByokRequest,
    RedactionOptOut,
    TransformDebug,

    SemanticFilterOptOut,
}

persisted_names!(Capability, name, {
    Mock => "mock",
    DeploymentPin => "deployment_pin",
    ByokRequest => "byok_request",
    RedactionOptOut => "redaction_opt_out",
    TransformDebug => "transform_debug",

    SemanticFilterOptOut => "semantic_filter_opt_out",
});

/// A switch in the target model group's `RoutingPolicy` that a `GroupOpt` control needs.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum GroupFlag {
    RequestFallbacks,
    ClientKeepalive,
    ClientDropParams,
    SmartRoutingHints,
}

persisted_names!(GroupFlag, name, {
    RequestFallbacks => "request_fallbacks",
    ClientKeepalive => "client_keepalive",
    ClientDropParams => "client_drop_params",
    SmartRoutingHints => "smart_routing_hints",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlRule {
    Open,
    /// May only tighten the configured value; a widening value is rejected, never clamped.
    Narrow,
    Capability(Capability),
    GroupOpt(GroupFlag),
    Rejected,
}

impl fmt::Display for ControlRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ControlRule::Open => f.write_str("open"),
            ControlRule::Narrow => f.write_str("narrow"),
            ControlRule::Capability(c) => write!(f, "capability `{}`", c.name()),
            ControlRule::GroupOpt(g) => write!(f, "group option `{}`", g.name()),
            ControlRule::Rejected => f.write_str("rejected"),
        }
    }
}

/// How a control is written as an `x-litellm-<name>` header value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeaderKind {
    Bool,
    Number,
    Text,
    List,
}

/// One control with its own rule. `logging.redact` is two fields because `true` only adds
/// redaction while `false` needs a capability; `cache.namespace` exists only to be rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControlField {
    Fallbacks,
    ContextWindowFallbacks,
    ContentPolicyFallbacks,
    DisableFallbacks,
    NumRetries,
    Timeout,
    StreamTimeout,
    KeepaliveSeconds,
    Priority,
    DeploymentId,
    FastestResponse,
    Region,
    Tags,
    SessionId,
    CacheNoCache,
    CacheNoStore,
    CacheTtl,
    CacheMaxAge,
    CacheNamespace,
    Metadata,
    SpendMetadata,
    TraceName,
    TraceUserId,
    TraceVersion,
    TraceRelease,
    TraceMetadata,
    TraceMaskInput,
    TraceMaskOutput,
    EndUser,
    DropParams,
    Drop,
    UpstreamHeaders,
    ResponseMergeReasoning,
    ResponseSignatureInToolCallId,
    ResponseValidateJsonSchema,
    Mock,
    FaultInjection,
    Credentials,
    LoggingRedact,
    LoggingRedactOptOut,
    SearchTool,
    DisableIntegrations,
    IncludeGuardrailResponse,
    MinQualityTier,
    AdaptiveRouterModel,
    AgentId,
    SemanticFilter,
    SemanticFilterTools,
    SemanticFilterOptOut,
}

/// One row of the static table: dotted path in the `litellm` object, rule, header form.
struct Row(
    &'static str,
    ControlRule,
    Option<(&'static str, HeaderKind)>,
);

impl ControlField {
    pub const ALL: [ControlField; 49] = [
        ControlField::Fallbacks,
        ControlField::ContextWindowFallbacks,
        ControlField::ContentPolicyFallbacks,
        ControlField::DisableFallbacks,
        ControlField::NumRetries,
        ControlField::Timeout,
        ControlField::StreamTimeout,
        ControlField::KeepaliveSeconds,
        ControlField::Priority,
        ControlField::DeploymentId,
        ControlField::FastestResponse,
        ControlField::Region,
        ControlField::Tags,
        ControlField::SessionId,
        ControlField::CacheNoCache,
        ControlField::CacheNoStore,
        ControlField::CacheTtl,
        ControlField::CacheMaxAge,
        ControlField::CacheNamespace,
        ControlField::Metadata,
        ControlField::SpendMetadata,
        ControlField::TraceName,
        ControlField::TraceUserId,
        ControlField::TraceVersion,
        ControlField::TraceRelease,
        ControlField::TraceMetadata,
        ControlField::TraceMaskInput,
        ControlField::TraceMaskOutput,
        ControlField::EndUser,
        ControlField::DropParams,
        ControlField::Drop,
        ControlField::UpstreamHeaders,
        ControlField::ResponseMergeReasoning,
        ControlField::ResponseSignatureInToolCallId,
        ControlField::ResponseValidateJsonSchema,
        ControlField::Mock,
        ControlField::FaultInjection,
        ControlField::Credentials,
        ControlField::LoggingRedact,
        ControlField::LoggingRedactOptOut,
        ControlField::SearchTool,
        ControlField::DisableIntegrations,
        ControlField::IncludeGuardrailResponse,
        ControlField::MinQualityTier,
        ControlField::AdaptiveRouterModel,
        ControlField::AgentId,
        ControlField::SemanticFilter,
        ControlField::SemanticFilterTools,
        ControlField::SemanticFilterOptOut,
    ];

    fn row(self) -> Row {
        use Capability as C;
        use ControlRule::{GroupOpt, Narrow, Open, Rejected};
        use GroupFlag as G;
        use HeaderKind::{Bool, List, Number, Text};
        match self {
            ControlField::Fallbacks => Row(
                "fallbacks",
                GroupOpt(G::RequestFallbacks),
                Some(("fallbacks", List)),
            ),
            ControlField::ContextWindowFallbacks => Row(
                "context_window_fallbacks",
                GroupOpt(G::RequestFallbacks),
                Some(("context-window-fallbacks", List)),
            ),
            ControlField::ContentPolicyFallbacks => Row(
                "content_policy_fallbacks",
                GroupOpt(G::RequestFallbacks),
                Some(("content-policy-fallbacks", List)),
            ),
            ControlField::DisableFallbacks => {
                Row("disable_fallbacks", Open, Some(("disable-fallbacks", Bool)))
            }
            ControlField::NumRetries => Row("num_retries", Narrow, Some(("num-retries", Number))),
            ControlField::Timeout => Row("timeout", Narrow, Some(("timeout", Number))),
            ControlField::StreamTimeout => {
                Row("stream_timeout", Narrow, Some(("stream-timeout", Number)))
            }
            ControlField::KeepaliveSeconds => Row(
                "keepalive_seconds",
                GroupOpt(G::ClientKeepalive),
                Some(("keepalive-seconds", Number)),
            ),
            ControlField::Priority => Row("priority", Narrow, Some(("priority", Text))),
            ControlField::DeploymentId => Row(
                "deployment_id",
                ControlRule::Capability(C::DeploymentPin),
                Some(("deployment-id", Text)),
            ),
            ControlField::FastestResponse => {
                Row("fastest_response", Narrow, Some(("fastest-response", Bool)))
            }
            ControlField::Region => Row("region", Narrow, Some(("region", Text))),
            ControlField::Tags => Row("tags", Open, Some(("tags", List))),
            ControlField::SessionId => Row("session_id", Open, Some(("session-id", Text))),
            ControlField::CacheNoCache => Row("cache.no_cache", Open, None),
            ControlField::CacheNoStore => Row("cache.no_store", Open, None),
            ControlField::CacheTtl => Row("cache.ttl", Narrow, None),
            ControlField::CacheMaxAge => Row("cache.max_age", Open, None),
            ControlField::CacheNamespace => Row("cache.namespace", Rejected, None),
            ControlField::Metadata => Row("metadata", Open, None),
            ControlField::SpendMetadata => Row("spend_metadata", Open, None),
            ControlField::TraceName => Row("trace.name", Open, None),
            ControlField::TraceUserId => Row("trace.user_id", Open, None),
            ControlField::TraceVersion => Row("trace.version", Open, None),
            ControlField::TraceRelease => Row("trace.release", Open, None),
            ControlField::TraceMetadata => Row("trace.metadata", Open, None),
            ControlField::TraceMaskInput => Row("trace.mask_input", Narrow, None),
            ControlField::TraceMaskOutput => Row("trace.mask_output", Narrow, None),
            ControlField::EndUser => Row("end_user", Open, Some(("end-user-id", Text))),
            ControlField::DropParams => Row(
                "drop_params",
                GroupOpt(G::ClientDropParams),
                Some(("drop-params", Bool)),
            ),
            ControlField::Drop => Row("drop", Open, Some(("drop", List))),
            ControlField::UpstreamHeaders => Row("upstream_headers", Open, None),
            ControlField::ResponseMergeReasoning => Row("response.merge_reasoning", Open, None),
            ControlField::ResponseSignatureInToolCallId => {
                Row("response.signature_in_tool_call_id", Open, None)
            }
            ControlField::ResponseValidateJsonSchema => {
                Row("response.validate_json_schema", Open, None)
            }
            ControlField::Mock => Row("mock", ControlRule::Capability(C::Mock), None),
            ControlField::FaultInjection => {
                Row("fault_injection", ControlRule::Capability(C::Mock), None)
            }
            ControlField::Credentials => {
                Row("credentials", ControlRule::Capability(C::ByokRequest), None)
            }
            ControlField::LoggingRedact => Row("logging.redact", Narrow, None),
            ControlField::LoggingRedactOptOut => Row(
                "logging.redact",
                ControlRule::Capability(C::RedactionOptOut),
                None,
            ),
            ControlField::SearchTool => Row("search_tool", Open, Some(("search-tool", Text))),
            ControlField::DisableIntegrations => Row(
                "disable_integrations",
                Open,
                Some(("disable-integrations", List)),
            ),
            ControlField::IncludeGuardrailResponse => Row("include_guardrail_response", Open, None),
            ControlField::MinQualityTier => Row(
                "x-litellm-min-quality-tier",
                GroupOpt(G::SmartRoutingHints),
                Some(("min-quality-tier", Text)),
            ),
            ControlField::AdaptiveRouterModel => Row(
                "x-litellm-adaptive-router-model",
                GroupOpt(G::SmartRoutingHints),
                Some(("adaptive-router-model", Text)),
            ),
            ControlField::AgentId => Row("x-litellm-agent-id", Open, Some(("agent-id", Text))),
            ControlField::SemanticFilter => Row(
                "x-litellm-semantic-filter",
                Open,
                Some(("semantic-filter", Text)),
            ),
            ControlField::SemanticFilterTools => Row(
                "x-litellm-semantic-filter-tools",
                Open,
                Some(("semantic-filter-tools", List)),
            ),
            ControlField::SemanticFilterOptOut => Row(
                "x-litellm-semantic-filter",
                ControlRule::Capability(C::SemanticFilterOptOut),
                None,
            ),
        }
    }

    /// Dotted path in the `litellm` object, or the header name of a header-only control; also
    /// the name every `ControlError` reports.
    pub fn path(self) -> &'static str {
        self.row().0
    }

    /// The name a key's `allowed_cache_controls` list uses for this control (the legacy spelling
    /// of the `cache` request field, A.3.3 `cache_control_check`); `None` for a control that is
    /// not a cache control.
    pub fn cache_control_name(self) -> Option<&'static str> {
        match self {
            ControlField::CacheNoCache => Some("no-cache"),
            ControlField::CacheNoStore => Some("no-store"),
            ControlField::CacheTtl => Some("ttl"),
            ControlField::CacheMaxAge => Some("s-maxage"),
            _ => None,
        }
    }

    /// The first field at `path`; for `logging.redact` that is the `Narrow` one.
    pub fn from_path(path: &str) -> Option<ControlField> {
        ControlField::ALL
            .into_iter()
            .find(|f| !f.header_only() && f.path() == path)
    }

    /// Read only from its `x-litellm-*` header; the `litellm` object has no such key.
    pub fn header_only(self) -> bool {
        self.path().starts_with(super::HEADER_PREFIX)
    }

    /// The field behind `x-litellm-<suffix>`; only scalar and list controls have one.
    pub(crate) fn from_header(suffix: &str) -> Option<(ControlField, HeaderKind)> {
        ControlField::ALL.into_iter().find_map(|f| match f.row().2 {
            Some((name, kind)) if name == suffix => Some((f, kind)),
            _ => None,
        })
    }
}

pub fn rule_of(field: ControlField) -> ControlRule {
    field.row().1
}
