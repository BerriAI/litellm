//! The errors the platform features add to the pipeline's error (§6.5). `status` and `code` are
//! the only source of the HTTP status and the error code; the text a client reads is fixed per
//! variant, so no request content, template variable or secret can reach an error body.

use std::time::Duration;

/// Why a prompt template could not be rendered. The reason names the rule, never the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderReason {
    MissingVariable,
    LimitExceeded,
    RoleMarkerInjection,
    Invalid,
}

impl RenderReason {
    fn text(self) -> &'static str {
        match self {
            RenderReason::MissingVariable => {
                "the prompt template needs a variable that was not given"
            }
            RenderReason::LimitExceeded => "the prompt template exceeds a rendering limit",
            RenderReason::RoleMarkerInjection => {
                "a prompt variable contains a role marker the template does not allow"
            }
            RenderReason::Invalid => "the prompt template is invalid",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlatformError {
    #[error("{}", .reason.text())]
    PromptRender { reason: RenderReason },
    #[error("the prompt source is unavailable")]
    PromptSourceUnavailable,
    #[error("the applicable policies cannot be resolved")]
    PolicyUnresolvable,
    #[error("the smart router has no target the caller may use")]
    SmartRouteTargetForbidden,
    #[error("the session state is lost")]
    SessionStateLost,
    #[error("the sandbox is unavailable")]
    SandboxUnavailable,
    #[error("the harness is not installed in the sandbox image")]
    HarnessInstallFailed,
    #[error("a turn is already running in the session")]
    TurnInProgress,
    #[error("the sandbox budget cannot hold the session")]
    SandboxBudgetExceeded,
    #[error("streaming is not supported for this request")]
    StreamingNotSupported,
    #[error("the document is too large for inline extraction")]
    PdfTooLargeForInlineExtraction,
    #[error("the request queue is full")]
    QueueFull { retry_after: Duration },
    #[error("no deployment matches the requested tags")]
    NoDeploymentsWithTagRouting,
    #[error("every deployment has used its provider budget")]
    NoDeploymentsWithProviderBudgetRouting { retry_after: Option<Duration> },
    /// The model group or an MCP server a stored agent definition names is deleted or out of the
    /// caller's reach (§8.23.7.1): the call fails closed instead of reaching another group.
    #[error("the model group or an MCP server of this agent is not available to the caller")]
    AgentBackendUnavailable,
    /// This gateway serves no model call for a stored agent definition on this entry (§8.23.7.1).
    #[error("this agent backend is not served by the gateway")]
    AgentBackendNotServed,
}

impl PlatformError {
    pub fn status(&self) -> u16 {
        match self {
            PlatformError::PromptRender { .. }
            | PlatformError::StreamingNotSupported
            | PlatformError::NoDeploymentsWithTagRouting => 400,
            PlatformError::PromptSourceUnavailable => 502,
            PlatformError::SandboxBudgetExceeded => 402,
            PlatformError::PolicyUnresolvable
            | PlatformError::SandboxUnavailable
            | PlatformError::HarnessInstallFailed
            | PlatformError::NoDeploymentsWithProviderBudgetRouting { .. } => 503,
            PlatformError::SmartRouteTargetForbidden => 403,
            PlatformError::SessionStateLost
            | PlatformError::TurnInProgress
            | PlatformError::AgentBackendUnavailable => 409,
            PlatformError::AgentBackendNotServed => 501,
            PlatformError::PdfTooLargeForInlineExtraction => 413,
            PlatformError::QueueFull { .. } => 429,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            PlatformError::PromptRender { .. } => "prompt_render_error",
            PlatformError::PromptSourceUnavailable => "prompt_source_unavailable",
            PlatformError::PolicyUnresolvable => "policy_unresolvable",
            PlatformError::SmartRouteTargetForbidden => "smart_route_target_forbidden",
            PlatformError::SessionStateLost => "session_state_lost",
            PlatformError::SandboxUnavailable => "sandbox_unavailable",
            PlatformError::HarnessInstallFailed => "harness_install_failed",
            PlatformError::TurnInProgress => "turn_in_progress",
            PlatformError::SandboxBudgetExceeded => "sandbox_budget_exceeded",
            PlatformError::StreamingNotSupported => "streaming_not_supported",
            PlatformError::PdfTooLargeForInlineExtraction => "pdf_too_large_for_inline_extraction",
            PlatformError::QueueFull { .. } => "queue_full",
            PlatformError::NoDeploymentsWithTagRouting => "no_deployments_with_tag_routing",
            PlatformError::NoDeploymentsWithProviderBudgetRouting { .. } => {
                "no_deployments_with_provider_budget_routing"
            }
            PlatformError::AgentBackendUnavailable => "agent_backend_unavailable",
            PlatformError::AgentBackendNotServed => "agent_backend_not_served",
        }
    }

    /// The wait a client is asked to observe, for the variants that carry one.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            PlatformError::QueueFull { retry_after } => Some(*retry_after),
            PlatformError::NoDeploymentsWithProviderBudgetRouting { retry_after } => *retry_after,
            PlatformError::PromptRender { .. }
            | PlatformError::PromptSourceUnavailable
            | PlatformError::PolicyUnresolvable
            | PlatformError::SmartRouteTargetForbidden
            | PlatformError::SessionStateLost
            | PlatformError::SandboxUnavailable
            | PlatformError::HarnessInstallFailed
            | PlatformError::TurnInProgress
            | PlatformError::SandboxBudgetExceeded
            | PlatformError::StreamingNotSupported
            | PlatformError::PdfTooLargeForInlineExtraction
            | PlatformError::NoDeploymentsWithTagRouting
            | PlatformError::AgentBackendUnavailable
            | PlatformError::AgentBackendNotServed => None,
        }
    }
}
