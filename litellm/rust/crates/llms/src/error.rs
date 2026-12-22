use litellm_core_utils::decline::Decline;
use litellm_error::Source;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("expected {expected}, got {actual}")]
    InvalidType {
        expected: &'static str,
        actual: &'static str,
    },
    #[error("missing required field: {0}")]
    MissingField(&'static str),
    #[error("invalid request")]
    InvalidRequest(#[source] ErrorDetail),
    #[error("invalid response")]
    InvalidResponse(#[source] ErrorDetail),
    #[error(transparent)]
    Declined(Decline),
    #[error(transparent)]
    Auth(#[from] litellm_auth::Error),
    #[error(transparent)]
    Http(#[from] litellm_http::Error),
}

impl Error {
    pub fn is_request(&self) -> bool {
        match self {
            Self::InvalidType { .. } | Self::MissingField(_) | Self::InvalidRequest(_) => true,
            Self::Auth(error) => error.is_request(),
            Self::Http(error) => error.is_request(),
            Self::InvalidResponse(_) | Self::Declined(_) => false,
        }
    }

    pub fn is_response(&self) -> bool {
        match self {
            Self::InvalidResponse(_) => true,
            Self::Http(error) => error.is_response(),
            Self::InvalidType { .. }
            | Self::MissingField(_)
            | Self::InvalidRequest(_)
            | Self::Declined(_)
            | Self::Auth(_) => false,
        }
    }

    pub fn is_missing_credential(&self) -> bool {
        match self {
            Self::Auth(error) => error.is_missing_credential(),
            Self::InvalidType { .. }
            | Self::MissingField(_)
            | Self::InvalidRequest(_)
            | Self::InvalidResponse(_)
            | Self::Declined(_)
            | Self::Http(_) => false,
        }
    }

    /// A transformation runs on both sides of the send, so only the transport and credential
    /// resolution, which always runs before it, can tell whether the request reached the provider.
    pub fn may_have_reached_provider(&self) -> bool {
        match self {
            Self::Http(error) => error.may_have_reached_provider(),
            Self::Auth(_) => false,
            Self::InvalidType { .. }
            | Self::MissingField(_)
            | Self::InvalidRequest(_)
            | Self::InvalidResponse(_) => true,
            Self::Declined(_) => false,
        }
    }

    /// Why the transformation rejected the caller's request, rendered as Python's own
    /// validation renders it, without this layer's "invalid request" prefix.
    pub fn rejected_request(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidRequest(detail) => Some(detail),
            Self::InvalidType { .. } | Self::MissingField(_) => Some(self),
            Self::InvalidResponse(_) | Self::Declined(_) | Self::Auth(_) | Self::Http(_) => None,
        }
    }

    /// Why the transformation refused the provider's reply.
    pub fn invalid_response(&self) -> Option<&ErrorDetail> {
        match self {
            Self::InvalidResponse(detail) => Some(detail),
            Self::InvalidType { .. }
            | Self::MissingField(_)
            | Self::InvalidRequest(_)
            | Self::Declined(_)
            | Self::Auth(_)
            | Self::Http(_) => None,
        }
    }

    pub fn as_declined(&self) -> Option<&Decline> {
        match self {
            Self::Declined(decline) => Some(decline),
            Self::InvalidType { .. }
            | Self::MissingField(_)
            | Self::InvalidRequest(_)
            | Self::InvalidResponse(_)
            | Self::Auth(_)
            | Self::Http(_) => None,
        }
    }

    pub fn upstream_headers(&self) -> &[(String, String)] {
        match self {
            Self::Http(error) => error.upstream_headers(),
            _ => &[],
        }
    }

    pub fn is_body_read_timeout(&self) -> bool {
        matches!(self, Self::Http(error) if error.is_body_read_timeout())
    }

    pub fn connect_origin(&self) -> Option<&str> {
        match self {
            Self::Http(error) => error.connect_origin(),
            _ => None,
        }
    }

    pub fn body_cut(&self) -> Option<litellm_http::BodyCut> {
        match self {
            Self::Http(error) => error.body_cut(),
            _ => None,
        }
    }

    pub fn is_timeout(&self) -> Option<bool> {
        match self {
            Self::Http(error) if error.is_timeout() => Some(error.is_connect_timeout()),
            _ => None,
        }
    }

    pub fn upstream_response(&self) -> Option<(u16, &str)> {
        match self {
            Self::Http(error) => error.upstream_response(),
            Self::InvalidType { .. }
            | Self::MissingField(_)
            | Self::InvalidRequest(_)
            | Self::InvalidResponse(_)
            | Self::Declined(_)
            | Self::Auth(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ErrorDetail {
    #[error("invalid {subject}")]
    Invalid {
        subject: &'static str,
        #[source]
        cause: Source,
    },
    #[error("{operation} failed")]
    Failed {
        operation: &'static str,
        #[source]
        cause: Source,
    },
    #[error("{route} requires at least one message")]
    NoMessages { route: &'static str },
    #[error("messages: no message has content left after dropping empty or non-string text blocks")]
    EmptiedMessages,
    #[error("{path}: Input should be a valid string")]
    NonStringText { path: String },
    #[error("{subject} must be {expected}")]
    Expected {
        subject: &'static str,
        expected: &'static str,
    },
    #[error("{subject} is missing {field}")]
    MissingField {
        subject: &'static str,
        field: &'static str,
    },
    #[error("{field} must be {expected}, got {actual}")]
    InvalidValue {
        field: &'static str,
        expected: &'static str,
        actual: serde_json::Value,
    },
    #[error("Unmapped {field}: {actual}. Must be one of: {}.", .choices.iter().map(|choice| format!("'{choice}'")).collect::<Vec<_>>().join(", "))]
    InvalidChoice {
        field: &'static str,
        actual: String,
        choices: Vec<&'static str>,
    },
    #[error(
        "Invalid reasoning_effort: {actual}. Must be one of: 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'none'"
    )]
    InvalidReasoningEffort { actual: String },
    #[error("Invalid {field}: {actual}. DeepSeek accepts one of: {levels}")]
    InvalidDeepSeekEffort {
        field: &'static str,
        actual: String,
        levels: String,
    },
    #[error("{field}='{value}' is not supported by this model. Got model: {model}")]
    UnsupportedValue {
        field: &'static str,
        value: &'static str,
        model: String,
    },
    #[error(
        "{model} does not support {param}={value}. {hint}To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` in the proxy config."
    )]
    UnsupportedParameter {
        model: String,
        param: String,
        value: String,
        hint: String,
    },
    /// A Messages field `provider` rejects whatever the model.
    #[error(
        "{field} is not supported for provider {provider}. Send the request without {field}, or set drop_params to drop it"
    )]
    UnservedMessagesField {
        field: &'static str,
        provider: &'static str,
        model: String,
    },
    /// Python's Vertex config attributes this refusal to `vertex_ai` and the model.
    #[error(
        "{model} does not support anthropic-version={value}. To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` in the proxy config."
    )]
    UnsupportedVertexAnthropicVersion { model: String, value: String },
    #[error(
        "{model} on vertex_ai needs `output_format` to be a JSON object, got {actual}. To drop it, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
    )]
    NonObjectVertexOutputFormat { model: String, actual: &'static str },
    /// Python's Copilot config attributes this refusal to `github_copilot` and the model.
    #[error(
        "GitHub Copilot text documents cannot preserve structured citations when converted to text. Disable document citations, set drop_params to drop them, or use a provider that supports text document sources."
    )]
    CitedTextDocuments { model: String },
    #[error(
        "thinking.budget_tokens must be a number, got {actual}. To drop it, set `litellm.drop_params=True`, or `drop_params: true` under `litellm_settings` on the proxy"
    )]
    NonNumericThinkingBudget { actual: &'static str },
    /// Python's comparison of two operands it cannot order, which raises `TypeError` with this
    /// text before any request is sent.
    #[error("'{op}' not supported between instances of '{left}' and '{right}'")]
    UnorderableTypes {
        op: &'static str,
        left: &'static str,
        right: &'static str,
    },
    /// Python's azure_ai Messages `get_complete_url` raises this bare `ValueError` when neither the
    /// call nor `AZURE_API_BASE` names a base.
    #[error(
        "Missing Azure API Base - Please set `api_base` or `AZURE_API_BASE` environment variable. Expected format: https://<resource-name>.services.ai.azure.com/anthropic"
    )]
    MissingAzureApiBase,
    /// Python's `BaseAWSLLM.validate_aws_region_name` refusal of a Mantle region.
    #[error(
        "Invalid AWS region format: '{}'. Region names must contain only lowercase letters, digits, and hyphens.",
        region.escape_debug()
    )]
    InvalidMantleRegion {
        region: String,
        check: MantleRegionCheck,
    },
    /// Python's `BaseAWSLLM._validate_aws_region_name` refusal of a Claude Platform region, raised
    /// as a bare `ValueError` while the call is built.
    #[error(
        "Invalid AWS region format: '{}'. Region names must contain only lowercase letters, digits, and hyphens.",
        region.escape_debug()
    )]
    InvalidAwsRegion { region: String },
    /// A Mantle reply whose `usage` is present but is not an object of token counts, which litellm
    /// cannot bill.
    #[error("Bedrock Mantle returned a `usage` litellm cannot bill: {reason}")]
    UnbillableUsage { reason: String },
    #[error(
        "Missing API Base - A call is being made to LLM Provider but no api base is set either in the environment variables ({{LLM_PROVIDER}}_API_KEY) or via params"
    )]
    MissingApiBase,
    #[error("the host call raised an exception")]
    HostCall,
    #[error("{0} is not handled by the rust path")]
    Unhandled(&'static str),
    #[error("invalid {subject} on line {line}")]
    InvalidLine {
        subject: &'static str,
        line: usize,
        #[source]
        cause: Source,
    },
    #[error(
        "Bedrock does not support Anthropic's server-side web search tool (tool type '{tool_type}', model '{model}'). To use web search with this model, enable LiteLLM's web search interception so the proxy executes the search instead: https://docs.litellm.ai/docs/integrations/websearch_interception. Alternatively, remove the web_search tool from the request."
    )]
    UnsupportedBedrockWebSearchTool { tool_type: String, model: String },
    #[error("{operation} failed: {detail}")]
    RemoteFailure {
        operation: &'static str,
        detail: serde_json::Value,
    },
}

/// Where Python validates a Mantle region: `get_llm_provider` wraps a refusal while resolving the
/// `bedrock_mantle/` provider into its `BadRequestError`, later checks raise the bare `ValueError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MantleRegionCheck {
    ProviderResolution,
    Request,
}

impl ErrorDetail {
    pub fn invalid(
        subject: &'static str,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Invalid {
            subject,
            cause: Source::new(cause),
        }
    }

    pub fn failed(
        operation: &'static str,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Failed {
            operation,
            cause: Source::new(cause),
        }
    }

    pub fn invalid_line(
        subject: &'static str,
        line: usize,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::InvalidLine {
            subject,
            line,
            cause: Source::new(cause),
        }
    }
}
