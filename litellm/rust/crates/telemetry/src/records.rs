//! What one request, one provider attempt and one UI action contribute to a report, before the
//! operator's groups strip what they do not allow.

use std::collections::BTreeSet;

/// A group of metrics turned on or off together. A group needs the one [`Self::requires`] names.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    strum::VariantArray,
    strum::EnumString,
    strum::IntoStaticStr,
)]
pub enum TelemetryGroup {
    #[strum(serialize = "heartbeat")]
    Heartbeat,
    #[strum(serialize = "request_success")]
    RequestSuccess,
    #[strum(serialize = "token_info")]
    TokenInfo,
    #[strum(serialize = "request_taxonomy")]
    RequestTaxonomy,
    #[strum(serialize = "event_details")]
    EventDetails,
    #[strum(serialize = "instance_configuration")]
    InstanceConfiguration,
    #[strum(serialize = "page_navigation")]
    PageNavigation,
}

impl TelemetryGroup {
    pub const fn requires(self) -> Option<Self> {
        match self {
            Self::Heartbeat => None,
            Self::RequestSuccess | Self::InstanceConfiguration | Self::PageNavigation => {
                Some(Self::Heartbeat)
            }
            Self::TokenInfo | Self::RequestTaxonomy => Some(Self::RequestSuccess),
            Self::EventDetails => Some(Self::RequestTaxonomy),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, strum::IntoStaticStr)]
pub enum StatusClass {
    #[default]
    #[strum(serialize = "none")]
    None,
    #[strum(serialize = "2xx")]
    Success,
    #[strum(serialize = "3xx")]
    Redirect,
    #[strum(serialize = "4xx")]
    ClientError,
    #[strum(serialize = "5xx")]
    ServerError,
    #[strum(serialize = "timeout")]
    Timeout,
    #[strum(serialize = "connection_error")]
    ConnectionError,
}

impl StatusClass {
    pub fn from_status_code(status: Option<u16>) -> Self {
        match status {
            Some(200..=299) => Self::Success,
            Some(300..=399) => Self::Redirect,
            Some(400..=499) => Self::ClientError,
            Some(500..=599) => Self::ServerError,
            _ => Self::None,
        }
    }
}

/// Ordered by wire spelling, which is the order a report lists them in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, strum::IntoStaticStr)]
pub enum BlockType {
    #[strum(serialize = "audio")]
    Audio,
    #[strum(serialize = "file")]
    File,
    #[strum(serialize = "image")]
    Image,
    #[strum(serialize = "other")]
    Other,
    #[strum(serialize = "text")]
    Text,
    #[strum(serialize = "thinking")]
    Thinking,
    #[strum(serialize = "tool_result")]
    ToolResult,
    #[strum(serialize = "tool_use")]
    ToolUse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::EnumString, strum::IntoStaticStr)]
pub enum UiAction {
    #[strum(serialize = "view")]
    View,
    #[strum(serialize = "click")]
    Click,
    #[strum(serialize = "submit")]
    Submit,
}

/// The header name every key outside [`ALLOWED_HEADER_KEYS`] is counted under.
pub const OTHER_HEADER_KEY: &str = "other";

/// The request header names a report may name. Values are never recorded.
pub const ALLOWED_HEADER_KEYS: [&str; 12] = [
    "anthropic-beta",
    "anthropic-version",
    "openai-beta",
    "openai-organization",
    "x-litellm-api-key",
    "x-litellm-disable-callbacks",
    "x-litellm-enable-message-redaction",
    "x-litellm-num-retries",
    "x-litellm-tags",
    "x-litellm-timeout",
    "x-stainless-lang",
    "x-stainless-package-version",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenCounts {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockCounts {
    pub total: u64,
    pub by_type: Vec<(BlockType, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceInfo {
    pub instance_id: String,
    pub litellm_version: String,
    pub groups: BTreeSet<TelemetryGroup>,
    pub config_keys: BTreeSet<String>,
}

/// One request the proxy answered, joined with the provider attempt that settled it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RequestRecord {
    pub endpoint: String,
    pub stream: bool,
    pub litellm_status: StatusClass,
    pub provider: Option<String>,
    pub deployment_hash: Option<String>,
    pub provider_status: StatusClass,
    pub litellm_cache_hit: bool,
    pub handled_by_rust: bool,
    pub provider_cache_hit: bool,
    pub provider_attempts: u64,
    pub tokens: TokenCounts,
    pub latency_to_headers_ms: Option<f64>,
    pub latency_to_first_byte_ms: Option<f64>,
    pub blocks: Option<BlockCounts>,
    pub header_keys: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttemptRecord {
    pub provider: String,
    pub provider_status: StatusClass,
    pub stream: bool,
    pub deployment_hash: Option<String>,
    pub latency_to_first_token_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UiEvent {
    pub page: String,
    pub action: UiAction,
    pub target: Option<String>,
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::ok(Some(200), StatusClass::Success)]
    #[case::redirect(Some(302), StatusClass::Redirect)]
    #[case::client(Some(429), StatusClass::ClientError)]
    #[case::server(Some(503), StatusClass::ServerError)]
    #[case::informational(Some(101), StatusClass::None)]
    #[case::out_of_range(Some(600), StatusClass::None)]
    #[case::missing(None, StatusClass::None)]
    fn a_status_code_falls_in_its_class(#[case] status: Option<u16>, #[case] class: StatusClass) {
        assert_eq!(StatusClass::from_status_code(status), class);
    }
}
