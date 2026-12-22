use std::time::Duration;

use bytes::Bytes;
use litellm_host::call::CallOutput;
use litellm_llms::prompt_cache::{CacheLimits, Policy};
use litellm_llms::{
    ErrorDetail,
    base_llm::messages::context::{
        DeploymentThinking, MessagesModelCapabilities, MessagesShapeOptions,
    },
};
use litellm_llms_types::{
    formats::messages::{MessagesRequest, MessagesResponse},
    headers::ProviderSpecificHeaders,
};
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::Error;

pub struct MessagesCall {
    pub body: MessagesRequest,
    pub api_key: Option<String>,
    pub api_base: Option<String>,
    pub custom_llm_provider: Option<String>,
    pub litellm_params: LitellmParams,
    pub extra_headers: Option<Map<String, Value>>,
    pub provider_specific_header: Option<ProviderSpecificHeaders>,
    pub timeout: Option<Duration>,
    pub shaping: MessagesShaping,
}

pub fn messages_body(body: Map<String, Value>) -> Result<MessagesRequest, Error> {
    serde_json::from_value(Value::Object(body)).map_err(invalid_request)
}

/// The caller's litellm params, projected by a host from the keys [`LitellmParams::fields`]
/// names. A key present with a value of the wrong type is a request error, as it is for
/// Python's `GenericLiteLLMParams(**kwargs)`.
pub fn litellm_params(fields: Map<String, Value>) -> Result<LitellmParams, Error> {
    serde_json::from_value(Value::Object(fields))
        .map_err(|err| Error::invalid_request(ErrorDetail::invalid("litellm params", err)))
}

pub(super) fn invalid_request(err: serde_json::Error) -> Error {
    Error::invalid_request(ErrorDetail::invalid("Anthropic messages request", err))
}

pub type MessagesCallResponse =
    CallOutput<MessagesBody, super::route::MessagesStreamHead, Bytes, Error>;

// Python's `transform_anthropic_messages_response` returns any JSON object the provider sends
// with a 200, message or not, so one that is not a message passes through as sent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessagesBody {
    Message(Box<MessagesResponse>),
    Unchecked(Map<String, Value>),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MessagesShaping {
    #[serde(default)]
    pub capabilities: MessagesModelCapabilities,
    #[serde(default)]
    pub vertex: VertexShaping,
    /// The prompt cache breakpoints the route places on the normalized request. The Python host
    /// places its own before the call, so it projects none.
    #[serde(skip)]
    pub cache_policy: Policy,
    /// What the deployment's model allows those breakpoints, from its cost map entry.
    #[serde(skip)]
    pub cache_limits: CacheLimits,
    #[serde(flatten)]
    pub settings: MessagesSettings,
}

/// What a Python host knows of a Claude on Vertex AI call that the login and URL depend on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VertexShaping {
    /// The model map's `supported_regions`, which Python's `VertexBase.get_vertex_region`
    /// routes the call by.
    #[serde(default)]
    pub supported_regions: Vec<String>,
}

/// A deployment that serves `/v1/messages` itself, as its `model_info` declares it. The call goes
/// there untranslated instead of to its provider's own Messages config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeploymentPassthrough {
    #[serde(default)]
    pub cache_control_ttl: bool,
    #[serde(default)]
    pub thinking: DeploymentThinking,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MessagesSettings {
    #[serde(default)]
    pub deployment_passthrough: Option<DeploymentPassthrough>,
    #[serde(default)]
    pub drop_params: bool,
    #[serde(default)]
    pub reasoning_auto_summary: bool,
    #[serde(default)]
    pub additional_drop_params: Vec<String>,
    #[serde(default)]
    pub request_timeout: Option<f64>,
    #[serde(default)]
    pub mock_response: Option<Map<String, Value>>,
    #[serde(default)]
    pub whole_sse_frames: bool,
    #[serde(default)]
    pub joined_reads: bool,
    #[serde(default)]
    pub presanitized: bool,
    #[serde(default)]
    pub drops_unsupported_params: bool,
    #[serde(default)]
    pub global_drop_params: bool,
    #[serde(default)]
    pub proxy_serves_safeguards: bool,
    #[serde(default)]
    pub intercepted: bool,
    #[serde(default)]
    pub mcp_gateway: bool,
    #[serde(default)]
    pub ascii_response_headers: bool,
    #[serde(default)]
    pub unencodable_request_header: Option<Vec<u8>>,
    /// Python's HTTP client encodes every header value it sends as ASCII, so a value it cannot
    /// encode fails the call before the send.
    #[serde(default)]
    pub ascii_request_headers: bool,
    /// The module-level key Python's config for this provider reads after the call's own, such
    /// as `litellm.api_key or litellm.azure_key` for `azure_ai`. A host projects it, never Python's
    /// settings dict.
    #[serde(skip)]
    pub module_api_key: Option<SecretValue>,
    #[serde(default)]
    pub base_model: Option<String>,
    /// The deployment's `model_info.deferred_tools`, as its operator wrote it.
    #[serde(default)]
    pub deferred_tools: Option<Value>,
    #[serde(default)]
    pub detached_drain_timeout: Option<f64>,
    #[serde(default)]
    pub detached_drain_limit: Option<usize>,
    /// Python's async client retries a request whose connection failed to open, once.
    #[serde(default)]
    pub connect_retry: bool,
    /// The deployment facts the route prices the call with. Absent when the host prices the call itself
    #[serde(default)]
    pub pricing: Option<crate::pricing::PricingIdentity>,
    /// Each streamed usage event carries its cost as `usage.cost`
    #[serde(default)]
    pub inject_stream_cost: bool,
}

impl MessagesSettings {
    pub fn shape_options(&self) -> MessagesShapeOptions {
        MessagesShapeOptions {
            reasoning_auto_summary: self.reasoning_auto_summary,
            presanitized: self.presanitized,
            drops_unsupported_params: self.drops_unsupported_params,
        }
    }

    /// Python's Bedrock Messages relay keeps reading the provider stream after its client leaves,
    /// for at most this long and in at most this many calls at once. A limit of 0 disables
    /// detached draining so the host aborts the upstream immediately on disconnect without
    /// waiting for the next chunk.
    pub fn detached_drain(&self) -> Option<litellm_host::protocol::DetachedDrain> {
        let limit = self.detached_drain_limit.filter(|&limit| limit > 0)?;
        Some(litellm_host::protocol::DetachedDrain {
            timeout: Duration::try_from_secs_f64(self.detached_drain_timeout?).ok()?,
            limit,
        })
    }

    pub fn request_timeout(&self) -> Option<Duration> {
        self.request_timeout
            .and_then(|secs| Duration::try_from_secs_f64(secs).ok())
            .filter(|timeout| !timeout.is_zero())
    }
}

#[cfg(test)]
mod tests {
    use litellm_llms::base_llm::messages::context::SupportedEffortTiers;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    #[rstest]
    #[case::nothing_projected(json!({}), MessagesShaping::default())]
    #[case::only_drop_params(
        json!({"drop_params": true}),
        MessagesShaping {
            settings: MessagesSettings { drop_params: true, ..MessagesSettings::default() },
            ..MessagesShaping::default()
        },
    )]
    #[case::only_reasoning_auto_summary(
        json!({"reasoning_auto_summary": true}),
        MessagesShaping {
            settings: MessagesSettings { reasoning_auto_summary: true, ..MessagesSettings::default() },
            ..MessagesShaping::default()
        },
    )]
    #[case::only_additional_drop_params(
        json!({"additional_drop_params": ["tools[*].input_examples"]}),
        MessagesShaping {
            settings: MessagesSettings {
                additional_drop_params: vec!["tools[*].input_examples".to_string()],
                ..MessagesSettings::default()
            },
            ..MessagesShaping::default()
        },
    )]
    #[case::partial_capabilities(
        json!({"capabilities": {"supports_reasoning": true}}),
        MessagesShaping {
            capabilities: MessagesModelCapabilities {
                supports_reasoning: true,
                ..MessagesModelCapabilities::default()
            },
            ..MessagesShaping::default()
        },
    )]
    #[case::everything_the_python_host_projects(
        json!({
            "capabilities": {
                "supports_reasoning": true,
                "known_non_reasoning": true,
                "supports_adaptive_thinking": true,
                "thinking_always_on": false,
                "thinking_on_by_default": true,
                "supports_legacy_thinking": false,
                "supports_output_config": true,
                "supports_sampling_params": false,
                "supports_speed": true,
                "effort_tiers": {"minimal": false, "low": true, "medium": true, "high": true, "xhigh": true, "max": false}
            },
            "drop_params": true,
            "reasoning_auto_summary": true,
            "additional_drop_params": ["metadata.user_id", "thinking"],
            "request_timeout": 1800.0,
            "drops_unsupported_params": true
        }),
        MessagesShaping {
            vertex: VertexShaping::default(),
            cache_policy: Default::default(),
            cache_limits: Default::default(),
            settings: MessagesSettings {
                drop_params: true,
                reasoning_auto_summary: true,
                additional_drop_params: vec!["metadata.user_id".to_string(), "thinking".to_string()],
                request_timeout: Some(1800.0),
                drops_unsupported_params: true,
                ..MessagesSettings::default()
            },
            capabilities: MessagesModelCapabilities {
                supports_reasoning: true,
                known_non_reasoning: true,
                supports_adaptive_thinking: true,
                thinking_always_on: false,
                supports_between_tools_thinking: false,
                thinking_on_by_default: true,
                supports_legacy_thinking: false,
                supports_output_config: true,
                supports_sampling_params: false,
                supports_speed: true,
                supports_mid_conversation_system: false,
                supports_per_turn_effort: false,
                supports_server_side_fallback: false,
                bedrock: Default::default(),
                effort_tiers: SupportedEffortTiers {
                    minimal: false,
                    low: true,
                    medium: true,
                    high: true,
                    xhigh: true,
                    max: false,
                },
            },
        },
    )]
    fn shaping_deserializes_with_defaults_for_absent_fields(
        #[case] projected: Value,
        #[case] expected: MessagesShaping,
    ) {
        let shaping: MessagesShaping = serde_json::from_value(projected).unwrap();
        assert_eq!(shaping, expected);
        let serialized = serde_json::to_value(&shaping).unwrap();
        assert_eq!(
            serialized["drop_params"],
            json!(expected.settings.drop_params)
        );
        assert_eq!(
            serialized["reasoning_auto_summary"],
            json!(expected.settings.reasoning_auto_summary)
        );
        assert_eq!(
            serialized["drops_unsupported_params"],
            json!(expected.settings.drops_unsupported_params)
        );
        assert_eq!(
            serialized["additional_drop_params"],
            json!(expected.settings.additional_drop_params)
        );
        assert_eq!(
            serialized["capabilities"],
            serde_json::to_value(expected.capabilities).unwrap()
        );
    }

    #[rstest]
    #[case::disabled_when_limit_zero(Some(600.0), Some(0), None)]
    #[case::disabled_when_limit_unset(Some(600.0), None, None)]
    #[case::disabled_when_timeout_unset(None, Some(100), None)]
    #[case::enabled_with_positive_limit(
        Some(600.0),
        Some(100),
        Some(litellm_host::protocol::DetachedDrain {
            timeout: Duration::from_secs(600),
            limit: 100,
        })
    )]
    fn detached_drain_disables_when_limit_is_zero(
        #[case] timeout: Option<f64>,
        #[case] limit: Option<usize>,
        #[case] expected: Option<litellm_host::protocol::DetachedDrain>,
    ) {
        let settings = MessagesSettings {
            detached_drain_timeout: timeout,
            detached_drain_limit: limit,
            ..MessagesSettings::default()
        };
        assert_eq!(settings.detached_drain(), expected);
    }
}
