use litellm_env::{Lookup, ProcessEnvironment};
use litellm_llms_types::formats::messages::EffortLevel;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupportedEffortTiers {
    #[serde(default)]
    pub minimal: bool,
    #[serde(default)]
    pub low: bool,
    #[serde(default)]
    pub medium: bool,
    #[serde(default)]
    pub high: bool,
    #[serde(default)]
    pub xhigh: bool,
    #[serde(default)]
    pub max: bool,
}

const EFFORT_STRENGTH_ORDER: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

impl SupportedEffortTiers {
    pub fn any(self) -> bool {
        self.minimal || self.low || self.medium || self.high || self.xhigh || self.max
    }

    fn supports(self, level: &str) -> bool {
        match level {
            "minimal" => self.minimal,
            "low" => self.low,
            "medium" => self.medium,
            "high" => self.high,
            "xhigh" => self.xhigh,
            "max" => self.max,
            _ => false,
        }
    }

    pub fn nearest(self, requested: &'static str, rounding: EffortRounding) -> &'static str {
        let declared = || {
            EFFORT_STRENGTH_ORDER
                .into_iter()
                .enumerate()
                .filter(move |(_, level)| self.supports(level))
        };
        let Some(rank) = EFFORT_STRENGTH_ORDER
            .iter()
            .position(|level| *level == requested)
        else {
            return requested;
        };
        if self.supports(requested) {
            return requested;
        }
        let rounded = match rounding {
            EffortRounding::Up => declared()
                .find(|(strength, _)| *strength > rank)
                .or_else(|| declared().next_back()),
            EffortRounding::Down => declared()
                .rev()
                .find(|(strength, _)| *strength < rank)
                .or_else(|| declared().next()),
        };
        rounded.map_or(requested, |(_, level)| level)
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, strum::VariantArray,
)]
#[serde(rename_all = "lowercase")]
pub enum EffortRounding {
    #[default]
    Up,
    Down,
}

/// A deployment's own `model_info.reasoning_effort_levels`, with the rounding Python's
/// `deployment_reasoning_effort_rounding` resolves for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeploymentEffort {
    pub levels: SupportedEffortTiers,
    pub rounding: EffortRounding,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MessagesShapeOptions {
    pub reasoning_auto_summary: bool,
    pub presanitized: bool,
    pub drops_unsupported_params: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessagesModelCapabilities {
    #[serde(default)]
    pub supports_reasoning: bool,
    /// Mirrors Python's `is_known_non_reasoning_model`, which an unlisted model never is
    #[serde(default)]
    pub known_non_reasoning: bool,
    #[serde(default)]
    pub supports_adaptive_thinking: bool,
    #[serde(default)]
    pub thinking_always_on: bool,
    #[serde(default)]
    pub supports_between_tools_thinking: bool,
    #[serde(default)]
    pub thinking_on_by_default: bool,
    #[serde(default)]
    pub supports_legacy_thinking: bool,
    #[serde(default)]
    pub supports_output_config: bool,
    #[serde(default = "default_true")]
    pub supports_sampling_params: bool,
    #[serde(default)]
    pub supports_speed: bool,
    #[serde(default)]
    pub supports_mid_conversation_system: bool,
    #[serde(default)]
    pub supports_per_turn_effort: bool,
    #[serde(default)]
    pub effort_tiers: SupportedEffortTiers,
    #[serde(default)]
    pub bedrock: BedrockCapabilities,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BedrockCapabilities {
    /// Python's `is_adaptive_thinking_model(model, "bedrock")`, which the Invoke helpers read.
    #[serde(default)]
    pub supports_adaptive_thinking: bool,
    /// Python's `model_supports_effort_param(model, "bedrock")`, which the Invoke helpers read.
    #[serde(default)]
    pub supports_effort_param: bool,
    #[serde(default)]
    pub output_config_effort_ceiling: Option<EffortLevel>,
    #[serde(default)]
    pub supports_output_config: bool,
    #[serde(default)]
    pub supports_prompt_cache_ttl: bool,
    #[serde(default)]
    pub supports_tool_search: bool,
    #[serde(default)]
    pub supports_per_turn_control: bool,
    #[serde(default)]
    pub supports_thinking_token_count: bool,
    #[serde(default)]
    pub supports_per_turn_effort: bool,
    #[serde(default)]
    pub supports_server_side_fallback: bool,
    #[serde(default)]
    pub native_output: NativeOutputSupport,
    #[serde(default)]
    pub deployment_effort: Option<DeploymentEffort>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeOutputSupport {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub opt_in: bool,
    #[serde(default)]
    pub mapped: bool,
    #[serde(default)]
    pub replaces_unforceable_tool: bool,
}

impl NativeOutputSupport {
    pub fn is_opt_in(self) -> bool {
        !self.enabled && (self.opt_in || self.replaces_unforceable_tool)
    }

    pub fn retries(self) -> bool {
        self.enabled || self.is_opt_in()
    }
}

fn default_true() -> bool {
    true
}

impl Default for MessagesModelCapabilities {
    fn default() -> Self {
        Self {
            supports_reasoning: false,
            known_non_reasoning: false,
            supports_adaptive_thinking: false,
            thinking_always_on: false,
            supports_between_tools_thinking: false,
            thinking_on_by_default: false,
            supports_legacy_thinking: false,
            supports_output_config: false,
            supports_sampling_params: true,
            supports_speed: false,
            supports_mid_conversation_system: false,
            supports_per_turn_effort: false,
            effort_tiers: SupportedEffortTiers::default(),
            bedrock: BedrockCapabilities::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkingBudgets {
    pub minimal: u64,
    pub low: u64,
    pub medium: u64,
    pub high: u64,
    pub xhigh: u64,
    pub max: u64,
    pub bedrock_min: u64,
}

impl Default for ThinkingBudgets {
    fn default() -> Self {
        Self {
            minimal: 128,
            low: 1024,
            medium: 2048,
            high: 4096,
            xhigh: 8192,
            max: 16384,
            bedrock_min: 1024,
        }
    }
}

impl ThinkingBudgets {
    pub fn from_lookup(env: &impl Lookup) -> Self {
        let defaults = Self::default();
        let tier = |name: &str, default: u64| {
            env.get_parsed::<u64>(&format!("DEFAULT_REASONING_EFFORT_{name}_THINKING_BUDGET"))
                .unwrap_or(default)
        };
        Self {
            minimal: tier("MINIMAL", defaults.minimal),
            low: tier("LOW", defaults.low),
            medium: tier("MEDIUM", defaults.medium),
            high: tier("HIGH", defaults.high),
            xhigh: tier("XHIGH", defaults.xhigh),
            max: tier("MAX", defaults.max),
            bedrock_min: env
                .get_parsed::<u64>("BEDROCK_MIN_THINKING_BUDGET_TOKENS")
                .unwrap_or(defaults.bedrock_min),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThinkingContext {
    pub capabilities: MessagesModelCapabilities,
    pub budgets: ThinkingBudgets,
    /// `drop_params` as Python's thinking translation reads it.
    pub drop_params: bool,
    /// The provider accepts `display: "updates"` on thinking translated from the legacy shape
    /// (Python's `LEGACY_THINKING_DISPLAY_UPDATES_PROVIDERS`).
    pub keeps_display_updates: bool,
    /// Python's Mantle and Vertex AI routes log why they drop `thinking: {"type": "disabled"}` on
    /// a model that always thinks.
    pub warns_dropped_disabled_thinking: bool,
    pub keeps_clear_thinking_edits: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MessagesTransformContext {
    pub thinking: ThinkingContext,
    pub drop_params: bool,
    pub drops_unsupported_params: bool,
    pub global_drop_params: bool,
    pub claude_base_model: bool,
    pub keeps_unsigned_thinking: bool,
    pub caller_final_turn_opens_with_thinking: bool,
    pub caller_final_turn_opens_with_unsigned_thinking: bool,
    pub final_http_error_retry: bool,
    pub thinking_stripped_by_an_earlier_retry: bool,
}
impl MessagesTransformContext {
    pub fn new(capabilities: MessagesModelCapabilities, drop_params: bool) -> Self {
        Self::with_lookup(capabilities, drop_params, &ProcessEnvironment)
    }

    pub fn with_lookup(
        capabilities: MessagesModelCapabilities,
        drop_params: bool,
        env: &impl Lookup,
    ) -> Self {
        Self {
            thinking: ThinkingContext {
                capabilities,
                budgets: ThinkingBudgets::from_lookup(env),
                drop_params,
                keeps_display_updates: false,
                warns_dropped_disabled_thinking: false,
                keeps_clear_thinking_edits: false,
            },
            drop_params,
            drops_unsupported_params: false,
            global_drop_params: false,
            claude_base_model: false,
            keeps_unsigned_thinking: false,
            caller_final_turn_opens_with_thinking: false,
            caller_final_turn_opens_with_unsigned_thinking: false,
            final_http_error_retry: false,
            thinking_stripped_by_an_earlier_retry: false,
        }
    }

    /// The same context for a route that warns when it drops a disabled `thinking`.
    #[must_use]
    pub fn warning_dropped_disabled_thinking(&self) -> Self {
        Self {
            thinking: ThinkingContext {
                warns_dropped_disabled_thinking: true,
                ..self.thinking
            },
            ..*self
        }
    }

    #[must_use]
    pub fn keeping_clear_thinking_edits(&self) -> Self {
        Self {
            thinking: ThinkingContext {
                keeps_clear_thinking_edits: true,
                ..self.thinking
            },
            ..*self
        }
    }

    /// The same context for a provider in Python's `LEGACY_THINKING_DISPLAY_UPDATES_PROVIDERS`.
    #[must_use]
    pub fn keeping_display_updates(&self) -> Self {
        Self {
            thinking: ThinkingContext {
                keeps_display_updates: true,
                ..self.thinking
            },
            ..*self
        }
    }
}
