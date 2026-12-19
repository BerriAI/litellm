//! Anthropic Messages usage read into the quantities the pricing core bills. A port of Python's
//! `AnthropicConfig.calculate_usage` (`llms/anthropic/chat/transformation.py`) followed by `billed_usage` and
//! `priced_usage` (`litellm_core_utils/llm_cost_calc`), the two steps every `/v1/messages` call priced in Python went
//! through, so one reader serves message bodies and streams alike

use litellm_cost::call::{InferenceGeo, Speed};
use litellm_cost::query::{CacheReads, CacheWrites, Modalities, TokenUsage, WebSearchUse};
use litellm_llms_types::formats::messages::{
    CacheCreationUsage, MessagesUsage, Speed as WireSpeed, UsageIteration, UsageIterationType,
};
use litellm_llms_types::recognized::Recognized;
use serde_json::{Map, Value};

/// A call's billed quantities and the service tier the provider says it served
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Metered {
    pub(crate) usage: TokenUsage,
    pub(crate) served_tier: Option<String>,
}

/// What a caller of [`meter_usage`] knows besides the usage object
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UsageContext {
    /// The request asked for `speed: fast`, which Python falls back to when the usage names no speed
    pub(crate) requested_fast: bool,
}

/// What Python prices outside the Rust token path, so a call whose answer uses it is left `Deferred`. Each variant
/// names both the answer that leaves a call unpriced ([`meter_usage`]) and the request that can get such an answer
/// ([`Unpriced::requested_by`]), so a caller that must know before the call reads the same rule. A new deferral does
/// not compile until it names its request
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
pub enum Unpriced {
    /// An advisor sub-inference, which Anthropic bills at the rates of the model its iteration names
    /// (<https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool#usage-and-billing>), so one row
    /// cannot price the call
    #[strum(serialize = "advisor")]
    Advisor,
    /// A server-side fallback chain, whose attempts Anthropic bills each at the rates of the model that ran it
    /// (<https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#how-refusals-are-billed>), so one
    /// row cannot price the call
    #[strum(serialize = "fallbacks")]
    FallbackChain,
}

impl Unpriced {
    /// Whether `request` can get an answer this leaves unpriced
    pub fn requested_by(self, request: &Map<String, Value>) -> bool {
        match self {
            Self::Advisor => offers_tool(request, "advisor_"),
            Self::FallbackChain => request.contains_key("fallbacks"),
        }
    }
}

/// The first of [`Unpriced`] that `request` can get an answer priced by, before it is sent
pub fn detect_unpriced(request: &Map<String, Value>) -> Option<Unpriced> {
    <Unpriced as strum::VariantArray>::VARIANTS
        .iter()
        .copied()
        .find(|unpriced| unpriced.requested_by(request))
}

/// Whether `request` offers the web search server tool, whose searches bill at the row's search price. Any
/// `web_search_*` version counts, so one newer than the wire types does too
pub fn searches(request: &Map<String, Value>) -> bool {
    offers_tool(request, "web_search_")
}

/// Whether `request` offers a server tool whose versioned type starts with `family`
fn offers_tool(request: &Map<String, Value>, family: &str) -> bool {
    request
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("type")?.as_str())
        .any(|kind| kind.starts_with(family))
}

/// The billed quantities of `usage`, or what in it Python prices outside the Rust token path
pub(crate) fn meter_usage(
    usage: &MessagesUsage,
    context: UsageContext,
) -> Result<Metered, Unpriced> {
    let iterations = usage.iterations.as_deref().filter(|its| !its.is_empty());
    let has = |kind: UsageIterationType| {
        iterations
            .into_iter()
            .flatten()
            .any(|it| it.iteration_type == Recognized::Known(kind.clone()))
    };
    if has(UsageIterationType::AdvisorMessage) {
        return Err(Unpriced::Advisor);
    }
    if has(UsageIterationType::FallbackMessage) {
        return Err(Unpriced::FallbackChain);
    }
    let counts = match iterations {
        Some(iterations) => Counts::from_iterations(iterations),
        None => Counts::of(usage),
    };
    let reported_thinking = iterations
        .and_then(iteration_thinking_tokens)
        .or_else(|| thinking_tokens(usage));
    let web_search = usage
        .server_tool_use
        .as_ref()
        .and_then(|used| used.web_search_requests)
        .map(|requests| WebSearchUse {
            requests,
            context: None,
        });
    let reasoning = reported_thinking.map_or(0, |thinking| thinking.min(counts.output));
    let writes = cache_writes(
        counts.cache_creation,
        cache_creation_details(usage, iterations),
    );
    let speed = match usage.speed {
        Some(served) => served == WireSpeed::Fast,
        None => context.requested_fast,
    };
    Ok(Metered {
        usage: TokenUsage {
            prompt_tokens: counts.input + counts.cache_creation + counts.cache_read,
            input: Modalities {
                text: counts.input,
                ..Modalities::default()
            },
            cache_read: CacheReads {
                text: counts.cache_read,
                ..CacheReads::default()
            },
            cache_write: writes,
            output: Modalities {
                text: counts.output - reasoning,
                ..Modalities::default()
            },
            reasoning,
            web_search,
            speed: speed.then_some(Speed::Fast),
            inference_geo: usage.inference_geo.as_deref().map(InferenceGeo::new),
            ..TokenUsage::default()
        },
        served_tier: usage.service_tier.clone(),
    })
}

/// The token counts `calculate_usage` reads: the usage's own, or the sums over its iterations when it has any
struct Counts {
    input: u64,
    output: u64,
    cache_creation: u64,
    cache_read: u64,
}

impl Counts {
    fn of(usage: &MessagesUsage) -> Self {
        Self {
            input: usage.input_tokens.unwrap_or(0),
            output: usage.output_tokens.unwrap_or(0),
            cache_creation: usage.cache_creation_input_tokens.unwrap_or(0),
            cache_read: usage.cache_read_input_tokens.unwrap_or(0),
        }
    }

    fn from_iterations(iterations: &[UsageIteration]) -> Self {
        let sum = |count: fn(&UsageIteration) -> Option<u64>| {
            iterations.iter().map(|it| count(it).unwrap_or(0)).sum()
        };
        Self {
            input: sum(|it| it.input_tokens),
            output: sum(|it| it.output_tokens),
            cache_creation: sum(|it| it.cache_creation_input_tokens),
            cache_read: sum(|it| it.cache_read_input_tokens),
        }
    }
}

/// `_resolve_cache_creation_token_details`: the 5m and 1h write counts summed over the iterations that report them,
/// with writes no iteration attributes counted as 5m, or the usage's own `cache_creation`
fn cache_creation_details(
    usage: &MessagesUsage,
    iterations: Option<&[UsageIteration]>,
) -> Option<(u64, u64)> {
    let aggregated = iterations.and_then(|iterations| {
        let detailed: Vec<&CacheCreationUsage> = iterations
            .iter()
            .filter_map(|it| it.cache_creation.as_ref())
            .collect();
        if detailed.is_empty() {
            return None;
        }
        let five_minutes: u64 = detailed
            .iter()
            .map(|it| it.ephemeral_5m_input_tokens.unwrap_or(0))
            .sum();
        let one_hour: u64 = detailed
            .iter()
            .map(|it| it.ephemeral_1h_input_tokens.unwrap_or(0))
            .sum();
        let total: u64 = iterations
            .iter()
            .map(|it| it.cache_creation_input_tokens.unwrap_or(0))
            .sum();
        let undetailed = total.saturating_sub(five_minutes + one_hour);
        Some((five_minutes + undetailed, one_hour))
    });
    aggregated.or_else(|| {
        usage.cache_creation.as_ref().map(|written| {
            (
                written.ephemeral_5m_input_tokens.unwrap_or(0),
                written.ephemeral_1h_input_tokens.unwrap_or(0),
            )
        })
    })
}

/// `billed_usage`: 1h writes bill at the 1h rate, and the 5m writes and every write no lifetime covers at the base rate
fn cache_writes(total: u64, details: Option<(u64, u64)>) -> CacheWrites {
    let (five_minutes, one_hour) = details.unwrap_or((0, 0));
    let unattributed = total.saturating_sub(five_minutes + one_hour);
    CacheWrites {
        default: unattributed + five_minutes,
        one_hour,
        twelve_hours: 0,
    }
}

fn thinking_tokens(usage: &MessagesUsage) -> Option<u64> {
    usage.output_tokens_details.as_ref()?.thinking_tokens
}

/// `_sum_iteration_thinking_tokens`: the sum when every iteration reports its thinking tokens
fn iteration_thinking_tokens(iterations: &[UsageIteration]) -> Option<u64> {
    iterations
        .iter()
        .map(|it| {
            it.extra
                .get("output_tokens_details")?
                .get("thinking_tokens")?
                .as_u64()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::MessagesUsage;
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn usage(value: serde_json::Value) -> MessagesUsage {
        serde_json::from_value(value).unwrap()
    }

    #[rstest]
    #[case::reported_thinking_counts_bill_as_reasoning(Some(30), 30)]
    #[case::thinking_without_counts_bills_as_output(None, 0)]
    fn thinking_tokens_inside_the_output_bill_as_reasoning_only_when_reported(
        #[case] reported: Option<u64>,
        #[case] reasoning: u64,
    ) {
        let read = usage(json!({
            "input_tokens": 10,
            "output_tokens": 100,
            "output_tokens_details": reported.map(|tokens| json!({"thinking_tokens": tokens})),
        }));
        let billed = meter_usage(&read, UsageContext::default()).unwrap().usage;
        assert_eq!(
            (billed.reasoning, billed.output.text),
            (reasoning, 100 - reasoning)
        );
    }

    #[rstest]
    fn an_advisor_sub_inference_is_left_to_the_host_and_named_by_the_request_that_offers_it() {
        let read = usage(json!({
            "input_tokens": 300,
            "output_tokens": 70,
            "iterations": [
                {"type": "message", "input_tokens": 100, "output_tokens": 20},
                {"type": "advisor_message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 500},
                {"type": "message", "input_tokens": 200, "output_tokens": 50},
            ],
        }));
        let request = json!({"tools": [{"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-5-5"}]});
        assert_eq!(
            (
                meter_usage(&read, UsageContext::default()),
                detect_unpriced(request.as_object().unwrap()),
                detect_unpriced(&Map::new()),
            ),
            (Err(Unpriced::Advisor), Some(Unpriced::Advisor), None)
        );
    }

    #[rstest]
    fn a_fallback_chain_is_left_to_the_host_and_named_by_the_request_that_asks_for_one() {
        let read = usage(json!({
            "input_tokens": 412,
            "output_tokens": 264,
            "iterations": [
                {"type": "message", "model": "claude-fable-5", "input_tokens": 535, "output_tokens": 0},
                {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 412, "output_tokens": 264},
            ],
        }));
        let request = json!({"fallbacks": [{"model": "claude-opus-4-8"}]});
        assert_eq!(
            (
                meter_usage(&read, UsageContext::default()),
                detect_unpriced(request.as_object().unwrap()),
            ),
            (Err(Unpriced::FallbackChain), Some(Unpriced::FallbackChain))
        );
    }

    #[rstest]
    fn reported_thinking_beyond_the_output_is_capped_at_the_output() {
        let read =
            usage(json!({"output_tokens": 5, "output_tokens_details": {"thinking_tokens": 9}}));
        let billed = meter_usage(&read, UsageContext::default()).unwrap().usage;
        assert_eq!((billed.reasoning, billed.output.text), (5, 0));
    }

    #[rstest]
    #[case::served_fast(json!("fast"), false, true)]
    #[case::served_standard_overrides_a_fast_request(json!("standard"), true, false)]
    #[case::requested_fast_when_the_usage_is_silent(json!(null), true, true)]
    fn the_served_speed_wins_over_the_requested_one(
        #[case] served: serde_json::Value,
        #[case] requested_fast: bool,
        #[case] fast: bool,
    ) {
        let read = usage(json!({"input_tokens": 1, "output_tokens": 1, "speed": served}));
        let billed = meter_usage(&read, UsageContext { requested_fast })
            .unwrap()
            .usage;
        assert_eq!(billed.speed.is_some(), fast);
    }

    #[rstest]
    #[case::no_search(json!(null), None)]
    #[case::zero_searches(json!({"web_search_requests": 0}), Some(0))]
    #[case::one_search(json!({"web_search_requests": 1}), Some(1))]
    #[case::several_searches(json!({"web_search_requests": 3}), Some(3))]
    #[case::searches_without_a_count(json!({}), None)]
    fn reported_web_searches_reach_the_core(
        #[case] server_tool_use: serde_json::Value,
        #[case] expected: Option<u64>,
    ) {
        let read = usage(
            json!({"input_tokens": 1, "output_tokens": 1, "server_tool_use": server_tool_use}),
        );
        let billed = meter_usage(&read, UsageContext::default()).unwrap().usage;
        assert_eq!(billed.web_search.map(|used| used.requests), expected);
    }

    #[rstest]
    fn cache_writes_bill_undetailed_writes_at_the_base_rate() {
        let read = usage(json!({
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 600,
            "cache_creation": {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 200},
        }));
        let writes = meter_usage(&read, UsageContext::default())
            .unwrap()
            .usage
            .cache_write;
        assert_eq!(writes.default + writes.one_hour, 600);
        assert_eq!(writes.one_hour, 200);
    }
}
