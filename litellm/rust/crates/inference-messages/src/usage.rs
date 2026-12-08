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
/// ([`Unpriced::requested_by`]), so a caller that must know before the call reads the same rule. The route prices every
/// usage it reads today, so there is none, and a new deferral does not compile until it names its request
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
pub enum Unpriced {}

impl Unpriced {
    /// Whether `request` can get an answer this leaves unpriced
    pub fn requested_by(self, _request: &Map<String, Value>) -> bool {
        match self {}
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
pub(crate) fn searches(request: &Map<String, Value>) -> bool {
    request
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("type")?.as_str())
        .any(|kind| kind.starts_with("web_search_"))
}

/// The billed quantities of `usage`, or what in it Python prices outside the Rust token path
pub(crate) fn meter_usage(
    usage: &MessagesUsage,
    context: UsageContext,
) -> Result<Metered, Unpriced> {
    let iterations = usage.iterations.as_deref().filter(|its| !its.is_empty());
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

/// An `advisor_message` iteration that names the model that ran it, metered alone. Anthropic bills it at that model's
/// rates (<https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool#usage-and-billing>). It carries
/// no speed and no inference geo, which the usage reports for the call and not per iteration
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Advisor {
    /// Where the iteration sits in `usage.iterations`
    pub(crate) index: usize,
    pub(crate) model: String,
    pub(crate) usage: TokenUsage,
}

pub(crate) fn advisors(usage: &MessagesUsage) -> Vec<Advisor> {
    usage
        .iterations
        .iter()
        .flatten()
        .enumerate()
        .filter(|(_, it)| {
            it.iteration_type == Recognized::Known(UsageIterationType::AdvisorMessage)
        })
        .filter_map(|(index, it)| {
            let alone = MessagesUsage {
                iterations: Some(vec![it.clone()]),
                ..MessagesUsage::default()
            };
            Some(Advisor {
                index,
                model: it.model.clone().filter(|model| !model.is_empty())?,
                usage: meter_usage(&alone, UsageContext::default()).ok()?.usage,
            })
        })
        .collect()
}

/// `usage` without the iterations at `indices`
pub(crate) fn without_iterations(usage: &MessagesUsage, indices: &[usize]) -> MessagesUsage {
    MessagesUsage {
        iterations: usage.iterations.as_ref().map(|iterations| {
            iterations
                .iter()
                .enumerate()
                .filter(|(index, _)| !indices.contains(index))
                .map(|(_, it)| it.clone())
                .collect()
        }),
        ..usage.clone()
    }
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
