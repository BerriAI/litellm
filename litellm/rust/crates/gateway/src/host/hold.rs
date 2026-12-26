//! What a Rust call holds against its caller's budgets before it runs, as the proxy's
//! `_estimate_hold` (`litellm/proxy/spend_tracking/budget_reservation.py`) estimates a
//! `/v1/messages` body, priced by `litellm_cost::estimate_cost_bound` as Python prices it.
//!
//! A model group is held at the rates `_set_model_group_info` widens over its deployments, beside
//! each deployment's billed prices (`deployment_pricing`) and each `tiered_pricing` table one of
//! them carries. They depend on the deployments and the cost map alone, so [`HoldPrices`] reads
//! each group once at boot. A name is read as the router serves it, through its
//! `model_group_alias` once.
//!
//! The output asked for is the body's `max_tokens`, and [`DEFAULT_MAX_OUTPUT_TOKENS`] beside it
//! when a deployment of the group drops it, through the body's `additional_drop_params` or else
//! its own. Every other output cap and output count is a body key `admit` sends to Python.
//!
//! The prompt is counted with the tokenizer `litellm.token_counter` selects for the name as
//! written: the Anthropic one for an `anthropic` cost map key that is not a `claude-3` model, and
//! `cl100k_base` for any other. It is counted as [`Countable`] counts it, without the `system`
//! block, which Python's count leaves out too. Where that count differs from Python's is a
//! decision made here:
//! - A block or tool the counter does not read is counted as the text of its JSON, where Python
//!   counts it in Python. The hold is near Python's, not equal to it
//! - `tool_choice` is not counted
//! - A name Python counts with a tokenizer it downloads (Cohere, DeepSeek, Llama), or a group an
//!   OpenAI or Azure deployment serves, whose name may pick another encoding, is not counted, so
//!   the hold reads the group's input window, the most it can be
//!
//! A Vertex deployment's billed prices leave out the regional endpoint uplift, since the region
//! its secrets name is not read at boot, so its hold can be lower than Python's by that uplift.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock},
};

use futures_util::future;
use litellm_cost::{
    adjust::{Discounts, Margins},
    bound::{
        Bound, BoundModel, BoundPolicy, BoundQuery, CostShape, DEFAULT_MAX_OUTPUT_TOKENS,
        FlatSource, GroupRates, RequestCaps,
    },
    estimate_cost_bound,
    money::UnitPrice,
    query::Candidate,
    row::{Provenance, RowRef, RowSource},
};
use litellm_gateway_inference::routing::Prompt;
use litellm_model_catalog::{Catalog, LoweredRow};
use litellm_router_core::{
    Deployment,
    registry::{DeploymentFilter, NameFilter, Registry},
};
use litellm_token_counter::TokenCounter;
use serde_json::{Map, Value};

use super::precall::merged_info;
use crate::prompt_estimate::{Countable, SystemBlock};

const MAX_TOKENS: &str = "max_tokens";
/// The key that names the parameters a body or a deployment drops.
const ADDITIONAL_DROP_PARAMS: &str = "additional_drop_params";
const OUTPUT_COUNTS: [&str; 2] = ["n", "best_of"];
/// Providers whose deployment may name an OpenAI model, which Python counts on that model's own
/// encoding.
const OPENAI_PROVIDERS: [&str; 2] = ["openai", "azure"];

/// The names `huggingface_tokenizer_kind` (`litellm/utils.py`) counts with a tokenizer it
/// downloads. Broader than Python's, which also checks `cohere_models` for `command-r` and a
/// pattern for `deepseek`, so such a name holds its input window rather than a count.
const DOWNLOADED_TOKENIZER_NAMES: [&str; 5] =
    ["command-r", "deepseek", "llama-2", "llama-3", "replicate"];

static CL100K: LazyLock<Option<TokenCounter>> =
    LazyLock::new(|| TokenCounter::from_tiktoken("cl100k_base").ok());

/// The tokenizer a prompt for a model group is counted with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tokenizer {
    Anthropic,
    Cl100k,
}

impl Tokenizer {
    fn counter(self) -> Option<&'static TokenCounter> {
        match self {
            Self::Anthropic => litellm_gateway_inference::anthropic_tokenizer(),
            Self::Cl100k => CL100K.as_ref(),
        }
    }
}

/// The rows a group's shapes read, each under its index.
struct PriceRows(Vec<LoweredRow>);

impl PriceRows {
    fn row_ref(index: usize) -> RowRef {
        RowRef {
            key: index.to_string().into(),
            provenance: Provenance::PerCall,
        }
    }
}

static NO_DISCOUNTS: LazyLock<Discounts> = LazyLock::new(Discounts::default);
static NO_MARGINS: LazyLock<Margins> = LazyLock::new(Margins::default);

impl RowSource for PriceRows {
    type Row = LoweredRow;

    fn resolve(&self, _candidate: &Candidate) -> Option<RowRef> {
        None
    }

    fn row(&self, at: &RowRef) -> Option<&LoweredRow> {
        self.0.get(at.key.parse::<usize>().ok()?)
    }

    fn discounts(&self) -> &Discounts {
        &NO_DISCOUNTS
    }

    /// No customer margin, which Python adds on top of the hold, so a hold can be lower than
    /// Python's by it.
    fn margins(&self) -> &Margins {
        &NO_MARGINS
    }
}

/// One model group as its hold reads it.
struct GroupPrices {
    /// The group's rates as `_set_model_group_info` widens them.
    rates: GroupRates,
    /// Each deployment's billed prices, then each `tiered_pricing` table.
    rows: PriceRows,
    /// How many of `rows` are deployments' prices, the rest being tier tables.
    deployment_row_count: usize,
    /// The `additional_drop_params` of each deployment that serves the group.
    dropped_params: Vec<HashSet<String>>,
    /// The most outputs a deployment asks for, `n` or `best_of` in its `litellm_params`.
    output_count: i64,
    /// What the prompt is counted with, `None` when it is not counted and the hold reads the
    /// group's input window.
    tokenizer: Option<Tokenizer>,
}

/// What one call holds: the most it can cost, what its prompt costs, and the tokens counted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hold {
    /// The most the call can cost, which is reserved.
    pub reservation_cost: f64,
    /// What the prompt costs, which a call cancelled after it went to its provider is settled at.
    pub input_cost: f64,
    /// The prompt tokens counted, `None` when the prompt was not counted.
    pub input_tokens: Option<i64>,
}

/// The hold prices of each model group, and the aliases that name them.
#[derive(Default)]
pub struct HoldPrices {
    groups: HashMap<String, GroupPrices>,
    aliases: HashMap<String, String>,
}

/// What one deployment tells of its group's hold.
struct DeploymentInfo {
    deployment: Arc<Deployment>,
    /// The deployment's model info merged over its cost map row.
    merged_info: Option<Map<String, Value>>,
}

impl HoldPrices {
    pub(crate) async fn read(catalog: &Catalog, registry: &Registry) -> Self {
        let deployments = registry.deployments(&DeploymentFilter::default());
        let infos =
            future::join_all(
                deployments
                    .into_iter()
                    .map(async |deployment| DeploymentInfo {
                        merged_info: merged_info(catalog, &deployment).await,
                        deployment,
                    }),
            )
            .await;
        let groups = infos.into_iter().fold(
            HashMap::<String, Vec<DeploymentInfo>>::new(),
            |mut groups, info| {
                groups
                    .entry(info.deployment.model_name.clone())
                    .or_default()
                    .push(info);
                groups
            },
        );
        let aliases = registry
            .names(&NameFilter {
                include_aliases: true,
            })
            .into_iter()
            .filter_map(|name| {
                let target = registry.alias_of(&name)?.to_owned();
                Some((name, target))
            })
            .collect();
        Self {
            groups: groups
                .into_iter()
                .map(|(group, infos)| {
                    let prices = group_prices(catalog, &group, &infos);
                    (group, prices)
                })
                .collect(),
            aliases,
        }
    }

    /// The hold of a call that names `model` with `body`, `None` when nothing prices it. It
    /// tokenizes the whole prompt, so it runs off the event loop.
    pub(crate) async fn hold(&self, model: &str, body: &Map<String, Value>) -> Option<Hold> {
        let group = self.aliases.get(model).map_or(model, String::as_str);
        let prices = self.groups.get(group)?;
        let counted_input = match prices.tokenizer.and_then(Tokenizer::counter) {
            Some(counter) => {
                let countable = Countable::of(&Prompt::Messages(body), SystemBlock::Excluded)?;
                tokio::task::spawn_blocking(move || countable.tokens_on(counter))
                    .await
                    .ok()
                    .flatten()
            }
            None => None,
        };
        let bound = prices.bound(body, counted_input);
        Some(Hold {
            reservation_cost: bound.max?,
            input_cost: bound.input_floor.unwrap_or(0.0),
            input_tokens: counted_input,
        })
    }
}

impl GroupPrices {
    fn bound(&self, body: &Map<String, Value>, counted_input: Option<i64>) -> Bound {
        let deployments: Vec<RowRef> = (0..self.deployment_row_count)
            .map(PriceRows::row_ref)
            .collect();
        let tiers = (self.deployment_row_count..self.rows.0.len()).map(PriceRows::row_ref);
        let shape = |tiers: Option<RowRef>| CostShape {
            flat: FlatSource::Group(self.rates),
            tiers,
            deployments: deployments.clone(),
        };
        let query = BoundQuery {
            models: vec![BoundModel {
                counted_input,
                requested_output: self.requested_output(body),
                output_multiplier: self.output_count,
                candidates: [shape(None)]
                    .into_iter()
                    .chain(tiers.map(|tier| shape(Some(tier))))
                    .collect(),
            }],
            request: RequestCaps::default(),
            policy: BoundPolicy::Legacy,
        };
        estimate_cost_bound(&self.rows, &query)
    }

    /// `_requested_output_tokens`: the body's `max_tokens`, and the default beside it when a
    /// deployment does not receive it.
    fn requested_output(&self, body: &Map<String, Value>) -> i64 {
        let max_tokens = body
            .get(MAX_TOKENS)
            .and_then(int)
            .filter(|tokens| *tokens >= 0);
        let caller_dropped = body.get(ADDITIONAL_DROP_PARAMS).map(field_names);
        let received = |dropped: &HashSet<String>| {
            !caller_dropped
                .as_ref()
                .unwrap_or(dropped)
                .contains(MAX_TOKENS)
        };
        let honored = max_tokens.is_some() && self.dropped_params.iter().all(received);
        max_tokens
            .into_iter()
            .chain((!honored).then_some(DEFAULT_MAX_OUTPUT_TOKENS))
            .max()
            .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
    }
}

/// `_to_int`: a whole number, a float cut to one, or the text of one.
fn int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .filter(|float| float.is_finite())
                .map(|float| float as i64)
        }),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

/// `_field_names`: the names a list of strings holds.
fn field_names(value: &Value) -> HashSet<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

/// A cost as `float()` reads it, `None` for a bool or what is not a number.
fn cost(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text
            .trim()
            .parse()
            .ok()
            .filter(|cost: &f64| cost.is_finite()),
        _ => None,
    }
}

/// A deployment's model info, its own `litellm_params` costs over it, as its cost map row under
/// its id holds them.
fn billed_info(deployment_info: &DeploymentInfo) -> Option<Map<String, Value>> {
    let mut info = deployment_info.merged_info.clone()?;
    info.extend(
        deployment_info
            .deployment
            .raw_params
            .iter()
            .filter(|(name, value)| name.contains("cost") && !value.is_null())
            .map(|(name, value)| (name.clone(), value.clone())),
    );
    Some(info)
}

/// `_cost_fields`: the costs a model info lists.
fn cost_fields(info: &Map<String, Value>) -> Map<String, Value> {
    info.iter()
        .filter(|(name, _)| name.contains("cost"))
        .filter_map(|(name, value)| Some((name.clone(), Value::from(cost(value)?))))
        .collect()
}

/// `_set_model_group_info`'s widening of `field`: the largest value any deployment sets.
fn widened(infos: &[Map<String, Value>], field: &str) -> Option<f64> {
    infos
        .iter()
        .filter_map(|info| info.get(field).and_then(cost))
        .reduce(f64::max)
}

fn group_prices(catalog: &Catalog, group: &str, deployments: &[DeploymentInfo]) -> GroupPrices {
    let infos: Vec<Map<String, Value>> = deployments.iter().filter_map(billed_info).collect();
    let tokens = |field: &str| widened(&infos, field).map(|tokens| tokens as i64);
    let rates = GroupRates {
        input: widened(&infos, "input_cost_per_token").and_then(UnitPrice::new),
        output: widened(&infos, "output_cost_per_token").and_then(UnitPrice::new),
        max_input_tokens: tokens("max_input_tokens"),
        max_output_tokens: tokens("max_output_tokens"),
    };
    let lowered = |fields: Map<String, Value>| LoweredRow::lower(Arc::new(fields), "");
    let deployment_rows: Vec<LoweredRow> = infos
        .iter()
        .map(cost_fields)
        .filter(|costs| !costs.is_empty())
        .map(lowered)
        .collect();
    let tier_rows = infos.iter().filter_map(|info| {
        let table = info.get("tiered_pricing")?;
        table.as_array().filter(|table| !table.is_empty())?;
        Some(lowered(Map::from_iter([(
            "tiered_pricing".to_owned(),
            table.clone(),
        )])))
    });
    let deployment_row_count = deployment_rows.len();
    GroupPrices {
        rates,
        rows: PriceRows(deployment_rows.into_iter().chain(tier_rows).collect()),
        deployment_row_count,
        dropped_params: deployments
            .iter()
            .map(|info| {
                info.deployment
                    .raw_params
                    .get(ADDITIONAL_DROP_PARAMS)
                    .map(field_names)
                    .unwrap_or_default()
            })
            .collect(),
        output_count: deployments
            .iter()
            .flat_map(|info| {
                OUTPUT_COUNTS
                    .iter()
                    .filter_map(|key| info.deployment.raw_params.get(*key).and_then(int))
            })
            .fold(1, i64::max),
        tokenizer: select_tokenizer(catalog, group, deployments),
    }
}

/// `_select_tokenizer_helper`: the tokenizer `litellm.token_counter` selects for `group` as written, `None` when Python
/// counts it with one the gateway does not have.
fn select_tokenizer(
    catalog: &Catalog,
    group: &str,
    deployments: &[DeploymentInfo],
) -> Option<Tokenizer> {
    let openai = deployments.iter().any(|info| {
        info.deployment
            .resolved_provider
            .as_deref()
            .or(info.deployment.params.custom_llm_provider.as_deref())
            .is_some_and(|provider| OPENAI_PROVIDERS.contains(&provider))
    });
    let lowered = group.to_lowercase();
    let downloaded = DOWNLOADED_TOKENIZER_NAMES
        .iter()
        .any(|name| lowered.contains(name));
    if openai || downloaded {
        return None;
    }
    let anthropic = catalog.lookup(group).is_some_and(|found| {
        found.matched_key == group
            && found
                .entry
                .fields()
                .get("litellm_provider")
                .and_then(Value::as_str)
                == Some("anthropic")
    });
    Some(if anthropic && !group.contains("claude-3") {
        Tokenizer::Anthropic
    } else {
        Tokenizer::Cl100k
    })
}

#[cfg(test)]
impl HoldPrices {
    /// The hold prices of the router `config` describes, over the bundled cost map.
    pub(crate) async fn of(config: &str) -> Self {
        let config = litellm_config::Config::from_yaml(config).unwrap();
        let router = crate::boot::router_without_host(&config);
        let catalog = Catalog::parse(litellm_model_catalog::BUNDLED_REGISTRY)
            .unwrap()
            .value;
        Self::read(&catalog, &router.registry()).await
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    const GROUP: &str = "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-sonnet-4-5\n";

    fn body(fields: Value) -> Map<String, Value> {
        let mut body = json!({
            "model": "claude",
            "messages": [{"role": "user", "content": "hello there"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        body.as_object().unwrap().clone()
    }

    #[rstest]
    #[case::the_cap_sent(json!({"max_tokens": 100}), 100)]
    #[case::the_default_when_none_is_sent(json!({}), DEFAULT_MAX_OUTPUT_TOKENS)]
    #[case::the_default_beside_a_cap_the_caller_drops(
        json!({"max_tokens": 100, "additional_drop_params": ["max_tokens"]}),
        DEFAULT_MAX_OUTPUT_TOKENS
    )]
    #[case::a_cap_above_the_default(json!({"max_tokens": 64000}), 64000)]
    #[case::a_negative_cap_is_none(json!({"max_tokens": -1}), DEFAULT_MAX_OUTPUT_TOKENS)]
    #[tokio::test]
    async fn the_output_asked_for(#[case] fields: Value, #[case] expected: i64) {
        let prices = HoldPrices::of(GROUP).await;
        let group = prices.groups.get("claude").unwrap();
        assert_eq!(group.requested_output(&body(fields)), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_deployment_that_drops_the_cap_holds_the_default() {
        let prices = HoldPrices::of(&format!(
            "{GROUP}      additional_drop_params: [max_tokens]\n"
        ))
        .await;
        let group = prices.groups.get("claude").unwrap();
        assert_eq!(
            group.requested_output(&body(json!({"max_tokens": 100}))),
            DEFAULT_MAX_OUTPUT_TOKENS
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_call_holds_its_prompt_and_its_output_at_the_group_rates() {
        let prices = HoldPrices::of(GROUP).await;
        let group = prices.groups.get("claude").unwrap();
        let (input, output) = (
            group.rates.input.unwrap().get(),
            group.rates.output.unwrap().get(),
        );
        let hold = prices
            .hold("claude", &body(json!({"max_tokens": 100})))
            .await
            .unwrap();
        let tokens = hold.input_tokens.unwrap();
        assert!(tokens > 0);
        assert!((hold.input_cost - tokens as f64 * input).abs() < 1e-12);
        assert!(
            (hold.reservation_cost - (tokens as f64 * input + 100.0 * output)).abs() < 1e-12,
            "{hold:?}"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_unknown_model_holds_nothing() {
        let prices = HoldPrices::of(GROUP).await;
        assert_eq!(prices.hold("other", &body(json!({}))).await, None);
    }

    #[rstest]
    #[case::an_anthropic_key("claude-sonnet-4-5", Some(Tokenizer::Anthropic))]
    #[case::a_claude_3_key("claude-3-haiku-20240307", Some(Tokenizer::Cl100k))]
    #[case::a_name_of_its_own("claude", Some(Tokenizer::Cl100k))]
    #[case::a_downloaded_tokenizer("llama-3-70b", None)]
    #[tokio::test]
    async fn the_tokenizer_follows_the_name_as_written(
        #[case] name: &str,
        #[case] expected: Option<Tokenizer>,
    ) {
        let prices = HoldPrices::of(&format!(
            "model_list:\n  - model_name: {name}\n    litellm_params:\n      model: anthropic/claude-sonnet-4-5\n"
        ))
        .await;
        assert_eq!(prices.groups.get(name).unwrap().tokenizer, expected);
    }
}
