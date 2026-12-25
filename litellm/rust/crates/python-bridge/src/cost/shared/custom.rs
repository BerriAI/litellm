//! The prices a caller or a row states outright: `custom_cost_per_token`, `custom_cost_per_second` and a row's
//! per-second rate, and the Azure Prompt Shield price a guardrail is configured with

use litellm_cost::provider_tool_fees::ProviderToolFee;
use litellm_cost::{CallLength, FlatAmounts, FlatCounts, LengthRates};
use litellm_host_python::from_py_argument;
use pyo3::prelude::*;
use pyo3::types::PyMapping;

/// The input and output cost of a call at the caller's `custom_cost_per_token`, else at its
/// `custom_cost_per_second`. `None` when the caller passed neither. `prompt_tokens` includes the cache tokens
#[pyfunction]
#[pyo3(signature = (
    prompt_tokens=0.0,
    completion_tokens=0.0,
    response_time_ms=Some(0.0),
    cached_tokens=0.0,
    cache_creation_tokens=0.0,
    custom_cost_per_token=None,
    custom_cost_per_second=None,
))]
pub(crate) fn cost_per_token_custom_pricing_helper(
    prompt_tokens: f64,
    completion_tokens: f64,
    response_time_ms: Option<f64>,
    cached_tokens: f64,
    cache_creation_tokens: f64,
    custom_cost_per_token: Option<Bound<'_, PyMapping>>,
    custom_cost_per_second: Option<f64>,
) -> PyResult<Option<(f64, f64)>> {
    let Some(rates) = custom_cost_per_token else {
        return Ok(custom_cost_per_second.map(|rate| {
            (
                0.0,
                litellm_cost::custom_second_cost(rate, response_time_ms),
            )
        }));
    };
    let rates = FlatAmounts {
        input: rates.get_item("input_cost_per_token")?.extract()?,
        output: rates.get_item("output_cost_per_token")?.extract()?,
        cache_read: written(&rates, "cache_read_input_token_cost")?,
        cache_write: written(&rates, "cache_creation_input_token_cost")?,
    };
    let counts = FlatCounts {
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        cache_creation_tokens,
    };
    Ok(Some(litellm_cost::flat_token_cost(&rates, counts)))
}

fn written(rates: &Bound<'_, PyMapping>, key: &str) -> PyResult<Option<f64>> {
    match rates.contains(key)? {
        true => rates.get_item(key)?.extract().map(Some),
        false => Ok(None),
    }
}

/// The input and output cost of a call on a row that bills by the second and lists no token price. `None` where the
/// row is priced another way
#[pyfunction]
#[pyo3(signature = (model_info, response_time_ms, audio_seconds=0.0, bills_audio_seconds=false))]
pub(crate) fn per_second_pricing_cost_from_info(
    model_info: &Bound<'_, PyAny>,
    response_time_ms: Option<f64>,
    audio_seconds: f64,
    bills_audio_seconds: bool,
) -> PyResult<Option<(f64, f64)>> {
    let field = |key: &str| model_info.call_method1("get", (key,));
    let rates = LengthRates {
        input_cost_per_token: field("input_cost_per_token")?.extract()?,
        output_cost_per_token: field("output_cost_per_token")?.extract()?,
        tiered: !field("tiered_pricing")?.is_none(),
        mode: field("mode")?.extract()?,
        cost_per_second: field("cost_per_second")?.extract()?,
        input_cost_per_second: field("input_cost_per_second")?.extract()?,
        output_cost_per_second: field("output_cost_per_second")?.extract()?,
    };
    let length = CallLength {
        response_time_ms,
        audio_seconds,
        bills_audio_seconds,
    };
    Ok(litellm_cost::length_cost(&rates, length).map(|cost| (cost, 0.0)))
}

/// What an Azure Prompt Shield call costs: `0.0` on the free tier, its text records at the configured price per
/// 1,000 otherwise, and `None` when no price is configured
#[pyfunction]
pub(crate) fn azure_prompt_shield_cost(
    text_records: f64,
    cost_tier: Option<&str>,
    price_per_1000_text_records: Option<f64>,
) -> Option<f64> {
    litellm_cost::guardrail::prompt_shield_cost(
        text_records,
        cost_tier == Some("free"),
        price_per_1000_text_records,
    )
}

/// What a provider charges for a tool it ran beside the tokens. `fee` names the fee and carries the counts the host
/// read off the usage and the rates it read off the row
#[pyfunction]
pub(crate) fn provider_tool_fee(fee: &Bound<'_, PyAny>) -> PyResult<f64> {
    let fee: ProviderToolFee = from_py_argument(fee)?;
    Ok(fee.cost())
}
