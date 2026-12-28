use pyo3::prelude::*;
use pyo3::types::PyMapping;

use crate::model_cost::model_info;

/// The input and output cost of `duration` seconds at `row`'s per-second rates, or at the model's own when no row is
/// given. A missing provider reads the model as OpenAI's
#[pyfunction]
#[pyo3(signature = (model, custom_llm_provider, duration=0.0, row=None))]
pub(crate) fn cost_per_second(
    py: Python<'_>,
    model: &str,
    custom_llm_provider: Option<&str>,
    duration: f64,
    row: Option<Bound<'_, PyMapping>>,
) -> PyResult<(f64, f64)> {
    let row = match row {
        Some(row) => row.into_any(),
        None => {
            let provider = match custom_llm_provider {
                None | Some("") => "openai",
                Some(name) => name,
            };
            model_info(py, model, provider)?
        }
    };
    let output_rate = rate(&row, "output_cost_per_second")?.filter(|rate| *rate > 0.0);
    let input_rate = match output_rate {
        Some(_) => None,
        None => rate(&row, "input_cost_per_second")?,
    };
    let cost = litellm_cost::cost_per_second(input_rate, output_rate, duration);
    crate::logger::capture(py).scope(|| {
        tracing::debug!(
            "For model={model} - input_cost_per_second: {input_rate:?}; output_cost_per_second: {output_rate:?}; duration: {duration}"
        );
    });
    Ok((cost.input, cost.output))
}

fn rate(row: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<f64>> {
    row.call_method1("get", (key,))?.extract()
}
