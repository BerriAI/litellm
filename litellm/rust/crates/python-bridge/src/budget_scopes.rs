//! `litellm_budget_scopes` for the proxy: the rules of budget scopes, with scopes and counters
//! crossing as JSON text.

use std::collections::BTreeMap;

use chrono::NaiveDate;
use litellm_budget_scopes::{Request, ScopePolicy};
use pyo3::{exceptions::PyValueError, prelude::*};

fn invalid(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn day(text: &str) -> PyResult<NaiveDate> {
    text.parse().map_err(invalid)
}

/// The AI tool id a `User-Agent` names, if it names a product.
#[pyfunction]
pub(crate) fn budget_scope_ai_tool_id(user_agent: &str) -> Option<String> {
    litellm_budget_scopes::ai_tool_id(user_agent)
}

/// The stored match for submitted `dimensions`, as JSON text. Raises `ValueError` with the
/// reason when no scope can match that.
#[pyfunction]
pub(crate) fn budget_scope_match(dimensions: BTreeMap<String, Vec<String>>) -> PyResult<String> {
    let matches = litellm_budget_scopes::validate_match(dimensions).map_err(invalid)?;
    litellm_host_python::json_dumps(&matches)
}

#[pyfunction]
pub(crate) fn budget_scope_valid_duration(duration: &str) -> bool {
    litellm_budget_scopes::valid_duration(duration)
}

/// `(start, end)` ISO dates of the window of `duration` that holds the ISO date `today`.
#[pyfunction]
pub(crate) fn budget_scope_window(duration: &str, today: &str) -> PyResult<(String, String)> {
    let window = litellm_budget_scopes::window(duration, day(today)?)
        .ok_or_else(|| invalid(format!("{duration} is not a budget scope duration")))?;
    Ok((window.start.to_string(), window.end.to_string()))
}

/// The counters a request charges on the ISO date `today`, as JSON text. `scopes` is the JSON
/// text of the scopes of the request's team, or of its user when it has none.
#[pyfunction]
#[pyo3(signature = (scopes, team_id, org_id, user_id, ai_tool, today))]
pub(crate) fn budget_scope_counters(
    scopes: Vec<String>,
    team_id: Option<&str>,
    org_id: Option<&str>,
    user_id: Option<&str>,
    ai_tool: Option<&str>,
    today: &str,
) -> PyResult<Vec<String>> {
    let scopes: Vec<ScopePolicy> = scopes
        .iter()
        .map(|scope| litellm_host_python::json_parse("a budget scope", scope))
        .collect::<PyResult<_>>()?;
    let request = Request {
        team_id,
        org_id,
        user_id,
        ai_tool,
    };
    litellm_budget_scopes::counters(&scopes, &request, day(today)?)
        .iter()
        .map(litellm_host_python::json_dumps)
        .collect()
}
