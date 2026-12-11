//! Custom callbacks v3 planning for Python. Manifests and grants cross as the Serde JSON of the
//! `litellm-callbacks-v3` types, and the answer is a tagged document, so an invalid manifest comes
//! back as a value for Python to report instead of an exception.

use std::collections::BTreeMap;

use litellm_callbacks_v3::{Grants, Hook, HookPlan, Manifest, ResolveError, resolve};
use litellm_error::Report;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use serde::Serialize;

#[derive(Debug, thiserror::Error)]
enum PlanFailure {
    #[error("callback manifests are not valid manifest JSON")]
    Manifests(#[source] serde_json::Error),
    #[error("callback grants are not valid grants JSON")]
    Grants(#[source] serde_json::Error),
    #[error(transparent)]
    Resolve(#[from] ResolveError),
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Answer {
    Ok(BTreeMap<Hook, HookPlan>),
    Error(String),
}

fn plan(manifests_json: &str, grants_json: &str) -> Result<BTreeMap<Hook, HookPlan>, PlanFailure> {
    let manifests: Vec<Manifest> =
        serde_json::from_str(manifests_json).map_err(PlanFailure::Manifests)?;
    let grants: Grants = serde_json::from_str(grants_json).map_err(PlanFailure::Grants)?;
    Ok(resolve(&manifests, &grants)?.hooks)
}

fn answer(manifests_json: &str, grants_json: &str) -> Answer {
    match plan(manifests_json, grants_json) {
        Ok(hooks) => Answer::Ok(hooks),
        Err(failure) => Answer::Error(Report::new(&failure).to_string()),
    }
}

/// Validates the manifests against the grants and plans every hook, answering
/// `{"ok": {hook: plan}}` or `{"error": message}`.
#[pyfunction]
pub(crate) fn plan_callbacks_v3(manifests_json: &str, grants_json: &str) -> PyResult<String> {
    serde_json::to_string(&answer(manifests_json, grants_json))
        .map_err(|error| PyRuntimeError::new_err(Report::new(&error).to_string()))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    fn a_valid_config_answers_a_plan_for_every_hook() {
        let manifests = r#"[{"selection": {"name": "logger", "activation": "default_on"},
            "subscriptions": [{"hook": "log_prepare", "handler": "log", "reads": null, "writes": [],
                "may_abort": false, "parallel": false, "awaited": false}],
            "outputs": [], "capabilities": []}]"#;
        let Answer::Ok(hooks) = answer(manifests, r#"{"granted": []}"#) else {
            panic!("expected a plan");
        };
        assert_eq!(hooks[&Hook::LogPrepare].off_path, vec![0]);
        assert_eq!(hooks.len(), <Hook as strum::VariantArray>::VARIANTS.len());
    }

    #[rstest]
    #[case::manifests_not_json("not json", r#"{"granted": []}"#, "manifests")]
    #[case::grants_not_json("[]", "{", "grants")]
    fn malformed_input_answers_an_error_naming_it(
        #[case] manifests: &str,
        #[case] grants: &str,
        #[case] named: &str,
    ) {
        let Answer::Error(message) = answer(manifests, grants) else {
            panic!("expected an error");
        };
        assert!(message.contains(named), "{message}");
    }
}
