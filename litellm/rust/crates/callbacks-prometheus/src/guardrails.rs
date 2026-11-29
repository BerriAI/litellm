//! How much of a call's overhead its guardrails take, as `PrometheusLogger` sums it.

use litellm_callbacks::{CallbackError, GuardrailEntry, Scalar};

use crate::{
    attempt::py,
    emit::{callback_error, py_float, py_int_or_bool},
    wire::{is_truthy, py_number},
};

fn mode_names(entry: &GuardrailEntry) -> impl Iterator<Item = &str> {
    entry.modes.iter().flatten().filter_map(|mode| match mode {
        Some(Scalar::Text(name)) => Some(name.as_str()),
        _ => None,
    })
}

/// The guardrails that ran before or after the provider's call. The others ran beside it, so
/// their time adds nothing to the call's.
fn additive(entries: &[GuardrailEntry]) -> Result<Vec<&GuardrailEntry>, CallbackError> {
    if entries.iter().any(|entry| entry.mapping != Some(true)) {
        return Err(callback_error("guardrail info has no attribute 'get'"));
    }
    Ok(entries
        .iter()
        .filter(|entry| {
            mode_names(entry).next().is_some()
                && mode_names(entry).all(|name| matches!(name, "pre_call" | "post_call"))
        })
        .collect())
}

fn epoch_seconds(value: Option<&Scalar>) -> Option<f64> {
    let value = py(value);
    py_number(&value).or_else(|| py_int_or_bool(&value))
}

/// Whether an additive guardrail ran before the provider was called. One configured for both
/// modes logs both on each run, so its start decides.
fn ran_before(entry: &GuardrailEntry, llm_call_start: Option<f64>) -> bool {
    match (epoch_seconds(entry.start_time.as_ref()), llm_call_start) {
        (Some(started), Some(called)) => started < called,
        _ => mode_names(entry).all(|name| name == "pre_call"),
    }
}

fn durations<'a>(entries: impl Iterator<Item = &'a GuardrailEntry>) -> Result<f64, CallbackError> {
    entries
        .map(|entry| py(entry.duration.as_ref()))
        .filter(is_truthy)
        .try_fold(0.0, |total, duration| Ok(total + py_float(&duration)?))
}

/// `_get_guardrail_overhead_seconds`: the seconds the guardrails before and after the provider's
/// call took, without the ones before it when the overhead they are added to already spans them.
pub(crate) fn additive_seconds(
    entries: &[GuardrailEntry],
    is_pre_call_spanned: bool,
    llm_call_start: Option<f64>,
) -> Result<f64, CallbackError> {
    durations(
        additive(entries)?
            .into_iter()
            .filter(|entry| !(is_pre_call_spanned && ran_before(entry, llm_call_start))),
    )
}

/// `_get_pre_call_guardrail_seconds`: the wall clock the guardrails before the provider's call
/// took. Parallel ones overlap, so timed runs count their union, and a run without both times
/// counts its duration.
pub(crate) fn pre_call_seconds(
    entries: &[GuardrailEntry],
    llm_call_start: Option<f64>,
) -> Result<f64, CallbackError> {
    let entries: Vec<&GuardrailEntry> = additive(entries)?
        .into_iter()
        .filter(|entry| ran_before(entry, llm_call_start))
        .collect();
    let span = |entry: &GuardrailEntry| {
        Some((
            epoch_seconds(entry.start_time.as_ref())?,
            epoch_seconds(entry.end_time.as_ref())?,
        ))
    };
    let mut spans: Vec<(f64, f64)> = entries.iter().filter_map(|entry| span(entry)).collect();
    spans.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.total_cmp(&right.1)));
    let (covered, _) = spans.into_iter().fold(
        (0.0, f64::NEG_INFINITY),
        |(total, covered_until), (started, ended)| {
            let added: f64 = ended - started.max(covered_until);
            (total + added.max(0.0), covered_until.max(ended))
        },
    );
    let untimed = durations(entries.into_iter().filter(|entry| span(entry).is_none()))?;
    Ok(covered + untimed)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    fn entries(runs: Value) -> Vec<GuardrailEntry> {
        serde_json::from_value(runs).unwrap_or_else(|error| panic!("{error}"))
    }

    fn run(modes: &[&str], start: Option<f64>, end: Option<f64>, duration: f64) -> Value {
        json!({"mapping": true, "modes": modes, "start_time": start, "end_time": end, "duration": duration})
    }

    #[rstest]
    #[case::overlapping_runs_count_once(json!([
        run(&["pre_call"], Some(10.0), Some(10.2), 0.2),
        run(&["pre_call"], Some(10.05), Some(10.3), 0.25),
        run(&["pre_call"], Some(11.0), Some(11.1), 0.1),
    ]), 0.4)]
    #[case::untimed_runs_add_their_duration(json!([
        run(&["pre_call"], Some(10.0), Some(10.2), 0.2),
        run(&["pre_call"], None, Some(10.2), 0.5),
    ]), 0.7)]
    #[case::a_run_after_the_call_started_is_left_out(json!([
        run(&["pre_call", "post_call"], Some(10.0), Some(10.2), 0.2),
        run(&["pre_call", "post_call"], Some(21.0), Some(22.0), 1.0),
    ]), 0.2)]
    #[case::a_run_beside_the_call_is_left_out(json!([
        run(&["pre_call", "during_call"], Some(10.0), Some(10.2), 0.2),
    ]), 0.0)]
    #[case::a_run_that_ends_before_it_starts_adds_nothing(json!([
        run(&["pre_call"], Some(10.2), Some(10.0), 0.2),
    ]), 0.0)]
    fn pre_call_guardrails_take_their_wall_clock(#[case] runs: Value, #[case] expected: f64) {
        let seconds =
            pre_call_seconds(&entries(runs), Some(20.0)).unwrap_or_else(|error| panic!("{error}"));
        assert!((seconds - expected).abs() < 1e-9, "{seconds}");
    }

    #[rstest]
    #[case::added_when_the_overhead_starts_at_the_sdk(false, Some(20.0), 0.7)]
    #[case::dropped_when_the_overhead_spans_them(true, Some(20.0), 0.5)]
    #[case::kept_when_the_call_start_is_unknown(true, None, 0.7)]
    fn additive_guardrails_are_counted_once(
        #[case] is_pre_call_spanned: bool,
        #[case] llm_call_start: Option<f64>,
        #[case] expected: f64,
    ) {
        let both = ["pre_call", "post_call"];
        let runs = entries(json!([
            run(&both, Some(10.0), None, 0.2),
            run(&both, Some(21.0), None, 0.5),
            run(&["during_call"], None, None, 9.0),
        ]));
        let seconds = additive_seconds(&runs, is_pre_call_spanned, llm_call_start)
            .unwrap_or_else(|error| panic!("{error}"));
        assert!((seconds - expected).abs() < 1e-9, "{seconds}");
    }

    #[test]
    fn a_guardrail_that_is_not_a_mapping_is_refused() {
        let runs = entries(json!([{"mapping": false}]));
        assert!(additive_seconds(&runs, false, None).is_err());
        assert!(pre_call_seconds(&runs, None).is_err());
    }
}
