//! Python LiteLLM's `PrometheusLogger` in Rust: the metric families it declares, what it records
//! for each call, and the text `/metrics` answers with, byte for byte as `prometheus_client`
//! writes it.
//!
//! The parts, in the order a call runs through them:
//!
//! 1. [`store`] holds the metric families and their series, and [`families`] registers the
//!    families the logger declares with its default settings.
//! 2. [`AttemptFacts`] reads an ended attempt once, from its hook's fields and the host's facts.
//! 3. [`Prometheus`] runs the attempt's [`Step`]s: for a success the head, limits, latency and
//!    tail steps, which stop where Python's logger raises, and for a failure the failure step.
//!    Each step labels its series by [`labels`] and records them into the store.
//! 4. [`ops`] records the metrics the proxy sets outside a call's success and failure logs.
//! 5. [`exposition`] writes the store as a scrape of `/metrics` reads it, and [`multiproc`]
//!    writes every series to `PROMETHEUS_MULTIPROC_DIR` as well, for Python's
//!    `MultiProcessCollector` to merge with its workers' files.
//! 6. [`services`] records the calls to Redis and Postgres that `prometheus_system` reports.

#![warn(missing_docs)]

mod attempt;
mod callback;
mod emit;
pub mod exposition;
mod failure;
pub mod families;
mod guardrails;
pub mod labels;
pub mod multiproc;
pub mod ops;
pub mod payload;
pub mod services;
pub mod store;
mod success;
mod tracker;
mod wire;

use std::cell::RefCell;

use litellm_callbacks::CallbackError;
use serde_json::Value;

#[cfg(any(test, feature = "test-support"))]
pub use crate::store::ManualClock;
pub use crate::{
    attempt::{AttemptFacts, HostFacts, Moment, Timestamps},
    callback::{Attempt, Event, LogSink, Prometheus, READS, Stop, StopKind},
    store::{
        Action, Clock, FamilySpec, Forwarded, GaugeMode, Kind, Op, Store, StoreError, SystemClock,
        Target,
    },
    success::{Level, LogLine, exception_text},
    tracker::SeriesLimits,
};
use crate::{
    emit::Emitter,
    failure::Failure,
    success::{Success, SuccessStep},
};

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
/// One part of what the logger records for an attempt, cut where Python's logger can raise.
pub enum Step {
    /// Requests, spend, zero-cost requests and tokens.
    #[strum(serialize = "success_head")]
    SuccessHead,
    /// The remaining rate limits of the key and the deployment.
    #[strum(serialize = "success_limits")]
    SuccessLimits,
    /// Latencies, then the deployment's success metrics, whose error is logged and not raised.
    #[strum(serialize = "success_latency")]
    SuccessLatency,
    /// The cache, media, MCP and proxy request metrics.
    #[strum(serialize = "success_tail")]
    SuccessTail,
    /// A failed attempt.
    #[strum(serialize = "failure")]
    Failure,
}

/// What one step recorded: the lines it logged, and whether it ran to its end.
pub(crate) struct Recorded {
    pub(crate) logs: Vec<LogLine>,
    pub(crate) outcome: Result<(), CallbackError>,
}

/// Records `step` of the attempt `facts` describes into `store`.
pub(crate) fn record(
    store: &Store,
    facts: &AttemptFacts,
    step: Step,
    input_sequence_length: Option<String>,
) -> Recorded {
    let logs = RefCell::new(Vec::new());
    let emit = Emitter {
        store,
        settings: facts.settings(),
    };
    let outcome = match step {
        Step::Failure => Failure {
            emit,
            facts,
            logs: &logs,
        }
        .run(),
        Step::SuccessHead => success(emit, facts, None, &logs).run(SuccessStep::Head),
        Step::SuccessLimits => success(emit, facts, None, &logs).run(SuccessStep::Limits),
        Step::SuccessLatency => {
            success(emit, facts, input_sequence_length, &logs).run(SuccessStep::Latency)
        }
        Step::SuccessTail => success(emit, facts, None, &logs).run(SuccessStep::Tail),
    };
    Recorded {
        logs: logs.into_inner(),
        outcome,
    }
}

fn success<'a>(
    emit: Emitter<'a>,
    facts: &'a AttemptFacts,
    input_sequence_length: Option<String>,
    logs: &'a RefCell<Vec<LogLine>>,
) -> Success<'a> {
    Success {
        emit,
        facts,
        input_sequence_length: input_sequence_length.map_or(Value::Null, Value::from),
        logs,
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::json;
    use strum::VariantArray;

    use super::*;

    const COUNTERS: [&str; 5] = [
        "litellm_requests_metric",
        "litellm_spend_metric",
        "litellm_total_tokens_metric",
        "litellm_input_tokens_metric",
        "litellm_output_tokens_metric",
    ];

    #[fixture]
    fn store() -> Store {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for name in COUNTERS {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind: Kind::Counter,
                    labelnames: vec!["team".to_owned()],
                    excluded: Vec::new(),
                    buckets: Vec::new(),
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
        }
        store
    }

    fn decoded<T: serde::de::DeserializeOwned>(value: Value) -> T {
        serde_json::from_value(value).unwrap_or_else(|error| panic!("{error}"))
    }

    fn facts(completion_tokens: Value) -> AttemptFacts {
        AttemptFacts {
            identity: Some(decoded(json!({
                "metadata_kind": "mapping",
                "user_id": "u",
                "key_hash": "hashed",
                "team_id": "team-1",
            }))),
            usage: decoded(json!({
                "completion_tokens": completion_tokens,
                "total_tokens": 30,
                "prompt_tokens": 20,
            })),
            cost: decoded(json!({"response_cost": 0.5})),
            tags: Some(Vec::new()),
            deployment_labels: decoded(json!({
                "model_group": "group",
                "model_id": "id",
                "api_base": "base",
                "custom_llm_provider": "openai",
            })),
            ..AttemptFacts::default()
        }
    }

    fn totals(store: &Store) -> Vec<(&'static str, Vec<f64>)> {
        COUNTERS
            .into_iter()
            .map(|name| {
                let id = store
                    .family(name)
                    .unwrap_or_else(|| panic!("{name} is registered"));
                let values = store
                    .snapshot(id)
                    .series
                    .into_iter()
                    .map(|(_, series)| series.value)
                    .collect();
                (name, values)
            })
            .collect()
    }

    #[rstest]
    fn steps_parse_from_the_names_python_sends(#[values(0, 1, 2, 3, 4)] index: usize) {
        let step = Step::VARIANTS[index];
        let name: &'static str = step.into();
        assert_eq!(name.parse::<Step>(), Ok(step));
    }

    #[rstest]
    fn the_head_step_stops_where_python_raises(store: Store) {
        let recorded = record(&store, &facts(json!("ten")), Step::SuccessHead, None);
        assert_eq!(
            recorded.outcome.map_err(|error| exception_text(&error)),
            Err("could not convert string to float: 'ten'".to_owned())
        );
        assert_eq!(
            totals(&store),
            vec![
                ("litellm_requests_metric", vec![1.0]),
                ("litellm_spend_metric", vec![0.5]),
                ("litellm_total_tokens_metric", vec![30.0]),
                ("litellm_input_tokens_metric", vec![20.0]),
                ("litellm_output_tokens_metric", vec![]),
            ]
        );
    }

    #[rstest]
    fn only_the_head_step_counts_requests_and_tokens(
        store: Store,
        #[values(Step::SuccessLimits, Step::SuccessLatency, Step::SuccessTail)] step: Step,
    ) {
        let recorded = record(&store, &facts(json!(10)), step, None);
        assert!(recorded.outcome.is_ok());
        assert!(
            totals(&store)
                .into_iter()
                .all(|(_, values)| values.is_empty())
        );
    }

    #[rstest]
    #[case::without_reason(json!({"reason_present": false}), Err("'reason'".to_owned()), vec![])]
    #[case::with_reason(json!({"reason": "failed_call", "reason_present": true}), Ok(()), vec![(vec!["team-1".to_owned(), "failed_call".to_owned()], 1.0)])]
    fn the_failure_step_counts_the_failure_before_the_zero_cost_reason(
        #[case] diagnostic: Value,
        #[case] expected: Result<(), String>,
        #[case] zero_cost: Vec<(Vec<String>, f64)>,
    ) {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        for (name, labelnames) in [
            ("litellm_llm_api_failed_requests_metric", vec!["team"]),
            ("litellm_zero_cost_requests_total", vec!["team", "reason"]),
        ] {
            store
                .register(FamilySpec {
                    declared: name.to_owned(),
                    documentation: "doc".to_owned(),
                    kind: Kind::Counter,
                    labelnames: labelnames.into_iter().map(str::to_owned).collect(),
                    excluded: Vec::new(),
                    buckets: Vec::new(),
                    mode: GaugeMode::All,
                    is_wrapped: false,
                    is_overflow_shared: true,
                })
                .unwrap_or_else(|error| panic!("{error}"));
        }
        let mut facts = facts(json!(10));
        facts.cost.zero_cost = Some(decoded(diagnostic));
        let recorded = record(&store, &facts, Step::Failure, None);
        assert_eq!(
            recorded.outcome.map_err(|error| exception_text(&error)),
            expected
        );
        let series = |name: &str| -> Vec<(Vec<String>, f64)> {
            let id = store
                .family(name)
                .unwrap_or_else(|| panic!("{name} is registered"));
            store
                .snapshot(id)
                .series
                .into_iter()
                .map(|(values, series)| (values, series.value))
                .collect()
        };
        assert_eq!(
            series("litellm_llm_api_failed_requests_metric"),
            vec![(vec!["team-1".to_owned()], 1.0)]
        );
        assert_eq!(series("litellm_zero_cost_requests_total"), zero_cost);
    }

    fn counter(store: &Store, declared: &str, labelnames: &[&str]) {
        store
            .register(FamilySpec {
                declared: declared.to_owned(),
                documentation: "doc".to_owned(),
                kind: Kind::Counter,
                labelnames: labelnames.iter().map(|name| (*name).to_owned()).collect(),
                excluded: Vec::new(),
                buckets: Vec::new(),
                mode: GaugeMode::All,
                is_wrapped: false,
                is_overflow_shared: true,
            })
            .unwrap_or_else(|error| panic!("{error}"));
    }

    fn counted(store: &Store, name: &str) -> Vec<(Vec<String>, f64)> {
        let id = store
            .family(name)
            .unwrap_or_else(|| panic!("{name} is registered"));
        store
            .snapshot(id)
            .series
            .into_iter()
            .map(|(values, series)| (values, series.value))
            .collect()
    }

    #[rstest]
    #[case::filtered(Some("SAFETY"), &["api_provider", "reason"], vec![(vec!["openai".to_owned(), "SAFETY".to_owned()], 1.0)])]
    #[case::reason_label_left_out(Some("SAFETY"), &["api_provider"], vec![(vec!["openai".to_owned()], 1.0)])]
    #[case::every_label_left_out(Some("SAFETY"), &[], vec![(vec![], 1.0)])]
    #[case::let_through(None, &["api_provider", "reason"], vec![])]
    fn the_head_step_counts_a_response_the_provider_filtered(
        store: Store,
        #[case] reason: Option<&str>,
        #[case] labelnames: &[&str],
        #[case] expected: Vec<(Vec<String>, f64)>,
    ) {
        let name = "litellm_provider_filtered_responses_total";
        counter(&store, name, labelnames);
        let facts = AttemptFacts {
            provider_filter_reason: reason.map(str::to_owned),
            ..facts(json!(10))
        };
        let recorded = record(&store, &facts, Step::SuccessHead, None);
        assert!(recorded.outcome.is_ok());
        assert_eq!(counted(&store, name), expected);
        assert_eq!(
            totals(&store).last(),
            Some(&("litellm_output_tokens_metric", vec![10.0]))
        );
    }

    #[rstest]
    #[case::answered(true, vec![(vec!["search".to_owned(), "team-1".to_owned()], 1.0)])]
    #[case::not_answered(false, vec![])]
    fn the_failure_step_counts_a_tool_call_whose_error_the_model_was_given(
        store: Store,
        #[case] is_tool_error_answered_to_model: bool,
        #[case] calls: Vec<(Vec<String>, f64)>,
    ) {
        for (name, labelnames) in [
            ("litellm_mcp_tool_calls_total", ["mcp_tool_name", "team"]),
            (
                "litellm_mcp_tool_call_spend_metric",
                ["mcp_tool_name", "team"],
            ),
        ] {
            counter(&store, name, &labelnames);
        }
        counter(&store, "litellm_llm_api_failed_requests_metric", &["team"]);
        let facts = AttemptFacts {
            mcp: Some(decoded(json!({"name": "search"}))),
            is_tool_error_answered_to_model,
            ..facts(json!(10))
        };
        let recorded = record(&store, &facts, Step::Failure, None);
        assert!(recorded.outcome.is_ok());
        assert_eq!(counted(&store, "litellm_mcp_tool_calls_total"), calls);
        assert_eq!(
            counted(&store, "litellm_mcp_tool_call_spend_metric"),
            vec![]
        );
        assert_eq!(
            counted(&store, "litellm_llm_api_failed_requests_metric"),
            vec![(vec!["team-1".to_owned()], 1.0)]
        );
    }
}
