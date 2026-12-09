//! The metric families `PrometheusLogger` declares with its default settings, in the order it
//! declares them, and the label names `get_labels_for_metric` gives each metric. `families.json`
//! is recorded from the Python logger, and `tests/unit/integrations/test_prometheus_rust_families.py`
//! checks it against the logger as it is.

use serde::Deserialize;

use crate::{
    multiproc::Files,
    store::{FamilySpec, GaugeMode, Kind, Store, StoreError},
    tracker::SeriesLimits,
};

const FAMILIES: &str = include_str!("../families.json");

/// The one metric `get_labels` adds the `stream` label to when `prometheus_emit_stream_label` is
/// on.
const STREAM_LABELLED: &str = "litellm_proxy_total_requests_metric";
const STREAM: &str = "stream";

#[derive(Deserialize)]
pub(crate) struct Declared {
    pub(crate) declared: String,
    documentation: String,
    kind: String,
    labelnames: Vec<String>,
    #[serde(default)]
    buckets: Vec<f64>,
    #[serde(default)]
    multiprocess_mode: GaugeMode,
}

#[derive(Deserialize)]
struct Table {
    families: Vec<Declared>,
    metric_labels: std::collections::BTreeMap<String, Vec<String>>,
}

/// A family table that does not describe a store.
#[derive(Debug, thiserror::Error)]
pub enum FamiliesError {
    /// The table is no valid JSON of its shape.
    #[error("families.json: {0}")]
    Table(#[from] serde_json::Error),
    /// A family's kind is no metric type.
    #[error("families.json: {0} is no metric kind")]
    Kind(String),
    /// A family the table was expected to declare is not in it.
    #[error("{0} is not declared")]
    Undeclared(String),
    /// The store refused a family.
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// `labels` with the `stream` label `get_labels` adds to `metric` when `emit_stream_label` is on.
fn stream_labelled(metric: &str, labels: Vec<String>, emit_stream_label: bool) -> Vec<String> {
    if !emit_stream_label || metric != STREAM_LABELLED || labels.iter().any(|label| label == STREAM)
    {
        return labels;
    }
    labels.into_iter().chain([STREAM.to_owned()]).collect()
}

/// Registers each of `families` in `store`, in order, unwrapped, with the `stream` label when
/// `emit_stream_label` is on.
pub(crate) fn register(
    store: &Store,
    families: Vec<Declared>,
    emit_stream_label: bool,
) -> Result<(), FamiliesError> {
    for family in families {
        let kind: Kind = family
            .kind
            .parse()
            .map_err(|_| FamiliesError::Kind(family.kind.clone()))?;
        let labelnames = stream_labelled(&family.declared, family.labelnames, emit_stream_label);
        store.register(FamilySpec {
            declared: family.declared,
            documentation: family.documentation,
            kind,
            labelnames,
            excluded: Vec::new(),
            buckets: family.buckets,
            mode: family.multiprocess_mode,
            is_wrapped: false,
            is_overflow_shared: kind != Kind::Gauge,
        })?;
    }
    Ok(())
}

/// A store holding every family the logger declares with its default settings, which has no
/// series cap and no excluded label, so no family is wrapped, and with the `stream` label when
/// `emit_stream_label` is on. With `files`, every series is also written to this process's files
/// in the multiprocess directory.
pub fn default_store(
    limits: SeriesLimits,
    clock: Box<dyn crate::Clock>,
    files: Option<Files>,
    emit_stream_label: bool,
) -> Result<Store, FamiliesError> {
    let table: Table = serde_json::from_str(FAMILIES)?;
    let store = Store::new(limits, clock);
    if let Some(files) = files {
        store.share(files);
    }
    register(&store, table.families, emit_stream_label)?;
    for (metric, labels) in table.metric_labels {
        store.declare_labels(&metric, stream_labelled(&metric, labels, emit_stream_label));
    }
    Ok(store)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::{
        ManualClock,
        exposition::{Scrape, render},
    };

    fn store() -> Store {
        stored(false)
    }

    fn stored(emit_stream_label: bool) -> Store {
        default_store(
            SeriesLimits::default(),
            Box::new(ManualClock::default()),
            None,
            emit_stream_label,
        )
        .unwrap_or_else(|error| panic!("{error}"))
    }

    fn is_stream_labelled(store: &Store, metric: &str) -> (bool, bool) {
        let family = store
            .family(metric)
            .unwrap_or_else(|| panic!("{metric} is declared"));
        (
            store.labelnames(family).iter().any(|label| label == STREAM),
            store
                .metric_labels(metric)
                .iter()
                .any(|label| label == STREAM),
        )
    }

    #[rstest]
    #[case::on_for_proxy_total_requests(true, STREAM_LABELLED, (true, true))]
    #[case::off_for_proxy_total_requests(false, STREAM_LABELLED, (false, false))]
    #[case::on_for_proxy_failed_requests(true, "litellm_proxy_failed_requests_metric", (false, false))]
    #[case::on_for_llm_requests(true, "litellm_requests_metric", (false, false))]
    fn only_proxy_total_requests_is_labelled_with_the_stream_and_only_when_asked(
        #[case] emit_stream_label: bool,
        #[case] metric: &str,
        #[case] expected: (bool, bool),
    ) {
        assert_eq!(
            is_stream_labelled(&stored(emit_stream_label), metric),
            expected
        );
    }

    #[rstest]
    fn every_family_registers_once_under_the_name_python_declares() {
        let store = store();
        let table: Table = serde_json::from_str(FAMILIES).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(store.snapshots().len(), table.families.len());
        for family in &table.families {
            assert!(
                store.family(&family.declared).is_some(),
                "{}",
                family.declared
            );
        }
    }

    #[rstest]
    fn an_unlabeled_family_is_scraped_at_zero_and_a_labeled_one_by_its_help_alone() {
        let text = render(
            &store(),
            &Scrape {
                names: Vec::new(),
                is_created_written: false,
            },
        );
        assert!(text.contains(
            "# HELP litellm_total_users Total number of users in LiteLLM\n# TYPE litellm_total_users gauge\nlitellm_total_users 0.0\n"
        ));
        assert!(text.contains(
            "# TYPE litellm_requests_metric_total counter\n# HELP litellm_zero_cost_requests_total"
        ));
    }
}
