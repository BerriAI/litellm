//! The metric families `PrometheusLogger` declares with its default settings, in the order it
//! declares them, and the label names `get_labels_for_metric` gives each metric. `families.json`
//! is recorded from the Python logger, and `tests/unit/integrations/test_prometheus_rust_families.py`
//! checks it against the logger as it is.

use std::collections::{BTreeMap, BTreeSet};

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
    fixed_labels: bool,
    #[serde(default)]
    multiprocess_mode: GaugeMode,
}

#[derive(Deserialize)]
struct Table {
    families: Vec<Declared>,
    metric_labels: BTreeMap<String, Vec<String>>,
    valid_labels: BTreeSet<String>,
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

/// Registers each of `families` in `store`, in order, with the `stream` label when
/// `emit_stream_label` is on. A family with fixed labels is wrapped to drop its `excluded_labels`,
/// and any other family is declared without them.
pub(crate) fn register(
    store: &Store,
    families: impl IntoIterator<Item = Declared>,
    emit_stream_label: bool,
    excluded_labels: &BTreeSet<String>,
) -> Result<(), FamiliesError> {
    for family in families {
        let kind: Kind = family
            .kind
            .parse()
            .map_err(|_| FamiliesError::Kind(family.kind.clone()))?;
        let mut labelnames =
            stream_labelled(&family.declared, family.labelnames, emit_stream_label);
        let excluded = if family.fixed_labels {
            labelnames
                .iter()
                .filter(|name| excluded_labels.contains(*name))
                .cloned()
                .collect::<Vec<_>>()
        } else {
            labelnames.retain(|name| !excluded_labels.contains(name));
            Vec::new()
        };
        store.register(FamilySpec {
            declared: family.declared,
            documentation: family.documentation,
            kind,
            labelnames,
            is_wrapped: !excluded.is_empty(),
            excluded,
            buckets: family.buckets,
            mode: family.multiprocess_mode,
            is_overflow_shared: kind != Kind::Gauge,
        })?;
    }
    Ok(())
}

/// Exclusions at registration. An invalid list leaves its field empty and registers no families.
#[derive(Default)]
pub struct Exclusions {
    /// Families omitted from the registry.
    pub metrics: Option<BTreeSet<String>>,
    /// Label dimensions removed before samples are stored.
    pub labels: Option<BTreeSet<String>>,
}

/// Registers families only for valid exclusions. An absent list here denotes malformed input.
pub fn configured_store(
    limits: SeriesLimits,
    clock: Box<dyn crate::Clock>,
    files: Option<Files>,
    emit_stream_label: bool,
    metrics: Option<&BTreeSet<String>>,
    labels: Option<&BTreeSet<String>>,
) -> Result<(Store, Exclusions), FamiliesError> {
    let table: Table = serde_json::from_str(FAMILIES)?;
    let exclusions = Exclusions {
        metrics: metrics
            .filter(|names| {
                names
                    .iter()
                    .all(|name| table.metric_labels.contains_key(name))
            })
            .cloned(),
        labels: labels
            .filter(|names| names.is_subset(&table.valid_labels))
            .cloned(),
    };
    let store = Store::new(limits, clock);
    let (Some(metrics), Some(labels)) = (&exclusions.metrics, &exclusions.labels) else {
        return Ok((store, exclusions));
    };
    if let Some(files) = files {
        store.share(files);
    }
    register(
        &store,
        table
            .families
            .into_iter()
            .filter(|family| !metrics.contains(&family.declared)),
        emit_stream_label,
        labels,
    )?;
    for (metric, declared) in table.metric_labels {
        let mut names = stream_labelled(&metric, declared, emit_stream_label);
        names.retain(|name| !labels.contains(name));
        store.declare_labels(&metric, names);
    }
    Ok((store, exclusions))
}

/// Registers all default families and labels.
pub fn default_store(
    limits: SeriesLimits,
    clock: Box<dyn crate::Clock>,
    files: Option<Files>,
    emit_stream_label: bool,
) -> Result<Store, FamiliesError> {
    configured_store(
        limits,
        clock,
        files,
        emit_stream_label,
        Some(&BTreeSet::new()),
        Some(&BTreeSet::new()),
    )
    .map(|(store, _)| store)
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
