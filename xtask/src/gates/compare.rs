use std::collections::BTreeMap;

use super::verdict::{Metric, Verdict};
use crate::XtaskError;

pub const DEFAULT_WARN_MARGIN_SHRINK: f64 = 0.2;

#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    pub gate: String,
    pub metric: String,
    pub base: f64,
    pub head: f64,
    pub margin_shrink: f64,
}

fn worst_metrics(verdict: &Verdict, gate: &str) -> BTreeMap<String, Metric> {
    let mut worst: BTreeMap<String, Metric> = BTreeMap::new();
    let runs = verdict
        .gate(gate)
        .map(|g| g.runs.as_slice())
        .unwrap_or_default();
    for metric in runs.iter().flat_map(|run| run.metrics.iter()) {
        match worst.get(&metric.name) {
            Some(known) if known.margin() <= metric.margin() => {}
            _ => {
                worst.insert(metric.name.clone(), metric.clone());
            }
        }
    }
    worst
}

pub fn diff(base: &Verdict, head: &Verdict) -> Result<Vec<Delta>, XtaskError> {
    match (&base.attestation, &head.attestation) {
        (Some(a), Some(b)) if a == b => {}
        _ => {
            return Err(XtaskError::Bench(
                "the verdicts do not share one attested environment and cannot be compared"
                    .to_owned(),
            ));
        }
    }
    let mut deltas = Vec::new();
    for gate in &base.gates {
        let before = worst_metrics(base, &gate.gate);
        let after = worst_metrics(head, &gate.gate);
        for (name, base_metric) in &before {
            if let Some(head_metric) = after.get(name) {
                deltas.push(Delta {
                    gate: gate.gate.clone(),
                    metric: name.clone(),
                    base: base_metric.observed,
                    head: head_metric.observed,
                    margin_shrink: base_metric.margin() - head_metric.margin(),
                });
            }
        }
    }
    Ok(deltas)
}

pub fn warnings(deltas: &[Delta], threshold: f64) -> Vec<&Delta> {
    deltas
        .iter()
        .filter(|delta| delta.margin_shrink >= threshold)
        .collect()
}
