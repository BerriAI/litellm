use std::path::Path;

use jiff::Timestamp;
use serde::Deserialize;

use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconciliationStatus {
    Pending,
    Reconciled,
    NotReconcilable,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reconciliation {
    pub status: ReconciliationStatus,
    #[serde(default)]
    pub provider_usage_total: Option<f64>,
    #[serde(default)]
    pub usage_granularity: Option<f64>,
    #[serde(default)]
    pub usage_rows: Option<u64>,
    #[serde(default)]
    pub billed_cost: Option<f64>,
    #[serde(default)]
    pub cost_quantum: Option<f64>,
    #[serde(default)]
    pub cost_rows: Option<u64>,
    #[serde(default)]
    pub not_reconcilable_reason: Option<String>,
    #[serde(default)]
    pub price_evidence: Vec<String>,
}

impl Manifest {
    /// Why the batch's O2 record keeps it from passing at cut-over (adr_010 section 6, ruling 130):
    /// no `[reconciliation]` record, a record still `pending`, a `reconciled` record without the
    /// export figures of section 5, or a `not_reconcilable` one without its reason and the
    /// reviewer's price evidence. `None` when the record is complete.
    pub fn reconciliation_gap(&self) -> Option<&'static str> {
        let Some(record) = &self.reconciliation else {
            return Some("no [reconciliation] record");
        };
        match record.status {
            ReconciliationStatus::Pending => Some("the reconciliation is pending"),
            ReconciliationStatus::Reconciled => {
                let usage = record.provider_usage_total.is_some()
                    && record.usage_granularity.is_some()
                    && record.usage_rows.is_some();
                let cost = record.billed_cost.is_none()
                    || (record.cost_quantum.is_some() && record.cost_rows.is_some());
                (!(usage && cost)).then_some("the reconciled record lacks the export figures")
            }
            ReconciliationStatus::NotReconcilable => {
                let reason = record
                    .not_reconcilable_reason
                    .as_deref()
                    .is_some_and(|reason| !reason.trim().is_empty());
                (!(reason && !record.price_evidence.is_empty()))
                    .then_some("the not-reconcilable record lacks its reason or price evidence")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaiverRecord {
    pub id: String,
    pub samples: Vec<String>,
    pub fields: Vec<String>,
    pub observed: String,
    pub expected: String,
    pub root_cause: String,
    pub anchor: String,
    pub proposer: String,
    pub approver: String,
    pub expect_hash: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub batch_id: String,
    pub provider: String,
    pub samples: Vec<String>,
    pub window_start: Timestamp,
    pub window_end: Timestamp,
    pub gateway_tip_sha: String,
    pub price_version: String,
    pub credential_label: String,
    pub recorder: String,
    pub reviewer: String,
    pub discount_factor: f64,
    pub reconciliation: Option<Reconciliation>,
    pub waivers: Vec<WaiverRecord>,
}

fn default_discount_factor() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    batch_id: String,
    provider: String,
    #[serde(default)]
    samples: Vec<String>,
    window_start: String,
    window_end: String,
    gateway_tip_sha: String,
    price_version: String,
    credential_label: String,
    recorder: String,
    reviewer: String,
    #[serde(default = "default_discount_factor")]
    discount_factor: f64,
    #[serde(default)]
    reconciliation: Option<Reconciliation>,
    #[serde(default)]
    waivers: Vec<WaiverRecord>,
}

fn manifest_error(path: &Path, detail: impl std::fmt::Display) -> XtaskError {
    XtaskError::Replay(format!("manifest {}: {detail}", path.display()))
}

fn timestamp(path: &Path, field: &str, value: &str) -> Result<Timestamp, XtaskError> {
    value
        .parse()
        .map_err(|err| manifest_error(path, format!("{field} `{value}`: {err}")))
}

pub fn load(path: &Path) -> Result<Manifest, XtaskError> {
    let text = std::fs::read_to_string(path)?;
    let raw: RawManifest = toml::from_str(&text).map_err(|err| manifest_error(path, err))?;
    if !raw.discount_factor.is_finite() || raw.discount_factor <= 0.0 {
        return Err(manifest_error(
            path,
            "discount_factor must be a positive number",
        ));
    }
    Ok(Manifest {
        window_start: timestamp(path, "window_start", &raw.window_start)?,
        window_end: timestamp(path, "window_end", &raw.window_end)?,
        batch_id: raw.batch_id,
        provider: raw.provider,
        samples: raw.samples,
        gateway_tip_sha: raw.gateway_tip_sha,
        price_version: raw.price_version,
        credential_label: raw.credential_label,
        recorder: raw.recorder,
        reviewer: raw.reviewer,
        discount_factor: raw.discount_factor,
        reconciliation: raw.reconciliation,
        waivers: raw.waivers,
    })
}
