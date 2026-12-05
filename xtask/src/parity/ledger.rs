use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvidenceKind {
    Replay,
    Live,
    Local,
    Sdk,
    Bench,
    Drill,
    Rehearsal,
}

impl EvidenceKind {
    fn lists_tests(self) -> bool {
        matches!(self, Self::Replay | Self::Live | Self::Local | Self::Sdk)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Freshness {
    Hours72,
    Days7,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub id: String,
    pub rows: Vec<String>,
    #[serde(default)]
    pub tests: Vec<String>,
    #[serde(default)]
    pub artifact: Option<String>,
    pub kind: EvidenceKind,
    pub fresh: Freshness,
    #[serde(default)]
    pub license_gate: bool,
    #[serde(default)]
    pub reviewer: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Waiver {
    pub row: String,
    pub reason: String,
    pub proposer: String,
    pub approver: String,
    pub anchor: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Approvers(pub Vec<String>);

impl Approvers {
    /// Whether `name` may hold two roles at once (proposer and approver of a waiver, recorder and
    /// reviewer of a replay batch). True only when `name` is the single listed approver: the user
    /// is the sole approver for every role (ruling 57, adr_050 decision 7). With two or more listed
    /// approvers every role stays a different person.
    pub fn holds_every_role(&self, name: &str) -> bool {
        matches!(self.0.as_slice(), [sole] if sole == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    pub meta_baseline: String,
    pub evidence: Vec<Evidence>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMeta {
    baseline: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLedger {
    meta: RawMeta,
    #[serde(default)]
    evidence: Vec<Evidence>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWaivers {
    #[serde(default)]
    waiver: Vec<Waiver>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawApprovers {
    #[serde(default)]
    approvers: Vec<String>,
}

fn blank(value: &str) -> bool {
    value.trim().is_empty()
}

fn present(value: &Option<String>) -> bool {
    value.as_deref().is_some_and(|text| !blank(text))
}

fn invalid(what: &str, detail: impl std::fmt::Display) -> XtaskError {
    XtaskError::Parity(format!("{what}: {detail}"))
}

fn validate_evidence(evidence: &Evidence) -> Result<(), XtaskError> {
    if blank(&evidence.id) {
        return Err(invalid("evidence", "empty id"));
    }
    if evidence.rows.is_empty() || evidence.rows.iter().any(|row| blank(row)) {
        return Err(invalid(
            &evidence.id,
            "rows must be a non-empty list of row ids",
        ));
    }
    if evidence.kind.lists_tests() {
        if evidence.tests.is_empty() || evidence.tests.iter().any(|test| blank(test)) {
            return Err(invalid(
                &evidence.id,
                "this kind of evidence must list test ids",
            ));
        }
    } else if !present(&evidence.artifact) {
        return Err(invalid(
            &evidence.id,
            "this kind of evidence must name an artifact",
        ));
    }
    Ok(())
}

impl Ledger {
    pub fn parse(text: &str) -> Result<Ledger, XtaskError> {
        let raw: RawLedger = toml::from_str(text).map_err(|err| invalid("ledger", err))?;
        if blank(&raw.meta.baseline) {
            return Err(invalid("ledger", "meta.baseline is empty"));
        }
        let mut seen = BTreeSet::new();
        for evidence in &raw.evidence {
            validate_evidence(evidence)?;
            if !seen.insert(evidence.id.as_str()) {
                return Err(invalid(
                    "ledger",
                    format!("duplicate evidence id `{}`", evidence.id),
                ));
            }
        }
        Ok(Ledger {
            meta_baseline: raw.meta.baseline,
            evidence: raw.evidence,
        })
    }

    pub fn load(path: &Path) -> Result<Ledger, XtaskError> {
        Self::parse(&std::fs::read_to_string(path)?)
    }

    pub fn expand(
        &self,
        inventory_ids: &BTreeSet<String>,
    ) -> Result<BTreeMap<String, Vec<&Evidence>>, XtaskError> {
        let mut expanded: BTreeMap<String, Vec<&Evidence>> = BTreeMap::new();
        for evidence in &self.evidence {
            let mut ids: BTreeSet<&String> = BTreeSet::new();
            for entry in &evidence.rows {
                if let Some(prefix) = entry.strip_suffix('*') {
                    if !prefix.ends_with(':')
                        || !present(&evidence.reviewer)
                        || !present(&evidence.note)
                    {
                        return Err(invalid(
                            &evidence.id,
                            format!(
                                "selector `{entry}` needs a `<domain>:*` form with a reviewer and a note"
                            ),
                        ));
                    }
                    let before = ids.len();
                    ids.extend(inventory_ids.iter().filter(|id| id.starts_with(prefix)));
                    if ids.len() == before {
                        return Err(invalid(
                            &evidence.id,
                            format!("selector `{entry}` matches no row"),
                        ));
                    }
                } else if let Some(id) = inventory_ids.get(entry) {
                    ids.insert(id);
                } else {
                    return Err(invalid(&evidence.id, format!("unknown row id `{entry}`")));
                }
            }
            for id in ids {
                expanded.entry(id.clone()).or_default().push(evidence);
            }
        }
        Ok(expanded)
    }
}

/// Parses `waivers.toml`. A waiver proposed and approved by the same person is refused unless
/// that person holds every role ([`Approvers::holds_every_role`]).
pub fn parse_waivers(text: &str, approvers: &Approvers) -> Result<Vec<Waiver>, XtaskError> {
    let raw: RawWaivers = toml::from_str(text).map_err(|err| invalid("waivers", err))?;
    for waiver in &raw.waiver {
        let fields = [
            &waiver.row,
            &waiver.reason,
            &waiver.proposer,
            &waiver.approver,
            &waiver.anchor,
        ];
        if fields.iter().any(|field| blank(field)) {
            return Err(invalid(
                "waivers",
                format!("waiver for `{}` has an empty field", waiver.row),
            ));
        }
        if waiver.proposer == waiver.approver && !approvers.holds_every_role(&waiver.approver) {
            return Err(invalid(
                "waivers",
                format!(
                    "waiver for `{}` is proposed and approved by the same person",
                    waiver.row
                ),
            ));
        }
    }
    Ok(raw.waiver)
}

pub fn load_waivers(path: &Path, approvers: &Approvers) -> Result<Vec<Waiver>, XtaskError> {
    parse_waivers(&std::fs::read_to_string(path)?, approvers)
}

pub fn parse_approvers(text: &str, strict: bool) -> Result<Approvers, XtaskError> {
    let raw: RawApprovers = toml::from_str(text).map_err(|err| invalid("approvers", err))?;
    let mut seen = BTreeSet::new();
    for name in &raw.approvers {
        if blank(name) {
            return Err(invalid("approvers", "empty approver name"));
        }
        if !seen.insert(name.as_str()) {
            return Err(invalid("approvers", format!("duplicate approver `{name}`")));
        }
    }
    if strict && raw.approvers.is_empty() {
        return Err(invalid(
            "approvers",
            "the approver list is empty and strict mode fails closed",
        ));
    }
    Ok(Approvers(raw.approvers))
}

pub fn load_approvers(path: &Path, strict: bool) -> Result<Approvers, XtaskError> {
    parse_approvers(&std::fs::read_to_string(path)?, strict)
}
