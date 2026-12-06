use std::collections::{BTreeMap, BTreeSet};

use jiff::Timestamp;

use crate::parity::ledger::{Approvers, Evidence, Freshness, Ledger, Waiver};
use crate::parity::results::{Run, TestOutcome};
use crate::parity::rows::{Inventory, Row, RowStatus};

const PLACEHOLDER_REASONS: [&str; 8] = ["附理由", "理由", "待补", "tbd", "无", "同上", "n/a", "-"];
const HOURS_72_SECONDS: i64 = 72 * 3600;
const DAYS_7_SECONDS: i64 = 7 * 24 * 3600;
const SELECTOR_FORBIDDEN_PREFIXES: [&str; 2] = ["A1:", "A2-"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Rc,
    Cutover,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityRule {
    R1MissingStatus,
    R2NotAccepted,
    R3EvidenceMissing,
    R3TestNotPassed,
    R4ReasonMissing,
    R4ReasonPlaceholder,
    R4NoWaiver,
    R5Orphan,
    R6Stale,
    R7CredentialsNotReady,
    R8Ratchet,
    R9Counts,
    R10EnterpriseGate,
    R11SelectorNotAllowed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityFinding {
    pub rule: ParityRule,
    pub row: Option<String>,
    pub detail: String,
    pub blocking: bool,
}

#[derive(Debug, Clone)]
pub struct RunArtifact {
    pub run: Run,
    pub started_at: Timestamp,
    pub source_tip: String,
    pub tip_valid: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub findings: Vec<ParityFinding>,
    pub accepted: usize,
    pub not_applicable: usize,
    pub open: Vec<String>,
    pub coarse_rows: Vec<String>,
}

impl Report {
    pub fn blocking(&self) -> bool {
        self.findings.iter().any(|finding| finding.blocking)
    }
}

fn finding(rule: ParityRule, row: &str, detail: impl Into<String>) -> ParityFinding {
    ParityFinding {
        rule,
        row: Some(row.to_owned()),
        detail: detail.into(),
        blocking: true,
    }
}

fn window_seconds(fresh: Freshness) -> i64 {
    match fresh {
        Freshness::Hours72 => HOURS_72_SECONDS,
        Freshness::Days7 => DAYS_7_SECONDS,
    }
}

pub fn passed_in(run: &Run, test: &str) -> bool {
    run.listed.contains(test)
        && run.outcomes.get(test) == Some(&TestOutcome::Ok)
        && !run.skipped.iter().any(|skip| skip.test == test)
}

fn evidence_findings(
    row: &str,
    evidence: &Evidence,
    runs: &[RunArtifact],
    as_of: Timestamp,
    artifact_ok: &dyn Fn(&str) -> bool,
) -> Vec<ParityFinding> {
    let valid: Vec<&RunArtifact> = runs.iter().filter(|run| run.tip_valid).collect();
    let mut out = Vec::new();
    if let Some(artifact) = evidence.artifact.as_deref()
        && !artifact_ok(artifact)
    {
        out.push(finding(
            ParityRule::R3TestNotPassed,
            row,
            format!(
                "evidence `{}` artifact `{artifact}` is missing or its source tip is not valid",
                evidence.id
            ),
        ));
    }
    let window = window_seconds(evidence.fresh);
    for test in &evidence.tests {
        let passing: Vec<&&RunArtifact> = valid
            .iter()
            .filter(|run| passed_in(&run.run, test))
            .collect();
        if passing.is_empty() {
            out.push(finding(
                ParityRule::R3TestNotPassed,
                row,
                format!(
                    "evidence `{}` test `{test}` has no passing, listed, unskipped run on a valid source tip",
                    evidence.id
                ),
            ));
        } else if !passing
            .iter()
            .any(|run| as_of.as_second() - run.started_at.as_second() <= window)
        {
            out.push(finding(
                ParityRule::R6Stale,
                row,
                format!(
                    "evidence `{}` test `{test}` last passed outside its freshness window",
                    evidence.id
                ),
            ));
        }
    }
    out
}

fn reason_findings(row: &Row, waivers: &[Waiver], approvers: &Approvers) -> Vec<ParityFinding> {
    let id = row.id.0.as_str();
    let reason = row.status.1.as_deref().map_or("", str::trim);
    let mut out = Vec::new();
    if reason.is_empty() {
        out.push(finding(
            ParityRule::R4ReasonMissing,
            id,
            "not applicable without a reason",
        ));
    } else if PLACEHOLDER_REASONS.contains(&reason.to_lowercase().as_str()) {
        out.push(finding(
            ParityRule::R4ReasonPlaceholder,
            id,
            format!("reason `{reason}` is a placeholder"),
        ));
    }
    let waived = waivers.iter().any(|waiver| {
        waiver.row == id
            && (waiver.approver != waiver.proposer || approvers.holds_every_role(&waiver.approver))
            && approvers.0.contains(&waiver.approver)
    });
    if !waived && !row.marker {
        out.push(finding(
            ParityRule::R4NoWaiver,
            id,
            "not applicable needs a waiver from a listed approver or a design decision marker",
        ));
    }
    out
}

fn selector_findings(ledger: &Ledger, profile: Profile) -> Vec<ParityFinding> {
    if profile != Profile::Cutover {
        return Vec::new();
    }
    ledger
        .evidence
        .iter()
        .flat_map(|evidence| {
            evidence
                .rows
                .iter()
                .filter(|entry| {
                    entry.ends_with('*')
                        && SELECTOR_FORBIDDEN_PREFIXES
                            .iter()
                            .any(|prefix| entry.starts_with(prefix))
                })
                .map(|entry| ParityFinding {
                    rule: ParityRule::R11SelectorNotAllowed,
                    row: None,
                    detail: format!(
                        "evidence `{}` uses selector `{entry}` on appendix A.1 or A.2 rows",
                        evidence.id
                    ),
                    blocking: true,
                })
        })
        .collect()
}

fn coarse_rows(ledger: &Ledger, ids: &BTreeSet<String>) -> Vec<String> {
    let matched: BTreeSet<&String> = ledger
        .evidence
        .iter()
        .flat_map(|evidence| evidence.rows.iter())
        .filter_map(|entry| entry.strip_suffix('*'))
        .flat_map(|prefix| ids.iter().filter(move |id| id.starts_with(prefix)))
        .collect();
    matched.into_iter().cloned().collect()
}

pub struct Evaluation<'a> {
    pub ledger: &'a Ledger,
    pub waivers: &'a [Waiver],
    pub approvers: &'a Approvers,
    pub runs: &'a [RunArtifact],
    pub profile: Profile,
    pub as_of: Timestamp,
    pub artifact_ok: &'a dyn Fn(&str) -> bool,
}

pub fn evaluate(inv: &[Row], input: &Evaluation<'_>) -> Report {
    let Evaluation {
        ledger,
        waivers,
        approvers,
        runs,
        profile,
        as_of,
        artifact_ok,
    } = *input;
    let ids: BTreeSet<String> = inv.iter().map(|row| row.id.0.clone()).collect();
    let expanded = match ledger.expand(&ids) {
        Ok(expanded) => expanded,
        Err(err) => {
            return Report {
                findings: vec![ParityFinding {
                    rule: ParityRule::R5Orphan,
                    row: None,
                    detail: err.to_string(),
                    blocking: true,
                }],
                accepted: 0,
                not_applicable: 0,
                open: Vec::new(),
                coarse_rows: Vec::new(),
            };
        }
    };
    let none: Vec<&Evidence> = Vec::new();
    let mut report = Report {
        findings: selector_findings(ledger, profile),
        accepted: 0,
        not_applicable: 0,
        open: Vec::new(),
        coarse_rows: coarse_rows(ledger, &ids),
    };
    for row in inv {
        let id = row.id.0.as_str();
        let evidence = expanded.get(id).unwrap_or(&none);
        match (row.status.0, evidence.is_empty()) {
            (RowStatus::NotStarted | RowStatus::InProgress | RowStatus::ToVerify, _)
            | (RowStatus::FromEvidence, true) => {
                report.open.push(id.to_owned());
                let detail = if row.status.0 == RowStatus::FromEvidence {
                    "row has no status cell and no evidence entry"
                } else {
                    "row is not accepted"
                };
                report.findings.push(ParityFinding {
                    rule: ParityRule::R2NotAccepted,
                    row: Some(id.to_owned()),
                    detail: detail.to_owned(),
                    blocking: profile == Profile::Cutover,
                });
            }
            (RowStatus::NotApplicable, _) => {
                report.not_applicable += 1;
                report
                    .findings
                    .extend(reason_findings(row, waivers, approvers));
            }
            (RowStatus::Accepted, _) | (RowStatus::FromEvidence, false) => {
                report.accepted += 1;
                report
                    .findings
                    .extend(accepted_findings(row, evidence, runs, as_of, artifact_ok));
            }
        }
    }
    report
}

fn accepted_findings(
    row: &Row,
    evidence: &[&Evidence],
    runs: &[RunArtifact],
    as_of: Timestamp,
    artifact_ok: &dyn Fn(&str) -> bool,
) -> Vec<ParityFinding> {
    let id = row.id.0.as_str();
    let mut out = Vec::new();
    if evidence.is_empty() {
        out.push(finding(
            ParityRule::R3EvidenceMissing,
            id,
            "accepted row has no evidence",
        ));
    }
    for item in evidence {
        out.extend(evidence_findings(id, item, runs, as_of, artifact_ok));
    }
    if row.credentials_ready == Some(false) {
        out.push(finding(
            ParityRule::R7CredentialsNotReady,
            id,
            "accepted provider row whose credentials are not ready",
        ));
    }
    if row.enterprise && !evidence.iter().any(|item| item.license_gate) {
        out.push(finding(
            ParityRule::R10EnterpriseGate,
            id,
            "enterprise row has no license gate evidence",
        ));
    }
    out
}

pub fn check_counts(inventory: &Inventory, ledger: &Ledger) -> Vec<ParityFinding> {
    let mut per_domain: BTreeMap<u8, usize> = BTreeMap::new();
    for row in &inventory.rows {
        let domain = row
            .id
            .0
            .strip_prefix("A2-g")
            .and_then(|rest| rest.split_once(':'))
            .and_then(|(number, _)| number.parse::<u8>().ok());
        if let Some(domain) = domain {
            *per_domain.entry(domain).or_default() += 1;
        }
    }
    let mut out: Vec<ParityFinding> = inventory
        .a2_domain_counts
        .iter()
        .filter(|(domain, stated)| per_domain.get(domain).copied().unwrap_or(0) != *stated)
        .map(|(domain, stated)| ParityFinding {
            rule: ParityRule::R9Counts,
            row: None,
            detail: format!(
                "appendix A.2 domain g{domain:02} states {stated} rows but {} were extracted",
                per_domain.get(domain).copied().unwrap_or(0)
            ),
            blocking: true,
        })
        .collect();
    let a1_rows = inventory
        .rows
        .iter()
        .filter(|row| row.id.0.starts_with("A1:"))
        .count();
    if a1_rows != inventory.a1_stated_count {
        out.push(ParityFinding {
            rule: ParityRule::R9Counts,
            row: None,
            detail: format!(
                "appendix A.1 states {} providers but {a1_rows} rows were extracted",
                inventory.a1_stated_count
            ),
            blocking: true,
        });
    }
    if inventory.baseline_commit != ledger.meta_baseline {
        out.push(ParityFinding {
            rule: ParityRule::R9Counts,
            row: None,
            detail: format!(
                "ledger baseline `{}` differs from the design baseline `{}`",
                ledger.meta_baseline, inventory.baseline_commit
            ),
            blocking: true,
        });
    }
    out
}
