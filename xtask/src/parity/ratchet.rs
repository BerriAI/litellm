use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

use serde::Deserialize;

use crate::XtaskError;
use crate::parity::gate::{ParityFinding, ParityRule};
use crate::parity::ledger::{Approvers, Ledger, Waiver};
use crate::parity::rows::{Row, RowStatus};
use crate::repo::git_text;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct RcReport {
    pub source_tip: String,
    pub head_at_report: String,
}

pub fn load_rc_report(path: &Path) -> Result<RcReport, XtaskError> {
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(&text)
        .map_err(|err| XtaskError::Parity(format!("rc report `{}`: {err}", path.display())))
}

pub fn load_at(root: &Path, rev: &str, rel: &str) -> Result<String, XtaskError> {
    git_text(root, &["show", &format!("{rev}:{rel}")])
}

pub fn introducing_author(root: &Path, rel: &str, key: &str) -> Result<String, XtaskError> {
    let needle = format!("-S{key}");
    let authors = git_text(
        root,
        &["log", "--reverse", "--format=%an", &needle, "--", rel],
    )?;
    authors
        .lines()
        .next()
        .map(str::to_owned)
        .ok_or_else(|| XtaskError::Parity(format!("no commit introduces `{key}` in `{rel}`")))
}

pub fn is_ancestor(root: &Path, ancestor: &str, descendant: &str) -> Result<bool, XtaskError> {
    let status = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["merge-base", "--is-ancestor", ancestor, descendant])
        .status()?;
    match status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        other => Err(XtaskError::Git {
            status: other.unwrap_or(-1),
            stderr: format!("merge-base --is-ancestor {ancestor} {descendant} failed"),
        }),
    }
}

fn ratchet(row: &str, detail: impl Into<String>) -> ParityFinding {
    ParityFinding {
        rule: ParityRule::R8Ratchet,
        row: Some(row.to_owned()),
        detail: detail.into(),
        blocking: true,
    }
}

fn tests_by_row(
    ledger: &Ledger,
    rows: &[Row],
) -> Result<BTreeMap<String, BTreeSet<String>>, XtaskError> {
    let ids: BTreeSet<String> = rows.iter().map(|row| row.id.0.clone()).collect();
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (row, evidence) in ledger.expand(&ids)? {
        let tests = out.entry(row).or_default();
        tests.extend(evidence.iter().flat_map(|item| item.tests.iter().cloned()));
    }
    Ok(out)
}

/// Whether `row` was accepted at the baseline: its design status is 已验收, or it has no status
/// cell ([`RowStatus::FromEvidence`]) and the baseline ledger names it. `tests` is the baseline's
/// [`tests_by_row`], which holds an entry for every row with evidence.
fn accepted_at(row: &Row, tests: &BTreeMap<String, BTreeSet<String>>) -> bool {
    match row.status.0 {
        RowStatus::Accepted => true,
        RowStatus::FromEvidence => tests.contains_key(&row.id.0),
        RowStatus::NotStarted
        | RowStatus::InProgress
        | RowStatus::NotApplicable
        | RowStatus::ToVerify => false,
    }
}

pub fn compare(
    base: &Ledger,
    head: &Ledger,
    base_rows: &[Row],
    head_rows: &[Row],
) -> Vec<ParityFinding> {
    let base_tests = match tests_by_row(base, base_rows) {
        Ok(tests) => tests,
        Err(err) => {
            return vec![ratchet(
                "baseline",
                format!("baseline ledger is invalid: {err}"),
            )];
        }
    };
    let head_tests = match tests_by_row(head, head_rows) {
        Ok(tests) => tests,
        Err(err) => return vec![ratchet("head", format!("head ledger is invalid: {err}"))],
    };
    let head_ids: BTreeSet<&str> = head_rows.iter().map(|row| row.id.0.as_str()).collect();
    let empty = BTreeSet::new();
    base_rows
        .iter()
        .filter(|row| accepted_at(row, &base_tests))
        .filter_map(|row| {
            let id = row.id.0.as_str();
            if !head_ids.contains(id) {
                return Some(ratchet(id, "accepted row was removed from the design"));
            }
            if row.status.0 == RowStatus::FromEvidence && !head_tests.contains_key(id) {
                return Some(ratchet(
                    id,
                    "row accepted through its evidence lost every evidence entry",
                ));
            }
            let before = base_tests.get(id).unwrap_or(&empty);
            let after = head_tests.get(id).unwrap_or(&empty);
            let lost: Vec<&String> = before.difference(after).collect();
            (!lost.is_empty())
                .then(|| ratchet(id, format!("evidence test ids were dropped: {lost:?}")))
        })
        .collect()
}

pub fn compare_waivers(base: &[Waiver], head: &[Waiver]) -> Vec<ParityFinding> {
    let kept: BTreeSet<&str> = head.iter().map(|waiver| waiver.row.as_str()).collect();
    base.iter()
        .filter(|waiver| !kept.contains(waiver.row.as_str()))
        .map(|waiver| ratchet(&waiver.row, "waiver entry was removed"))
        .collect()
}

pub fn waiver_findings(
    root: &Path,
    rel: &str,
    waivers: &[Waiver],
    approvers: &Approvers,
) -> Result<Vec<ParityFinding>, XtaskError> {
    let mut out = Vec::new();
    for waiver in waivers {
        let reject = |detail: String| ParityFinding {
            rule: ParityRule::R4NoWaiver,
            row: Some(waiver.row.clone()),
            detail,
            blocking: true,
        };
        if !approvers.0.contains(&waiver.approver) {
            out.push(reject(format!(
                "approver `{}` is not in the approvers list",
                waiver.approver
            )));
        }
        if !approvers.holds_every_role(&waiver.proposer)
            && introducing_author(root, rel, &waiver.row)? == waiver.proposer
        {
            out.push(reject(format!(
                "waiver was introduced by its proposer `{}`",
                waiver.proposer
            )));
        }
    }
    Ok(out)
}
