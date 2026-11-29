use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestOutcome {
    Ok,
    Failed,
    Ignored,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkipRow {
    pub test: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    pub listed: BTreeSet<String>,
    pub outcomes: BTreeMap<String, TestOutcome>,
    pub skipped: Vec<SkipRow>,
}

fn results_error(detail: impl std::fmt::Display) -> XtaskError {
    XtaskError::Parity(format!("test results: {detail}"))
}

pub fn parse_list(text: &str) -> BTreeSet<String> {
    text.lines()
        .filter_map(|line| line.strip_suffix(": test"))
        .map(str::to_owned)
        .collect()
}

fn is_slow_notice(line: &str) -> bool {
    line.starts_with("test ") && line.contains(" has been running for over ")
}

fn parse_outcome_line(line: &str) -> Result<(String, TestOutcome), XtaskError> {
    let body = line
        .strip_prefix("test ")
        .ok_or_else(|| results_error(format!("unrecognised line `{line}`")))?;
    let (id, verdict) = body
        .split_once(" ... ")
        .ok_or_else(|| results_error(format!("unrecognised test line `{line}`")))?;
    let outcome = match verdict.trim() {
        "ok" => TestOutcome::Ok,
        "FAILED" => TestOutcome::Failed,
        other if other == "ignored" || other.starts_with("ignored, ") => TestOutcome::Ignored,
        other => {
            return Err(results_error(format!(
                "unrecognised outcome `{other}` for `{id}`"
            )));
        }
    };
    Ok((id.to_owned(), outcome))
}

pub fn parse_run(text: &str) -> Result<BTreeMap<String, TestOutcome>, XtaskError> {
    let mut outcomes = BTreeMap::new();
    let mut in_failures = false;
    for line in text.lines() {
        if line.starts_with("failures:") {
            in_failures = true;
            continue;
        }
        if line.starts_with("test result:") {
            in_failures = false;
            continue;
        }
        if in_failures || is_slow_notice(line) || !line.starts_with("test ") {
            continue;
        }
        let (id, outcome) = parse_outcome_line(line)?;
        outcomes.insert(id, outcome);
    }
    Ok(outcomes)
}

pub fn parse_skipped(tsv: &str) -> Result<Vec<SkipRow>, XtaskError> {
    tsv.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let (test, reason) = line
                .split_once('\t')
                .ok_or_else(|| results_error(format!("skipped row without a tab `{line}`")))?;
            if test.trim().is_empty() || reason.trim().is_empty() {
                return Err(results_error(format!(
                    "skipped row with an empty cell `{line}`"
                )));
            }
            Ok(SkipRow {
                test: test.to_owned(),
                reason: reason.to_owned(),
            })
        })
        .collect()
}

fn read(path: &Path) -> Result<String, XtaskError> {
    std::fs::read_to_string(path).map_err(|err| results_error(format!("{}: {err}", path.display())))
}

pub fn load(list: &Path, run: &Path, skipped: Option<&Path>) -> Result<Run, XtaskError> {
    let skipped = match skipped {
        Some(path) => parse_skipped(&read(path)?)?,
        None => Vec::new(),
    };
    Ok(Run {
        listed: parse_list(&read(list)?),
        outcomes: parse_run(&read(run)?)?,
        skipped,
    })
}
