use serde::Deserialize;

use crate::XtaskError;
use crate::parity::gate::{ParityFinding, ParityRule};

#[derive(Debug, Clone, PartialEq)]
pub struct Threshold {
    pub prefix: &'static str,
    pub min_percent: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Thresholds(pub Vec<Threshold>);

impl Thresholds {
    pub fn design_section_11() -> Thresholds {
        Thresholds(vec![
            Threshold {
                prefix: "crates/domain/src/",
                min_percent: 100.0,
            },
            Threshold {
                prefix: "crates/app/src/admission/",
                min_percent: 100.0,
            },
            Threshold {
                prefix: "crates/app/src/billing/",
                min_percent: 100.0,
            },
            Threshold {
                prefix: "crates/app/src/router/",
                min_percent: 100.0,
            },
            Threshold {
                prefix: "crates/app/src/",
                min_percent: 90.0,
            },
        ])
    }

    fn for_path(&self, path: &str) -> Option<&Threshold> {
        self.0
            .iter()
            .filter(|threshold| path.starts_with(threshold.prefix))
            .max_by_key(|threshold| threshold.prefix.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exception {
    pub path: String,
    pub lines: Vec<u32>,
    pub reason: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawExceptions {
    #[serde(default)]
    exception: Vec<Exception>,
}

pub fn parse_exceptions(text: &str) -> Result<Vec<Exception>, XtaskError> {
    let raw: RawExceptions = toml::from_str(text)
        .map_err(|err| XtaskError::Parity(format!("coverage exceptions: {err}")))?;
    for exception in &raw.exception {
        if exception.reason.trim().is_empty()
            || exception.path.trim().is_empty()
            || exception.lines.is_empty()
        {
            return Err(XtaskError::Parity(format!(
                "coverage exception for `{}` needs a path, lines and a reason",
                exception.path
            )));
        }
    }
    Ok(raw.exception)
}

struct FileLines {
    path: String,
    count: u64,
    covered: u64,
}

fn relative(filename: &str) -> &str {
    filename
        .find("/crates/")
        .and_then(|at| filename.get(at + 1..))
        .unwrap_or(filename)
}

fn file_lines(summary: &serde_json::Value) -> Result<Vec<FileLines>, XtaskError> {
    let files = summary
        .pointer("/data/0/files")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| XtaskError::Parity("llvm-cov summary has no data[0].files".to_owned()))?;
    files
        .iter()
        .map(|file| {
            let filename = file
                .get("filename")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    XtaskError::Parity("llvm-cov file entry has no filename".to_owned())
                })?;
            let number = |key: &str| {
                file.pointer(&format!("/summary/lines/{key}"))
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| XtaskError::Parity(format!("`{filename}` has no lines.{key}")))
            };
            Ok(FileLines {
                path: relative(filename).to_owned(),
                count: number("count")?,
                covered: number("covered")?,
            })
        })
        .collect()
}

fn percent(count: u64, covered: u64) -> f64 {
    if count == 0 {
        return 100.0;
    }
    covered as f64 * 100.0 / count as f64
}

pub fn check(
    summary: &serde_json::Value,
    thresholds: &Thresholds,
    exceptions: &[Exception],
) -> Result<Vec<ParityFinding>, XtaskError> {
    let mut findings = Vec::new();
    for file in file_lines(summary)? {
        let Some(threshold) = thresholds.for_path(&file.path) else {
            continue;
        };
        let excepted: u64 = exceptions
            .iter()
            .filter(|exception| file.path.ends_with(&exception.path))
            .map(|exception| exception.lines.len() as u64)
            .sum();
        let covered = (file.covered + excepted).min(file.count);
        let actual = percent(file.count, covered);
        if actual + f64::EPSILON < threshold.min_percent {
            findings.push(ParityFinding {
                rule: ParityRule::R3TestNotPassed,
                row: None,
                detail: format!(
                    "{} line coverage {actual:.2}% is below {:.0}% ({} of {} lines, {excepted} excepted)",
                    file.path, threshold.min_percent, file.covered, file.count
                ),
                blocking: true,
            });
        }
    }
    Ok(findings)
}
