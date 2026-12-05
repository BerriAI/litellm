use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::Deserialize;

use crate::XtaskError;
use crate::parity::gate::{
    Evaluation, ParityFinding, Profile, Report, RunArtifact, check_counts, evaluate,
};
use crate::parity::ledger::{Approvers, Ledger, load_approvers, load_waivers, parse_waivers};
use crate::parity::ratchet::{
    compare, compare_waivers, is_ancestor, load_at, load_rc_report, waiver_findings,
};
use crate::parity::results::load as load_run;
use crate::parity::rows::{extract_all, extract_base_rows};
use crate::repo::{git_text, tip_valid};

pub const USAGE: &str = "usage: xtask parity --profile rc|cutover --design <path> --ledger <path> --runs <dir>... [--against <rev>] [--rc-report <file>] [--out <file>]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    pub profile: Profile,
    pub design: PathBuf,
    pub ledger: PathBuf,
    pub runs: Vec<PathBuf>,
    pub against: Option<String>,
    pub rc_report: Option<PathBuf>,
    pub out: Option<PathBuf>,
}

fn usage_error() -> XtaskError {
    XtaskError::Parity(USAGE.to_owned())
}

pub fn parse_args(flags: &[String]) -> Result<Args, XtaskError> {
    let mut profile = None;
    let mut design = None;
    let mut ledger = None;
    let mut runs = Vec::new();
    let mut against = None;
    let mut rc_report = None;
    let mut out = None;
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        let value = iter.next().ok_or_else(usage_error)?;
        match flag.as_str() {
            "--profile" => {
                profile = Some(match value.as_str() {
                    "rc" => Profile::Rc,
                    "cutover" => Profile::Cutover,
                    _ => return Err(usage_error()),
                });
            }
            "--design" => design = Some(PathBuf::from(value)),
            "--ledger" => ledger = Some(PathBuf::from(value)),
            "--runs" => runs.push(PathBuf::from(value)),
            "--against" => against = Some(value.clone()),
            "--rc-report" => rc_report = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            _ => return Err(usage_error()),
        }
    }
    let args = Args {
        profile: profile.ok_or_else(usage_error)?,
        design: design.ok_or_else(usage_error)?,
        ledger: ledger.ok_or_else(usage_error)?,
        runs,
        against,
        rc_report,
        out,
    };
    if args.profile == Profile::Cutover && (args.against.is_some() || args.rc_report.is_none()) {
        return Err(XtaskError::Parity(
            "cutover takes --rc-report and never --against".to_owned(),
        ));
    }
    Ok(args)
}

#[derive(Deserialize)]
struct RunReport {
    started_at: String,
    source_tip: String,
}

fn rel(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}

pub fn load_run_artifact(root: &Path, dir: &Path, head: &str) -> Result<RunArtifact, XtaskError> {
    let report: RunReport =
        serde_json::from_str(&std::fs::read_to_string(dir.join("report.json"))?)
            .map_err(|err| XtaskError::Parity(format!("{}: {err}", dir.display())))?;
    let started_at: Timestamp = report
        .started_at
        .parse()
        .map_err(|err| XtaskError::Parity(format!("{}: started_at: {err}", dir.display())))?;
    build_run_artifact(root, dir, head, started_at, report.source_tip)
}

/// A run artifact from the libtest files of `dir`, with the start time and source tip given by the
/// caller: the run in progress has no `report.json` before the report stage writes it.
pub fn build_run_artifact(
    root: &Path,
    dir: &Path,
    head: &str,
    started_at: Timestamp,
    source_tip: String,
) -> Result<RunArtifact, XtaskError> {
    let skipped = dir.join("skipped.tsv");
    let run = load_run(
        &dir.join("list.txt"),
        &dir.join("run.txt"),
        skipped.exists().then_some(skipped.as_path()),
    )?;
    let tip_valid = tip_valid(root, &source_tip, head)?;
    Ok(RunArtifact {
        run,
        started_at,
        source_tip,
        tip_valid,
    })
}

fn ratchet_findings(
    root: &Path,
    args: &Args,
    head: &str,
    ledger: &Ledger,
    waivers: &[crate::parity::ledger::Waiver],
    approvers: &Approvers,
    head_rows: &[crate::parity::rows::Row],
) -> Result<Vec<ParityFinding>, XtaskError> {
    let base_rev = match (&args.rc_report, &args.against) {
        (Some(path), _) => {
            let report = load_rc_report(path)?;
            if !is_ancestor(root, &report.head_at_report, head)? {
                return Err(XtaskError::Parity(format!(
                    "rc report head `{}` is not an ancestor of HEAD",
                    report.head_at_report
                )));
            }
            report.head_at_report
        }
        (None, Some(rev)) => rev.clone(),
        (None, None) => return Ok(Vec::new()),
    };
    let ledger_rel = rel(root, &args.ledger);
    let waivers_rel = rel(root, &args.ledger.with_file_name("waivers.toml"));
    let design_rel = rel(root, &args.design);
    let base_ledger = Ledger::parse(&load_at(root, &base_rev, &ledger_rel)?)?;
    let base_rows = extract_base_rows(&load_at(root, &base_rev, &design_rel)?)?;
    let base_waivers = parse_waivers(&load_at(root, &base_rev, &waivers_rel)?, approvers)?;
    let mut findings = compare(&base_ledger, ledger, &base_rows, head_rows);
    findings.extend(compare_waivers(&base_waivers, waivers));
    Ok(findings)
}

pub fn run(root: &Path, args: &Args, as_of: Timestamp) -> Result<Report, XtaskError> {
    run_with_current(root, args, as_of, None)
}

/// As [`run`], with the artifact of the run in progress added to the runs read from `args.runs`.
pub fn run_with_current(
    root: &Path,
    args: &Args,
    as_of: Timestamp,
    current: Option<RunArtifact>,
) -> Result<Report, XtaskError> {
    let strict = args.profile == Profile::Cutover;
    let inventory = extract_all(&std::fs::read_to_string(&args.design)?)?;
    let ledger = Ledger::load(&args.ledger)?;
    let approvers_path = args.ledger.with_file_name("approvers.toml");
    let approvers = load_approvers(&approvers_path, strict)?;
    let waivers = load_waivers(&args.ledger.with_file_name("waivers.toml"), &approvers)?;
    let head = git_text(root, &["rev-parse", "HEAD"])?.trim().to_owned();
    let mut runs = args
        .runs
        .iter()
        .map(|dir| load_run_artifact(root, dir, &head))
        .collect::<Result<Vec<_>, _>>()?;
    runs.extend(current);
    let artifact_ok = |artifact: &str| root.join(artifact).exists();
    let mut report = evaluate(
        &inventory.rows,
        &Evaluation {
            ledger: &ledger,
            waivers: &waivers,
            approvers: &approvers,
            runs: &runs,
            profile: args.profile,
            as_of,
            artifact_ok: &artifact_ok,
        },
    );
    report.findings.extend(check_counts(&inventory, &ledger));
    report.findings.extend(waiver_findings(
        root,
        &rel(root, &args.ledger.with_file_name("waivers.toml")),
        &waivers,
        &approvers,
    )?);
    report.findings.extend(ratchet_findings(
        root,
        args,
        &head,
        &ledger,
        &waivers,
        &approvers,
        &inventory.rows,
    )?);
    Ok(report)
}

pub fn print_report(report: &Report) {
    for finding in &report.findings {
        println!(
            "{:?} {} {}{}",
            finding.rule,
            finding.row.as_deref().unwrap_or("-"),
            finding.detail,
            if finding.blocking {
                ""
            } else {
                " (non-blocking)"
            }
        );
    }
    println!(
        "accepted={} not_applicable={} open={} coarse={}",
        report.accepted,
        report.not_applicable,
        report.open.len(),
        report.coarse_rows.len()
    );
}

pub fn report_json(report: &Report) -> serde_json::Value {
    serde_json::json!({
        "accepted": report.accepted,
        "not_applicable": report.not_applicable,
        "open": report.open,
        "coarse_rows": report.coarse_rows,
        "findings": report.findings.iter().map(|finding| serde_json::json!({
            "rule": format!("{:?}", finding.rule),
            "row": finding.row,
            "detail": finding.detail,
            "blocking": finding.blocking,
        })).collect::<Vec<_>>(),
    })
}
