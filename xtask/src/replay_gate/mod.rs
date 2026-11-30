//! The offline replay acceptance gate of adr_010: the sample floor `N_min` (section 2), the
//! replay results, and the checks of sections 6 and 7 over the batch manifests.

pub mod manifest;
pub mod o2;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::Deserialize;

use crate::XtaskError;
use crate::parity::rows::{Row, RowStatus};
use crate::repo::{git_text, tip_valid};
use manifest::Manifest;

/// The appendix A.1 endpoint abbreviations of the Call-shape families that offline replay covers
/// (adr_010 section 2).
pub const CALL_SHAPE_ENDPOINTS: [&str; 17] = [
    "chat", "msg", "resp", "tc", "emb", "img", "imgedit", "imgvar", "stt", "tts", "rerank", "ocr",
    "search", "mod", "gc", "int", "ct",
];

const SAMPLE_PROVIDER_MIN: u64 = 10;
const OTHER_PROVIDER_MIN: u64 = 3;
const STREAM_TRUNCATIONS_PER_STREAM_CELL: u64 = 2;
const REQUIRED_ERROR_CLASSES: u64 = 3;
const CONTEXT_WINDOW_CLASS: u64 = 1;
const BRIDGE_SUCCESSES_PER_MODE: u64 = 2;
const STREAM_MODES: u64 = 2;
const CLIENT_PROTOCOLS: u64 = 2;
const ROUTING_PATTERNS: u64 = 6;
const BRIDGE_COUNT: u64 = 18;
/// A cell must have been recorded within this many days of the cut-over run (adr_010 section 3).
pub const FRESHNESS_DAYS: i64 = 90;
const SECONDS_PER_DAY: i64 = 86_400;

/// A pinned-catalog field name that marks a price tier.
const TIERED_PRICING_FIELD: &str = "tiered_pricing";

/// One `(provider, family)` pair of appendix A.1 with the facts the ADR leaves to the provider
/// specs. `None` means the fact was not derived from A.1, the catalog or the design.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellFacts {
    pub provider: String,
    pub family: String,
    pub sample_provider: bool,
    /// `(non_stream, stream)` modes the provider declares for the family.
    pub modes: Option<(bool, bool)>,
    /// Number of priced meters the pair can produce.
    pub meters: Option<u64>,
    /// Whether the family is token-metered (decides the `context_window` error class).
    pub token_metered: Option<bool>,
}

/// Everything the `N_min` formula reads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Scope {
    pub cells: Vec<CellFacts>,
    pub tiers: u64,
    /// Number of section 6.5 rows a Call request can hit.
    pub gateway_error_rows: Option<u64>,
    pub bridge_lossy_rows: u64,
}

/// An input of the formula that no source named by the ADR provides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OpenInput {
    StreamModes,
    Meters,
    TokenMeteredFamilies,
    GatewayErrorRows,
}

impl OpenInput {
    fn describe(self) -> &'static str {
        match self {
            OpenInput::StreamModes => "the modes each provider declares per family",
            OpenInput::Meters => "the priced meters each provider and family can produce",
            OpenInput::TokenMeteredFamilies => "which families are token-metered",
            OpenInput::GatewayErrorRows => "the section 6.5 rows a Call request can hit",
        }
    }
}

/// The floor of adr_010 section 2, term by term. `open` lists the inputs that could not be
/// derived; while it is not empty the floor is undefined and the gate fails closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NMin {
    pub terms: Vec<(&'static str, u64)>,
    pub open: Vec<OpenInput>,
    pub pairs: Vec<(String, String, u64)>,
}

impl NMin {
    /// The floor, only when every input of the formula is known.
    pub fn floor(&self) -> Option<u64> {
        self.open
            .is_empty()
            .then(|| self.terms.iter().map(|(_, count)| count).sum())
    }

    fn open_text(&self) -> String {
        self.open
            .iter()
            .map(|input| input.describe())
            .collect::<Vec<_>>()
            .join("; ")
    }
}

fn success_minimum(cell: &CellFacts) -> u64 {
    if cell.sample_provider {
        SAMPLE_PROVIDER_MIN
    } else {
        OTHER_PROVIDER_MIN
    }
}

fn sum_known<T>(items: &[T], value: impl Fn(&T) -> Option<u64>) -> Option<u64> {
    items.iter().map(value).sum()
}

/// Evaluates the formula over `scope`: terms whose inputs are all known are returned, the others
/// are reported as open.
pub fn evaluate_scope(scope: &Scope) -> (Vec<(&'static str, u64)>, Vec<OpenInput>) {
    let mut terms: Vec<(&'static str, u64)> = Vec::new();
    let mut open: BTreeSet<OpenInput> = BTreeSet::new();
    let pairs = scope.cells.len() as u64;
    let success = sum_known(&scope.cells, |cell| {
        let (non_stream, stream) = cell.modes?;
        Some((u64::from(non_stream) + u64::from(stream)) * success_minimum(cell))
    });
    let stream_cells = sum_known(&scope.cells, |cell| Some(u64::from(cell.modes?.1)));
    match (success, stream_cells) {
        (Some(success), Some(stream_cells)) => {
            terms.push(("success", success));
            terms.push((
                "stream_truncation",
                STREAM_TRUNCATIONS_PER_STREAM_CELL * stream_cells,
            ));
        }
        _ => {
            open.insert(OpenInput::StreamModes);
        }
    }
    match sum_known(&scope.cells, |cell| cell.meters) {
        Some(meters) => terms.push(("meter_coverage", meters)),
        None => {
            open.insert(OpenInput::Meters);
        }
    }
    terms.push(("required_errors", REQUIRED_ERROR_CLASSES * pairs));
    match sum_known(&scope.cells, |cell| {
        Some(CONTEXT_WINDOW_CLASS * u64::from(cell.token_metered?))
    }) {
        Some(context_window) => terms.push(("context_window_errors", context_window)),
        None => {
            open.insert(OpenInput::TokenMeteredFamilies);
        }
    }
    terms.push(("tier_coverage", scope.tiers));
    match scope.gateway_error_rows {
        Some(rows) => terms.push(("gateway_errors", rows * CLIENT_PROTOCOLS)),
        None => {
            open.insert(OpenInput::GatewayErrorRows);
        }
    }
    terms.push((
        "bridges",
        scope.bridge_lossy_rows + BRIDGE_SUCCESSES_PER_MODE * STREAM_MODES * BRIDGE_COUNT,
    ));
    terms.push(("routing", ROUTING_PATTERNS * CLIENT_PROTOCOLS));
    (terms, open.into_iter().collect())
}

fn parenthetical_free(text: &str) -> String {
    let mut depth = 0usize;
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '（' | '(' => depth += 1,
            '）' | ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out.trim().to_owned()
}

fn design_error(detail: impl std::fmt::Display) -> XtaskError {
    XtaskError::Replay(format!("design: {detail}"))
}

fn table_rows_after<'a>(design: &'a str, heading: &str) -> Vec<Vec<&'a str>> {
    design
        .lines()
        .skip_while(|line| !line.starts_with(heading))
        .skip(1)
        .skip_while(|line| !line.starts_with('|'))
        .take_while(|line| line.starts_with('|'))
        .skip(2)
        .map(|line| {
            line.trim()
                .trim_matches('|')
                .split('|')
                .map(str::trim)
                .collect()
        })
        .collect()
}

/// The 15 sample providers of design 7.3.8.
fn sample_providers(design: &str) -> Result<BTreeSet<String>, XtaskError> {
    let rows = table_rows_after(design, "#### 7.3.8 ");
    let names: BTreeSet<String> = rows
        .iter()
        .filter_map(|cells| cells.get(1).map(|name| parenthetical_free(name)))
        .collect();
    if names.len() != 15 {
        return Err(design_error(format!(
            "section 7.3.8 lists {} sample providers instead of 15",
            names.len()
        )));
    }
    Ok(names)
}

/// The rows of the lossy-field tables of design 7.5.3, one table per bridge heading.
fn bridge_lossy_rows(design: &str) -> Result<u64, XtaskError> {
    let body: Vec<&str> = design
        .lines()
        .skip_while(|line| !line.starts_with("#### 7.5.3 "))
        .skip(1)
        .take_while(|line| !line.starts_with("#### 7.5.4 "))
        .collect();
    let mut tables = 0u64;
    let mut rows = 0u64;
    let mut in_table = false;
    for line in body {
        if line.starts_with('|') {
            if !in_table {
                tables += 1;
                in_table = true;
            } else {
                rows += 1;
            }
        } else {
            in_table = false;
        }
    }
    let rows = rows.saturating_sub(tables);
    if tables != 10 {
        return Err(design_error(format!(
            "section 7.5.3 has {tables} lossy-field tables instead of 10 (B1 to B10)"
        )));
    }
    Ok(rows)
}

fn recorded_models(fixtures: &Path) -> Result<BTreeMap<String, BTreeSet<String>>, XtaskError> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for provider in subdirs(fixtures)? {
        let name = file_name(&provider);
        for family in subdirs(&provider)? {
            if file_name(&family) == "batches" {
                continue;
            }
            for mode in subdirs(&family)? {
                for sample in subdirs(&mode)? {
                    if let Some(model) = request_model(&sample.join("request.json"))? {
                        out.entry(name.clone()).or_default().insert(model);
                    }
                }
            }
        }
    }
    Ok(out)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn subdirs(dir: &Path) -> Result<Vec<PathBuf>, XtaskError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn request_model(path: &Path) -> Result<Option<String>, XtaskError> {
    if !path.is_file() {
        return Ok(None);
    }
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    Ok(value
        .get("model")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned))
}

fn is_tier_field(key: &str) -> bool {
    key == TIERED_PRICING_FIELD || (key.contains("_above_") && key.ends_with("k_tokens"))
}

/// Number of `(provider, tier field)` pairs of the pinned catalog for models that have a recording.
fn tier_pairs(catalog: &Path, fixtures: &Path) -> Result<u64, XtaskError> {
    let recorded = recorded_models(fixtures)?;
    if recorded.is_empty() {
        return Ok(0);
    }
    let document: serde_json::Value = serde_json::from_slice(&std::fs::read(catalog)?)?;
    let entries = document
        .as_object()
        .ok_or_else(|| XtaskError::Replay("the pinned catalog is not a JSON object".to_owned()))?;
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for (name, entry) in entries {
        let Some(provider) = entry
            .get("litellm_provider")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        let short = name.rsplit('/').next().unwrap_or(name);
        let is_recorded = recorded
            .get(provider)
            .is_some_and(|models| models.contains(name) || models.contains(short));
        if !is_recorded {
            continue;
        }
        for (key, value) in entry.as_object().into_iter().flatten() {
            if is_tier_field(key) && !value.is_null() {
                pairs.insert((provider.to_owned(), key.clone()));
            }
        }
    }
    Ok(pairs.len() as u64)
}

fn cells_of(a1: &[Row], samples: &BTreeSet<String>) -> Vec<CellFacts> {
    let mut cells = Vec::new();
    for row in a1 {
        let Some(provider) = row.id.0.strip_prefix("A1:") else {
            continue;
        };
        if row.status.0 == RowStatus::NotApplicable {
            continue;
        }
        for endpoint in &row.endpoints {
            if CALL_SHAPE_ENDPOINTS.contains(&endpoint.as_str()) {
                cells.push(CellFacts {
                    provider: provider.to_owned(),
                    family: endpoint.clone(),
                    sample_provider: samples.contains(provider),
                    modes: None,
                    meters: None,
                    token_metered: None,
                });
            }
        }
    }
    cells
}

/// Computes `N_min` from appendix A.1, the pinned catalog and the recordings directory. The design
/// supplies the sample providers (7.3.8) and the bridge tables (7.5.3).
pub fn n_min(
    design: &str,
    a1: &[Row],
    catalog: &Path,
    fixtures: &Path,
) -> Result<NMin, XtaskError> {
    let samples = sample_providers(design)?;
    let scope = Scope {
        cells: cells_of(a1, &samples),
        tiers: tier_pairs(catalog, fixtures)?,
        gateway_error_rows: None,
        bridge_lossy_rows: bridge_lossy_rows(design)?,
    };
    let (terms, open) = evaluate_scope(&scope);
    let pairs = scope
        .cells
        .iter()
        .map(|cell| {
            (
                cell.provider.clone(),
                cell.family.clone(),
                success_minimum(cell),
            )
        })
        .collect();
    Ok(NMin { terms, open, pairs })
}

/// One entry of `replay_results.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayResult {
    pub id: String,
    /// `<provider>/<family>/<mode>` of the sample's cell.
    pub cell: String,
    pub pass: bool,
    #[serde(default)]
    pub mismatches: Vec<String>,
}

/// The replay driver's output: one entry per sample.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct ReplayResults {
    pub samples: Vec<ReplayResult>,
}

/// Prefix of a mismatch that reports an unmatched outbound request or an unused recorded exchange
/// (adr_010 comparison field F2).
pub const OUTBOUND_MATCH_MISMATCH_PREFIX: &str = "F2";

pub fn load_results(path: &Path) -> Result<ReplayResults, XtaskError> {
    serde_json::from_slice(&std::fs::read(path)?)
        .map_err(|err| XtaskError::Replay(format!("{}: {err}", path.display())))
}

/// A stateful-family staging rehearsal record (adr_010 section 8).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RehearsalFamily {
    pub family: String,
    pub provider: String,
    pub lifecycle_steps: Vec<String>,
    pub test_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rehearsal {
    pub source_tip: String,
    pub environment: String,
    pub date: jiff::civil::Date,
    #[serde(default)]
    pub families: Vec<RehearsalFamily>,
}

pub fn load_rehearsal(path: &Path) -> Result<Rehearsal, XtaskError> {
    toml::from_str(&std::fs::read_to_string(path)?)
        .map_err(|err| XtaskError::Replay(format!("{}: {err}", path.display())))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayRule {
    CellMissing,
    CellBelowMinimum,
    SampleFailed,
    UnmatchedOutbound,
    BatchStale,
    RecorderIsReviewer,
    WaiverAnchorMissing,
    WaiverApproverIsProposer,
    NMinUnresolved,
    BelowNMin,
    RehearsalTipInvalid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayFinding {
    pub rule: ReplayRule,
    pub subject: String,
    pub detail: String,
}

fn finding(rule: ReplayRule, subject: &str, detail: impl Into<String>) -> ReplayFinding {
    ReplayFinding {
        rule,
        subject: subject.to_owned(),
        detail: detail.into(),
    }
}

/// Inputs of [`check`].
pub struct CheckInputs<'a> {
    pub manifests: &'a [Manifest],
    pub results: &'a ReplayResults,
    pub as_of: Timestamp,
    pub a1: &'a [Row],
    pub design: &'a str,
    pub n_min: &'a NMin,
    pub rehearsal_source_tip: &'a str,
    pub root: &'a Path,
}

fn pair_of(cell: &str) -> (String, String) {
    let mut parts = cell.split('/');
    (
        parts.next().unwrap_or_default().to_owned(),
        parts.next().unwrap_or_default().to_owned(),
    )
}

fn cell_findings(inputs: &CheckInputs<'_>) -> Vec<ReplayFinding> {
    let mut passing: BTreeMap<(String, String), u64> = BTreeMap::new();
    for sample in &inputs.results.samples {
        if sample.pass {
            *passing.entry(pair_of(&sample.cell)).or_default() += 1;
        }
    }
    let mut findings = Vec::new();
    for (provider, family, minimum) in &inputs.n_min.pairs {
        let subject = format!("{provider}/{family}");
        match passing.get(&(provider.clone(), family.clone())) {
            None => findings.push(finding(
                ReplayRule::CellMissing,
                &subject,
                "no passing sample is recorded for this cell",
            )),
            Some(count) if count < minimum => findings.push(finding(
                ReplayRule::CellBelowMinimum,
                &subject,
                format!("{count} passing samples, at least {minimum} are required"),
            )),
            Some(_) => {}
        }
    }
    findings
}

fn sample_findings(results: &ReplayResults) -> Vec<ReplayFinding> {
    let mut findings = Vec::new();
    for sample in &results.samples {
        if !sample.pass {
            findings.push(finding(
                ReplayRule::SampleFailed,
                &sample.id,
                sample.mismatches.join("; "),
            ));
        }
        if sample
            .mismatches
            .iter()
            .any(|mismatch| mismatch.starts_with(OUTBOUND_MATCH_MISMATCH_PREFIX))
        {
            findings.push(finding(
                ReplayRule::UnmatchedOutbound,
                &sample.id,
                "an outbound request is unmatched or a recorded exchange is unused",
            ));
        }
    }
    findings
}

fn anchor_exists(anchor: &str, a1: &[Row], design: &str) -> bool {
    if let Some(row) = a1.iter().find(|row| row.id.0 == anchor) {
        return row.status.0 == RowStatus::NotApplicable;
    }
    let token = anchor
        .trim_start_matches('§')
        .split_whitespace()
        .next()
        .unwrap_or_default();
    !token.is_empty()
        && design.lines().any(|line| {
            line.starts_with('#')
                && line.trim_start_matches('#').split_whitespace().next() == Some(token)
        })
}

fn manifest_findings(inputs: &CheckInputs<'_>) -> Vec<ReplayFinding> {
    let mut findings = Vec::new();
    for manifest in inputs.manifests {
        let subject = format!("{}/{}", manifest.provider, manifest.batch_id);
        let age = inputs.as_of.as_second() - manifest.window_end.as_second();
        if age > FRESHNESS_DAYS * SECONDS_PER_DAY {
            findings.push(finding(
                ReplayRule::BatchStale,
                &subject,
                format!("recorded {} days before the run", age / SECONDS_PER_DAY),
            ));
        }
        if manifest.recorder == manifest.reviewer {
            findings.push(finding(
                ReplayRule::RecorderIsReviewer,
                &subject,
                format!("`{}` recorded and reviewed the batch", manifest.recorder),
            ));
        }
        for waiver in &manifest.waivers {
            if !anchor_exists(&waiver.anchor, inputs.a1, inputs.design) {
                findings.push(finding(
                    ReplayRule::WaiverAnchorMissing,
                    &waiver.id,
                    format!(
                        "anchor `{}` is not a 不适用 A.1 row or a design section",
                        waiver.anchor
                    ),
                ));
            }
            if waiver.approver == waiver.proposer {
                findings.push(finding(
                    ReplayRule::WaiverApproverIsProposer,
                    &waiver.id,
                    format!("`{}` proposed and approved the waiver", waiver.approver),
                ));
            }
        }
    }
    findings
}

fn floor_findings(inputs: &CheckInputs<'_>) -> Vec<ReplayFinding> {
    match inputs.n_min.floor() {
        None => vec![finding(
            ReplayRule::NMinUnresolved,
            "N_min",
            format!(
                "the floor is undefined, unresolved inputs: {}",
                inputs.n_min.open_text()
            ),
        )],
        Some(floor) => {
            let actual = inputs.results.samples.len() as u64;
            if actual < floor {
                vec![finding(
                    ReplayRule::BelowNMin,
                    "N_min",
                    format!("{actual} samples, the floor is {floor}"),
                )]
            } else {
                Vec::new()
            }
        }
    }
}

fn rehearsal_findings(inputs: &CheckInputs<'_>) -> Vec<ReplayFinding> {
    let valid = git_text(inputs.root, &["rev-parse", "HEAD"])
        .and_then(|head| tip_valid(inputs.root, inputs.rehearsal_source_tip, head.trim()));
    match valid {
        Ok(true) => Vec::new(),
        Ok(false) => vec![finding(
            ReplayRule::RehearsalTipInvalid,
            inputs.rehearsal_source_tip,
            "source changed after the rehearsal",
        )],
        Err(err) => vec![finding(
            ReplayRule::RehearsalTipInvalid,
            inputs.rehearsal_source_tip,
            err.to_string(),
        )],
    }
}

/// The checks of adr_010 sections 6 and 7 that need no running gateway.
pub fn check(inputs: &CheckInputs<'_>) -> Vec<ReplayFinding> {
    let mut findings = cell_findings(inputs);
    findings.extend(sample_findings(inputs.results));
    findings.extend(manifest_findings(inputs));
    findings.extend(floor_findings(inputs));
    findings.extend(rehearsal_findings(inputs));
    findings
}

/// Loads every `<fixtures>/<provider>/batches/<batch_id>/manifest.toml` (adr_036).
pub fn load_manifests(fixtures: &Path) -> Result<Vec<Manifest>, XtaskError> {
    let mut manifests = Vec::new();
    for provider in subdirs(fixtures)? {
        for batch in subdirs(&provider.join("batches"))? {
            manifests.push(manifest::load(&batch.join("manifest.toml"))?);
        }
    }
    Ok(manifests)
}

const DESIGN_PATH: &str = "docs/superpowers/specs/2026-10-31-rust-rewrite-design.md";
const CATALOG_PATH: &str = "crates/infra-catalog/data/model_prices_and_context_window.json";

/// Arguments of `xtask replay-gate`; relative paths are taken as given.
#[derive(Debug, Clone)]
pub struct RunArgs {
    pub fixtures: PathBuf,
    pub results: PathBuf,
    pub as_of: Timestamp,
    pub root: PathBuf,
    pub rehearsal: PathBuf,
}

/// Runs the gate: loads the manifests, the replay results and the rehearsal record, computes
/// `N_min` from the design and the pinned catalog, and returns the findings with the floor.
pub fn run(args: &RunArgs) -> Result<(NMin, Vec<ReplayFinding>), XtaskError> {
    let design = std::fs::read_to_string(args.root.join(DESIGN_PATH))?;
    let a1 = crate::parity::rows::extract_a1_a2(&design)?.rows;
    let manifests = load_manifests(&args.fixtures)?;
    let results = load_results(&args.results)?;
    let rehearsal = load_rehearsal(&args.rehearsal)?;
    let floor = n_min(&design, &a1, &args.root.join(CATALOG_PATH), &args.fixtures)?;
    let findings = check(&CheckInputs {
        manifests: &manifests,
        results: &results,
        as_of: args.as_of,
        a1: &a1,
        design: &design,
        n_min: &floor,
        rehearsal_source_tip: &rehearsal.source_tip,
        root: &args.root,
    });
    Ok((floor, findings))
}
