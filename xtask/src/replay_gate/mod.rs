//! The offline replay acceptance gate of adr_010: the sample floor `N_min` (section 2), the
//! replay results, and the checks of sections 6 and 7 over the batch manifests.

pub mod manifest;
pub mod o2;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use jiff::Timestamp;
use serde::Deserialize;

use crate::XtaskError;
use crate::parity::ledger::{Approvers, load_approvers};
use crate::parity::rows::{Row, RowStatus};
use crate::repo::{git_text, tip_valid};
use manifest::Manifest;

const SAMPLE_PROVIDER_MIN: u64 = 10;
const OTHER_PROVIDER_MIN: u64 = 3;
const STREAM_TRUNCATIONS_PER_STREAM_CELL: u64 = 2;
const REQUIRED_ERROR_CLASSES: u64 = 3;
const CONTEXT_WINDOW_CLASS: u64 = 1;
const BRIDGE_SUCCESSES_PER_MODE: u64 = 2;
const STREAM_MODES: u64 = 2;
const CLIENT_PROTOCOLS: u64 = 2;
const ROUTING_PATTERNS: u64 = 6;
const BRIDGE_COUNT: u64 = 15;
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
    /// `provider/family: input` for every cell whose input has no source.
    pub unresolved: Vec<String>,
}

impl NMin {
    /// The floor, only when every input of the formula is known.
    pub fn floor(&self) -> Option<u64> {
        self.open
            .is_empty()
            .then(|| self.terms.iter().map(|(_, count)| count).sum())
    }

    fn open_text(&self) -> String {
        let cells = self.unresolved.len();
        let inputs = self
            .open
            .iter()
            .map(|input| input.describe())
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "{inputs} ({cells} unresolved cell inputs, first: {:?})",
            self.unresolved.first()
        )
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
        // The numbered rows only: the `+` row is the generic adapter, not a sample provider.
        .filter(|cells| {
            cells
                .first()
                .is_some_and(|number| number.parse::<u32>().is_ok())
        })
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
    if tables != 9 {
        return Err(design_error(format!(
            "section 7.5.3 has {tables} lossy-field tables instead of 9 (B1 to B9)"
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

/// What design section 8.18.3 table A says about a Call-shape family: whether it has a stream
/// mode (column 流式), whether its primary metering unit is tokens (column 计量单位, which decides
/// the `context_window` error class) and which catalog `mode` values carry its prices.
struct FamilyDesign {
    abbreviation: &'static str,
    stream: bool,
    token_metered: bool,
    /// `None`: the family is not billed (countTokens), so it has no priced meter.
    catalog_modes: Option<&'static [&'static str]>,
    /// The `[protocols.*]` key of a provider spec that can switch the stream mode off.
    spec_protocol: Option<&'static str>,
}

const FAMILIES: [FamilyDesign; 17] = [
    family("chat", true, true, Some(&["chat"]), Some("chat")),
    family("msg", true, true, Some(&["chat"]), Some("messages")),
    family(
        "resp",
        true,
        true,
        Some(&["responses", "chat"]),
        Some("responses"),
    ),
    family(
        "tc",
        true,
        true,
        Some(&["completion", "chat"]),
        Some("text_completion"),
    ),
    family("emb", false, true, Some(&["embedding"]), None),
    family("img", true, false, Some(&["image_generation"]), None),
    family(
        "imgedit",
        true,
        false,
        Some(&["image_edit", "image_generation"]),
        None,
    ),
    family("imgvar", false, false, Some(&["image_generation"]), None),
    family("stt", true, false, Some(&["audio_transcription"]), None),
    family("tts", true, false, Some(&["audio_speech"]), None),
    family("rerank", false, false, Some(&["rerank"]), None),
    family("ocr", false, false, Some(&["ocr"]), None),
    family("search", false, false, Some(&["search"]), None),
    family("mod", false, true, Some(&["moderation"]), None),
    family("gc", true, true, Some(&["chat"]), None),
    family("int", true, true, Some(&["chat"]), None),
    family("ct", false, false, None, None),
];

const fn family(
    abbreviation: &'static str,
    stream: bool,
    token_metered: bool,
    catalog_modes: Option<&'static [&'static str]>,
    spec_protocol: Option<&'static str>,
) -> FamilyDesign {
    FamilyDesign {
        abbreviation,
        stream,
        token_metered,
        catalog_modes,
        spec_protocol,
    }
}

/// Rows of the design 6.5 mapping table that a Call request cannot hit as a gateway-originated
/// error: `IdempotencyMismatch` belongs to the admin API (design 8.11 idempotency keys) and
/// `Upstream` is not gateway-originated (it is covered by the upstream error classes).
const NON_CALL_ERROR_ROWS: [&str; 2] = ["IdempotencyMismatch", "Upstream"];

/// Number of design 6.5 error-mapping rows a Call request can hit.
fn gateway_error_rows(design: &str) -> Result<u64, XtaskError> {
    let rows = table_rows_after(design, "### 6.5 ");
    let hit = rows
        .iter()
        .filter(|cells| {
            cells.first().is_some_and(|name| {
                !NON_CALL_ERROR_ROWS
                    .iter()
                    .any(|skip| name.starts_with(skip))
            })
        })
        .count();
    if rows.is_empty() || hit == 0 {
        return Err(design_error("section 6.5 has no error mapping table"));
    }
    Ok(hit as u64)
}

/// `(provider id, spec protocol)` pairs whose provider spec declares `stream = false`, read from
/// every `crates/infra-providers-*/specs/*.toml`.
fn spec_stream_flags(crates: &Path) -> Result<BTreeMap<(String, String), bool>, XtaskError> {
    let mut flags = BTreeMap::new();
    for crate_dir in subdirs(crates)? {
        if !file_name(&crate_dir).starts_with("infra-providers-") {
            continue;
        }
        let specs = crate_dir.join("specs");
        if !specs.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&specs)? {
            let path = entry?.path();
            if path.extension().is_none_or(|ext| ext != "toml") {
                continue;
            }
            let spec: toml::Value = toml::from_str(&std::fs::read_to_string(&path)?)
                .map_err(|err| XtaskError::Replay(format!("{}: {err}", path.display())))?;
            let Some(id) = spec.get("id").and_then(toml::Value::as_str) else {
                continue;
            };
            let Some(protocols) = spec.get("protocols").and_then(toml::Value::as_table) else {
                continue;
            };
            for (name, protocol) in protocols {
                if let Some(stream) = protocol.get("stream").and_then(toml::Value::as_bool) {
                    flags.insert((id.to_owned(), name.clone()), stream);
                }
            }
        }
    }
    Ok(flags)
}

/// The base of a catalog price field: tier, batch, flex, priority and balanced variants of a field
/// are the same meter.
fn meter_base(key: &str) -> String {
    let cut = key.split("_above_").next().unwrap_or(key);
    for suffix in ["_batches", "_priority", "_flex", "_balanced"] {
        if let Some(base) = cut.strip_suffix(suffix) {
            return base.to_owned();
        }
    }
    cut.to_owned()
}

fn is_price_field(key: &str, value: &serde_json::Value) -> bool {
    let priced = match value {
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|n| n > 0.0),
        serde_json::Value::Object(map) => !map.is_empty(),
        _ => false,
    };
    priced && (key.contains("cost") || key.contains("price"))
}

type MeterMap = BTreeMap<(String, String), BTreeSet<String>>;

/// `(litellm_provider, catalog mode)` to the distinct priced meters of the pinned catalog.
fn catalog_meters(catalog: &Path) -> Result<MeterMap, XtaskError> {
    let document: serde_json::Value = serde_json::from_slice(&std::fs::read(catalog)?)?;
    let entries = document
        .as_object()
        .ok_or_else(|| XtaskError::Replay("the pinned catalog is not a JSON object".to_owned()))?;
    let mut meters: MeterMap = BTreeMap::new();
    for entry in entries.values() {
        let (Some(provider), Some(mode)) = (
            entry
                .get("litellm_provider")
                .and_then(serde_json::Value::as_str),
            entry.get("mode").and_then(serde_json::Value::as_str),
        ) else {
            continue;
        };
        for (key, value) in entry.as_object().into_iter().flatten() {
            if is_price_field(key, value) {
                meters
                    .entry((provider.to_owned(), mode.to_owned()))
                    .or_default()
                    .insert(meter_base(key));
            }
        }
    }
    Ok(meters)
}

fn cell_meters(design: &FamilyDesign, provider: &str, meters: &MeterMap) -> Option<u64> {
    let Some(modes) = design.catalog_modes else {
        return Some(0);
    };
    let union: BTreeSet<&String> = modes
        .iter()
        .filter_map(|mode| meters.get(&(provider.to_owned(), (*mode).to_owned())))
        .flatten()
        .collect();
    (!union.is_empty()).then_some(union.len() as u64)
}

fn cells_of(
    a1: &[Row],
    samples: &BTreeSet<String>,
    streams: &BTreeMap<(String, String), bool>,
    meters: &MeterMap,
) -> Vec<CellFacts> {
    let mut cells = Vec::new();
    for row in a1 {
        let Some(provider) = row.id.0.strip_prefix("A1:") else {
            continue;
        };
        if row.status.0 == RowStatus::NotApplicable {
            continue;
        }
        for endpoint in &row.endpoints {
            let Some(design) = FAMILIES.iter().find(|f| f.abbreviation == endpoint) else {
                continue;
            };
            let spec_stream = design
                .spec_protocol
                .and_then(|name| streams.get(&(provider.to_owned(), name.to_owned())))
                .copied();
            cells.push(CellFacts {
                provider: provider.to_owned(),
                family: endpoint.clone(),
                sample_provider: samples.contains(provider),
                modes: Some((true, design.stream && spec_stream.unwrap_or(true))),
                meters: cell_meters(design, provider, meters),
                token_metered: Some(design.token_metered),
            });
        }
    }
    cells
}

fn unresolved_cells(cells: &[CellFacts]) -> Vec<String> {
    let mut out = Vec::new();
    for cell in cells {
        if cell.modes.is_none() {
            out.push(format!("{}/{}: modes", cell.provider, cell.family));
        }
        if cell.meters.is_none() {
            out.push(format!(
                "{}/{}: priced meters (no catalog entry for the provider and mode)",
                cell.provider, cell.family
            ));
        }
        if cell.token_metered.is_none() {
            out.push(format!("{}/{}: token metering", cell.provider, cell.family));
        }
    }
    out
}

/// Computes `N_min` from appendix A.1, the pinned catalog, the provider specs under `crates` and
/// the recordings directory. The design supplies the sample providers (7.3.8), the family table
/// (8.18.3 table A), the error table (6.5) and the bridge tables (7.5.3).
pub fn n_min(
    design: &str,
    a1: &[Row],
    catalog: &Path,
    crates: &Path,
    fixtures: &Path,
) -> Result<NMin, XtaskError> {
    let samples = sample_providers(design)?;
    let cells = cells_of(
        a1,
        &samples,
        &spec_stream_flags(crates)?,
        &catalog_meters(catalog)?,
    );
    let unresolved = unresolved_cells(&cells);
    let scope = Scope {
        cells,
        tiers: tier_pairs(catalog, fixtures)?,
        gateway_error_rows: Some(gateway_error_rows(design)?),
        bridge_lossy_rows: bridge_lossy_rows(design)?,
    };
    let (terms, open) = evaluate_scope(&scope);
    let pairs = scope
        .cells
        .iter()
        .map(|cell| {
            let modes = cell.modes.map_or(1, |(non_stream, stream)| {
                (u64::from(non_stream) + u64::from(stream)).max(1)
            });
            (
                cell.provider.clone(),
                cell.family.clone(),
                modes * success_minimum(cell),
            )
        })
        .collect();
    Ok(NMin {
        terms,
        open,
        pairs,
        unresolved,
    })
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
    /// The batch's O2 reconciliation record is missing, pending or incomplete at cut-over.
    BatchUnreconciled,
    RecorderIsReviewer,
    WaiverAnchorMissing,
    WaiverApproverIsProposer,
    NMinUnresolved,
    BelowNMin,
    RehearsalTipInvalid,
    RehearsalPairMissing,
    RehearsalStepMissing,
    RehearsalTestNotOk,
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
    /// `docs/parity/approvers.toml`: its single listed approver may record and review a batch and
    /// propose and approve its waivers (ruling 57, adr_050 decision 7).
    pub approvers: &'a Approvers,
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
        if let Some(gap) = manifest.reconciliation_gap() {
            findings.push(finding(ReplayRule::BatchUnreconciled, &subject, gap));
        }
        if manifest.recorder == manifest.reviewer
            && !inputs.approvers.holds_every_role(&manifest.recorder)
        {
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
            if waiver.approver == waiver.proposer
                && !inputs.approvers.holds_every_role(&waiver.approver)
            {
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
const CRATES_PATH: &str = "crates";
const CATALOG_PATH: &str = "crates/infra-catalog/data/model_prices_and_context_window.json";
const APPROVERS_PATH: &str = "docs/parity/approvers.toml";

/// Arguments of `xtask replay-gate`; relative paths are taken as given.
#[derive(Debug, Clone)]
pub struct RunArgs {
    /// Directory with `list.txt` and `run.txt` of the `record` mode run of the rehearsal; without it
    /// no rehearsal test id counts as green.
    pub record_run: Option<PathBuf>,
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
    let approvers = load_approvers(&args.root.join(APPROVERS_PATH), false)?;
    let run = match &args.record_run {
        Some(dir) => Some(crate::parity::results::load(
            &dir.join("list.txt"),
            &dir.join("run.txt"),
            None,
        )?),
        None => None,
    };
    let floor = n_min(
        &design,
        &a1,
        &args.root.join(CATALOG_PATH),
        &args.root.join(CRATES_PATH),
        &args.fixtures,
    )?;
    let findings = check(&CheckInputs {
        manifests: &manifests,
        results: &results,
        as_of: args.as_of,
        a1: &a1,
        design: &design,
        n_min: &floor,
        rehearsal_source_tip: &rehearsal.source_tip,
        root: &args.root,
        approvers: &approvers,
    });
    let mut findings = findings;
    findings.extend(check_rehearsal(
        &rehearsal,
        &required_rehearsal_pairs(&a1),
        run.as_ref(),
    ));
    Ok((floor, findings))
}

/// A1 endpoint abbreviations of the stateful families that appendix A.1 names (adr_010 section 2):
/// `resp` stands for Responses continuation, background and WebSocket Responses. MCP sessions, RAG
/// and passthrough sessions have no A.1 abbreviation, so their pairs cannot be derived from A.1.
pub const STATEFUL_ENDPOINTS: [&str; 12] = [
    "resp", "rt", "video", "batch", "files", "ft", "vs", "vsf", "cont", "asst", "evals", "skills",
];

/// The lifecycle of adr_010 section 8: each group needs at least one of its step names.
const LIFECYCLE_GROUPS: [&[&str]; 6] = [
    &["create"],
    &["use"],
    &["query"],
    &["continue", "poll"],
    &["cancel"],
    &["delete", "expire"],
];

/// Every `(family, provider)` pair that appendix A.1 declares natively for a stateful family.
pub fn required_rehearsal_pairs(a1: &[Row]) -> BTreeSet<(String, String)> {
    let mut pairs = BTreeSet::new();
    for row in a1 {
        let Some(provider) = row.id.0.strip_prefix("A1:") else {
            continue;
        };
        if row.status.0 == RowStatus::NotApplicable {
            continue;
        }
        for endpoint in &row.endpoints {
            if STATEFUL_ENDPOINTS.contains(&endpoint.as_str()) {
                pairs.insert((endpoint.clone(), provider.to_owned()));
            }
        }
    }
    pairs
}

/// Completeness of a rehearsal record (adr_010 section 8): every required pair is present, lists
/// every lifecycle group, and every test id was green in the `record` mode run.
pub fn check_rehearsal(
    rehearsal: &Rehearsal,
    required: &BTreeSet<(String, String)>,
    run: Option<&crate::parity::results::Run>,
) -> Vec<ReplayFinding> {
    use crate::parity::results::TestOutcome;
    let mut findings = Vec::new();
    for (family, provider) in required {
        let subject = format!("{family}/{provider}");
        let entry = rehearsal
            .families
            .iter()
            .find(|entry| entry.family == *family && entry.provider == *provider);
        let Some(entry) = entry else {
            findings.push(finding(
                ReplayRule::RehearsalPairMissing,
                &subject,
                "no rehearsal lifecycle is recorded for this pair",
            ));
            continue;
        };
        for group in LIFECYCLE_GROUPS {
            if !entry
                .lifecycle_steps
                .iter()
                .any(|step| group.contains(&step.as_str()))
            {
                findings.push(finding(
                    ReplayRule::RehearsalStepMissing,
                    &subject,
                    format!("no lifecycle step of {group:?} ran"),
                ));
            }
        }
        for test_id in &entry.test_ids {
            let green = run
                .and_then(|run| run.outcomes.get(test_id))
                .is_some_and(|outcome| *outcome == TestOutcome::Ok);
            if !green {
                findings.push(finding(
                    ReplayRule::RehearsalTestNotOk,
                    &subject,
                    format!("`{test_id}` was not ok in the record mode run"),
                ));
            }
        }
    }
    findings
}
