use std::path::Path;

use serde::{Deserialize, Serialize};

use super::calibration::{Attestation, Calibration, Primitive};
use super::ceilings::{
    G5_MIN_PER_INSTANCE_MINUTE, G6A_P50_MS, G6A_P99_MS, G6B_MIN_EVENTS_PER_S, G6C_P50_MS,
    G6C_P99_MS, G7_MAX_RSS_BYTES, G8_MAX_STARTUP_S, Quantile, Shape, g1_ceiling_ms, g2_ceiling_ms,
    g3_bounds_ms, g4_ceiling_ms,
};
use crate::XtaskError;

pub const REQUIRED_RUNS: usize = 3;
pub const MAX_ERROR_RATIO: f64 = 0.0001;
pub const G3_OFFERED_RPS: f64 = 150.0;
pub const G3_MIN_COMPLETION: f64 = 0.99;
pub const G3_SHARDING_EFFICIENCY: f64 = 0.7;

const GATES: [&str; 11] = [
    "g1", "g2", "g3", "g4", "g5", "g6a", "g6b", "g6c", "g7", "g8", "g9",
];
const G1_SHAPES: [Shape; 6] = [
    Shape::CallNonStream,
    Shape::CallStream,
    Shape::AsyncJobCreate,
    Shape::ResourceCreate,
    Shape::BackgroundCreate,
    Shape::PollOrResourceGet,
];
const G6_PARTS: [&str; 3] = ["g6a", "g6b", "g6c"];
/// The G6 result that aggregates its three parts; a complete verdict carries it next to `GATES`.
const G6_AGGREGATE: &str = "g6";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Environment {
    Conforming,
    NonConforming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Conclusion {
    Pass,
    Fail,
    NoVerdict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Advice {
    FixImplementation,
    ShardingReview,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    AtMost,
    LessThan,
    AtLeast,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metric {
    pub name: String,
    pub observed: f64,
    pub bound: f64,
    pub relation: Relation,
}

impl Metric {
    pub fn passes(&self) -> bool {
        match self.relation {
            Relation::AtMost => self.observed <= self.bound,
            Relation::LessThan => self.observed < self.bound,
            Relation::AtLeast => self.observed >= self.bound,
        }
    }

    pub fn margin(&self) -> f64 {
        if self.bound == 0.0 {
            return if self.passes() { 0.0 } else { -1.0 };
        }
        match self.relation {
            Relation::AtMost | Relation::LessThan => (self.bound - self.observed) / self.bound,
            Relation::AtLeast => (self.observed - self.bound) / self.bound,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Traffic {
    pub requests: u64,
    pub failed_requests: u64,
    pub dropped_iterations: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeLatency {
    pub shape: Shape,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "gate", rename_all = "snake_case")]
pub enum Measurement {
    G1 {
        shapes: Vec<ShapeLatency>,
    },
    G2 {
        added_p50_ms: f64,
        added_p99_ms: f64,
    },
    G3 {
        completed_rps: f64,
        hot_p50_ms: f64,
        hot_p99_ms: f64,
        theta_hot_rps: f64,
    },
    G4 {
        p50_ms: f64,
        p99_ms: f64,
    },
    G5 {
        min_bucket_jobs_per_instance_minute: f64,
    },
    G6a {
        p50_ms: f64,
        p99_ms: f64,
    },
    G6b {
        events_per_s: f64,
    },
    G6c {
        p50_ms: f64,
        p99_ms: f64,
    },
    G7 {
        max_rss_bytes: u64,
    },
    G8 {
        max_startup_s: f64,
    },
    G9 {
        uncertain: u64,
        stale_non_terminal: u64,
    },
}

impl Measurement {
    pub fn gate(&self) -> &'static str {
        match self {
            Measurement::G1 { .. } => "g1",
            Measurement::G2 { .. } => "g2",
            Measurement::G3 { .. } => "g3",
            Measurement::G4 { .. } => "g4",
            Measurement::G5 { .. } => "g5",
            Measurement::G6a { .. } => "g6a",
            Measurement::G6b { .. } => "g6b",
            Measurement::G6c { .. } => "g6c",
            Measurement::G7 { .. } => "g7",
            Measurement::G8 { .. } => "g8",
            Measurement::G9 { .. } => "g9",
        }
    }

    fn requires_traffic(&self) -> bool {
        matches!(
            self,
            Measurement::G1 { .. }
                | Measurement::G2 { .. }
                | Measurement::G3 { .. }
                | Measurement::G4 { .. }
                | Measurement::G5 { .. }
                | Measurement::G6c { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunInput {
    pub calibration_before: Calibration,
    pub calibration_after: Calibration,
    #[serde(default)]
    pub traffic: Option<Traffic>,
    pub measurements: Vec<Measurement>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerdictInputs {
    pub source_tip: String,
    pub k6_version: String,
    #[serde(default)]
    pub attestation: Option<Attestation>,
    pub runs: Vec<RunInput>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunResult {
    pub run: usize,
    pub passed: bool,
    #[serde(default)]
    pub theta_hot_rps: Option<f64>,
    #[serde(default)]
    pub efficiency: Option<f64>,
    #[serde(default)]
    pub problems: Vec<String>,
    #[serde(default)]
    pub metrics: Vec<Metric>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateResult {
    pub gate: String,
    pub environment: Environment,
    pub conclusion: Conclusion,
    #[serde(default)]
    pub advice: Option<Advice>,
    #[serde(default)]
    pub runs: Vec<RunResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunCalibration {
    pub run: usize,
    pub before: Calibration,
    pub after: Calibration,
    pub used: Calibration,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    pub source_tip: String,
    pub k6_version: String,
    #[serde(default)]
    pub attestation: Option<Attestation>,
    pub calibration: Vec<RunCalibration>,
    pub gates: Vec<GateResult>,
}

impl Verdict {
    /// The gates the verdict should carry but does not, and the names it carries more than once or
    /// that are not gates (design §10, §13 gate 3: every one of G1-G9). Empty for a complete verdict.
    pub fn gate_set_problems(&self) -> Vec<String> {
        let expected: Vec<&str> = GATES.iter().copied().chain([G6_AGGREGATE]).collect();
        let missing = expected
            .iter()
            .filter(|name| !self.gates.iter().any(|gate| gate.gate == **name))
            .map(|name| format!("missing gate `{name}`"));
        let extra = self.gates.iter().enumerate().filter_map(|(index, gate)| {
            if !expected.contains(&gate.gate.as_str()) {
                Some(format!("unknown gate `{}`", gate.gate))
            } else if self
                .gates
                .iter()
                .take(index)
                .any(|seen| seen.gate == gate.gate)
            {
                Some(format!("duplicate gate `{}`", gate.gate))
            } else {
                None
            }
        });
        missing.chain(extra).collect()
    }

    /// True only when the gate set is complete and every gate passed: a missing gate is a failure.
    pub fn all_pass(&self) -> bool {
        self.gate_set_problems().is_empty()
            && self
                .gates
                .iter()
                .all(|gate| gate.conclusion == Conclusion::Pass)
    }

    pub fn gate(&self, name: &str) -> Option<&GateResult> {
        self.gates.iter().find(|gate| gate.gate == name)
    }

    pub fn to_toml(&self) -> Result<String, XtaskError> {
        toml::to_string(self).map_err(|err| XtaskError::Bench(format!("verdict: {err}")))
    }

    pub fn from_toml(text: &str) -> Result<Verdict, XtaskError> {
        toml::from_str(text).map_err(|err| XtaskError::Bench(format!("verdict: {err}")))
    }
}

fn larger(a: Primitive, b: Primitive) -> Primitive {
    Primitive {
        p50_ms: a.p50_ms.max(b.p50_ms),
        p99_ms: a.p99_ms.max(b.p99_ms),
    }
}

pub fn conservative_calibration(before: &Calibration, after: &Calibration) -> Calibration {
    Calibration {
        net: larger(before.net, after.net),
        redis: larger(before.redis, after.redis),
        statement: larger(before.statement, after.statement),
        commit: larger(before.commit, after.commit),
    }
}

fn shape_name(shape: Shape) -> &'static str {
    match shape {
        Shape::CallNonStream => "call_non_stream",
        Shape::CallStream => "call_stream",
        Shape::AsyncJobCreate => "async_job_create",
        Shape::ResourceCreate => "resource_create",
        Shape::BackgroundCreate => "background_create",
        Shape::PollOrResourceGet => "poll_or_resource_get",
    }
}

fn at_most(name: impl Into<String>, observed: f64, bound: f64) -> Metric {
    Metric {
        name: name.into(),
        observed,
        bound,
        relation: Relation::AtMost,
    }
}

fn at_least(name: impl Into<String>, observed: f64, bound: f64) -> Metric {
    Metric {
        name: name.into(),
        observed,
        bound,
        relation: Relation::AtLeast,
    }
}

fn less_than(name: impl Into<String>, observed: f64, bound: f64) -> Metric {
    Metric {
        name: name.into(),
        observed,
        bound,
        relation: Relation::LessThan,
    }
}

fn quantile_pair(prefix: &str, p50: f64, p99: f64, bound50: f64, bound99: f64) -> [Metric; 2] {
    [
        at_most(format!("{prefix}.p50"), p50, bound50),
        at_most(format!("{prefix}.p99"), p99, bound99),
    ]
}

struct Evaluated {
    metrics: Vec<Metric>,
    problems: Vec<String>,
    theta_hot_rps: Option<f64>,
    efficiency: Option<f64>,
}

fn evaluate_measurement(measurement: &Measurement, used: &Calibration) -> Evaluated {
    let mut metrics = Vec::new();
    let mut problems = Vec::new();
    let mut theta_hot_rps = None;
    let mut efficiency = None;
    match measurement {
        Measurement::G1 { shapes } => {
            for shape in G1_SHAPES {
                let name = shape_name(shape);
                match shapes.iter().find(|entry| entry.shape == shape) {
                    Some(entry) => metrics.extend(quantile_pair(
                        &format!("g1.{name}"),
                        entry.p50_ms,
                        entry.p99_ms,
                        g1_ceiling_ms(shape, Quantile::P50, used),
                        g1_ceiling_ms(shape, Quantile::P99, used),
                    )),
                    None => problems.push(format!("g1 has no measurement for shape {name}")),
                }
            }
        }
        Measurement::G2 {
            added_p50_ms,
            added_p99_ms,
        } => metrics.extend(quantile_pair(
            "g2.added",
            *added_p50_ms,
            *added_p99_ms,
            g2_ceiling_ms(Quantile::P50, used),
            g2_ceiling_ms(Quantile::P99, used),
        )),
        Measurement::G3 {
            completed_rps,
            hot_p50_ms,
            hot_p99_ms,
            theta_hot_rps: theta,
        } => {
            metrics.push(at_least(
                "g3.completed_rps",
                *completed_rps,
                G3_MIN_COMPLETION * G3_OFFERED_RPS,
            ));
            match g3_bounds_ms(Shape::CallNonStream, used) {
                Some((bound50, bound99)) => metrics.extend(quantile_pair(
                    "g3.hot_overhead",
                    *hot_p50_ms,
                    *hot_p99_ms,
                    bound50,
                    bound99,
                )),
                None => problems.push("g3 has no latency bound".to_owned()),
            }
            theta_hot_rps = Some(*theta);
            efficiency = Some(*theta / used.theta_max_rps());
        }
        Measurement::G4 { p50_ms, p99_ms } => metrics.extend(quantile_pair(
            "g4.session_txn",
            *p50_ms,
            *p99_ms,
            g4_ceiling_ms(Quantile::P50, used),
            g4_ceiling_ms(Quantile::P99, used),
        )),
        Measurement::G5 {
            min_bucket_jobs_per_instance_minute,
        } => metrics.push(at_least(
            "g5.jobs_per_instance_minute",
            *min_bucket_jobs_per_instance_minute,
            G5_MIN_PER_INSTANCE_MINUTE as f64,
        )),
        Measurement::G6a { p50_ms, p99_ms } => metrics.extend(quantile_pair(
            "g6a.batch",
            *p50_ms,
            *p99_ms,
            G6A_P50_MS,
            G6A_P99_MS,
        )),
        Measurement::G6b { events_per_s } => metrics.push(at_least(
            "g6b.events_per_s",
            *events_per_s,
            G6B_MIN_EVENTS_PER_S as f64,
        )),
        Measurement::G6c { p50_ms, p99_ms } => metrics.extend(quantile_pair(
            "g6c.lag", *p50_ms, *p99_ms, G6C_P50_MS, G6C_P99_MS,
        )),
        Measurement::G7 { max_rss_bytes } => metrics.push(less_than(
            "g7.max_rss_bytes",
            *max_rss_bytes as f64,
            G7_MAX_RSS_BYTES as f64,
        )),
        Measurement::G8 { max_startup_s } => {
            metrics.push(less_than(
                "g8.max_startup_s",
                *max_startup_s,
                G8_MAX_STARTUP_S,
            ));
        }
        Measurement::G9 {
            uncertain,
            stale_non_terminal,
        } => {
            metrics.push(at_most("g9.uncertain", *uncertain as f64, 0.0));
            metrics.push(at_most(
                "g9.stale_non_terminal",
                *stale_non_terminal as f64,
                0.0,
            ));
        }
    }
    Evaluated {
        metrics,
        problems,
        theta_hot_rps,
        efficiency,
    }
}

fn traffic_checks(measurement: &Measurement, traffic: Option<&Traffic>, evaluated: &mut Evaluated) {
    match traffic {
        Some(traffic) if traffic.requests == 0 => evaluated
            .problems
            .push("the run offered no requests".to_owned()),
        Some(traffic) => {
            evaluated.metrics.push(at_most(
                "traffic.error_ratio",
                traffic.failed_requests as f64 / traffic.requests as f64,
                MAX_ERROR_RATIO,
            ));
            evaluated.metrics.push(at_most(
                "traffic.dropped_iterations",
                traffic.dropped_iterations as f64,
                0.0,
            ));
        }
        None if measurement.requires_traffic() => evaluated
            .problems
            .push("the run has no request counters".to_owned()),
        None => {}
    }
}

struct GateRun<'a> {
    input: &'a RunInput,
    used: &'a Calibration,
    measurement: &'a Measurement,
}

fn run_result(index: usize, run: &GateRun<'_>) -> RunResult {
    let mut evaluated = evaluate_measurement(run.measurement, run.used);
    traffic_checks(run.measurement, run.input.traffic.as_ref(), &mut evaluated);
    let passed = evaluated.problems.is_empty() && evaluated.metrics.iter().all(Metric::passes);
    RunResult {
        run: index,
        passed,
        theta_hot_rps: evaluated.theta_hot_rps,
        efficiency: evaluated.efficiency,
        problems: evaluated.problems,
        metrics: evaluated.metrics,
    }
}

fn conforming(attestation: Option<&Attestation>, used: &[&Calibration]) -> Environment {
    if attestation.is_some() && used.iter().all(|c| c.within_envelope()) {
        Environment::Conforming
    } else {
        Environment::NonConforming
    }
}

fn conclude(environment: Environment, runs: &[RunResult]) -> Conclusion {
    if environment == Environment::NonConforming {
        Conclusion::NoVerdict
    } else if runs.iter().any(|run| !run.passed) {
        Conclusion::Fail
    } else if runs.len() < REQUIRED_RUNS {
        Conclusion::NoVerdict
    } else {
        Conclusion::Pass
    }
}

fn g3_advice(conclusion: Conclusion, runs: &[RunResult]) -> Option<Advice> {
    if conclusion != Conclusion::Fail {
        return None;
    }
    let efficiencies: Vec<f64> = runs
        .iter()
        .filter(|run| !run.passed)
        .filter_map(|run| run.efficiency)
        .collect();
    if efficiencies.iter().any(|e| *e < G3_SHARDING_EFFICIENCY) {
        Some(Advice::FixImplementation)
    } else if efficiencies.is_empty() {
        None
    } else {
        Some(Advice::ShardingReview)
    }
}

fn evaluate_gate(
    name: &str,
    attestation: Option<&Attestation>,
    runs: &[GateRun<'_>],
) -> GateResult {
    let used: Vec<&Calibration> = runs.iter().map(|run| run.used).collect();
    let environment = conforming(attestation, &used);
    let results: Vec<RunResult> = runs
        .iter()
        .enumerate()
        .map(|(index, run)| run_result(index + 1, run))
        .collect();
    let conclusion = conclude(environment, &results);
    let advice = if name == "g3" {
        g3_advice(conclusion, &results)
    } else {
        None
    };
    GateResult {
        gate: name.to_owned(),
        environment,
        conclusion,
        advice,
        runs: results,
    }
}

fn g6_aggregate(gates: &[GateResult]) -> GateResult {
    let parts: Vec<Option<&GateResult>> = G6_PARTS
        .iter()
        .map(|part| gates.iter().find(|gate| gate.gate == *part))
        .collect();
    let environment = if parts
        .iter()
        .all(|part| part.is_some_and(|g| g.environment == Environment::Conforming))
    {
        Environment::Conforming
    } else {
        Environment::NonConforming
    };
    let conclusions: Vec<Conclusion> = parts
        .iter()
        .map(|part| part.map_or(Conclusion::NoVerdict, |g| g.conclusion))
        .collect();
    let conclusion = if conclusions.contains(&Conclusion::Fail) {
        Conclusion::Fail
    } else if conclusions.iter().all(|c| *c == Conclusion::Pass) {
        Conclusion::Pass
    } else {
        Conclusion::NoVerdict
    };
    GateResult {
        gate: G6_AGGREGATE.to_owned(),
        environment,
        conclusion,
        advice: None,
        runs: Vec::new(),
    }
}

pub fn evaluate(inputs: &VerdictInputs) -> Result<Verdict, XtaskError> {
    if inputs.source_tip.trim().is_empty() || inputs.k6_version.trim().is_empty() {
        return Err(XtaskError::Bench(
            "a verdict needs the source tip and the k6 version".to_owned(),
        ));
    }
    let used: Vec<Calibration> = inputs
        .runs
        .iter()
        .map(|run| conservative_calibration(&run.calibration_before, &run.calibration_after))
        .collect();
    let mut gates: Vec<GateResult> = GATES
        .iter()
        .map(|name| {
            let runs: Vec<GateRun<'_>> = inputs
                .runs
                .iter()
                .zip(&used)
                .flat_map(|(input, used)| {
                    input
                        .measurements
                        .iter()
                        .filter(|measurement| measurement.gate() == *name)
                        .map(move |measurement| GateRun {
                            input,
                            used,
                            measurement,
                        })
                })
                .collect();
            evaluate_gate(name, inputs.attestation.as_ref(), &runs)
        })
        .collect();
    let aggregate = g6_aggregate(&gates);
    let position = gates
        .iter()
        .position(|gate| gate.gate == "g6c")
        .map_or(gates.len(), |i| i + 1);
    gates.insert(position, aggregate);
    let calibration = inputs
        .runs
        .iter()
        .zip(&used)
        .enumerate()
        .map(|(index, (run, used))| RunCalibration {
            run: index + 1,
            before: run.calibration_before,
            after: run.calibration_after,
            used: *used,
        })
        .collect();
    Ok(Verdict {
        source_tip: inputs.source_tip.clone(),
        k6_version: inputs.k6_version.clone(),
        attestation: inputs.attestation.clone(),
        calibration,
        gates,
    })
}

const META_FILE: &str = "meta.toml";
const ATTESTATION_FILE: &str = "attestation.toml";

#[derive(Deserialize)]
struct Meta {
    source_tip: String,
    k6_version: String,
}

/// The run number of a `run-<n>.toml` file name.
fn run_number(file_name: &str) -> Option<usize> {
    file_name
        .strip_prefix("run-")?
        .strip_suffix(".toml")?
        .parse()
        .ok()
}

fn read_toml<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, XtaskError> {
    toml::from_str(&std::fs::read_to_string(path)?)
        .map_err(|err| XtaskError::Bench(format!("{}: {err}", path.display())))
}

/// Reads a results directory: `meta.toml` (source tip and k6 version recorded when the runs were
/// measured), `attestation.toml` (absent means no attestation) and `run-1.toml`, `run-2.toml`, ...
/// one [`RunInput`] each. The run numbers must be one contiguous sequence from 1, so a run cannot
/// be left out of the evaluation.
pub fn load_inputs(dir: &Path) -> Result<VerdictInputs, XtaskError> {
    let meta: Meta = read_toml(&dir.join(META_FILE))?;
    let attestation_path = dir.join(ATTESTATION_FILE);
    let attestation = if attestation_path.exists() {
        Some(Attestation::load(&attestation_path)?)
    } else {
        None
    };
    let mut numbers = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        if let Some(number) = entry?.file_name().to_str().and_then(run_number) {
            numbers.push(number);
        }
    }
    numbers.sort_unstable();
    if numbers.is_empty() || numbers.iter().enumerate().any(|(i, n)| *n != i + 1) {
        return Err(XtaskError::Bench(format!(
            "{} must hold run-1.toml to run-N.toml without gaps, found {numbers:?}",
            dir.display()
        )));
    }
    let runs = numbers
        .iter()
        .map(|n| read_toml(&dir.join(format!("run-{n}.toml"))))
        .collect::<Result<Vec<RunInput>, XtaskError>>()?;
    Ok(VerdictInputs {
        source_tip: meta.source_tip,
        k6_version: meta.k6_version,
        attestation,
        runs,
    })
}

impl Conclusion {
    pub fn name(self) -> &'static str {
        match self {
            Conclusion::Pass => "pass",
            Conclusion::Fail => "fail",
            Conclusion::NoVerdict => "no_verdict",
        }
    }
}

impl Verdict {
    /// One line per gate: `<gate> <environment> <conclusion>`, the G3 advice when there is one,
    /// then one line per failing metric.
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for gate in &self.gates {
            let environment = match gate.environment {
                Environment::Conforming => "conforming",
                Environment::NonConforming => "non_conforming",
            };
            lines.push(format!(
                "{} {environment} {}",
                gate.gate,
                gate.conclusion.name()
            ));
            match gate.advice {
                Some(Advice::FixImplementation) => {
                    lines.push(format!(
                        "{} advice: fix the implementation first",
                        gate.gate
                    ));
                }
                Some(Advice::ShardingReview) => lines.push(format!(
                    "{} advice: trigger the section 15 sharding review and stop",
                    gate.gate
                )),
                None => {}
            }
            for run in gate.runs.iter().filter(|run| !run.passed) {
                for problem in &run.problems {
                    lines.push(format!("{} run {}: {problem}", gate.gate, run.run));
                }
                for metric in run.metrics.iter().filter(|metric| !metric.passes()) {
                    lines.push(format!(
                        "{} run {}: {} observed {} against bound {}",
                        gate.gate, run.run, metric.name, metric.observed, metric.bound
                    ));
                }
            }
        }
        lines
    }
}
