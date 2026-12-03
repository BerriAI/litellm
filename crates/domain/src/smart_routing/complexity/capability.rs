//! The capability classifier's verdict and decision (§8.24.3). The model forecasts the probability
//! `p_solve` that the efficient model completes the task and names the rule of a fixed capability
//! card that decided; the rule fixes a boundary, the boundary a required probability
//! (`base_threshold + step * {supported 0, uncertain 1, unmatched 1, unsupported 2}`). Anything the
//! model returns that does not parse exactly is a failure, and a failure goes to the capable tier.

use serde::Deserialize;

use super::calibration::sigmoid;
use crate::smart_routing::profile::{CapabilityCfg, ResponseFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    Supported,
    Uncertain,
    Unsupported,
    Unmatched,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Rule {
    #[serde(rename = "SUP-1")]
    Sup1,
    #[serde(rename = "SUP-2")]
    Sup2,
    #[serde(rename = "SUP-3")]
    Sup3,
    #[serde(rename = "SUP-4")]
    Sup4,
    #[serde(rename = "SUP-5")]
    Sup5,
    #[serde(rename = "UNC-1")]
    Unc1,
    #[serde(rename = "UNC-2")]
    Unc2,
    #[serde(rename = "LIM-1")]
    Lim1,
    #[serde(rename = "LIM-2")]
    Lim2,
    #[serde(rename = "none")]
    NoRule,
}

impl Rule {
    /// The boundary a rule belongs to.
    pub fn boundary(self) -> Boundary {
        match self {
            Rule::Sup1 | Rule::Sup2 | Rule::Sup3 | Rule::Sup4 | Rule::Sup5 => Boundary::Supported,
            Rule::Unc1 | Rule::Unc2 => Boundary::Uncertain,
            Rule::Lim1 | Rule::Lim2 => Boundary::Unsupported,
            Rule::NoRule => Boundary::Unmatched,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Verdict {
    pub crux: String,
    pub primary_rule: Rule,
    pub capability_boundary: Boundary,
    pub p_solve: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the answer is not a capability verdict")]
pub struct VerdictError;

/// The first complete JSON object in a reply, whatever prose or code fence surrounds it; the
/// stripped reply when there is none (so the parse that follows reports it).
pub fn extract_json(content: &str) -> &str {
    content
        .char_indices()
        .filter(|(_, c)| *c == '{')
        .find_map(|(start, _)| {
            let rest = content.get(start..)?;
            let mut stream =
                serde_json::Deserializer::from_str(rest).into_iter::<serde_json::Value>();
            let value = stream.next()?.ok()?;
            value
                .is_object()
                .then(|| rest.get(..stream.byte_offset()))?
        })
        .unwrap_or_else(|| content.trim())
}

/// Parses the verdict out of a bare, fenced or prose-wrapped reply: exactly the four fields, a
/// non-blank crux, `p_solve` in 0..=1, and a boundary that matches the rule.
pub fn parse_verdict(content: &str) -> Result<Verdict, VerdictError> {
    let verdict: Verdict = serde_json::from_str(extract_json(content)).map_err(|_| VerdictError)?;
    let valid = !verdict.crux.trim().is_empty()
        && verdict.p_solve.is_finite()
        && (0.0..=1.0).contains(&verdict.p_solve)
        && verdict.primary_rule.boundary() == verdict.capability_boundary;
    if valid {
        Ok(verdict)
    } else {
        Err(VerdictError)
    }
}

impl Verdict {
    /// The probability the efficient model must reach for this boundary.
    pub fn routing_threshold(&self, base: f64, step: f64) -> f64 {
        let steps = match self.capability_boundary {
            Boundary::Supported => 0.0,
            Boundary::Uncertain | Boundary::Unmatched => 1.0,
            Boundary::Unsupported => 2.0,
        };
        base + steps * step
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub use_efficient: bool,
    pub p_solve: f64,
    pub threshold: f64,
    pub calibration_version: Option<String>,
}

/// The efficient tier when the (calibrated) forecast reaches the boundary's threshold, within one
/// epsilon; the capable tier otherwise.
pub fn decide(verdict: &Verdict, cfg: &CapabilityCfg) -> Decision {
    let p_solve = match &cfg.calibration {
        Some(calibration) => sigmoid(verdict.p_solve, calibration.slope, calibration.intercept),
        None => verdict.p_solve,
    };
    let threshold = verdict.routing_threshold(cfg.base_threshold, cfg.threshold_step);
    Decision {
        use_efficient: p_solve >= threshold || (threshold - p_solve).abs() <= f64::EPSILON,
        p_solve,
        threshold,
        calibration_version: cfg.calibration.as_ref().map(|c| c.version.clone()),
    }
}

/// The packaged capability card and the instructions of the forecaster.
pub const SYSTEM_PROMPT: &str = r#"You are a task-level probability forecaster for a model router. You receive the
task's opening instruction and, when present, its latest user follow-up, plus
the qualitative capability card below.

Forecast one binary event:

SUCCESS means that the efficient agent completes the whole task correctly on
one fresh run under the actual harness, tools, and budget, as judged by the
final verifier. FAILURE means any other outcome. The two outcomes are
exhaustive.

Use only evidence in the instruction and the capability card. Do not assume
hidden repository state, unmentioned tools, validators, documentation, access,
or future work habits. Do not invent empirical counts, success rates, or base
rates. The capability card is qualitative evidence, not a measured prior.

# Assessment procedure

1. State the crux: the hardest material requirement for whole-task success.
2. Select the one capability rule that best describes the crux. Use
   primary_rule=none and capability_boundary=unmatched when no rule applies.
   Rule ids are opaque labels. Do not infer a boundary from an id's spelling.
3. Privately identify the strongest instruction-visible reasons for SUCCESS
   and FAILURE, then imagine the most likely concrete failure.
4. Privately consider material unknowns. Missing information should limit
   extreme estimates, but it is not evidence that p_solve must equal 0.50.
5. Estimate p_solve last. It is the probability of whole-task SUCCESS, not
   confidence in this assessment, a route recommendation, or a cost judgment.

Interpret probabilities as natural frequencies. If p_solve is 0.70 for 100
comparable fresh runs, about 70 should succeed and 30 should fail. Use the full
range when justified. Reserve 0.00 and 1.00 for outcomes that are logically
impossible or certain under the visible contract. Supported does not mean 1.00,
and unsupported does not mean 0.00. The downstream routing threshold is not
part of this forecast.

# Efficient-agent capability card

The route verbs in this source card are inherited qualitative descriptions.
They do not ask you to output a route and do not assign a fixed probability to
any boundary.

- SUP-1 [supported]: Route to the Efficient model when the task provides a complete output contract and a deterministic local validator that covers the material requirements.
- SUP-2 [supported]: Route to the Efficient model when all required inputs are available, the target environment can be inspected, and correctness can be verified end-to-end without inaccessible external state.
- SUP-3 [supported]: Route to the Efficient model when mathematical behavior, interfaces, shapes, data types, tolerances, and performance requirements are explicit and exercised by a representative harness.
- SUP-4 [supported]: Route to the Efficient model when the required mechanism is identified, the relevant search space is bounded, and the success condition is executable. Do not infer this rule merely from the task's technical domain.
- SUP-5 [supported]: Route to the Efficient model when reconstruction or behavioral reproduction is constrained by an executable reference, parser, format specification, or checker strong enough to distinguish correct from merely plausible output.
- UNC-1 [uncertain]: Treat the route as uncertain when multiple reasonable interpretations of preprocessing, representation, indexing, naming, or output placement would produce different results and neither the instructions nor a validator resolve the choice.
- UNC-2 [uncertain]: Treat the route as uncertain when success requires finding every relevant item across heterogeneous inputs or environment state, but the task does not define the search boundary or provide a completeness check.
- LIM-1 [unsupported]: Prefer the Capable model when correctness depends primarily on extracting precise information from noisy visual, temporal, or rendered media and no machine-checkable extraction or replay mechanism is available.
- LIM-2 [unsupported]: Prefer the Capable model when success depends on reproducing undocumented reference behavior, hidden intermediate state, or an unknown configuration, and small deviations fail despite satisfying the visible specification.

# Output

Return exactly one JSON object matching the response schema supplied with the
request. Do not include markdown or commentary.

p_solve must be between 0.00 and 1.00. p_fail is exactly 1.00 - p_solve and
must not be emitted separately. Do not output recommended_route, confidence,
abstain, counts, task totals, empirical rates, or any other field."#;

fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["crux", "primary_rule", "capability_boundary", "p_solve"],
        "properties": {
            "crux": { "type": "string", "minLength": 1 },
            "primary_rule": {
                "type": "string",
                "enum": ["SUP-1", "SUP-2", "SUP-3", "SUP-4", "SUP-5", "UNC-1", "UNC-2", "LIM-1", "LIM-2", "none"]
            },
            "capability_boundary": {
                "type": "string",
                "enum": ["supported", "uncertain", "unsupported", "unmatched"]
            },
            "p_solve": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
        }
    })
}

/// The response format the forecaster is called with: the strict schema, or a bare JSON object
/// when the model takes no schema (then the schema is part of the system prompt).
pub fn response_format(format: ResponseFormat) -> serde_json::Value {
    match format {
        ResponseFormat::JsonObject => serde_json::json!({ "type": "json_object" }),
        ResponseFormat::JsonSchema => serde_json::json!({
            "type": "json_schema",
            "json_schema": { "name": "CapabilityClassifierDecision", "strict": true, "schema": schema() }
        }),
    }
}

/// The system role of the forecaster; for `json_object` the schema follows the card.
pub fn system_prompt(format: ResponseFormat) -> String {
    match format {
        ResponseFormat::JsonSchema => SYSTEM_PROMPT.to_owned(),
        ResponseFormat::JsonObject => format!(
            "{SYSTEM_PROMPT}\n\nReturn exactly one JSON object matching this JSON Schema:\n{}",
            serde_json::to_string_pretty(&schema()).unwrap_or_default()
        ),
    }
}
