//! The capability classifier's verdict and decision (§8.24.3). The model forecasts the probability
//! `p_solve` that the efficient model completes the task and names the rule of a fixed capability
//! card that decided; the rule fixes a boundary, the boundary a required probability
//! (`base_threshold + step * {supported 0, uncertain 1, unmatched 1, unsupported 2}`). Anything the
//! model returns that does not parse exactly is a failure, and a failure goes to the capable tier.

use serde::Deserialize;

use super::calibration::sigmoid;
use crate::smart_routing::profile::CapabilityCfg;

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
