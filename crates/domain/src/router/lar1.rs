//! LAR-1 semantic routing (§8.24.6): the caller states how confident the agent is and how it knows,
//! and the request goes to the deployment type that fits that confidence.

use serde_json::Value;

pub const DEFAULT_LOW: f64 = 0.3;
pub const DEFAULT_MEDIUM: f64 = 0.5;
pub const DEFAULT_HIGH: f64 = 0.7;
const DEFAULT_CONFIDENCE: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Time {
    #[default]
    Now,
    Mem,
    Ctx,
    Pre,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Evidence {
    Synth,
    Retrieved,
    Unverified,
    Confirmed,
}

/// The `metadata.lar1` object. `act` and `mind` do not influence routing and are not kept.
#[derive(Debug, Clone, PartialEq)]
pub struct Lar1Meta {
    pub time: Time,
    pub confidence: f64,
    pub evidence: Vec<Evidence>,
}

impl Default for Lar1Meta {
    fn default() -> Lar1Meta {
        Lar1Meta {
            time: Time::Now,
            confidence: DEFAULT_CONFIDENCE,
            evidence: Vec::new(),
        }
    }
}

impl Lar1Meta {
    /// Parses the metadata; anything that is not a valid object (a wrong type, an unknown enum
    /// value, a confidence outside 0..=1) gives the defaults.
    pub fn parse(raw: Option<&Value>) -> Lar1Meta {
        raw.and_then(Lar1Meta::try_parse).unwrap_or_default()
    }

    fn try_parse(raw: &Value) -> Option<Lar1Meta> {
        let object = raw.as_object()?;
        for (field, allowed) in [
            ("act", &["INF", "OBS", "RET", "GEN"][..]),
            ("mind", &["REF", "REC", "HYP", "ACT"][..]),
        ] {
            if let Some(value) = object.get(field)
                && !value.as_str().is_some_and(|text| allowed.contains(&text))
            {
                return None;
            }
        }
        let time = match object.get("time").map(Value::as_str) {
            None => Time::Now,
            Some(Some("NOW")) => Time::Now,
            Some(Some("MEM")) => Time::Mem,
            Some(Some("CTX")) => Time::Ctx,
            Some(Some("PRE")) => Time::Pre,
            Some(_) => return None,
        };
        let confidence = match object.get("confidence") {
            None => DEFAULT_CONFIDENCE,
            Some(value) => value.as_f64().filter(|c| (0.0..=1.0).contains(c))?,
        };
        let evidence = match object.get("evidence") {
            None => Vec::new(),
            Some(value) => value
                .as_array()?
                .iter()
                .map(|item| match item.as_str()? {
                    "SYNTH" => Some(Evidence::Synth),
                    "RETRIEVED" => Some(Evidence::Retrieved),
                    "UNVERIFIED" => Some(Evidence::Unverified),
                    "CONFIRMED" => Some(Evidence::Confirmed),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
        };
        Some(Lar1Meta {
            time,
            confidence,
            evidence,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    pub low: f64,
    pub medium: f64,
    pub high: f64,
}

impl Default for Thresholds {
    fn default() -> Thresholds {
        Thresholds {
            low: DEFAULT_LOW,
            medium: DEFAULT_MEDIUM,
            high: DEFAULT_HIGH,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("LAR-1 thresholds must satisfy 0 < low < medium < high < 1")]
pub struct ThresholdError;

impl Thresholds {
    /// Reads `confidence_threshold_low`, `_medium` and `_high` from the strategy arguments; a
    /// value that is not a number takes its default. The result must satisfy
    /// `0 < low < medium < high < 1`.
    pub fn from_args(args: &serde_json::Map<String, Value>) -> Result<Thresholds, ThresholdError> {
        let read =
            |key: &str, default: f64| args.get(key).and_then(Value::as_f64).unwrap_or(default);
        Thresholds {
            low: read("confidence_threshold_low", DEFAULT_LOW),
            medium: read("confidence_threshold_medium", DEFAULT_MEDIUM),
            high: read("confidence_threshold_high", DEFAULT_HIGH),
        }
        .validated()
    }

    pub fn validated(self) -> Result<Thresholds, ThresholdError> {
        if 0.0 < self.low && self.low < self.medium && self.medium < self.high && self.high < 1.0 {
            Ok(self)
        } else {
            Err(ThresholdError)
        }
    }
}

/// The deployment type a request calls for.
pub fn target_type(meta: &Lar1Meta, th: &Thresholds) -> &'static str {
    if meta.evidence.contains(&Evidence::Unverified) {
        "cloud-smart"
    } else if meta.time == Time::Mem {
        "cloud-fast"
    } else if meta.confidence < th.low {
        "cloud-smart"
    } else if meta.confidence < th.medium {
        "cloud-fast"
    } else if meta.confidence < th.high {
        "local"
    } else {
        "deep"
    }
}

/// A healthy deployment and its declared `lar1_type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate<'a> {
    pub lar1_type: Option<&'a str>,
}

/// The index of the first healthy candidate of the target type, else of the first healthy one
/// (the caller logs a warning for that case), `None` for no candidates. The flag is whether the
/// type matched.
pub fn select(
    meta: &Lar1Meta,
    deployments: &[Candidate<'_>],
    th: &Thresholds,
) -> Option<(usize, bool)> {
    let target = target_type(meta, th);
    deployments
        .iter()
        .position(|d| d.lar1_type == Some(target))
        .map(|index| (index, true))
        .or_else(|| (!deployments.is_empty()).then_some((0, false)))
}

/// The deployment types the strategy matches (§8.24.6).
pub const DEPLOYMENT_TYPES: [&str; 4] = ["cloud-smart", "cloud-fast", "local", "deep"];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("lar1_type must be one of cloud-smart, cloud-fast, local, deep")]
pub struct DeploymentTypeError;

/// A deployment's `lar1_type` must be one of the four types a request can be routed to.
pub fn validate_type(value: &str) -> Result<(), DeploymentTypeError> {
    if DEPLOYMENT_TYPES.contains(&value) {
        Ok(())
    } else {
        Err(DeploymentTypeError)
    }
}
