//! The trained tier predictor behind heuristic v2 (§8.24.3): for each of four tiers the
//! probability that the tier solves a request of this kind, from success counts of a labelled
//! dataset. A tier's probability is the global rate, shrunk towards by the request type's own
//! counts (prior mass 200) and then by the counts of the request's similarity cohort (prior mass
//! 20). Probabilities are made non-decreasing by tier with a running maximum and the required tier
//! is the first one that reaches the routing threshold, the top tier when none does.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::smart_routing::adaptive::request_type::RequestType;

const EMBEDDED_JSON: &str = include_str!("../../../data/complexity/ultrafeedback_tiers.json");
const TIERS: [u8; 4] = [1, 2, 3, 4];
pub const DEFAULT_ROUTING_THRESHOLD: f64 = 0.75;
const NON_ASCII_SHARE: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ArtifactError {
    #[error("the tier artifact is not readable")]
    Unreadable,
    #[error("global statistics must contain each tier exactly once")]
    GlobalTiers,
    #[error(
        "a statistic has a tier outside 1..=4, negative counts or more successes than observations"
    )]
    Statistic,
    #[error("statistics must be unique per request type or cohort and tier")]
    Duplicate,
    #[error("prior masses must be positive and the routing threshold within 0..=1")]
    Parameters,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct Counts {
    tier: u8,
    successes: f64,
    observations: f64,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct DomainCounts {
    tier: u8,
    successes: f64,
    observations: f64,
    request_type: RequestType,
}

#[derive(Debug, Clone, Deserialize)]
struct CohortCounts {
    tier: u8,
    successes: f64,
    observations: f64,
    cohort: String,
}

fn default_domain_mass() -> f64 {
    200.0
}

fn default_cohort_mass() -> f64 {
    20.0
}

fn default_threshold() -> f64 {
    DEFAULT_ROUTING_THRESHOLD
}

#[derive(Debug, Clone, Deserialize)]
struct Raw {
    schema_version: u8,
    global_statistics: Vec<Counts>,
    #[serde(default)]
    domain_statistics: Vec<DomainCounts>,
    #[serde(default)]
    cohort_statistics: Vec<CohortCounts>,
    #[serde(default = "default_domain_mass")]
    domain_prior_mass: f64,
    #[serde(default = "default_cohort_mass")]
    cohort_prior_mass: f64,
    #[serde(default = "default_threshold")]
    routing_threshold: f64,
}

#[derive(Debug, Clone)]
pub struct TierArtifact {
    global: BTreeMap<u8, Counts>,
    domain: BTreeMap<(RequestType, u8), Counts>,
    cohort: BTreeMap<(String, u8), Counts>,
    domain_prior_mass: f64,
    cohort_prior_mass: f64,
    routing_threshold: f64,
}

/// The four tier probabilities (index 0 is tier 1) after the running maximum, and the tier the
/// threshold selects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    pub probabilities: [f64; 4],
    pub required_tier: u8,
}

fn counts_ok(tier: u8, successes: f64, observations: f64) -> bool {
    TIERS.contains(&tier)
        && successes.is_finite()
        && observations.is_finite()
        && successes >= 0.0
        && observations > 0.0
        && successes <= observations
}

impl TierArtifact {
    pub fn parse(json: &str) -> Result<TierArtifact, ArtifactError> {
        let raw: Raw = serde_json::from_str(json).map_err(|_| ArtifactError::Unreadable)?;
        if raw.schema_version != 1 {
            return Err(ArtifactError::Unreadable);
        }
        let all_ok = raw
            .global_statistics
            .iter()
            .all(|c| counts_ok(c.tier, c.successes, c.observations))
            && raw
                .domain_statistics
                .iter()
                .all(|c| counts_ok(c.tier, c.successes, c.observations))
            && raw
                .cohort_statistics
                .iter()
                .all(|c| counts_ok(c.tier, c.successes, c.observations));
        if !all_ok {
            return Err(ArtifactError::Statistic);
        }
        let global: BTreeMap<u8, Counts> =
            raw.global_statistics.iter().map(|c| (c.tier, *c)).collect();
        if raw.global_statistics.len() != TIERS.len() || global.len() != TIERS.len() {
            return Err(ArtifactError::GlobalTiers);
        }
        let domain: BTreeMap<(RequestType, u8), Counts> = raw
            .domain_statistics
            .iter()
            .map(|c| {
                (
                    (c.request_type, c.tier),
                    Counts {
                        tier: c.tier,
                        successes: c.successes,
                        observations: c.observations,
                    },
                )
            })
            .collect();
        let cohort: BTreeMap<(String, u8), Counts> = raw
            .cohort_statistics
            .iter()
            .map(|c| {
                (
                    (c.cohort.clone(), c.tier),
                    Counts {
                        tier: c.tier,
                        successes: c.successes,
                        observations: c.observations,
                    },
                )
            })
            .collect();
        if domain.len() != raw.domain_statistics.len()
            || cohort.len() != raw.cohort_statistics.len()
        {
            return Err(ArtifactError::Duplicate);
        }
        let parameters_ok = raw.domain_prior_mass > 0.0
            && raw.cohort_prior_mass > 0.0
            && raw.domain_prior_mass.is_finite()
            && raw.cohort_prior_mass.is_finite()
            && (0.0..=1.0).contains(&raw.routing_threshold);
        if !parameters_ok {
            return Err(ArtifactError::Parameters);
        }
        Ok(TierArtifact {
            global,
            domain,
            cohort,
            domain_prior_mass: raw.domain_prior_mass,
            cohort_prior_mass: raw.cohort_prior_mass,
            routing_threshold: raw.routing_threshold,
        })
    }

    pub fn routing_threshold(&self) -> f64 {
        self.routing_threshold
    }

    /// The prediction for `prompt` of `request_type`; `threshold` replaces the artifact's own.
    pub fn predict(
        &self,
        prompt: &str,
        request_type: RequestType,
        threshold: Option<f64>,
    ) -> Prediction {
        let cohort = similarity_cohort(prompt, request_type);
        let mut probabilities = [0.0f64; 4];
        let mut best = 0.0f64;
        for (slot, tier) in probabilities.iter_mut().zip(TIERS) {
            best = best.max(self.probability(tier, request_type, &cohort));
            *slot = best;
        }
        let threshold = threshold.unwrap_or(self.routing_threshold);
        let required_tier = probabilities
            .iter()
            .zip(TIERS)
            .find(|(probability, _)| **probability >= threshold)
            .map_or(4, |(_, tier)| tier);
        Prediction {
            probabilities,
            required_tier,
        }
    }

    fn probability(&self, tier: u8, request_type: RequestType, cohort: &str) -> f64 {
        let global_mean = self
            .global
            .get(&tier)
            .map_or(0.0, |c| (c.successes + 1.0) / (c.observations + 2.0));
        let domain_mean = posterior_mean(
            self.domain.get(&(request_type, tier)),
            self.domain_prior_mass,
            global_mean,
        );
        posterior_mean(
            self.cohort.get(&(cohort.to_owned(), tier)),
            self.cohort_prior_mass,
            domain_mean,
        )
    }
}

fn posterior_mean(statistic: Option<&Counts>, prior_mass: f64, prior_mean: f64) -> f64 {
    match statistic {
        None => prior_mean,
        Some(c) => (c.successes + prior_mass * prior_mean) / (c.observations + prior_mass),
    }
}

fn pattern(source: &str, insensitive: bool) -> Option<Regex> {
    RegexBuilder::new(source)
        .case_insensitive(insensitive)
        .build()
        .ok()
}

static CODE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    pattern(
        r"```|\b(def|class|function|python|javascript|typescript|sql|code)\b",
        true,
    )
});
static MATH: LazyLock<Option<Regex>> = LazyLock::new(|| {
    pattern(
        r"\b(solve|calculate|equation|probability|theorem|proof|integral)\b|[$=]",
        true,
    )
});
static MULTIPLE_CHOICE: LazyLock<Option<Regex>> =
    LazyLock::new(|| pattern(r"(?:^|\s)[A-D][.)]\s", false));

fn hit(regex: &LazyLock<Option<Regex>>, prompt: &str) -> u8 {
    u8::from(regex.as_ref().is_some_and(|r| r.is_match(prompt)))
}

/// Whether the cohort patterns compiled: code, math and multiple choice.
pub fn cohort_patterns_compiled() -> bool {
    CODE.is_some() && MATH.is_some() && MULTIPLE_CHOICE.is_some()
}

/// The cohort key of a prompt: request type, length bucket (characters: under 200, 800, 2000 or
/// more), code, math and multiple-choice markers and whether more than a tenth of the characters
/// are non-ASCII.
pub fn similarity_cohort(prompt: &str, request_type: RequestType) -> String {
    let length = prompt.chars().count();
    let bucket = if length < 200 {
        "short"
    } else if length < 800 {
        "medium"
    } else if length < 2000 {
        "long"
    } else {
        "very_long"
    };
    let non_ascii = prompt.chars().filter(|c| u32::from(*c) > 127).count();
    let international = u8::from(non_ascii as f64 / length.max(1) as f64 > NON_ASCII_SHARE);
    format!(
        "{}|{bucket}|code={}|math={}|mc={}|intl={international}",
        request_type.name(),
        hit(&CODE, prompt),
        hit(&MATH, prompt),
        hit(&MULTIPLE_CHOICE, prompt),
    )
}

static EMBEDDED: LazyLock<Result<TierArtifact, ArtifactError>> =
    LazyLock::new(|| TierArtifact::parse(EMBEDDED_JSON));

/// The artifact shipped with the gateway.
pub fn embedded() -> Result<&'static TierArtifact, ArtifactError> {
    EMBEDDED.as_ref().map_err(|error| *error)
}

/// The content hash of the embedded artifact, recorded with a decision.
pub fn embedded_artifact_sha256() -> String {
    hex::encode(Sha256::digest(EMBEDDED_JSON.as_bytes()))
}
